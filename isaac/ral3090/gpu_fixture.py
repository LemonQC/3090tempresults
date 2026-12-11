"""Source-free physical calibration fixture for the native SR5 benchmark.

An explicit simulated box and a geometry-derived target are test inputs,
not positive labels. Every world must physically pick and hold the box.
"""
import math
import torch

from srnew.io import atomic_json
from ral_dls_motion import qapply, qnorm

SIZE=(.040,.040,.060)
MASS=.080
RELEASE=.006


def configure(cfg, sim_utils, base):
    # Reuse the calibrated legacy SR5/table scene but replace its object with
    # an ordinary rigid cuboid. No special attachment or disabled dynamics.
    cfg.scene.robot.init_state.joint_pos["ral_.*_jaw"]=.04
    cfg.scene.object.spawn=sim_utils.CuboidCfg(
        size=SIZE, mass_props=sim_utils.MassPropertiesCfg(mass=MASS),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True,kinematic_enabled=False,
                                                     disable_gravity=False,solver_position_iteration_count=16),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.8,dynamic_friction=.6,restitution=0.),
        activate_contact_sensors=True)
    cfg.scene.object.init_state.pos=(float(base[0])+.50,float(base[1]),SIZE[2]/2+RELEASE)
    cfg.scene.object.init_state.rot=(1.,0.,0.,0.)
    return cfg


@torch.no_grad()
def make_reset(env,robot,obj,robot_ids,object_ids,out):
    from pxr import Usd,UsdGeom
    from srnew.planner import BASE
    device=robot.device
    n=robot.num_instances
    scene=env.scene
    dt=env.physics_dt
    def t(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
    ro=scene.env_origins[robot_ids]
    oo=scene.env_origins[object_ids]
    qhome=robot.data.default_joint_pos.clone()
    jaws=[robot.joint_names.index("ral_"+side+"_jaw") for side in ("left","right")]
    qhome[:,jaws]=.04
    root=robot.data.default_root_state[:,:7].clone()
    root[:,:3]+=ro
    expected_base=ro+t(BASE)
    if float((root[:,:3]-expected_base).abs().max())>.002:
        raise RuntimeError("SR5 default root does not match the calibrated world anchor")
    palm=robot.body_names.index("ral_tcp")
    def restore_robot():
        scene.reset()
        robot.write_root_pose_to_sim(root)
        robot.write_root_velocity_to_sim(torch.zeros((n,6),device=device))
        robot.write_joint_state_to_sim(qhome,torch.zeros_like(qhome))
        robot.set_joint_position_target(qhome)
        robot.set_joint_velocity_target(torch.zeros_like(qhome))
        env.action_manager.reset()
        scene.write_data_to_sim()
        env.sim.forward()
        scene.update(dt)
    restore_robot()
    pose=(robot.data.body_link_pose_w[:,palm] if hasattr(robot.data,"body_link_pose_w")
          else robot.data.body_state_w[:,palm,:7]).clone()
    home=pose[:,:3]-ro
    homeq=qnorm(pose[:,3:7])
    down=qapply(homeq,t([0.,0.,1.]).expand(n,-1))
    if not bool(torch.isfinite(pose).all()) or not bool((down[:,2]<-.97).all()):
        raise RuntimeError("SR5 home TCP is not the calibrated downward observation pose")
    # The tabletop is static: compute its actual top from the scene asset,
    # instead of assuming the table root position is its top surface.
    robot_path=str(robot.root_physx_view.prim_paths[0])
    table_path=robot_path.split("/Robot",1)[0]+"/Table"
    table=scene.stage.GetPrimAtPath(table_path)
    if not table.IsValid():raise RuntimeError("Missing calibration tabletop")
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],
                            useExtentsHint=False).ComputeWorldBound(table).ComputeAlignedRange()
    low=t(list(bounds.GetMin()))-ro[0]
    high=t(list(bounds.GetMax()))-ro[0]
    if not bool(torch.isfinite(low).all() and torch.isfinite(high).all()) or float(high[2]-low[2])<=0:
        raise RuntimeError("Invalid tabletop bounds")
    # Vary local XY and yaw deterministically. Unlike a trace replay each
    # world has an independently computed target and live state feedback.
    i=robot_ids
    delta=t([-.02,0.,.02])
    xy=home[:,:2]+torch.stack((delta[i%3],delta[(i//3)%3]),dim=1)
    yaw=(i%3-1).to(torch.float32)*math.radians(10.)
    rest=torch.cat((xy,(high[2]+SIZE[2]/2).expand(n,1)),dim=1)
    if not bool(((xy>=low[:2]+.06)&(xy<=high[:2]-.06)).all()):
        raise RuntimeError("Calibration fixture outside usable tabletop")
    rest_q=torch.stack((torch.cos(yaw/2),torch.zeros_like(yaw),torch.zeros_like(yaw),torch.sin(yaw/2)),-1)
    # Bind exact environment IDs in case PhysX orders objects differently.
    index={int(e):j for j,e in enumerate(robot_ids.tolist())}
    order=torch.tensor([index[int(e)] for e in object_ids.tolist()],device=device)
    release=rest[order].clone()+oo
    release[:,2]+=RELEASE
    release_pose=torch.cat((release,rest_q[order]),dim=1)
    def reset():
        restore_robot()
        obj.reset()
        obj.write_root_pose_to_sim(release_pose)
        obj.write_root_velocity_to_sim(torch.zeros((n,6),device=device))
        scene.write_data_to_sim()
        env.sim.forward();scene.update(dt)
        base_error=(robot.root_physx_view.get_root_transforms()[:,:3]-expected_base).abs().max()
        object_error=(obj.root_physx_view.get_transforms()[:,:3]-release).abs().max()
        error=torch.maximum(base_error,object_error)
        if not bool(torch.isfinite(error)) or float(error)>.002:
            raise RuntimeError("Fixture reset/anchor mismatch: "+str(float(error)))
        return float(error)
    reset()
    spec=dict(object_id="ral_calibration_box_040_040_060",size_m=list(SIZE),mass_kg=MASS,
              friction={"static":.8,"dynamic":.6},release_height_m=RELEASE,
              table_top_local_m=float(high[2]),table_bounds_local=[low.tolist(),high.tolist()],
              target_offset_above_center_m=.008,xy_offsets_m=[-.02,0.,.02],
              object_yaw_offsets_deg=[-10,0,10],grasp_orientation="calibrated downward home TCP",
              input_kind="procedural_physical_fixture_not_preverified",
              scope="calibration only; not GOMP dataset labels or learned grasp proposal")
    atomic_json(out/"fixture_config.json",spec)
    return reset,rest,rest_q,homeq,pose,spec
