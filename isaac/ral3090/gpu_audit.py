"""Replay a verified SR5 action trace in cloned native GPU PhysX scenes."""
from hashlib import sha256
import json
import re
from time import perf_counter, time

import numpy as np
import torch

from srnew.io import atomic_json


def joint_observation(env):
    return env.scene["robot"].data.joint_pos


def configure_gpu_anchors(env, env_ids=None):
    import carb
    from pxr import Gf, UsdPhysics
    from srnew.planner import BASE

    origins = env.scene.env_origins.cpu().numpy()
    anchored = set()
    for prim in env.scene.stage.Traverse():
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        hit = re.search(r"/env_(\d+)/Robot/",str(prim.GetPath()))
        joint = UsdPhysics.FixedJoint(prim)
        if hit and not joint.GetBody0Rel().GetTargets():
            slot = int(hit[1])
            if slot in anchored:
                raise RuntimeError(f"More than one fixed world anchor for GPU SR5 scene {slot}")
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(*map(float,origins[slot]+BASE)))
            anchored.add(slot)
    if len(anchored)!=env.num_envs:
        raise RuntimeError(f"Expected {env.num_envs} world anchors, found {len(anchored)}")
    settings = carb.settings.get_settings()
    for name in ("fabricUpdateTransformations", "fabricUpdateVelocities",
                 "fabricUpdateJointStates", "useFastCache"):
        settings.set_bool("/physics/"+name,True)


def run(source, manifest, out, worlds, repeats, dls_mode="substep", *, closed_loop=False, source_slot=0, min_success_rate=.95):
    import isaaclab.sim as sim_utils
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.math import quat_apply_inverse, quat_inv, quat_mul
    from lib.tasks.sr5.sr5_gomp_env_cfg import SR5GOMPEnvCfg

    @configclass
    class RobotOnly(ObservationGroupCfg):
        joints = ObservationTermCfg(func=joint_observation)

    # Keep the validated table, USD arm, joint drives, decimation and 6D DLS
    # controls. Every clone replays the same scene, making this a throughput
    # and GPU contact sanity check with an exact input trace.
    fixture=source is None
    if fixture:
        if not closed_loop:raise ValueError("Source-free mode is closed-loop only")
        # The asset metadata is required by SR5GOMPEnvCfg construction;
        # the actual spawned object is replaced by the physical fixture below.
        asset=next(r for r in manifest["objects"] if r["object_id"]=="gomp_seen_002")
    else:
        result = json.loads((source/"result.json").read_text())
        winner = next(row for row in result["rows"] if row["slot"]==source_slot and row["label"]==1)
        trial = next(t for t in winner["trials"] if t["label"]==1)
        asset = next(r for r in manifest["objects"] if r["object_id"]==winner["object_id"])
        replay = source/f'rank_{trial["rank"]:02d}.npz'
        state_file = source/"initial.pt"
        if sha256(state_file.read_bytes()).hexdigest()!=result["snapshot_sha256"]:
            raise RuntimeError(f"Saved physical initial state has changed: {state_file}")
        state = torch.load(state_file, map_location="cpu", weights_only=False)
    asset_file = out/"object_batch.json"
    atomic_json(asset_file, [{"id":0,"usd_path":asset["usd_path"],"scale":asset["scale"]}])
    cfg = SR5GOMPEnvCfg(object_file=str(asset_file), random_mass=False, random_scale=False)
    cfg.scene.num_envs = worlds
    cfg.scene.replicate_physics = False
    cfg.scene.wrist_camera = None
    cfg.scene.external_camera = None
    cfg.scene.ee_frame = None
    cfg.scene.robot.spawn.activate_contact_sensors = True
    if fixture:
        from srnew.planner import BASE
        from .gpu_fixture import configure
        configure(cfg,sim_utils,BASE)
    else:
        cfg.scene.object.spawn = cfg.scene.object.spawn.assets_cfg[0]
    cfg.scene.object.spawn.activate_contact_sensors = True
    cfg.scene.table.spawn.activate_contact_sensors = True
    cfg.sim.device = "cuda:0"
    cfg.sim.use_fabric = True
    cfg.rerender_on_reset = False
    cfg.observations = {"robot": RobotOnly()}
    cfg.events.sr5_anchors.func = configure_gpu_anchors
    for event in ("reset_robot", "reset_object_init_pose", "reset_object_target_state", "reset_friction"):
        setattr(cfg.events, event, None)
    setup_start = perf_counter()
    env = ManagerBasedEnv(cfg)
    setup_seconds = perf_counter()-setup_start

    try:
        scene = env.scene
        robot, obj = scene["robot"], scene["object"]
        arm = env.action_manager.get_term("arm_action")
        palm = robot.body_names.index("ral_tcp")
        jaw = [robot.joint_names.index(n) for n in ("ral_left_jaw", "ral_right_jaw")]
        device = env.device
        view = sim_utils.SimulationContext.instance().get_physics_context()
        native_gpu = (view.is_gpu_dynamics_enabled() and str(view.get_broadphase_type()).upper()=="GPU")
        if not native_gpu:
            raise RuntimeError(f"Expected native GPU dynamics and broadphase, got {view.get_broadphase_type()}")
        tensor_view = robot.root_physx_view.get_dof_positions()
        if not tensor_view.is_cuda or tensor_view.shape[0]!=worlds:
            raise RuntimeError(f"Unexpected native articulation tensor {tensor_view.device} {tensor_view.shape}")
        physics = obj.root_physx_view
        if not physics.get_transforms().is_cuda or physics.count!=worlds:
            raise RuntimeError("Native object view is not fully batched on CUDA")
        from isaacsim.core.simulation_manager import SimulationManager
        root_view = SimulationManager.get_physics_sim_view()
        prefix = "/World/envs/env_*"
        target = f"{prefix}/Object"
        table = f"{prefix}/Table/Thor_table"
        contact_views=()
        if not closed_loop:
            left = root_view.create_rigid_contact_view(f"{prefix}/Robot/ral_left_finger", [target])
            right = root_view.create_rigid_contact_view(f"{prefix}/Robot/ral_right_finger", [target])
            support = root_view.create_rigid_contact_view(target, [table])
            contact_views = (left, right, support)
            if any(v.sensor_count!=worlds or v.filter_count!=1 for v in contact_views):
                raise RuntimeError("Native contact views do not match the exact frozen scene slots")
        def slot_ids(native_paths):
            ids = [int(re.search(r"/env_(\d+)/",path)[1]) for path in native_paths]
            if sorted(ids)!=list(range(worlds)):
                raise RuntimeError("Native CUDA view does not cover each scene exactly once")
            return torch.as_tensor(ids, device=device)

        robot_ids = slot_ids(robot.root_physx_view.prim_paths)
        object_ids = slot_ids(physics.prim_paths)
        robot_order, object_order = robot_ids.argsort(), object_ids.argsort()
        contact_orders = [slot_ids(v.sensor_paths).argsort() for v in contact_views]
        robot_origins = scene.env_origins[robot_ids]
        object_origins = scene.env_origins[object_ids]
        atomic_json(out/"slot_binding.json", {"articulation":robot_ids.tolist(), "object":object_ids.tolist(),
                    "contact_sensors":[v.sensor_paths for v in contact_views]})
        if fixture:
            from .gpu_fixture import make_reset
            from .gpu_closed_loop import run as qualify_closed_loop
            reset,expected,q_expected,grasp_q,home_pose,spec=make_reset(env,robot,obj,robot_ids,object_ids,out)
            return qualify_closed_loop(env,robot,obj,out,None,{"object_id":spec["object_id"]},None,None,
                    robot_ids,object_ids,reset,expected,q_expected,env.physics_dt,repeats,min_success_rate,setup_seconds,
                    fixture=dict(spec=spec,grasp_q=grasp_q,home_pose=home_pose))
        if not closed_loop:
            with np.load(replay,allow_pickle=False) as raw:
                action = torch.as_tensor(raw["action"][:,source_slot],device=device)
                jaws = torch.as_tensor(raw["v_jaw_target"][:,source_slot],device=device)
                phases = raw["phase"].copy()
        dt = env.physics_dt
        gpu_robot = state["scene"]["articulation"]["robot"]
        gpu_obj = state["scene"]["rigid_object"]["object"]
        cpu_table = state["scene"]["rigid_object"]["table"]["root_pose"][source_slot,:3]
        source_origin = cpu_table.to(device)-scene["table"].data.default_root_state[0,:3]
        expected_robot = gpu_robot["root_pose"][source_slot,:3].to(device)-source_origin
        expected_object = gpu_obj["root_pose"][source_slot,:3].to(device)-source_origin

        def batched(x):
            return x[source_slot:source_slot+1].to(device).expand(worlds,-1).clone()

        def reset():
            scene.reset()
            base = batched(gpu_robot["root_pose"])
            base[:,:3] = expected_robot + robot_origins
            robot.write_root_pose_to_sim(base)
            robot.write_root_velocity_to_sim(batched(gpu_robot["root_velocity"]))
            robot.write_joint_state_to_sim(batched(gpu_robot["joint_position"]),batched(gpu_robot["joint_velocity"]))
            robot.set_joint_position_target(batched(state["joint_position_target"]))
            robot.set_joint_velocity_target(batched(state["joint_velocity_target"]))
            root = batched(gpu_obj["root_pose"])
            root[:,:3] = expected_object + object_origins
            obj.write_root_pose_to_sim(root)
            obj.write_root_velocity_to_sim(batched(gpu_obj["root_velocity"]))
            env.action_manager.reset()
            ik = arm._ik_controller
            for k,count in state["ik"].items():
                getattr(ik,k).copy_(batched(count))
            scene.write_data_to_sim()
            base = robot.root_physx_view.get_root_transforms()[:, :3]-robot_origins
            target = physics.get_transforms()[:, :3]-object_origins
            error = torch.maximum((base-expected_robot).abs().max(),(target-expected_object).abs().max())
            if not bool(torch.isfinite(error)) or float(error)>.002:
                raise RuntimeError(f"GPU robot clone anchor mismatch: {float(error):.6f} m")
            return float(error)

        def impulses():
            return torch.stack([v.get_contact_force_matrix(dt=dt).reshape(worlds,3)[order].norm(dim=1)
                                for v,order in zip(contact_views,contact_orders,strict=True)],dim=1)

        if closed_loop:
            from .gpu_closed_loop import run as qualify_closed_loop
            return qualify_closed_loop(env,robot,obj,out,source,winner,trial,source_slot,robot_ids,
                    object_ids,reset,expected_object,gpu_obj["root_pose"][source_slot,3:7].to(device),dt,repeats,min_success_rate,setup_seconds)
        for rep in range(repeats):
            base_error = reset()
            torch.cuda.synchronize()
            started = time()
            start = perf_counter()
            sensor, poses, relative_pos, relative_quat, anchor_drift = [], [], [], [], []
            for tick,(u,j) in enumerate(zip(action,jaws,strict=True),1):
                env.action_manager.process_action(u.expand(worlds,-1))
                robot.set_joint_position_target(j.expand(worlds,-1),joint_ids=jaw)
                if dls_mode=="control":
                    env.action_manager.apply_action()
                    scene.write_data_to_sim()
                for _ in range(cfg.decimation):
                    if dls_mode=="substep":
                        env.action_manager.apply_action()
                        scene.write_data_to_sim()
                    env.sim.step(render=False)
                    if dls_mode=="substep":
                        scene.update(dt)
                if dls_mode=="control":
                    scene.update(dt*cfg.decimation)
                sensor.append(impulses())
                op = obj.data.root_pos_w[object_order]
                oq = obj.data.root_quat_w[object_order]
                pp = robot.data.body_pos_w[robot_order,palm]
                pq = robot.data.body_quat_w[robot_order,palm]
                poses.append(op-scene.env_origins)
                relative_pos.append(quat_apply_inverse(pq,op-pp))
                relative_quat.append(quat_mul(quat_inv(pq),oq))
                base = robot.root_physx_view.get_root_transforms()[:, :3]-robot_origins
                anchor_drift.append((base-expected_robot).abs().amax(dim=1)[robot_order])
                if tick%30==0:
                    atomic_json(out/"live_control.json", {"phase":"gpu_trace_replay", "worlds":worlds,
                                "control_rows":tick, "target_control_rows":len(action)})
            torch.cuda.synchronize()
            seconds = perf_counter()-start
            finished = time()
            forces = torch.stack(sensor)
            coords = torch.stack(poses)
            ridx = torch.as_tensor(phases=="hold",device=device)
            hold_z = coords[ridx,:,2]-expected_object[2]
            rel_pos = torch.stack(relative_pos)[ridx]
            rel_quat = torch.stack(relative_quat)[ridx]
            slip = (rel_pos-rel_pos[:1]).norm(dim=-1).amax(dim=0)
            rotation = torch.rad2deg(2*torch.acos(torch.nn.functional.cosine_similarity(
                rel_quat,rel_quat[:1].expand_as(rel_quat),dim=-1).abs().clamp(0.,1.))).amax(dim=0)
            bilateral = (forces[ridx,:,:2]>0).all(dim=(0,2))
            on_table = (forces[ridx,:,2]>0).any(dim=0)
            anchor_error = torch.stack(anchor_drift).amax(dim=0)
            strict_diag = (bilateral & ~on_table & (hold_z>=.08).all(dim=0) &
                           (slip<=.012) & (rotation<=15.) & (anchor_error<=.002))
            np.savez_compressed(out/f"replay_{rep:02d}.npz",forces_N=forces.cpu().numpy(),
                                positions_scene_m=coords.cpu().numpy(),phase=phases,
                                hold_slip_m=slip.cpu().numpy(),hold_rot_deg=rotation.cpu().numpy(),
                                dynamic_anchor_error_m=anchor_error.cpu().numpy())
            report = {"status":"COMPLETE","device":str(device),"gpu":torch.cuda.get_device_name(),
                "gpu_dynamics":native_gpu,"broadphase":view.get_broadphase_type(),
                "articulation_tensor_device":str(tensor_view.device),"object_tensor_device":str(physics.get_transforms().device),
                "worlds":worlds,"control_steps":len(action),"substeps_per_control":cfg.decimation,
                "dls_mode":dls_mode,
                "physics_dt_s":dt,"replay":rep,"seconds":seconds,
                "scene_setup_seconds":setup_seconds,
                "started_unix_s":started,"finished_unix_s":finished,
                "world_control_steps_per_s":len(action)*worlds/seconds,
                "world_physics_steps_per_s":len(action)*worlds*cfg.decimation/seconds,
                "rendering":False,"source":str(replay),"object_id":winner["object_id"],
                "source_scene_origin_m":source_origin.tolist(),"source_local_object_m":expected_object.tolist(),
                "initial_world_transfer_error_m":base_error,
                "max_dynamic_anchor_error_m":float(anchor_error.max()),
                "failed_dynamic_anchors":int((anchor_error>.002).sum()),
                "finite":bool(torch.isfinite(coords).all() and torch.isfinite(forces).all()),
                "table_contact_worlds":int((forces[:,:,2]>0).any(dim=0).sum()),
                "both_fingers_hold_worlds":int(bilateral.sum()),"contact_based_hold_diagnostic":int(strict_diag.sum()),
                "hold_frames":int(ridx.sum()),"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
                "scope":"Repeated known action trace with live GPU DLS and target/table contact tensor reads. No PPO update or formal grasp safety verdict."}
            atomic_json(out/"summary.json",report)
            print("RAL_GPU_REPLAY",json.dumps(report,allow_nan=False),flush=True)
    finally:
        env.close()
