"""Scale qualification for SR5 native physics + deployment-facing depth.

This is a sensor/control throughput benchmark, NOT a grasp success or PPO
experiment. It uses one real GOMP asset type per run and homogeneous clones.
Native external depth is enabled only for the reference qualification.
"""
from dataclasses import asdict
import math
import json
import re
from time import perf_counter,time
from pathlib import Path

import torch

from srnew.io import atomic_json
from ral_dls_motion import qapply,qinv,qmul,qnorm,rot_error
from ral_depth_observation import DepthCalibration,DepthObservation
from ral_nvdr_scene import load_rigid_visual_meshes,poses_in_base,NvdrDepthRenderer


def ids(paths,n,device):
    result=[int(re.search(r"/env_(\d+)(?:/|$)",str(p))[1]) for p in paths]
    if sorted(result)!=list(range(n)):
        raise RuntimeError("Native view does not bind every environment exactly once")
    return torch.as_tensor(result,device=device)


def root_pose(asset):
    d=asset.data
    return d.root_link_pose_w if hasattr(d,"root_link_pose_w") else d.root_pose_w


def report_progress(out,phase,**fields):
    payload=dict(phase=phase,unix_s=time(),**fields)
    atomic_json(out/"live_visual.json",payload)
    print("RAL_VECTOR",json.dumps(payload,allow_nan=False),flush=True)


@torch.no_grad()
def run(manifest,out,worlds,steps,asset_id,calibration_path=None,reference=False,
        width=160,height=120,chunk_worlds=16,backend="cuda",tune_chunks=False,fast_render=False,focus_sampling=False):
    import isaaclab.sim as sim_utils
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationGroupCfg,ObservationTermCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.math import matrix_from_quat
    from lib.tasks.sr5.sr5_gomp_env_cfg import SR5GOMPEnvCfg
    from .gpu_audit import configure_gpu_anchors,joint_observation
    if focus_sampling and not fast_render:
        raise ValueError("Focus-sampling audit requires the qualified fast renderer")
    if reference and calibration_path is not None:
        raise ValueError("Reference run obtains its calibration from live native RGB-D")
    if not reference and calibration_path is None:
        raise ValueError("Scale run requires a passed native-camera calibration file")
    asset=next(r for r in manifest["objects"] if r["object_id"]==asset_id)
    atomic_json(out/"object_batch.json",[dict(id=0,usd_path=asset["usd_path"],scale=asset["scale"])])
    @configclass
    class RobotOnly(ObservationGroupCfg):
        joints=ObservationTermCfg(func=joint_observation)
    cfg=SR5GOMPEnvCfg(object_file=str(out/"object_batch.json"),random_mass=False,random_scale=False,
                    camera_width=640,camera_height=480,use_tiled_camera=True,
                    external_camera_width=640,external_camera_height=480)
    cfg.scene.num_envs=worlds
    cfg.scene.replicate_physics=False
    cfg.scene.object.spawn=cfg.scene.object.spawn.assets_cfg[0]
    cfg.scene.robot.init_state.joint_pos["ral_.*_jaw"]=.04
    cfg.scene.wrist_camera=None
    cfg.scene.ee_frame=None
    if reference:
        cfg.scene.external_camera.update_period=0.
        cfg.scene.external_camera.data_types=["distance_to_image_plane"]
        cfg.scene.external_camera.update_latest_camera_pose=True
    else:
        cfg.scene.external_camera=None
    cfg.sim.device="cuda:0"
    cfg.sim.use_fabric=True
    cfg.seed=309072
    cfg.rerender_on_reset=False
    cfg.observations={"robot":RobotOnly()}
    cfg.events.sr5_anchors.func=configure_gpu_anchors
    for name in ("reset_robot","reset_object_init_pose","reset_object_target_state","reset_friction"):
        setattr(cfg.events,name,None)
    report_progress(out,"scene_setup_begin",worlds=worlds,reference=reference,asset=asset_id)
    t0=perf_counter()
    env=ManagerBasedEnv(cfg)
    setup=perf_counter()-t0
    try:
        scene=env.scene
        robot,obj,table=scene["robot"],scene["object"],scene["table"]
        device=torch.device(env.device);n=robot.num_instances;dt=env.physics_dt
        context=sim_utils.SimulationContext.instance().get_physics_context()
        if n!=worlds or not robot.root_physx_view.get_dof_positions().is_cuda or not obj.root_physx_view.get_transforms().is_cuda or not context.is_gpu_dynamics_enabled() or str(context.get_broadphase_type()).upper()!="GPU":
            raise RuntimeError("Native GPU scene qualification failed")
        ri=ids(robot.root_physx_view.prim_paths,n,device)
        oi=ids(obj.root_physx_view.prim_paths,n,device)
        ti=ids(table.root_physx_view.prim_paths,n,device)
        oo=oi.argsort()[ri];to=ti.argsort()[ri]
        first=int(torch.where(ri==0)[0][0])
        obj_first=int(torch.where(oi==0)[0][0])
        table_first=int(torch.where(ti==0)[0][0])
        link_paths=list(map(str,robot.root_physx_view.link_paths[first]))
        if [p.rsplit("/",1)[-1] for p in link_paths]!=list(robot.body_names):
            raise RuntimeError("Native robot link order differs from mesh body order")
        op=str(obj.root_physx_view.prim_paths[obj_first])
        tp=str(table.root_physx_view.prim_paths[table_first])
        prefix=str(robot.root_physx_view.prim_paths[first]).split("/Robot",1)[0]
        body_paths=link_paths+[op,tp]
        body_count=len(link_paths)
        origins=scene.env_origins[ri]
        def body_poses():
            d=robot.data
            links=d.body_link_pose_w if hasattr(d,"body_link_pose_w") else d.body_state_w[:,:,:7]
            poses=torch.cat((links,root_pose(obj)[oo,None,:],root_pose(table)[to,None,:]),1)
            return poses_in_base(poses,root_pose(robot))
        report_progress(out,"mesh_setup",worlds=n)
        meshes,tri,inventory=load_rigid_visual_meshes(scene.stage,[prefix+"/Robot",prefix+"/Object",prefix+"/Table"],body_paths,device)
        if not all(any(i==j for i,_ in meshes) for j in (body_count,body_count+1)) or not any(i<body_count for i,_ in meshes):
            raise RuntimeError("Must render object, robot AND tabletop")
        atomic_json(out/"mesh_inventory.json",inventory)
        obj_vertices=next(v for i,v in meshes if i==body_count)
        table_vertices=next(v for i,v in meshes if i==body_count+1)
        jaws=[robot.joint_names.index("ral_"+s+"_jaw") for s in ("left","right")]
        arm=[robot.joint_names.index("joint"+str(i)) for i in range(1,7)]
        palm=robot.body_names.index("ral_tcp")
        qhome=robot.data.default_joint_pos.clone();qhome[:,jaws]=.04
        limits=robot.data.soft_joint_pos_limits
        root=robot.data.default_root_state[:,:7].clone();root[:,:3]+=origins
        if not robot.is_fixed_base:
            raise RuntimeError("Expected calibrated fixed-base SR5")
        def forward():
            scene.write_data_to_sim();env.sim.forward();scene.update(dt)
        def home_robot():
            scene.reset()
            robot.write_root_pose_to_sim(root)
            robot.write_root_velocity_to_sim(torch.zeros((n,6),device=device))
            robot.write_joint_state_to_sim(qhome,torch.zeros_like(qhome))
            robot.set_joint_position_target(qhome)
            robot.set_joint_velocity_target(torch.zeros_like(qhome))
            env.action_manager.reset()
            forward()
        home_robot()
        p=body_poses()
        table_q=p[first,body_count+1,3:7].expand(len(table_vertices),-1)
        table_world=qapply(table_q,table_vertices)+p[first,body_count+1,:3]
        table_top=float(table_world[:,2].max())
        tcp=p[:,palm,:3]
        # Independent physical object starts under each live calibrated TCP.
        # Small XY offsets exercise image variation; poses are not labels.
        x=tcp[:,:2].clone()
        x[:,0]+=(ri%3-1)*.012
        x[:,1]+=((ri//3)%3-1)*.012
        z=table_top-float(obj_vertices[:,2].min())+.015
        local=torch.cat((x,torch.full((n,1),z,device=device)),1)
        bq=root[:,3:7]
        world=qapply(qnorm(bq),local)+root[:,:3]
        pose_robot_order=torch.cat((world,bq),1)
        inverse=oo.argsort()
        release=pose_robot_order[inverse]
        sub=max(1,round(.025/dt))
        def advance(joints,substeps):
            robot.set_joint_position_target(joints)
            scene.write_data_to_sim()
            for _ in range(substeps):env.sim.step(render=False)
            scene.update(dt*substeps)
        def reset():
            home_robot()
            obj.reset()
            obj.write_root_pose_to_sim(release)
            obj.write_root_velocity_to_sim(torch.zeros((n,6),device=device))
            forward()
            for _ in range(math.ceil(.75/(dt*sub))):advance(qhome,sub)
        reset()
        crop_min=(.18,-.32,table_top-.035)
        crop_max=(.90,.32,table_top+.45)
        def read_native():
            # Refresh renderer only in the small reference scene, never in the
            # scale benchmark or the policy training loop.
            for _ in range(3):env.sim.render()
            cam=scene["external_camera"]
            cam.update(dt,force_recompute=True)
            d=cam.data
            paths=getattr(cam._view,"prim_paths",None)
            if paths is None:raise RuntimeError("Cannot audit native camera-to-world ordering")
            ci=ids(paths,n,device);co=ci.argsort()[ri]
            native=d.output["distance_to_image_plane"][co,...,0].clone()
            camera_pose=torch.cat((d.pos_w[co],d.quat_w_ros[co]),1)
            rel=poses_in_base(camera_pose[:,None],root_pose(robot))[:,0]
            K=d.intrinsic_matrices[co].clone()
            return native,rel,K
        if reference:
            raw,cp,K=read_native()
            refp=cp[first]
            if float((cp[:,:3]-refp[:3]).norm(dim=1).max())>.002 or float(rot_error(refp[3:].expand(n,-1),cp[:,3:]).norm(dim=1).max())>.01 or float((K-K[first]).abs().max())>.01:
                raise RuntimeError("Fixed external camera calibration differs between clones")
            T=torch.eye(4,device=device)
            T[:3,:3]=matrix_from_quat(refp[3:])
            T[:3,3]=refp[:3]
            kh=K[first]
            h,w=raw.shape[-2:]
            calib=DepthCalibration(w,h,float(kh[0,0]),float(kh[1,1]),float(kh[0,2]),float(kh[1,2]),T.cpu().tolist())
            atomic_json(out/"depth_calibration.json",asdict(calib))
        else:
            proof=Path(calibration_path).parent/"reference_metrics.json"
            if not proof.is_file():
                raise RuntimeError("Missing native depth reference verdict")
            checked=json.loads(proof.read_text())
            if checked.get("status")!="PASS" or checked.get("asset_id")!=asset_id or checked.get("policy_resolution")!=[width,height]:
                raise RuntimeError("Native depth reference does not qualify this asset/resolution")
            calib=DepthCalibration.from_json(calibration_path)
            crop_min=tuple(checked["crop_min"]);crop_max=tuple(checked["crop_max"])
            atomic_json(out/"depth_calibration.json",asdict(calib))
        obs_args=dict(width=width,height=height,num_points=512,crop_min=crop_min,crop_max=crop_max,device=device)
        focus_range=(table_top+.006,table_top+.30) if focus_sampling else None
        if focus_sampling and not reference:
            proof_sampling=checked.get("sampling")
            if not proof_sampling or proof_sampling.get("profile")!="tabletop_focus_v1" or proof_sampling.get("status")!="PASS":
                raise RuntimeError("Focus sampling requires its own reference visibility audit")
            focus_range=tuple(proof_sampling["focus_z_range_m"])
        obs=DepthObservation(calib,**obs_args,focus_z_range_m=focus_range)
        uniform_obs=DepthObservation(calib,**obs_args) if focus_sampling and reference else None
        profile="full_mesh"
        static_ids=(robot.body_names.index("xMateSR5_base"),body_count+1) if fast_render else ()
        def make_fast(name):
            from ral_nvdr_optimized import CachedNvdrDepthRenderer
            if name not in ("cached_exact","cached_robot_3mm"):
                raise RuntimeError("Unknown qualified render profile "+str(name))
            return CachedNvdrDepthRenderer(meshes,tri,obs,static_ids=static_ids,object_id=body_count,
                robot_voxel_m=.003 if name=="cached_robot_3mm" else 0.,backend=backend,chunk_worlds=chunk_worlds)
        if fast_render and not reference:
            profile=checked.get("renderer_profile")
            if profile not in ("cached_exact","cached_robot_3mm") or checked.get("optimization_status")!="PASS" or checked.get("asset_sha256")!=asset["source_sha256"] or checked.get("source_mesh_counts")!=[inventory["vertices"],inventory["triangles"]]:
                raise RuntimeError("Optimized renderer requires its own passed reference/geometry proof")
            renderer=make_fast(profile)
        else:
            renderer=NvdrDepthRenderer(meshes,tri,obs,backend=backend,chunk_worlds=chunk_worlds)
        atomic_json(out/"observation_contract.json",dict(protocol="ral_depth_observation_v1",
                    depth_units="metres",optical_axes="right_down_forward",point_frame="SR5_base",
                    native_resolution=[calib.width,calib.height],policy_resolution=[width,height],
                    num_points=512,crop_min=crop_min,crop_max=crop_max,
                    actor_uses_segmentation=False,actor_uses_object_pose=False,
                    simulation_camera_calibration_only=True,backend=backend,chunk_worlds=chunk_worlds,
                    asset_id=asset_id,asset_sha256=asset["source_sha256"],
                    fast_render_requested=fast_render,
                    sampling_profile="tabletop_focus_v1" if focus_sampling else "uniform_v1",
                    focus_z_range_m=focus_range,focus_points=obs.focus_points,context_points=512-obs.focus_points))
        if reference:
            report_progress(out,"native_depth_comparison",worlds=n)
            # Evaluate two actual robot configurations, not a reference image
            # generated by the lightweight renderer itself.
            def native_metrics(native,lightweight,tick):
                _,a=obs.dense(native);_,b=obs.dense(lightweight)
                overlap=a&b;union=a|b
                diff=(native-lightweight).abs().flatten(1)
                iou=overlap.sum(1)/union.sum(1).clamp_min(1)
                within=((diff<=.020)&overlap).sum(1)/overlap.sum(1).clamp_min(1)
                mae=torch.where(overlap,diff,torch.zeros_like(diff)).sum(1)/overlap.sum(1).clamp_min(1)
                passed=(overlap.sum(1)>=16)&(iou>=.80)&(within>=.90)&(mae<=.015)
                return dict(configuration=tick,passed=int(passed.sum()),
                    min_crop_iou=float(iou.min()),min_depth_within_20mm_fraction=float(within.min()),
                    max_overlap_mae_m=float(mae.max()),min_overlap_pixels=int(overlap.sum(1).min()),
                    per_world_iou=iou.cpu().tolist(),per_world_within_20mm=within.cpu().tolist())
            def render_batch(r,pose,owners=False):
                parts=[r.depth(pose[i:i+r.chunk],return_body=owners) for i in range(0,n,r.chunk)]
                if owners:return torch.cat([p[0] for p in parts]),torch.cat([p[1] for p in parts])
                return torch.cat(parts)
            def optimization_metrics(full,full_id,fast,fast_id,tick):
                _,a=obs.dense(full);_,b=obs.dense(fast)
                a=a.reshape_as(full);b=b.reshape_as(fast)
                overlap=a&b;union=a|b
                def counts(mask):return mask.flatten(1).sum(1)
                def iou(x,y):
                    u=counts(x|y)
                    return torch.where(u>0,counts(x&y)/u.clamp_min(1),torch.ones_like(u,dtype=torch.float32))
                obj=a&(full_id==body_count);obj2=b&(fast_id==body_count)
                robot_mask=a&(full_id>=0)&(full_id<body_count)&(full_id!=static_ids[0])
                robot2=b&(fast_id>=0)&(fast_id<body_count)&(fast_id!=static_ids[0])
                d=(full-fast).abs()
                within=counts(overlap&(d<=.005))/counts(overlap).clamp_min(1)
                obj_iou=iou(obj,obj2);robot_iou=iou(robot_mask,robot2)
                obj_n=counts(obj);obj2_n=counts(obj2)
                joint_obj=obj&obj2
                obj_mae=torch.where(joint_obj,d,torch.zeros_like(d)).flatten(1).sum(1)/counts(joint_obj).clamp_min(1)
                silhouette_ok=torch.where(obj_n>=16,obj_iou>=.95,(counts(obj^obj2)<=2))
                passed=(counts(overlap)>=16)&(iou(a,b)>=.98)&(within>=.99)&silhouette_ok&(robot_iou>=.95)&(obj_mae<=.005)
                return dict(configuration=tick,passed=int(passed.sum()),
                    min_crop_iou=float(iou(a,b).min()),min_within_5mm=float(within.min()),
                    min_object_iou=float(obj_iou.min()),min_moving_robot_iou=float(robot_iou.min()),
                    max_visible_object_mae_m=float(obj_mae.max()),
                    reference_object_pixels=obj_n.cpu().tolist(),optimized_object_pixels=obj2_n.cpu().tolist(),
                    per_world_object_iou=obj_iou.cpu().tolist())
            def sampling_metrics(depth,owner,tick):
                # Both observation adapters consume ONLY the same metric
                # depth. Renderer body IDs score sampled pixels afterwards;
                # no object ID or mask is supplied to the sampler or actor.
                gen0=torch.Generator(device=device).manual_seed(309072+tick)
                gen1=torch.Generator(device=device).manual_seed(309072+tick)
                a=uniform_obs.from_metric_depth(depth,generator=gen0,diagnostic_indices=True)
                b=obs.from_metric_depth(depth,generator=gen1,diagnostic_indices=True)
                _,valid=obs.dense(depth)
                target=valid&(owner.flatten(1)==body_count)
                visible=target.sum(1)
                def count(x):
                    index=x["sample_pixel_indices"]
                    safe=index.clamp_min(0)
                    hit=(index>=0)&target.gather(1,safe)
                    ordered=torch.where(hit,index,torch.full_like(index,-1)).sort(dim=1).values
                    unique=(ordered>=0)
                    unique[:,1:] &= ordered[:,1:]!=ordered[:,:-1]
                    return hit.sum(1).cpu().tolist(),unique.sum(1).cpu().tolist()
                ac,au=count(a);bc,bu=count(b)
                return dict(configuration=tick,visible_object_pixels=visible.cpu().tolist(),
                    all_visible_pixels=a["visible_pixels"].cpu().tolist(),
                    focus_visible_pixels=b["focus_pixels"].cpu().tolist(),
                    uniform_sampled_object_points=ac,uniform_unique_object_pixels=au,
                    focus_sampled_object_points=bc,focus_unique_object_pixels=bu)
            comparisons=[]
            candidates={}
            failures={}
            if fast_render:
                for name in ("cached_exact","cached_robot_3mm"):
                    try:
                        candidate=make_fast(name)
                        candidates[name]=dict(renderer=candidate,geometry=candidate.stats,native=[],fidelity=[],sampling=[])
                    except (ValueError,RuntimeError) as exc:
                        failures[name]=repr(exc)
            visible_object=torch.zeros(n,device=device,dtype=torch.bool)
            frame_count=4 if fast_render else 2
            for tick in range(frame_count):
                if tick:
                    target=qhome.clone()
                    offsets=((.08,.10),(-.12,-.18),(.16,.22))
                    aa,bb=offsets[tick-1]
                    target[:,arm[0]]+=aa;target[:,arm[-1]]+=bb
                    if fast_render and tick>=2:target[:,arm[1]]+=.05*(-1 if tick==2 else 1)
                    target=target.clamp(min=limits[...,0],max=limits[...,1])
                    for _ in range(math.ceil(.5/(dt*sub))):advance(target,sub)
                raw,cp,K=read_native()
                native=obs.metric_depth(raw)
                pose=body_poses()
                if fast_render:
                    lightweight,owner=render_batch(renderer,pose,True)
                    _,crop=obs.dense(lightweight)
                    visible_object|=(crop.reshape_as(owner)&(owner==body_count)).flatten(1).sum(1)>=16
                    for name,info in candidates.items():
                        if name in failures:continue
                        try:
                            optimized,fast_id=render_batch(info["renderer"],pose,True)
                            info["native"].append(native_metrics(native,optimized,tick))
                            info["fidelity"].append(optimization_metrics(lightweight,owner,optimized,fast_id,tick))
                            if focus_sampling:info["sampling"].append(sampling_metrics(optimized,fast_id,tick))
                        except (ValueError,RuntimeError) as exc:
                            failures[name]=repr(exc)
                else:
                    lightweight=render_batch(renderer,pose)
                comparisons.append(native_metrics(native,lightweight,tick))
                import numpy as np
                np.savez_compressed(out/f"reference_depth_{tick:02d}.npz",
                                    native=native[first].cpu().numpy(),lightweight=lightweight[first].cpu().numpy())
            baseline_ok=all(c["passed"]==n for c in comparisons)
            optimization_status=None
            sampling=None
            if fast_render:
                eligible=[]
                if baseline_ok and bool(visible_object.all()):
                    for name,info in candidates.items():
                        if name not in failures and len(info["native"])==frame_count and all(x["passed"]==n for x in info["native"]+info["fidelity"]):
                            eligible.append(name)
                # Prefer the smallest qualified dynamic mesh; runtime batch
                # throughput is measured independently at the target scale.
                if eligible:
                    profile=min(eligible,key=lambda name:candidates[name]["geometry"]["dynamic_triangles"])
                    renderer=candidates[profile]["renderer"]
                    selected_comparisons=candidates[profile]["native"]
                else:selected_comparisons=comparisons
                optimization_status="PASS" if eligible else "FAIL"
                if focus_sampling:
                    cases=candidates[profile]["sampling"] if eligible else []
                    flat=lambda key:[v for frame in cases for v in frame[key]]
                    visible=flat("visible_object_pixels")
                    base=flat("uniform_unique_object_pixels")
                    focused=flat("focus_unique_object_pixels")
                    valid_rows=[i for i,v in enumerate(visible) if v>=16]
                    base_sum=sum(base[i] for i in valid_rows)
                    focus_sum=sum(focused[i] for i in valid_rows)
                    improvement=focus_sum/max(base_sum,1)
                    # This is a preliminary observability check, not a
                    # manipulation success or object-recognition metric.
                    passed=bool(valid_rows) and focus_sum>=2*max(base_sum,1) and all(focused[i]>=8 for i in valid_rows)
                    sampling=dict(profile="tabletop_focus_v1",status="PASS" if passed else "FAIL",
                        focus_z_range_m=focus_range,focus_points=obs.focus_points,context_points=512-obs.focus_points,
                        eligible_frames=len(valid_rows),unique_object_pixel_improvement=improvement,
                        uniform_unique_object_pixels_mean=base_sum/max(len(valid_rows),1),
                        focus_unique_object_pixels_mean=focus_sum/max(len(valid_rows),1),
                        min_focus_unique_object_pixels=min((focused[i] for i in valid_rows),default=0),
                        frames=cases,threshold=dict(min_visible_object_pixels=16,min_unique_coverage_ratio=2.,min_unique_object_pixels=8),
                        scope="Single asset, limited poses; renderer IDs score coverage only, not sampler inputs.")
                    atomic_json(out/"sampling_quality.json",sampling)
                atomic_json(out/"renderer_qualification.json",dict(status=optimization_status,
                    selected_profile=profile,baseline_native=comparisons,
                    worlds_with_visible_object=int(visible_object.sum()),worlds=n,failures=failures,
                    candidate_profiles={k:{x:y for x,y in v.items() if x!="renderer"} for k,v in candidates.items()},
                    threshold=dict(crop_iou=.98,within_5mm_fraction=.99,object_iou=.95,
                                   moving_robot_iou=.95,visible_object_mae_m=.005),
                    scope="Optimized visual mesh fidelity versus full-mesh native-qualified renderer. Body IDs are diagnostics only."))
            else:selected_comparisons=comparisons
            status="PASS" if baseline_ok and (not fast_render or optimization_status=="PASS") and (not focus_sampling or sampling["status"]=="PASS") else "FAIL"
            result=dict(protocol="ral_native_depth_crosscheck_v1",status=status,worlds=n,asset_id=asset_id,
                        asset_sha256=asset["source_sha256"],source_mesh_counts=[inventory["vertices"],inventory["triangles"]],
                        renderer_profile=profile,optimization_status=optimization_status,
                        sampling={k:v for k,v in sampling.items() if k!="frames"} if sampling is not None else None,
                        policy_resolution=[width,height],crop_min=crop_min,crop_max=crop_max,
                        scene_setup_seconds=setup,comparisons=selected_comparisons,
                        threshold=dict(crop_iou=.80,within_20mm_fraction=.90,mean_abs_error_m=.015),
                        scope="Native simulated depth parity, not real sensor accuracy or graspability validation")
            atomic_json(out/"reference_metrics.json",result)
            print("RAL_REFERENCE_RESULT",json.dumps(result),flush=True)
            if status!="PASS":raise RuntimeError("Native vs lightweight depth qualification failed; inspect reference_metrics.json and renderer_qualification.json")
        if fast_render:
            atomic_json(out/"renderer_optimization.json",renderer.stats)
        working_vertices=getattr(renderer,"working_vertices",inventory["vertices"])
        working_triangles=getattr(renderer,"working_triangles",inventory["triangles"])
        # Tune the real full-scene observation workload on this GPU, using
        # identical live link poses and the same raster / point-cloud math.
        # Never equate memory allocation with useful throughput.
        if tune_chunks:
            reset()
            pose=body_poses()
            choices=sorted({min(n,k) for k in (16,32,64,128,256,chunk_worlds)
                            if k<=chunk_worlds or k==16})
            choices=[k for k in choices if k<=chunk_worlds]
            trials=[]
            chosen=None
            best=float("inf")
            for k in choices:
                renderer.chunk=k
                torch.cuda.synchronize()
                free,total=torch.cuda.mem_get_info(device)
                # Conservative screening of transient geometry and pixel
                # tensors; this is not a guarantee of rasterizer workspace.
                estimate=k*(working_vertices*160+width*height*160)
                if estimate>.60*free and chosen is not None:
                    trials.append(dict(chunk_worlds=k,status="SKIPPED_MEMORY_HEADROOM",
                                       estimated_transient_bytes=estimate,free_bytes=free))
                    atomic_json(out/"render_chunk_tuning.json",dict(trials=trials,selected_chunk_worlds=chosen))
                    continue
                report_progress(out,"render_chunk_tuning",worlds=n,chunk_worlds=k)
                try:
                    for _ in range(2):
                        renderer.observe(pose)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                    start=perf_counter()
                    for _ in range(3):
                        state=renderer.observe(pose)
                    torch.cuda.synchronize()
                    seconds=(perf_counter()-start)/3.
                    valid=float(state["observation_valid"].float().mean())
                    del state
                    row=dict(chunk_worlds=k,status="PASS" if valid==1. else "INVALID_OBSERVATIONS",
                             seconds_per_scene=seconds,observations_s=n/seconds,
                             valid_fraction=valid,free_bytes_before=free,
                             estimated_transient_bytes=estimate,
                             peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
                             peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device))
                    trials.append(row)
                    if valid==1. and seconds<best:
                        chosen=k;best=seconds
                except torch.cuda.OutOfMemoryError:
                    trials.append(dict(chunk_worlds=k,status="TORCH_CUDA_OOM"))
                    torch.cuda.empty_cache()
                    # Do not try still larger batches after a memory failure.
                    atomic_json(out/"render_chunk_tuning.json",dict(trials=trials,selected_chunk_worlds=chosen))
                    break
                atomic_json(out/"render_chunk_tuning.json",dict(trials=trials,selected_chunk_worlds=chosen))
            if chosen is None:
                raise RuntimeError("No valid render chunk passed throughput tuning")
            chunk_worlds=chosen
            renderer.chunk=chosen
            report_progress(out,"render_chunk_selected",worlds=n,chunk_worlds=chosen)
        # Actual vectorized physics advances in BOTH benchmark modes. No
        # manipulation reward or policy is involved. Small commanded joint
        # changes exercise the renderer's live robot occlusion transforms.
        phases=[]
        gen=torch.Generator(device=device).manual_seed(309072)
        for mode in ("physics_only","physics_and_partial_depth"):
            reset()
            for k in range(3):
                advance(qhome,sub)
                if mode!="physics_only":renderer.observe(body_poses(),generator=gen)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            start_unix=time();started=perf_counter()
            valid_count=torch.zeros((),device=device,dtype=torch.long)
            min_pixels=torch.full((),2**30,device=device,dtype=torch.long)
            for k in range(steps):
                q=qhome.clone()
                q[:,arm[0]]+=.035*math.sin((k+1)*.12)
                q[:,arm[-1]]+=.05*math.sin((k+1)*.17)
                q=q.clamp(min=limits[...,0],max=limits[...,1])
                advance(q,sub)
                if mode!="physics_only":
                    state=renderer.observe(body_poses(),generator=gen)
                    valid_count+=state["observation_valid"].sum()
                    min_pixels=torch.minimum(min_pixels,state["visible_pixels"].min())
                if (k+1)%max(1,steps//4)==0:
                    report_progress(out,mode,worlds=n,control_step=k+1,steps=steps)
            torch.cuda.synchronize()
            elapsed=perf_counter()-started
            phases.append(dict(mode=mode,seconds=elapsed,started_unix_s=start_unix,finished_unix_s=time(),
                control_steps=steps,worlds=n,world_control_steps_s=n*steps/elapsed,
                world_physics_steps_s=n*steps*sub/elapsed,
                valid_observation_fraction=float(valid_count)/(n*steps) if mode!="physics_only" else None,
                min_visible_pixels=int(min_pixels) if mode!="physics_only" else None,
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device)))
        ok=phases[-1]["valid_observation_fraction"]==1.
        result=dict(protocol="ral_vector_visual_benchmark_v1",status="PASS" if ok else "FAIL",
                    worlds=n,asset_id=asset_id,reference=reference,backend=backend,
                    scene_setup_seconds=setup,physics_dt=dt,control_period_s=dt*sub,
                    phases=phases,vertices=inventory["vertices"],triangles=inventory["triangles"],
                    renderer_profile=profile,working_vertices=working_vertices,working_triangles=working_triangles,
                    sampling_profile="tabletop_focus_v1" if focus_sampling else "uniform_v1",
                    render_chunk_worlds=chunk_worlds,render_chunk_autotuned=tune_chunks,
                    native_camera_count=n if reference else 0,
                    resolution=[width,height],policy_points=512,
                    physical_grasp_test=False,ppo_test=False,real_camera_validated=False)
        atomic_json(out/"summary.json",result)
        print("RAL_VECTOR_RESULT",json.dumps(result),flush=True)
        if not ok:raise RuntimeError("Some vectorized point-cloud observations were empty")
    finally:
        env.close()
