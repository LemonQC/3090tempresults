"""Physical direct grasp and evidence. No posture is assigned a grasp label."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from srnew.grasp import Direct
from srnew.io import atomic_json
from srnew.planner import BASE

from .direct_ik import EndpointIKDirect
from .graspnet import GraspNet, optical_inputs, rank_pgias
from .physics import PhysicalSR5, camera_sizes


def save_state(sim,out,name):
    p=out/f"{name}.pt"
    temp=p.with_suffix(".tmp")
    torch.save(sim.snapshot(),temp)
    temp.replace(p)
    return str(p),sha256(p.read_bytes()).hexdigest()


def relative_slip(trace,i):
    hold=[v for v in trace if v["phase"]=="hold"]
    if not hold:
        return None,None
    obj=np.stack([v["v_local_object"][i] for v in hold])
    tcp=np.stack([v["tcp"][i] for v in hold])
    r=tcp[:,:3,:3]
    rel=np.einsum("tji,tj->ti",r,obj[:,:3]-tcp[:,:3,3])
    o=Rotation.from_quat(obj[:,[4,5,6,3]]).as_matrix()
    rot=Rotation.from_matrix(r.transpose(0,2,1)@o)
    return float(np.linalg.norm(rel-rel[0],axis=1).max()),float(np.rad2deg((rot*rot[0].inv()).magnitude().max()))


def video(frames,path,fps):
    import imageio.v2 as imageio
    with imageio.get_writer(str(path),fps=fps,codec="libx264",macro_block_size=1,ffmpeg_log_level="error",
                            ffmpeg_params=["-crf","17","-preset","fast"]) as w:
        for frame in frames:
            w.append_data(frame)


def interleave_candidates(wrist, external, budget):
    output = []
    for (front, front_rejections), (side, side_rejections) in zip(wrist, external, strict=True):
        selected = []
        for i in range(max(len(front), len(side))):
            for name, view in (("wrist", front), ("external", side)):
                if i>=len(view) or len(selected)>=budget:
                    continue
                goal = view[i]
                pos = np.asarray(goal["target_position_m"])
                rot = np.asarray(goal["target_rotation"])
                if any(np.linalg.norm(pos-x["target_position_m"])<.01 and
                       Rotation.from_matrix(rot @ np.asarray(x["target_rotation"]).T).magnitude()<.30
                       for x in selected):
                    continue
                selected.append(goal | {"candidate_view":name})
        output.append((selected, {"wrist":front_rejections, "external":side_rejections}))
    return output


def verify(sim,net,settings,kind,out,stable,episode,*,continuous=False,eligible=None,multiview=False,
           video_slots=None,mesh_point_seeds=None,full_video=False):
    execution=settings.get("cuda_grasp_execution","guarded") if sim.physics=="cuda:0" else "guarded"
    if execution not in ("guarded","endpoint_ik"):
        raise ValueError(f"Unknown CUDA grasp execution mode: {execution}")
    out.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    state=sim.snapshot()
    snapshot, snapshot_sha=save_state(sim,out,"initial")
    initial_obj=sim.labels_state()
    initial_tcp=sim.tcp()
    safe=~sim.unsafe.copy()
    counts=np.zeros(sim.n,int)
    trials=[[] for _ in range(sim.n)]
    labels=np.full(sim.n,-1,int)
    gpu=sim.physics=="cuda:0"
    disagreement=np.zeros(sim.n,bool)
    video_slots=set(range(sim.n) if video_slots is None else video_slots)
    stable=np.asarray(stable)&safe
    eligible=np.ones(sim.n,dtype=bool) if eligible is None else np.asarray(eligible,dtype=bool)
    stable &= eligible
    np.savez_compressed(out/"episode_initial_states.npz",object=initial_obj,q=sim.q(),jaws=sim.jaws(),tcp=initial_tcp)
    try:
        optical,camera,rotation,points,obs=optical_inputs(sim,kind,settings["seed"],mesh_point_seeds)
        np.savez_compressed(out/"observations.npz",**obs)
        observed=(points>=50) if kind in ("rgbd","wrist") else np.ones(sim.n,bool)
        infer=np.flatnonzero(stable&observed)
        raw=[np.empty((0,17),dtype=np.float32) for _ in range(sim.n)]
        rawpath=None
        if len(infer):
            predicted,rawpath=net.predict(optical[infer])
            for i,value in zip(infer,predicted,strict=True):
                raw[i]=value
        candidates=rank_pgias(raw,camera,rotation,sim,settings["max_candidates"])
        np.savez_compressed(out/"graspnet_raw.npz",**{f"g{i}":g for i,g in enumerate(raw)})
        inputs = {"wrist":rawpath}
        if multiview and len(infer):
            external = obs["external_camera_position_scene_m"] - BASE
            external_rotation = obs["external_camera_rotation_optical_to_scene"]
            points_base = optical @ np.swapaxes(rotation,1,2) + camera[:,None]
            predicted, inputs["external"] = net.predict(((points_base-external[:,None]) @ external_rotation)[infer])
            other_raw=[np.empty((0,17),dtype=np.float32) for _ in range(sim.n)]
            for i,value in zip(infer,predicted,strict=True):
                other_raw[i]=value
            np.savez_compressed(out/"graspnet_raw_external.npz",**{f"g{i}":g for i,g in enumerate(other_raw)})
            other = rank_pgias(other_raw,external,external_rotation,sim,settings["max_candidates"])
            candidates = interleave_candidates(candidates, other, settings["max_candidates"])
    except Exception as e:
        failure={"episode":episode,"observation":kind,"snapshot":snapshot,"snapshot_sha256":snapshot_sha,
                 "rows":[{"slot":i,"label":-1,"verdict":"GRASPNET_OR_OBSERVATION_ERROR","error":str(e),"trials":[]} for i in range(sim.n)]}
        atomic_json(out/"result.json",failure)
        raise
    atomic_json(out/"candidates.json",[{"goals":g,"rejections":u} for g,u in candidates])
    physical=EndpointIKDirect(sim) if execution=="endpoint_ik" else Direct(sim)
    run_error=None
    for rank in range(settings["max_candidates"]):
        enabled=np.array([len(g)>rank for g,_ in candidates])&stable&(labels!=1)
        enabled &= observed
        if not enabled.any():
            continue
        try:
            # The first post-manipulation attempt stays in the live PhysX world.
            # Later ranked attempts are separately marked as restored replays.
            err=None if continuous and rank==0 else sim.restore(state)
            assert np.max(np.abs(sim.labels_state()-initial_obj))<1e-5
            assert np.max(np.abs(sim.tcp()-initial_tcp))<1e-5
        except Exception as err:
            run_error=f"RESTORE_MISMATCH: {err}"
            break
        sim.trace.clear();sim.contact_events.clear();sim.contact_logged.clear()
        sim.unsafe[:]=~safe
        goals=[candidates[i][0][rank] if b else {"width_m":0.,"target_position_m":initial_tcp[i,:3,3],
                "target_rotation":initial_tcp[i,:3,:3]} for i,b in enumerate(enabled)]
        execute_start=perf_counter()
        sim_time_start=sim.time_s
        sim.start_video((i for i in video_slots if enabled[i]),include_wrist=full_video)
        reasons,legal,strict,closed,opened,width,held=physical.execute(goals)
        frames=sim.finish_video()
        execution_wall_s=perf_counter()-execute_start
        execution_sim_s=sim.time_s-sim_time_start
        n=len(sim.trace)
        path=out/f"rank_{rank+1:02d}.npz"
        if n:
            np.savez_compressed(path,**{k:np.stack([e[k] for e in sim.trace]) for k in sim.trace[0]})
        atomic_json(path.with_suffix(".contacts.json"),sim.contact_events)
        for i in np.flatnonzero(enabled):
            used=sum(bool(v["v_active"][i]) for v in sim.trace)
            counts[i]+=int(used>0)
            slip,angle=relative_slip(sim.trace,i)
            ok=bool(strict[i] and slip is not None and slip<=settings["relative_slip_m"] and angle<=settings["relative_rotation_deg"])
            contact_audit=None
            if gpu:
                from .gpu_contacts import compare_hold_readback

                contact_audit=compare_hold_readback(sim.trace,i)
                native_hold=(contact_audit["native_bilateral_samples"]==10 and
                             contact_audit["native_table_contact_samples"]==0)
                bad=bool((ok and not native_hold) or
                         (not ok and str(reasons[i])=="closure_failed" and
                          contact_audit["missing_callback_bilateral_samples"]>=2))
                disagreement[i] |= bad
                ok &= native_hold
            if ok:
                labels[i]=1
            why=("success" if ok else "CUDA_CONTACT_DISAGREEMENT" if gpu and bad else
                 "hold_relative_slip" if strict[i] else str(reasons[i]))
            evidence=out/f"slot_{i:02d}_rank_{rank+1:02d}_{why}.mp4"
            if i in frames and used and (full_video or ok or all(t["reason"]!=why for t in trials[i])):
                video(frames[i],evidence,sim.video_fps)
            trials[i].append({"rank":rank+1,"label":int(ok),"executed":used>0,"active_ticks":used,
                              "batch_execution_wall_s":execution_wall_s,"batch_execution_sim_s":execution_sim_s,
                              "reason":why,"restore_max":None if err is None else float(err),
                              "continuous_postmanipulation":err is None,"candidate":goals[i],
                              "height_min_m":float(held[:,i,0].min()) if len(held) else None,
                              "bilateral_hold_ticks":int(held[:,i,1].sum()),
                              "unsupported_hold_ticks":int(held[:,i,2].sum()),"relative_slip_m":slip,
                              "relative_rotation_deg":angle,"trajectory":str(path) if n else None,
                              "cuda_contact_audit":contact_audit,
                              "video":str(evidence) if evidence.exists() else None,
                              "stages":[{k:(v[i] if isinstance(v,list) else v) for k,v in x.items()} for x in physical.stages]})
        print("RAL_PHYSICAL",episode,kind,rank+1,counts.tolist(),labels.tolist(),reasons.tolist(),flush=True)
        atomic_json(out/"progress.json",{"rank":rank+1,"rows":trials})
    rows=[]
    for i,(cand,filtered) in enumerate(candidates):
        if stable[i] and not disagreement[i] and observed[i] and not run_error:
            labels[i]=max(0,labels[i])
        verdict=("SUCCESS_PHYSX_STRICT" if labels[i]==1 else
                 (run_error or ("CUDA_CONTACT_DISAGREEMENT" if disagreement[i] else
                                "NO_OBSERVABLE_RGBD_FOREGROUND")) if stable[i] and labels[i]<0 else
                 "NOT_SCHEDULED" if not eligible[i] else
                 "UNSTABLE_OR_UNSAFE_FIXTURE" if not stable[i] else
                 "NO_LEGAL_CANDIDATE" if not cand else "TOP10_VERIFICATION_FAILED")
        rows.append({"slot":i,"object_id":episode["object_ids"][i],"label":int(labels[i]),"verdict":verdict,
                     "candidate_count":len(cand),"candidate_cap":settings["max_candidates"],"physical_attempts":int(counts[i]),
                     "stable_for_inference":bool(stable[i]),"graspnet_inference_run":bool(stable[i] and observed[i]),
                     "object_pose_velocity":initial_obj[i].tolist(),"depth_or_sample_support":int(points[i]),
                     "wrist_foreground_pixels":int(obs["foreground_pixels"][i]),
                     "external_foreground_pixels":int(obs["external_foreground_pixels"][i]),
                     "state_id":sha256(np.ascontiguousarray(np.r_[initial_obj[i],initial_tcp[i].ravel(),
                         state["scene"]["articulation"]["robot"]["joint_position"][i].cpu().numpy(),
                         state["scene"]["articulation"]["robot"]["joint_velocity"][i].cpu().numpy(),
                         state["joint_position_target"][i].cpu().numpy()]).tobytes()).hexdigest(),
                     "trials":trials[i],"candidate_rejections":filtered})
    result={"episode":episode,"observation":kind,"physics":sim.physics,"grasp_execution":execution,
            "snapshot":snapshot,"snapshot_sha256":snapshot_sha,
            "network_input":rawpath,"network_views":inputs,"network_slots":infer.tolist(),
            "wall_s":perf_counter()-start,"rows":rows,
            "counts":dict(Counter(x["label"] for x in rows))}
    atomic_json(out/"result.json",result)
    return result


def run(settings,bank,out,kind,repeats,multiview=False):
    from external_camera_calibration import audit_runtime_external_camera
    index={a["object_id"]:a for a in bank["objects"]}
    rows=[index[k] for k in settings["assets"]]
    assets=[dict(id=i,usd_path=k["usd_path"],scale=k["scale"]) for i,k in enumerate(rows)]
    sim=PhysicalSR5(assets,out,settings["seed"],**camera_sizes(settings))
    network=None
    try:
        net=network=GraspNet(out)
        rng=np.random.default_rng(settings["seed"])
        atomic_json(out/"frozen_run.json",{"settings":settings,"asset_bindings":rows,"physics":"CPU PhysX",
                    "gpu_graspnet":True,"multiview_direct":multiview,
                    "official_reference_loaded":hasattr(sim.env,"pre_computed_grasps"),
                    "gomp_field_loaded":hasattr(sim.env,"sticky_mgr"),"fk_readback":sim.fk_readback})
        assert not hasattr(sim.env,"pre_computed_grasps") and not hasattr(sim.env,"sticky_mgr")
        for rep in range(repeats):
            if rep==0:
                quats=[]
                for m in sim.env.obj_verts_list:
                    a=int(np.argmax(np.ptp(m.cpu().numpy(),axis=0)))
                    quats.append((Rotation.from_euler('y',-90,degrees=True) if a==0 else
                                  Rotation.from_euler('x',90 if a==1 else 0,degrees=True)).as_quat())
                rotations=Rotation.from_quat(quats)
                xy=settings["initial_x_y_m"]
            else:
                rotations=Rotation.random(sim.n,random_state=rng)
                xy=np.c_[rng.uniform(.45,.57,sim.n),rng.uniform(-.10,.10,sim.n)]
            stable=sim.place(xy,rotations)
            if rep==0:
                sim.observe()
                audit_runtime_external_camera(sim.env,out)
            episode={"object_ids":settings["assets"],"phase":"random_or_upright_direct","repeat":rep,
                     "physical_seed":settings["seed"],"init_xy":np.asarray(xy).tolist(),
                     "method":"direct_multiview" if multiview else kind}
            verify(sim,net,settings,kind,out/f"direct_{rep:03d}",stable,episode,multiview=multiview)
        atomic_json(out/"PHYSICAL_COMPLETE.json",{"status":"COMPLETE","repeats":repeats,"source":kind})
    finally:
        if network is not None:
            network.close()
        sim.close()
