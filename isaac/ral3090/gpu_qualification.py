"""Check the full CUDA grasp executor on frozen physical positive and unsafe controls."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from srnew.grasp import Direct
from srnew.io import atomic_json
from .gpu_contacts import compare_hold_readback
from .physics import PhysicalSR5, camera_sizes
from .pilot import relative_slip, video


def remap_slot(state,source,i,j):
    old_table=source["scene"]["rigid_object"]["table"]["root_pose"][j,:3]
    new_table=state["scene"]["rigid_object"]["table"]["root_pose"][i,:3].cpu()
    shift=new_table-old_table
    for group,actor in (("articulation","robot"),("rigid_object","object")):
        for field,array in state["scene"][group][actor].items():
            array[i]=source["scene"][group][actor][field][j].to(array.device)
            if field=="root_pose":
                array[i,:3]+=shift.to(array.device)
    for field in ("joint_position_target","joint_velocity_target","initial_xy","action_raw","episode_length"):
        state[field][i]=source[field][j].to(state[field].device)
    for field,array in state["ik"].items():
        if array.ndim and array.shape[0]==len(state["episode_length"]):
            array[i]=source["ik"][field][j].to(array.device)


def remap_snapshot(sim, source, slots):
    state=sim.snapshot()
    for i,j in enumerate(slots):
        remap_slot(state,source,i,j)
    return state


def run(settings,manifest,source,out):
    result=json.loads((source/"result.json").read_text())
    snapshot=source/"initial.pt"
    if sha256(snapshot.read_bytes()).hexdigest()!=result["snapshot_sha256"]:
        raise ValueError("Frozen CPU source snapshot does not match the recorded physical grasp")
    old=torch.load(snapshot,map_location="cpu",weights_only=False)
    counts={1:0,0:0}
    cases=[]
    for row in result["rows"]:
        for trial in row["trials"]:
            if trial["label"]==1:
                cases.append((row,trial))
                counts[1]+=1
            elif trial["reason"].endswith("_unsafe"):
                cases.append((row,trial))
                counts[0]+=1
    if counts[1]<2 or counts[0]<1:
        raise ValueError("CUDA qualification needs diverse witnessed CPU positives and unsafe controls")
    assets_by_id={a["object_id"]:a for a in manifest["objects"]}
    assets=[]
    goals=[]
    for i,(row,trial) in enumerate(cases):
        a=assets_by_id[row["object_id"]]
        assets.append({"id":i,"usd_path":a["usd_path"],"scale":a["scale"]})
        goals.append(trial["candidate"])
    sim=PhysicalSR5(assets,out,seed=settings["seed"],physics="cuda:0",**camera_sizes(settings))
    try:
        slots=[row["slot"] for row,_ in cases]
        restored=remap_snapshot(sim,old,slots)
        error=sim.restore(restored)
        got=sim.labels_state()
        expect=np.asarray([row["object_pose_velocity"] for row,_ in cases])
        pose_error=float(np.max(np.abs(got-expect)))
        if pose_error>=1e-5:
            raise RuntimeError(f"GPU qualification source frame changed by {pose_error} m/rad")
        sim.trace.clear()
        sim.contact_events.clear()
        sim.contact_logged.clear()
        sim.start_video(range(sim.n))
        direct=Direct(sim)
        reason,_,strict,_,_,_,held=direct.execute(goals)
        frames=sim.finish_video()
        if sim.trace:
            np.savez_compressed(out/"physical_trajectory.npz",
                                **{k:np.stack([t[k] for t in sim.trace]) for k in sim.trace[0]})
        atomic_json(out/"contacts.json",sim.contact_events)
        rows=[]
        unsafe_controls=0
        for i,(row,original) in enumerate(cases):
            checks=compare_hold_readback(sim.trace,i)
            slip,angle=relative_slip(sim.trace,i)
            ok=bool(strict[i] and slip is not None and slip<=settings["relative_slip_m"]
                    and angle<=settings["relative_rotation_deg"]
                    and checks["native_bilateral_samples"]==10 and checks["native_table_contact_samples"]==0)
            unsafe=any(e["unsafe"] and e["env"]==i for e in sim.contact_events)
            unsafe_controls+=int(not original["label"] and unsafe)
            movie=out/f"slot_{i:02d}_{reason[i]}.mp4"
            video(frames[i],movie,sim.video_fps)
            rows.append({"slot":i,"object_id":row["object_id"],"source_slot":row["slot"],
                         "source_candidate_rank":original["rank"],"expected":original["label"],
                         "physical_label":int(ok),"reason":str(reason[i]),"unsafe_event_seen":unsafe,
                         "min_hold_height_m":float(held[:,i,0].min()) if len(held) else None,
                         "relative_slip_m":slip,"relative_rotation_deg":angle,
                         "contact_checks":checks,"video":str(movie)})
        passed=all(r["expected"]==r["physical_label"] for r in rows) and unsafe_controls>=1
        atomic_json(out/"summary.json",{"status":"PASS" if passed else "FAIL","physics":"cuda:0",
                    "worlds":sim.n,"snapshot_restore_error":error,"source_local_pose_error":pose_error,
                    "positive_passed":sum(r["expected"]==1 and r["physical_label"]==1 for r in rows),
                    "unsafe_controls_detected":unsafe_controls,"source":str(source),"rows":rows})
        print("RAL_GPU_GRASP_GATE",json.dumps(rows,allow_nan=False),flush=True)
        if not passed:
            raise RuntimeError("CUDA grasp qualification failed to reproduce the frozen physical controls")
    finally:
        sim.close()
