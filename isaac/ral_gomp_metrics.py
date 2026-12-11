"""GOMP-compatible evaluation math; not a policy or reference generator.

Port the published GOMP play/termination metrics (official repository
a7f1b99f1e87e9562246f856b77ad939a95cce92). Only evaluation may use the
official reference cache, ground-truth poses and bounding-box keypoints.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from ral_gomp_split import split

HORIZON_S=30.
CONTROL_DT=.1
REF_LIMIT=10
POS_LIMIT_M=.05
ORI_LIMIT_RAD=math.radians(15)
LINEAR_LIMIT_MPS=.01
ANGULAR_LIMIT_RADPS=.1

def evaluation_schedule(seed=309073,slots=1024,repeats=5):
    """Balanced RAL schedule of the same size as the released play CLI.

    Original episode seeds and initial states are not released in the paper.
    This schedule is NOT an assertion of identical author episode samples.
    Instantiate actual physical states once; freeze their hashes for all methods.
    """
    result=[]
    for split_name in ("seen","unseen"):
        ids=sorted(o["object_id"] for o in split()["objects"] if o["split"]==split_name)
        rng=random.Random(seed+int(split_name=="unseen"))
        order=[ids[i%len(ids)] for i in range(slots)]
        rng.shuffle(order)
        for slot,oid in enumerate(order):
            for repeat in range(repeats):
                result.append(dict(episode_id=f"{split_name}:{slot:04d}:{repeat}",split=split_name,
                    object_id=oid,seed=rng.randrange(1,2**31-1),slot=slot,repeat=repeat))
    return result

def normalize(q):
    q=np.asarray(q,dtype=float)
    n=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(n<1e-9) or not np.isfinite(q).all():raise ValueError("Invalid quaternion")
    return q/n

def rotation(q):
    w,x,y,z=np.moveaxis(normalize(q),-1,0)
    return np.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),axis=-1).reshape(*q.shape[:-1],3,3)

def score_step(pose,vel,refs,initial_xy,bbox,*,stable=True,assigned_reference=None):
    """All poses WXYZ. Refs are official auto_grasp_targets BEFORE XY shift.

    Mirrors may make 20 effective orientations from 10 original references;
    preserve the official env's effective set, not a RAL-generated substitute.
    bbox is the official object-frame eight-corner geometry, with actual scale.
    """
    pose=np.asarray(pose,float);vel=np.asarray(vel,float)
    refs=np.asarray(refs,float);bbox=np.asarray(bbox,float);initial_xy=np.asarray(initial_xy,float)
    if pose.shape!=(7,) or vel.shape!=(6,) or refs.ndim!=2 or refs.shape[1]!=7 or len(refs) not in (10,20) or bbox.shape!=(8,3) or initial_xy.shape!=(2,):
        raise ValueError("Invalid official evaluator tensors")
    if not all(np.isfinite(x).all() for x in (pose,vel,refs,bbox,initial_xy)):
        raise ValueError("Nonfinite physical evaluator input")
    # Match official code: planar XY displacement, min across references.
    # For official auto targets all XY offsets are zero before initial shift.
    xy=refs[:,:2]+initial_xy
    q=normalize(pose[3:]);rq=normalize(refs[:,3:])
    distances=np.linalg.norm(xy-pose[:2],axis=-1)
    angles=2*np.arccos(np.clip(np.abs(rq@q),0,1))
    if assigned_reference is not None:
        if not isinstance(assigned_reference,int) or not 0<=assigned_reference<len(refs):raise ValueError("Invalid assigned reference index")
        pd=float(distances[assigned_reference]);od=float(angles[assigned_reference])
    else:
        pd=float(distances.min());od=float(angles.min())
    lv=float(np.linalg.norm(vel[:3]));av=float(np.linalg.norm(vel[3:]))
    geometry=pd<POS_LIMIT_M and od<ORI_LIMIT_RAD
    settled=lv<LINEAR_LIMIT_MPS and av<ANGULAR_LIMIT_RADPS
    # Official get_grasp_implicit_dist(ignore_translation=True).
    transformed=bbox@rotation(q).T
    goals=np.einsum("gij,kj->gki",rotation(rq),bbox)
    diag=float(np.linalg.norm(bbox.max(0)-bbox.min(0)))
    if diag<=1e-6:raise ValueError("Degenerate official object bounding box")
    d=float(np.linalg.norm(goals-transformed[None],axis=-1).mean(1).min()/diag)
    return dict(success=bool(geometry and (settled or not stable)),geometry_success=bool(geometry),
                stable=bool(settled),position_error_m=pd,rotation_error_rad=od,
                linear_speed_mps=lv,angular_speed_radps=av,normalized_d=d)

def score_episode(ep):
    """Score a recorded episode; no simulated or fabricated missing samples.

    Required: real executed step states, official refs and bbox from the
    same environment/scale, initial_xy and a stable evaluation identity.
    Trace begins at pre-action state (step 0). Subsequent entries are states
    after actual control steps, before resets.
    """
    for k in ("episode_id","object_id","method","start_sha256","reference_cache_sha256"):
        if not ep.get(k):raise ValueError("Missing evaluation provenance "+k)
    for key in ("start_sha256","reference_cache_sha256"):
        if len(ep[key])!=64 or any(c not in "0123456789abcdef" for c in ep[key]):raise ValueError("Invalid digest")
    trace=ep["trace"]
    if not 2<=len(trace)<=301:raise ValueError("Expected executed trajectory, <=300 control steps")
    if ep.get("control_dt_s")!=CONTROL_DT:raise ValueError("GOMP metric requires 0.1s evaluation control interval")
    if not isinstance(ep.get("stable_check"),bool):raise ValueError("Explicit stable-check condition required")
    result=None;hit=None;before=None;prev=None
    for i,s in enumerate(trace):
        if s.get("step")!=i:raise ValueError("Missing or non-contiguous control step")
        if ep.get("target_pose") and s.get("assigned_reference") is None:
            raise ValueError("Target-conditioned method needs the actual assigned reference at every step")
        x=score_step(s["pose"],s["velocity"],ep["official_refs"],ep["initial_xy"],ep["official_bbox"],stable=ep["stable_check"],assigned_reference=s.get("assigned_reference") if ep.get("target_pose") else None)
        if i and x["success"] and hit is None:
            hit=i;result=x;before=prev;break
        before=prev;prev=x
        result=x
    # Released play.py records the pre-step d at termination. Save both
    # this comparable quantity and the actual terminal post-step distance.
    return dict(episode_id=ep["episode_id"],object_id=ep["object_id"],method=ep["method"],
                start_sha256=ep["start_sha256"],reference_cache_sha256=ep["reference_cache_sha256"],
                stable_check=ep["stable_check"],target_pose=bool(ep.get("target_pose",False)),
                success=hit is not None,success_time_s=hit*CONTROL_DT if hit is not None else None,
                final_d_pre_step=before["normalized_d"] if before is not None else None,
                final_d_terminal=result["normalized_d"],executed_steps=len(trace)-1,
                failure_reason=ep.get("failure_reason"),scope="GOMP geometric/stability metric, not physical grasp success")

def summarize(rows):
    """Micro-average all scheduled/evaluated episodes, success time on successes."""
    groups=defaultdict(list);official={r["object_id"]:r["split"] for r in split()["objects"]}
    seen=set()
    for r in rows:
        k=(r["method"],r["episode_id"])
        if k in seen:raise ValueError("Duplicate evaluation episode")
        seen.add(k)
        groups[r["method"],official[r["object_id"]]].append(r)
    result=[]
    for (method,split_name),items in sorted(groups.items()):
        successes=[r for r in items if r["success"]]
        ds=[r["final_d_pre_step"] for r in items]
        if any(x is None for x in ds):raise ValueError("Missing terminal distance")
        result.append(dict(method=method,split=split_name,n=len(items),success_count=len(successes),
            success_rate=len(successes)/len(items),avg_success_time_s=float(np.mean([r["success_time_s"] for r in successes])) if successes else None,
            final_d_all_episodes=float(np.mean(ds)),
            final_d_last_repeat=float(np.mean([r["final_d_pre_step"] for r in items if r["episode_id"].endswith(":4")])) if any(r["episode_id"].endswith(":4") for r in items) else None,
            object_count=len({r["object_id"] for r in items})))
    # Explicit match check. An incomplete method is not a comparable table.
    starts={}
    for r in rows:
        key=r["episode_id"]
        val=(r["object_id"],r["start_sha256"],r["reference_cache_sha256"])
        if key in starts and starts[key]!=val:raise ValueError("Methods do not share physical starts and reference caches")
        starts[key]=val
    full={(e["episode_id"],e["object_id"]) for e in evaluation_schedule()}
    methods={r["method"] for r in rows}
    complete=bool(methods) and all({(r["episode_id"],r["object_id"]) for r in rows if r["method"]==m}==full for m in methods)
    return dict(protocol="ral_gomp_eval_report_v1",full_schedule_complete=complete,
                table1_and_table3=result,scope="Matched RAL schedule; not identical to unreleased paper seeds. GOMP final d last-repeat convention also exported.")

def physical_table(rows):
    """Separate manipulation-to-grasp outcomes; no proxy reward is success."""
    counts=defaultdict(lambda:[0,0,0,0])
    for r in rows:
        if not all(isinstance(r.get(k),bool) for k in ("direct_success","prepared","post_grasp_success")):
            raise ValueError("Require actual recorded phase outcomes")
        if r["direct_success"] and (r["prepared"] or r["post_grasp_success"]):raise ValueError("Direct success must stop")
        if r["post_grasp_success"] and not r["prepared"]:raise ValueError("Grasp success without recorded transition")
        c=counts[r["object_id"]];c[0]+=1;c[1]+=int(r["prepared"]);c[2]+=int(r["post_grasp_success"]);c[3]+=int(r["direct_success"])
    def row(name,c):
        n,m,g,d=c
        return dict(object_id=name,n=n,manipulation=m,grasp_after_manipulation=g,direct=d,
            manipulation_sr=m/n if n else None,conditional_grasp_sr=g/m if m else None,
            total_sr=(g+d)/n if n else None)
    total=[sum(c[i] for c in counts.values()) for i in range(4)]
    return dict(objects=[row(k,c) for k,c in sorted(counts.items())],overall=row("ALL",total),
                scope="Physical outcomes only; hard-start and all-start cohorts must be reported separately.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule",action="store_true")
    p.add_argument("--episodes",type=Path)
    p.add_argument("--physical",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if sum((a.schedule,a.episodes is not None,a.physical is not None))!=1:p.error("Choose exactly one input")
    if a.schedule:result=evaluation_schedule()
    elif a.episodes:result=summarize([score_episode(x) for x in json.loads(a.episodes.read_text())])
    else:result=physical_table(json.loads(a.physical.read_text()))
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
