"""Collect stable wrist-camera grasp labels on a qualified native CUDA batch."""
from collections import Counter, defaultdict
from hashlib import sha256
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from srnew.io import atomic_json
from srnew.planner import BASE
from .bank import dedup, symmetries
from .graspnet import GraspNet
from .physics import PhysicalSR5, camera_sizes
from .pilot import verify


def state_id(row):
    return row.get("state_id",f'{row["snapshot_sha256"]}/{row["slot"]}')


def append_batch(result,path,canonical,rows):
    episode=result["episode"]
    for row in result["rows"]:
        j=row["slot"]
        physical=row["label"]
        if physical not in (-1,0,1) or (physical>=0 and not row["graspnet_inference_run"]):
            raise RuntimeError("A wrist grasp label was assigned without qualified stable inference")
        if physical==1:
            success=next(t for t in row["trials"] if t["label"]==1)
            if not (success["executed"] and success["bilateral_hold_ticks"]==10 and
                    success["unsupported_hold_ticks"]==10 and success["height_min_m"]>=.08):
                raise RuntimeError("Positive database record has incomplete physical outcome evidence")
        rows.append(row|{"slot":canonical[row["object_id"]],"source_slot":j,"source_result":str(path),
                         "snapshot":result["snapshot"],"snapshot_sha256":result["snapshot_sha256"],
                         "phase":episode["phase"],"parent":episode["parents"][j],
                         "fixture_source":episode["fixture_source"][j],"observation":"wrist","physics":"cuda:0",
                         "grasp_execution":result.get("grasp_execution","guarded")})


def save_bank(out,rows,symmetry,batch,planned):
    positive=dedup(rows,symmetry)
    negative=[r|{"hard_type":"verified_reverse_failure" if r["parent"] else "verified_ordinary_failure"}
              for r in rows if r["label"]==0]
    unknown=[r for r in rows if r["label"]<0]
    counts=dict(Counter(r["label"] for r in rows))
    physical=sum(r["physical_attempts"] for r in rows)
    atomic_json(out/"BANK.json",{"rows":rows,"counts":counts,"positive":positive,
                "negative":negative,"unknown":unknown,"physical_evidence_only":True,
                "observation":"wrist","physics":"cuda:0","planned":planned,"completed_batches":batch+1,
                "symmetries_xyzw":[Rotation.concatenate(group).as_quat().tolist() for group in symmetry],
                "physical_attempts":physical})
    fieldnames=("object_id","slot","source_slot","phase","fixture_source","parent","label","verdict",
                "candidate_count","physical_attempts","stable_for_inference","wrist_foreground_pixels",
                "physics","observation","grasp_execution","state_id","source_result")
    pending=out/"PHYSICAL_STATES.tmp"
    with pending.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fieldnames,extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(out/"PHYSICAL_STATES.csv")
    return counts


def assign_fixtures(settings,object_ids,old,positives,phase,batch):
    seeds=np.random.SeedSequence([settings["seed"],3090,batch])
    rng=np.random.default_rng(seeds)
    count=len(object_ids)
    xy=np.c_[rng.uniform(.43,.55,count),rng.uniform(-.095,.095,count)]
    rotations=list(Rotation.random(count,random_state=rng))
    parents=[None]*count
    material=["random_SO3"]*count
    n=len(settings["assets"])
    for j,oid in enumerate(object_ids):
        if phase=="reverse":
            refs=positives.get(oid,[])
            if not refs:
                continue
            parent=refs[(batch+j//n)%len(refs)]
            parent_pose=np.asarray(parent["object_pose_velocity"])
            axis=rng.normal(size=3)
            axis/=np.linalg.norm(axis)
            angle=rng.uniform(18.,150.)
            rotations[j]=Rotation.from_rotvec(np.deg2rad(angle)*axis)*Rotation.from_quat(parent_pose[[4,5,6,3]])
            xy[j]=np.clip(parent_pose[:2]+BASE[:2]+rng.uniform(-.035,.035,2),[.40,-.14],[.60,.14])
            parents[j]=state_id(parent)
            material[j]="wrist_verified_parent_perturbation"
        elif j>=n and j//n%2==1 and old.get(oid):
            parent=old[oid][(batch+j//n)%len(old[oid])]
            prior=np.asarray(parent["object_pose_velocity"])
            rotations[j]=Rotation.from_quat(prior[[4,5,6,3]])
            material[j]="historical_orientation_proposal"
    episode={"object_ids":object_ids,"phase":phase,"parents":parents,
             "fixture_source":material,"batch":batch,"random_seed":settings["seed"],
             "requested_xy_m":xy.tolist(),"requested_quat_xyzw":Rotation.concatenate(rotations).as_quat().tolist()}
    return xy,Rotation.concatenate(rotations),episode


def run(settings,manifest,source,qualification,out,worlds,random_rounds,reverse_rounds):
    gate=json.loads(qualification.read_text())
    if gate.get("status")!="PASS" or gate.get("physics")!="cuda:0" or gate.get("positive_passed",0)<2:
        raise ValueError("GPU collection requires a passed native physical grasp qualification")
    canonical={oid:i for i,oid in enumerate(settings["assets"])}
    if worlds<len(canonical) or worlds%len(canonical):
        raise ValueError("Use a balanced number of worlds that is a multiple of the frozen object list")
    rows_by_id={a["object_id"]:a for a in manifest["objects"]}
    object_ids=settings["assets"]*(worlds//len(canonical))
    assets=[{"id":i,"usd_path":rows_by_id[oid]["usd_path"],"scale":rows_by_id[oid]["scale"]}
            for i,oid in enumerate(object_ids)]
    old=defaultdict(list)
    if source is not None:
        if (source.parent/"STOP.json").exists():
            raise ValueError("Cannot use an invalidated collection as seed evidence")
        seed_bank=json.loads(source.read_text())
        for row in seed_bank["positive"]:
            if row["label"]==1 and row["object_id"] in canonical:
                old[row["object_id"]].append(row)
    total=random_rounds+reverse_rounds
    cameras=camera_sizes(settings)
    plan={"physics":"cuda:0","object_ids":object_ids,"worlds":worlds,"planned_new_states":total*worlds,
          "random_rounds":random_rounds,"reverse_rounds":reverse_rounds,"observation":"wrist",
          "grasp_execution":settings.get("cuda_grasp_execution","guarded"),
          "wrist_resolution":cameras["wrist_size"],"external_resolution":cameras["external_size"],
          "conditions":{"min_settle_s":.5,"min_wrist_depth_pixels":50,"max_candidates":settings["max_candidates"],
                        "accept_lift_m":settings["hold_lift_m"],"accept_hold_s":settings["hold_seconds"]},
          "qualification":str(qualification),"qualification_hash":sha256(qualification.read_bytes()).hexdigest(),
          "historical_states_are_proposals_only":True}
    atomic_json(out/"COLLECTION_CONFIG.json",plan)
    sim=PhysicalSR5(assets,out,seed=settings["seed"],physics="cuda:0",**cameras)
    net=None
    rows=[]
    began=perf_counter()
    try:
        sym=symmetries(sim)[:len(canonical)]
        net=GraspNet(out)
        for batch in range(total):
            positives=defaultdict(list)
            for row in dedup(rows,sym):
                positives[row["object_id"]].append(row)
            phase="random_direct" if batch<random_rounds else "reverse"
            xy,rotation,episode=assign_fixtures(settings,object_ids,old,positives,phase,batch)
            stable=sim.place(xy,rotation)
            episode["stable_slots"]=np.flatnonzero(stable).tolist()
            batch_dir=out/f"bank_{batch:03d}"
            controls={batch%len(canonical),(batch+1)%len(canonical),worlds-1}
            for i,case in enumerate(episode["fixture_source"]):
                if i>=len(canonical) and case=="historical_orientation_proposal":
                    controls.add(i)
            result=verify(sim,net,settings,"wrist",batch_dir,stable,episode,video_slots=controls)
            append_batch(result,batch_dir/"result.json",canonical,rows)
            counts=save_bank(out,rows,sym,batch,total*worlds)
            print("RAL_GPU_BANK",json.dumps({"batch":batch,"worlds":worlds,"counts":counts,
                  "physical_attempts":sum(r["physical_attempts"] for r in result["rows"]),
                  "batch_wall_s":result["wall_s"],"cumulative_wall_s":perf_counter()-began}),flush=True)
        atomic_json(out/"BANK_COMPLETE.json",{"status":"COMPLETE","planned":total*worlds,
                    "recorded":len(rows),"counts":counts,"wall_s":perf_counter()-began})
    finally:
        if net is not None:
            net.close()
        sim.close()
