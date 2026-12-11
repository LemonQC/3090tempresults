"""Bootstrap a small wrist-camera bank from physically witnessed stable poses."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from srnew.io import atomic_json
from .bank import symmetries
from .gpu_collect import append_batch, assign_fixtures, save_bank
from .gpu_qualification import remap_slot
from .graspnet import GraspNet
from .physics import PhysicalSR5, camera_sizes
from .pilot import verify


def run(settings,manifest,source,qualification,out):
    proof=json.loads(qualification.read_text())
    if proof.get("status")!="PASS" or proof.get("physics")!="cuda:0":
        raise ValueError("A real CUDA physical grasp qualification is required")
    seed_bank=json.loads(source.read_text())
    positives=defaultdict(list)
    canonical={oid:i for i,oid in enumerate(settings["assets"])}
    for row in seed_bank["positive"]:
        if row["label"]==1 and row["object_id"] in canonical:
            positives[row["object_id"]].append(row)
    selected=[r for oid in canonical for r in positives[oid][:2]]
    if not selected:
        raise ValueError("No witnessed prior pose proposals exist")
    object_ids=[r["object_id"] for r in selected]
    assets_by_id={a["object_id"]:a for a in manifest["objects"]}
    assets=[{"id":i,"usd_path":assets_by_id[oid]["usd_path"],"scale":assets_by_id[oid]["scale"]}
            for i,oid in enumerate(object_ids)]
    cameras=camera_sizes(settings)
    atomic_json(out/"COLLECTION_CONFIG.json",{"physics":"cuda:0","object_ids":object_ids,
                "worlds":len(assets),"planned_new_states":2*len(assets),"observation":"wrist",
                "wrist_resolution":cameras["wrist_size"],"external_resolution":cameras["external_size"],
                "qualification":str(qualification),
                "prior_poses_are_proposals_only":True})
    sim=PhysicalSR5(assets,out,settings["seed"],physics="cuda:0",**cameras)
    net=None
    try:
        sim_state=sim.snapshot()
        cache={}
        for i,row in enumerate(selected):
            p=Path(row["snapshot"])
            if p not in cache:
                if sha256(p.read_bytes()).hexdigest()!=row["snapshot_sha256"]:
                    raise ValueError(f"Seed snapshot changed: {p}")
                cache[p]=torch.load(p,map_location="cpu",weights_only=False)
            remap_slot(sim_state,cache[p],i,row.get("source_slot",row["slot"]))
        sim.restore(sim_state)
        sim.trace.clear()
        sim.contact_events.clear()
        sim.contact_logged.clear()
        stable=sim.settle_fixtures()
        net=GraspNet(out)
        targets=np.asarray([r["object_pose_velocity"] for r in selected])
        realized=sim.labels_state()
        delta=np.rad2deg((Rotation.from_quat(realized[:,[4,5,6,3]])*
                         Rotation.from_quat(targets[:,[4,5,6,3]]).inv()).magnitude())
        episode={"object_ids":object_ids,"phase":"wrist_positive_seed","parents":[None]*len(assets),
                 "fixture_source":["historical_physical_pose_revalidated"]*len(assets),
                 "settle_rotation_drift_deg":delta.tolist(),"stable_slots":np.flatnonzero(stable).tolist()}
        rows=[]
        symmetry=[[Rotation.identity()] for _ in canonical]
        for oid,s in zip(object_ids,symmetries(sim),strict=True):
            symmetry[canonical[oid]]=s
        folder=out/"bank_000"
        result=verify(sim,net,settings,"wrist",folder,stable,episode)
        append_batch(result,folder/"result.json",canonical,rows)
        counts=save_bank(out,rows,symmetry,0,2*len(assets))
        seeds=defaultdict(list)
        for r in rows:
            if r["label"]==1:
                seeds[r["object_id"]].append(r)
        if seeds:
            xy,rotation,episode=assign_fixtures(settings,object_ids,{},seeds,"reverse",1)
            enabled=np.array([bool(p) for p in episode["parents"]])
            stable=sim.place(xy,rotation)
            folder=out/"bank_001"
            result=verify(sim,net,settings,"wrist",folder,stable,episode,eligible=enabled)
            append_batch(result,folder/"result.json",canonical,rows)
            counts=save_bank(out,rows,symmetry,1,2*len(assets))
        atomic_json(out/"BANK_COMPLETE.json",{"status":"COMPLETE","recorded":len(rows),"counts":counts})
    finally:
        if net:
            net.close()
        sim.close()
