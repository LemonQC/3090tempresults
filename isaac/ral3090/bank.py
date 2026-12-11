"""Verified positives, system failures and reverse tasks for the training split."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from srnew.io import atomic_json
from srnew.planner import BASE
from .graspnet import GraspNet
from .physics import PhysicalSR5, camera_sizes
from .pilot import verify


def import_result(sources,settings,manifest,kind):
    index={r["object_id"]:r for r in manifest["objects"]}
    rows=[]
    for p in sources:
        p=Path(p).resolve()
        result=json.loads(p.read_text())
        assert result["observation"]==kind
        for row in result["rows"]:
            assert row["object_id"]==settings["assets"][row["slot"]]
            assert index[row["object_id"]]["split"]=="train"
            assert row["label"] in (-1,0,1)
            if row["label"]==1:
                w=next(t for t in row["trials"] if t["label"]==1)
                assert Path(w["trajectory"]).is_file()
                assert w["bilateral_hold_ticks"]==10 and w["unsupported_hold_ticks"]==10
                assert w["height_min_m"]>=settings["hold_lift_m"] and w["relative_slip_m"]<=settings["relative_slip_m"]
            rows.append(row|{"source_result":str(p),"snapshot":result["snapshot"],"snapshot_sha256":result["snapshot_sha256"],
                             "phase":result["episode"]["phase"],"parent":result["episode"].get("parents",[None]*len(result["rows"]))[row["slot"]]})
    return rows


def symmetries(sim):
    from scipy.spatial import cKDTree

    answer=[]
    for v in sim.env.obj_verts_list:
        vertex=v.cpu().numpy()
        centered=vertex-vertex.mean(0)
        tree=cKDTree(centered)
        candidates=[Rotation.identity()]
        span=max(np.ptp(centered,axis=0))
        for axis in np.eye(3):
            for ang in (.5*np.pi,np.pi,1.5*np.pi):
                r=Rotation.from_rotvec(ang*axis)
                if np.quantile(tree.query(r.apply(centered))[0],.95)<.018*span:
                    candidates.append(r)
        answer.append(candidates)
    return answer


def dedup(entries,symm):
    chosen=[]
    for r in entries:
        if r["label"]!=1:
            continue
        s=np.array(r["object_pose_velocity"])
        q=Rotation.from_quat(s[[4,5,6,3]])
        duplicate=False
        for prev in chosen:
            if r["object_id"]!=prev["object_id"]:
                continue
            p=np.asarray(prev["object_pose_velocity"])
            if np.linalg.norm(s[:3]-p[:3])>.005:
                continue
            rot=Rotation.from_quat(p[[4,5,6,3]])
            if min((q*(rot*x).inv()).magnitude() for x in symm[r["slot"]])<np.deg2rad(5.):
                duplicate=True
                break
        if not duplicate:
            chosen.append(r)
    return chosen


def collect(settings,manifest,out,sources,reverse_rounds,random_rounds,reverse_offset=0):
    kind="cad"
    source=list(map(str,sources))
    rows=import_result(source,settings,manifest,kind)
    byid={r["object_id"]:r for r in manifest["objects"]}
    assets=[dict(id=i,usd_path=byid[k]["usd_path"],scale=byid[k]["scale"])
            for i,k in enumerate(settings["assets"])]
    sim=PhysicalSR5(assets,out,settings["seed"]+941,**camera_sizes(settings))
    net=None
    try:
        symmetry=symmetries(sim)
        net=GraspNet(out)
        for k in range(random_rounds+reverse_rounds):
            pos=dedup(rows,symmetry)
            reverse=k>=random_rounds
            phase="reverse" if reverse else "random_direct"
            seed_parts=[settings["seed"],239,k]
            if reverse_offset:
                seed_parts.append(reverse_offset)
            rng=np.random.default_rng(np.random.SeedSequence(seed_parts))
            xy=np.c_[rng.uniform(.45,.56,sim.n),rng.uniform(-.09,.09,sim.n)]
            rotations=list(Rotation.random(sim.n,random_state=rng))
            parents=[None]*sim.n
            scales=[None]*sim.n
            if reverse:
                reverse_index=k-random_rounds+reverse_offset
                level=reverse_index%3
                lo,hi=((5.,30.),(30.,90.),(90.,180.))[level]
                width=[.015,.035,.05][level]
                for i in range(sim.n):
                    support=[r for r in pos if r["slot"]==i]
                    if not support:
                        continue
                    entry=support[reverse_index%len(support)]
                    p=np.asarray(entry["object_pose_velocity"])
                    axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
                    rotations[i]=Rotation.from_rotvec(np.deg2rad(rng.uniform(lo,hi))*axis)*Rotation.from_quat(p[[4,5,6,3]])
                    xy[i]=np.clip(p[:2]+BASE[:2]+rng.uniform(-width,width,2),[.39,-.19],[.65,.19])
                    parents[i]=entry.get("state_id",f'{entry["snapshot_sha256"]}/{i}')
                    scales[i]=level
            label=f"bank_{k:03d}"
            stable=sim.place(xy,Rotation.concatenate(rotations))
            episode={"object_ids":settings["assets"],"phase":phase,"parents":parents,"perturbation_level":scales,
                     "random_seed":settings["seed"],"seed_sequence":seed_parts,"round":k,"sampling_xy":xy.tolist(),
                     "sampling_wxyz":Rotation.concatenate(rotations).as_quat(scalar_first=True).tolist()}
            r=verify(sim,net,settings,kind,out/label,stable,episode)
            source.append(str(out/label/"result.json"))
            rows=import_result(source,settings,manifest,kind)
            positives=dedup(rows,symmetry)
            hard=[]
            for x in rows:
                if x["label"]==0:
                    x["hard_type"]="verified_reverse_failure" if x["parent"] else "verified_ordinary_failure"
                    hard.append(x)
            atomic_json(out/"BANK.json",{"sources":source,"rows":rows,"positive":positives,"negative":hard,
                       "unknown":[x for x in rows if x["label"]<0],"counts":dict(Counter(x["label"] for x in rows)),
                       "object_counts":{i:dict(Counter(x["label"] for x in rows if x["object_id"]==i)) for i in settings["assets"]},
                       "physical_evidence_only":True})
        atomic_json(out/"BANK_COMPLETE.json",{"status":"COMPLETE","rounds":random_rounds+reverse_rounds})
    finally:
        if net is not None:
            net.close()
        sim.close()
