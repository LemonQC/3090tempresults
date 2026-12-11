"""Test a verified wrist grasp and a failed orientation at matched table positions."""
from hashlib import sha256
import json

import numpy as np
from scipy.spatial.transform import Rotation

from srnew.io import atomic_json
from srnew.planner import BASE
from .bank import symmetries
from .gpu_collect import append_batch, save_bank, state_id
from .graspnet import GraspNet
from .orientation_bank import encoded_symmetries, orientation_bank_audit
from .physics import PhysicalSR5, camera_sizes
from .pilot import verify


POSITIONS = ((.47, 0.), (.53, -.075), (.53, .075))
MAX_XY_DRIFT_M = .015
MAX_ROTATION_DRIFT_DEG = 5.
MIN_MATCHED_FAILURES = 2
GRASP_PHASE_FAILURES = {"closure_failed","closure_unsafe","lift_failed","lift_unsafe","hold_failed","hold_relative_slip"}


def entered_grasp(row):
    return any(t["executed"] and t["reason"] in GRASP_PHASE_FAILURES for t in row["trials"])


def rotation_distance(current, reference, symmetry):
    return float(np.rad2deg(min((current*(reference*s).inv()).magnitude() for s in symmetry)))


def compare(rows, xy, rotation, symmetry):
    pairs = []
    for i, requested in enumerate(POSITIONS):
        a, d = rows[2*i:2*i+2]
        settled = np.array([r["object_pose_velocity"] for r in (a, d)])
        final_xy = settled[:,:2]+BASE[:2]
        final_q = Rotation.from_quat(settled[:,[4,5,6,3]])
        drift = [rotation_distance(final_q[j], rotation[2*i+j], symmetry) for j in range(2)]
        error = np.linalg.norm(final_xy-xy[2*i:2*i+2], axis=1)
        gap = float(np.linalg.norm(final_xy[0]-final_xy[1]))
        matched = (a["stable_for_inference"] and d["stable_for_inference"] and
                   gap<=MAX_XY_DRIFT_M and max(error)<=MAX_XY_DRIFT_M and
                   max(drift)<=MAX_ROTATION_DRIFT_DEG)
        attempted=entered_grasp(d)
        pairs.append({"position":i+1,"requested_xy_m":requested,"settled_xy_m":final_xy.tolist(),
                      "pair_xy_gap_m":gap,"placement_drift_m":error.tolist(),"rotation_drift_deg":drift,
                      "matched":bool(matched),"positive_orientation_label":a["label"],
                      "changed_orientation_label":d["label"],"changed_pose_attempts":d["physical_attempts"],
                      "changed_pose_entered_grasp":attempted,
                      "witness":bool(matched and a["label"]==1 and d["label"]==0 and attempted)})
    return pairs


def load_bank(source,qualification):
    gate=json.loads(qualification.read_text())
    if gate.get("status")!="PASS" or gate.get("physics")!="cuda:0" or gate.get("positive_passed",0)<2:
        raise ValueError("Orientation experiments require a passed native physical grasp qualification")
    if (source.parent/"STOP.json").exists():
        raise ValueError("Cannot use invalidated collection evidence")
    content=source.read_bytes()
    bank=json.loads(content)
    symmetry=encoded_symmetries(bank)
    if bank.get("observation")!="wrist" or bank.get("physics")!="cuda:0" or symmetry is None:
        raise ValueError("Orientation experiments require a native CUDA wrist bank with asset symmetries")
    return bank, symmetry, sha256(content).hexdigest()


def run(settings,manifest,source,qualification,out):
    bank,symmetry,digest=load_bank(source,qualification)
    choices,audit=orientation_bank_audit(bank,symmetry)
    atomic_json(out/"SCREENING.json",audit)
    if not choices:
        atomic_json(out/"BANK_COMPLETE.json",{"status":"NO_VERIFIED_REVERSE_PAIR","recorded":0})
        return
    hard=next((r for r in choices if entered_grasp(r)),choices[0])
    oid=hard["object_id"]
    graspable=next(r for r in bank["rows"] if r["object_id"]==oid and r["label"]==1 and state_id(r)==hard["parent"])
    canonical={k:i for i,k in enumerate(settings["assets"])}
    asset=next(a for a in manifest["objects"] if a["object_id"]==oid)
    xy=np.repeat(POSITIONS,2,axis=0)
    orientation=np.asarray([r["object_pose_velocity"] for r in (graspable,hard)])[:,[4,5,6,3]]
    rotation=Rotation.from_quat(np.tile(orientation,(len(POSITIONS),1)))
    worlds=len(xy)
    object_ids=[oid]*worlds
    cameras=camera_sizes(settings)
    atomic_json(out/"COLLECTION_CONFIG.json",{"physics":"cuda:0","object_ids":object_ids,
                "worlds":worlds,"planned_new_states":worlds,"observation":"wrist",
                "wrist_resolution":cameras["wrist_size"],"external_resolution":cameras["external_size"],
                "qualification":str(qualification),
                "source":str(source),"source_sha256":digest,
                "frozen_parent_state_id":state_id(graspable),"frozen_changed_state_id":state_id(hard),
                "max_xy_drift_m":MAX_XY_DRIFT_M,"max_rotation_drift_deg":MAX_ROTATION_DRIFT_DEG,
                "minimum_matched_failures":MIN_MATCHED_FAILURES})
    assets=[{"id":i,"usd_path":asset["usd_path"],"scale":asset["scale"]} for i in range(worlds)]
    sim=PhysicalSR5(assets,out,settings["seed"],physics="cuda:0",**cameras)
    net=None
    try:
        stable=sim.place(xy,rotation)
        results_dir=out/"crossed_000"
        episode={"object_ids":object_ids,"phase":"orientation_xy","parents":[None]*worlds,
                 "fixture_source":["verified_positive_orientation","verified_failed_orientation"]*len(POSITIONS),
                 "requested_xy_m":xy.tolist(),"requested_quat_xyzw":rotation.as_quat().tolist(),
                 "stable_slots":np.flatnonzero(stable).tolist()}
        net=GraspNet(out)
        result=verify(sim,net,settings,"wrist",results_dir,stable,episode)
        rows=[]
        append_batch(result,results_dir/"result.json",canonical,rows)
        measured_symmetry=symmetries(sim)[0]
        pairs=compare(rows,xy,rotation,measured_symmetry)
        contradicted=any(p["matched"] and p["changed_orientation_label"]==1 for p in pairs)
        verified=sum(p["witness"] for p in pairs)
        decision="POSE_HARD_CONFIRMED" if verified>=MIN_MATCHED_FAILURES and not contradicted else "POSE_HARD_NOT_CONFIRMED"
        for pair in pairs:
            i=2*(pair["position"]-1)
            if decision=="POSE_HARD_CONFIRMED" and pair["witness"]:
                rows[i+1]["parent"]=state_id(rows[i])
                rows[i+1]["orientation_xy_confirmed"]=True
        symmetry[canonical[oid]]=measured_symmetry
        counts=save_bank(out,rows,symmetry,0,worlds)
        atomic_json(out/"MATCHED_ORIENTATION_XY.json",{"object_id":oid,"decision":decision,
                    "matched_failures":verified,"changed_pose_success_detected":contradicted,"pairs":pairs})
        atomic_json(out/"BANK_COMPLETE.json",{"status":"COMPLETE","decision":decision,"recorded":len(rows),"counts":counts})
    finally:
        if net is not None:
            net.close()
        sim.close()


def sample_orientations(settings,manifest,source,qualification,out):
    bank,symmetry,digest=load_bank(source,qualification)
    known=bank["positive"][0]
    oid=known["object_id"]
    canonical={key:i for i,key in enumerate(settings["assets"])}
    asset=next(a for a in manifest["objects"] if a["object_id"]==oid)
    pose=np.asarray(known["object_pose_velocity"])
    q=Rotation.from_quat(pose[[4,5,6,3]])
    angles=[[0.,0.,0.],[0.,0.,90.],[0.,0.,180.],[0.,0.,270.],[90.,0.,0.],[-90.,0.,0.],
            [0.,90.,0.],[0.,-90.,0.],[180.,0.,0.],[45.,45.,0.],[-45.,-45.,0.]]
    rotations=Rotation.from_euler("XYZ",angles,degrees=True)*q
    worlds=len(angles)
    xy=np.repeat([pose[:2]+BASE[:2]],worlds,axis=0)
    object_ids=[oid]*worlds
    cameras=camera_sizes(settings)
    atomic_json(out/"COLLECTION_CONFIG.json",{"physics":"cuda:0","object_ids":object_ids,
                "worlds":worlds,"planned_new_states":worlds,"observation":"wrist",
                "wrist_resolution":cameras["wrist_size"],"external_resolution":cameras["external_size"],
                "qualification":str(qualification),
                "source":str(source),"source_sha256":digest,"reference_state_id":state_id(known),
                "relative_xyz_euler_deg":angles})
    assets=[{"id":i,"usd_path":asset["usd_path"],"scale":asset["scale"]} for i in range(worlds)]
    sim=PhysicalSR5(assets,out,settings["seed"],physics="cuda:0",**cameras)
    net=None
    try:
        stable=sim.place(xy,rotations)
        folder=out/"bank_000"
        episode={"object_ids":object_ids,"phase":"reverse","parents":[None]*worlds,
                 "fixture_source":["verified_orientation_reference"]+["frozen_rotation_grid"]*(worlds-1),
                 "requested_xy_m":xy.tolist(),"requested_quat_xyzw":rotations.as_quat().tolist(),
                 "stable_slots":np.flatnonzero(stable).tolist()}
        net=GraspNet(out)
        result=verify(sim,net,settings,"wrist",folder,stable,episode)
        rows=[]
        append_batch(result,folder/"result.json",canonical,rows)
        symmetry[canonical[oid]]=symmetries(sim)[0]
        same_orientation=[r for r in rows if r["label"]==1 and
                          rotation_distance(Rotation.from_quat(np.asarray(r["object_pose_velocity"])[[4,5,6,3]]),
                                            q,symmetry[canonical[oid]])<=MAX_ROTATION_DRIFT_DEG]
        prefix=[known]
        parent=state_id(same_orientation[0] if same_orientation else known)
        for row in rows[1:]:
            row["parent"]=parent
        counts=save_bank(out,prefix+rows,symmetry,0,worlds+1)
        _,audit=orientation_bank_audit(json.loads((out/"BANK.json").read_text()),symmetry)
        atomic_json(out/"ORIENTATION_SCREENING.json",audit)
        atomic_json(out/"BANK_COMPLETE.json",{"status":"COMPLETE","recorded":len(rows),"counts":counts})
    finally:
        if net is not None:
            net.close()
        sim.close()
