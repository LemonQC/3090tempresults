"""Identity/evidence contract for a separate SIMULATION grasp validator.

A rollout state may be submitted without revealing its privileged snapshot
to the actor. The future validator must reproduce that state in a separate
physics world, render wrist RGB-D, infer candidates and execute them.
This file is an interface, not a running queue or grasp executor.
"""
import hashlib
import json
import math


def canonical_hash(value):
    payload=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def make_job(*,asset_id,asset_sha256,scene_contract_sha256,snapshot,candidate_budget=10):
    if not asset_id or not 1<=candidate_budget<=10:
        raise ValueError("Invalid grasp validation request")
    for digest in (asset_sha256,scene_contract_sha256):
        if len(digest)!=64 or any(x not in "0123456789abcdef" for x in digest):
            raise ValueError("Expected immutable SHA256 provenance")
    # Snapshot belongs to the physical worker, NOT the actor observation.
    required={"object_pose_base_wxyz","object_velocity","arm_joint_position","arm_joint_velocity","jaw_position"}
    if not required.issubset(snapshot):
        raise ValueError("Incomplete physical replay snapshot")
    job=dict(protocol="ral_grasp_validation_job_v1",asset_id=asset_id,
             asset_sha256=asset_sha256,scene_contract_sha256=scene_contract_sha256,
             snapshot=snapshot,snapshot_sha256=canonical_hash(snapshot),
             candidate_budget=candidate_budget)
    job["job_id"]=canonical_hash(job)
    return job


def result_label(job,report):
    """Return A/D/U; never synthesize labels from an estimator or IK failure.

    The producer of this report must be a separately qualified physical
    executor; this schema check alone does not establish physical truth.
    """
    expected={k:v for k,v in job.items() if k!="job_id"}
    if canonical_hash(expected)!=job.get("job_id") or canonical_hash(job["snapshot"])!=job["snapshot_sha256"]:
        raise ValueError("Grasp job identity changed")
    if report.get("job_id")!=job["job_id"] or report.get("scene_contract_sha256")!=job["scene_contract_sha256"]:
        raise ValueError("Result belongs to a different state or physical scene")
    def finite_number(v):
        return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
    replay=report.get("replay",{})
    pe=replay.get("position_error_m")
    re=replay.get("rotation_error_rad")
    if not (report.get("qualified_physical_executor") is True and replay.get("accepted") is True
            and finite_number(pe) and 0<=pe<=.003
            and finite_number(re) and 0<=re<=math.radians(3)
            and replay.get("native_table_support_witness") is True
            and report.get("wrist_rgbd_inference_valid") is True):
        return "U"
    trials=report.get("trials",[])
    eligible=report.get("eligible_candidates")
    if not isinstance(eligible,int) or not 0<=eligible<=job["candidate_budget"] or len(trials)>eligible:
        raise ValueError("Invalid candidate accounting")
    ranks=[t.get("rank") for t in trials]
    if ranks!=list(range(1,len(trials)+1)):
        raise ValueError("Trials must preserve executed candidate order")
    for t in trials:
        if t.get("status")!="PHYSICAL_GRASP_SUCCESS":
            continue
        e=t.get("evidence",{})
        limits={"hold_seconds":(1.,float("inf")),"min_lift_m":(.08,float("inf")),
                "min_left_force_n":(.1,float("inf")),"min_right_force_n":(.1,float("inf")),
                "max_support_n":(0.,.01),"max_slip_m":(0.,.012),
                "max_relative_rotation_rad":(0.,math.radians(15))}
        if (t.get("executed") is True and t.get("forbidden_contact") is False
                and all(finite_number(e.get(k)) and lo<=e[k]<=hi for k,(lo,hi) in limits.items())):
            return "A"
    physical_fail={"APPROACH_DISPLACED","NO_BILATERAL_CONTACT","LIFT_OR_HOLD_FAILED"}
    if eligible>=2 and len(trials)==eligible and all(t.get("executed") is True
            and t.get("forbidden_contact") is False and t.get("status") in physical_fail for t in trials):
        return "D"
    return "U"
