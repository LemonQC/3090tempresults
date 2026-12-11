"""Select physically tested reverse starts for orientation recovery."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from srnew.io import atomic_json


def orientation_bank_audit(bank, symmetries=None, min_separation_deg=5.):
    """Keep raw pose outcomes intact and check which states qualify for orientation PPO."""
    positives=defaultdict(list)
    for row in bank["positive"]:
        positives[row["object_id"]].append(row)
    known_ids={(row["object_id"],row.get("state_id",f'{row["snapshot_sha256"]}/{row["slot"]}'))
               for row in bank["rows"] if row["label"]==1}
    selected=[]
    audit=[]
    coverage=defaultdict(Counter)
    for row in bank["rows"]:
        c=coverage[row["object_id"]]
        c["physical_positive" if row["label"]==1 else "direct_failure" if row["label"]==0 else "unknown"]+=1
        if row["label"]==0:
            c["executed_failure" if row["physical_attempts"] else "failure_without_execution"]+=1
    for row in bank["negative"]:
        obj=row["object_id"]
        if not row.get("parent"):
            continue
        refs=positives[obj]
        separation=None
        if (obj,row["parent"]) not in known_ids or not refs:
            why="NO_VERIFIED_PARENT"
        elif not row.get("graspnet_inference_run",True) or row["physical_attempts"]==0:
            why="NO_PHYSICAL_GRASP_EXECUTION"
        else:
            q=np.asarray(row["object_pose_velocity"])[[4,5,6,3]]
            qs=np.asarray([r["object_pose_velocity"] for r in refs])[:,[4,5,6,3]]
            current=Rotation.from_quat(q)
            ref=Rotation.from_quat(qs)
            group=symmetries[row["slot"]] if symmetries is not None else [Rotation.identity()]
            separation=float(np.rad2deg(min((current*(ref*s).inv()).magnitude().min() for s in group)))
            if separation<min_separation_deg:
                why="NEAR_VERIFIED_POSITIVE_ORIENTATION"
            else:
                why="ELIGIBLE_ORIENTATION_RECOVERY"
                selected.append(row|{"distance_to_verified_orientation_deg":separation})
                if row.get("orientation_xy_confirmed") is True:
                    coverage[obj]["same_position_confirmed"]+=1
        coverage[obj][why]+=1
        audit.append({"object_id":obj,"state_id":row.get("state_id"),"parent":row["parent"],
                      "physical_attempts":row["physical_attempts"],"nearest_positive_angle_deg":separation,
                      "decision":why})
    for obj,counts in coverage.items():
        if counts["same_position_confirmed"]:
            status="TRAIN"
        elif counts["ELIGIBLE_ORIENTATION_RECOVERY"]:
            status="MATCHED_TEST_REQUIRED"
        elif counts["physical_positive"] and not counts["direct_failure"]:
            status="DIRECT_ONLY_IN_SAMPLED_POSES"
        elif not counts["physical_positive"]:
            status="NO_POSITIVE_EXPERIENCE"
        else:
            status="NO_VERIFIED_ORIENTATION_HARD_START"
        counts["status"]=status
    result={"criterion_deg":min_separation_deg,"uses_geometry_symmetry":symmetries is not None,
            "eligible":len(selected),"object_counts":dict(coverage),"per_reverse_state":audit}
    return selected,result


def encoded_symmetries(bank):
    encoded=bank.get("symmetries_xyzw")
    return [list(Rotation.from_quat(group)) for group in encoded] if encoded is not None else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    original=json.loads(a.bank.read_text())
    _,result=orientation_bank_audit(original,encoded_symmetries(original))
    atomic_json(a.out,result)
    print(json.dumps(result["object_counts"],ensure_ascii=False))


if __name__=="__main__":
    main()
