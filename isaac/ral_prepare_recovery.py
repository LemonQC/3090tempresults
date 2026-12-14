"""Select verified seen D snapshots for a genuine visual PPO integration run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from ral_graspability_train import physical_label,train,atomic_json
from ral_gomp_split import split,validation_ids,sha

def prepare(campaign, diagnostic=None):
    allowed={o["object_id"]:o["source_sha256"] for o in split()["objects"] if o["split"]=="seen"}
    excluded=validation_ids()
    groups=defaultdict(list); positives=defaultdict(int); positive_rows=defaultdict(list); seen=set()
    for d in sorted(campaign.glob("run_*/dataset")):
        c=json.loads((d/"collection_config.json").read_text())
        if c.get("campaign_protocol")!="gomp_seen_collection_v1" or c.get("executor_protocol")!="ik_waypoint_pregrasp_dls_v3":
            raise RuntimeError("Physical source protocol mismatch")
        for file in sorted((d/"rounds").glob("round_*.json")):
            for s in json.loads(file.read_text())["states"]:
                oid=s["object_id"]
                if oid not in allowed or s["asset_sha256"]!=allowed[oid] or s["state_id"] in seen:
                    raise RuntimeError("Invalid campaign source identity")
                seen.add(s["state_id"])
                if oid in excluded:continue
                label=physical_label(s)
                if label in (0,1):
                    record=dict(s,source_round_sha256=sha(file),source_round=str(file),source_config_sha256=sha(d/"collection_config.json"))
                    if label==1:
                        positives[oid]+=1
                        if diagnostic:positive_rows[oid].append(record)
                    else:groups[oid].append(record)
    if diagnostic=="calibration":
        objects=sorted(positive_rows,key=lambda k:(-len(positive_rows[k]),k))[:4]
    elif diagnostic=="recovery":
        objects=sorted((k for k in groups if positives[k]),key=lambda k:(-len(groups[k]),-positives[k],k))[:4]
    else:
        objects=sorted(groups,key=lambda k:(-len(groups[k]),-positives[k],k))[:4]
    if not objects:raise RuntimeError("No qualified source states for "+str(diagnostic or "training"))
    bank=dict(protocol="ral_verified_recovery_starts_v1",objects=objects,
              records=[s for oid in objects for s in groups[oid]],
              source_campaign=str(campaign),source_counts={k:len(v) for k,v in groups.items()},
              excluded_internal_validation=sorted(excluded),scope="Initial training starts; not a test cohort")
    if diagnostic:
        bank.update(diagnostic_mode=diagnostic,positive_records=[s for oid in objects for s in positive_rows[oid]],
                    positive_counts={k:len(positive_rows[k]) for k in objects},scope="Isolated discovery/calibration; not PPO or test data")
    path=campaign/(f"recovery_{diagnostic}_bank.json" if diagnostic else "recovery_training_bank.json")
    atomic_json(path,bank)
    print("RAL_RECOVERY_BANK",json.dumps(dict(objects=objects,counts={k:len(groups[k]) for k in objects})),flush=True)
    return path

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path);p.add_argument("--fit",action="store_true")
    p.add_argument("--diagnostic",choices=("calibration","recovery"))
    a=p.parse_args()
    if a.fit and a.diagnostic:p.error("--fit and --diagnostic are mutually exclusive")
    if a.fit:train(a.campaign.resolve(),epochs=30,device="cpu",exploratory=True)
    prepare(a.campaign.resolve(),a.diagnostic)
