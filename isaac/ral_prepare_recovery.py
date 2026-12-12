"""Select verified seen D snapshots for a genuine visual PPO integration run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from ral_graspability_train import physical_label,train,atomic_json
from ral_gomp_split import split,validation_ids,sha

def prepare(campaign):
    allowed={o["object_id"]:o["source_sha256"] for o in split()["objects"] if o["split"]=="seen"}
    excluded=validation_ids()
    groups=defaultdict(list); positives=defaultdict(int); seen=set()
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
                if label==1:positives[oid]+=1
                if label==0:
                    groups[oid].append(dict(s,source_round_sha256=sha(file),source_round=str(file),source_config_sha256=sha(d/"collection_config.json")))
    if not groups:raise RuntimeError("No qualified training D states")
    # Prefer coverage of multiple objects, with no requirement of paired A.
    # The initial PPO integration uses <=4 distinct objects, never unseen.
    objects=sorted(groups,key=lambda k:(-len(groups[k]),-positives[k],k))[:4]
    bank=dict(protocol="ral_verified_recovery_starts_v1",objects=objects,
              records=[s for oid in objects for s in groups[oid]],
              source_campaign=str(campaign),source_counts={k:len(v) for k,v in groups.items()},
              excluded_internal_validation=sorted(excluded),scope="Initial training starts; not a test cohort")
    path=campaign/"recovery_training_bank.json"
    atomic_json(path,bank)
    print("RAL_RECOVERY_BANK",json.dumps(dict(objects=objects,counts={k:len(groups[k]) for k in objects})),flush=True)
    return path

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path);p.add_argument("--fit",action="store_true")
    a=p.parse_args()
    if a.fit:train(a.campaign.resolve(),epochs=30,device="cpu",exploratory=True)
    prepare(a.campaign.resolve())
