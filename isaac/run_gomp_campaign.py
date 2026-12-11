#!/usr/bin/env python3
"""Run seen-only physical collection in bounded groups, with optional refits.

All data stay on the 3090 worktree. This is the first collection campaign,
not a claim that the V3 executor is already qualified across the dataset.
Only completed round JSONs can feed provisional supervised training.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from ral_gomp_split import groups,split,verify_official_lists,validation_ids,sha,SPLIT_FILE

ROOT=Path(__file__).resolve().parent.parent

def read(p):return json.loads(p.read_text())
def write(p,d):
    temp=p.with_suffix(".tmp")
    temp.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    os.replace(temp,p)

def summary(campaign):
    result={o["object_id"]:Counter() for o in split()["objects"] if o["split"]=="seen"}
    for d in sorted(campaign.glob("run_*/dataset")):
        for p in sorted((d/"rounds").glob("round_*.json")):
            rr=read(p)
            records={s["env"]:s for s in rr["states"]}
            fs=list((d/"batches").glob(f'r{rr["round"]:07d}_*/sampling.json'))
            if len(fs)!=1:raise RuntimeError("Committed round lacks unique sampling record: "+str(p))
            sample=read(fs[0])
            for env,oid,requested,accepted in zip(sample["env_ids"],sample["object_ids"],sample["requested"],sample["accepted"]):
                if oid not in result:raise RuntimeError("Unseen object in collection")
                c=result[oid]
                c["scheduled_slots"]+=1
                c["requested"]+=int(requested)
                c["accepted"]+=int(accepted)
                if env in records:
                    state=records[env]
                    if state["object_id"]!=oid:raise RuntimeError("State identity mismatch")
                    c["states"]+=1
                    c[state["label"]]+=1
    obj={}
    overall=Counter()
    for oid,c in result.items():
        c["A"]=c["POSITIVE"];c["D"]=c["HARD_BOUNDED"]
        c["U"]=c["states"]-c["A"]-c["D"]
        overall.update(c)
        obj[oid]=dict(c)
    result=dict(protocol="ral_seen_physical_campaign_v1",counts=dict(overall),objects=obj,
        covered_requested_objects=sum(c.get("requested",0)>0 for c in obj.values()),
        covered_accepted_objects=sum(c.get("accepted",0)>0 for c in obj.values()),
        objects_with_positive=sum(c["A"]>0 for c in obj.values()),
        objects_with_bounded_hard=sum(c["D"]>0 for c in obj.values()),
        official_seen=66,official_unseen=20,unseen_training_objects=0,
        formal_ready=False,scope="Collection evidence, not GOMP manipulation SR or PPO results")
    write(campaign/"campaign_summary.json",result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds",type=int,default=5,help="Requested collection rounds per group; long rounds retain the existing quality stop")
    p.add_argument("--passes",type=int,default=1)
    p.add_argument("--groups",type=int,default=17,help="17 groups cover all 66 Seen; use 1 for a smoke test")
    p.add_argument("--worlds",type=int,choices=(8,16),default=8)
    p.add_argument("--collect-only",action="store_true")
    p.add_argument("--resume",type=Path,help="Resume a campaign only at unfinished GROUP boundaries")
    a=p.parse_args()
    if not 5<=a.rounds<=120 or not 1<=a.passes<=20 or not 1<=a.groups<=17:
        p.error("Invalid campaign bounds")
    platform=Path(os.environ.get("SRNEW_ROOT",str(ROOT.parent)))
    verify_official_lists(platform/"GOMP/data/GOMP_USD")
    parent=ROOT/"unified_4090/gomp_campaign"
    parent.mkdir(parents=True,exist_ok=True)
    revision=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    plan=dict(protocol="ral_seen_campaign_plan_v1",split_sha256=sha(SPLIT_FILE),
        git_revision=revision,worlds=a.worlds,rounds_per_group=a.rounds,passes=a.passes,
        train_each_group=not a.collect_only,validation_ids=sorted(validation_ids()),
        jobs=[dict(pass_index=pass_i,group_index=gi,objects=obj,seed=309072+pass_i*1000+gi)
              for pass_i in range(a.passes) for gi,obj in enumerate(groups()[:a.groups])])
    if a.resume:
        campaign=a.resume.resolve()
        if campaign.parent!=parent.resolve() or not campaign.name.startswith("run_"):
            raise ValueError("Invalid campaign path")
        if read(campaign/"campaign_plan.json")!=plan:
            raise ValueError("Resume requires identical plan and code revision")
        status=read(campaign/"campaign_progress.json")
    else:
        campaign=Path(tempfile.mkdtemp(prefix="run_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_",
                                       dir=parent))
        write(campaign/"campaign_plan.json",plan)
        status=dict(status="RUNNING",groups=[])
    print("RAL_CAMPAIGN",campaign,flush=True)
    write(campaign/"campaign_progress.json",status)
    done={ (r["pass_index"],r["group_index"]) for r in status["groups"]
          if r["status"] in ("COLLECTED","QUALITY_GATED") }
    # A crashed/partially committed group may already contain physical
    # states. Do not silently re-run it with identical seeds and duplicate
    # evidence. Start a new campaign or inspect the failed group first.
    if any(r["status"]=="FAILED" for r in status["groups"]):
        raise RuntimeError("Campaign has an unresolved failed group; inspect and start a new run")
    if status.get("active_job") is not None:
        raise RuntimeError("Interrupted group needs inspection before resuming; data preserved")
    for job in plan["jobs"]:
        if (job["pass_index"],job["group_index"]) in done:continue
        if shutil.disk_usage(campaign).free<8*1024**3:
            status["status"]="LOW_DISK_STOP";write(campaign/"campaign_progress.json",status);return 3
        before=set(campaign.glob("run_*"))
        status["active_job"]=job
        status["status"]="COLLECTING"
        write(campaign/"campaign_progress.json",status)
        print("RAL_CAMPAIGN_GROUP",json.dumps(job),flush=True)
        cmd=["bash",str(ROOT/"isaac/run_seed_pilot.sh"),"--visual-pilot-v3",
             f"--worlds={a.worlds}",f"--rounds={a.rounds}","--objects="+",".join(job["objects"]),
             f'--seed={job["seed"]}',f"--campaign-dir={campaign}"]
        rc=subprocess.run(cmd,cwd=ROOT).returncode
        created=sorted(set(campaign.glob("run_*"))-before)
        child=created[0] if len(created)==1 else None
        bank=read(child/"dataset/summary.json") if child and (child/"dataset/summary.json").is_file() else {}
        bank_status=bank.get("status")
        gated=bank_status=="COLLECTION_GATED_STOP"
        # A clean exit plus committed rounds is required. Never infer
        # positive labels from launcher exit status.
        committed=len(list((child/"dataset/rounds").glob("round_*.json"))) if child else 0
        ok=rc==0 and committed==a.rounds and bank_status not in ("CAMERA_GATE_FAILED","COLLECTION_GATED_STOP") and not (child/"dataset/fatal.json").exists()
        row=dict(job,run=child.name if child else None,returncode=rc,
                 status="COLLECTED" if ok else "QUALITY_GATED" if gated else "FAILED",
                 bank_status=bank_status,rounds_committed=committed,
                 A=bank.get("positive"),D=bank.get("hard"),U=bank.get("unknown"))
        status["groups"].append(row);status["active_job"]=None
        status["status"]=row["status"]
        write(campaign/"campaign_progress.json",status)
        report=summary(campaign)
        print("RAL_CAMPAIGN_PROGRESS",json.dumps(dict(row,**{"totals":report["counts"]})),flush=True)
        if not ok and not gated:
            return rc or 2
        if gated and bank.get("stop_reason")=="LOW_DISK_SPACE":
            return 3
        if not a.collect_only:
            # Interleaved collection/training: each group finishes before a
            # CPU refit. No GPU contention and no moving estimator within a
            # PPO rollout. The learner self-gates if A/D are insufficient.
            rc2=subprocess.run([sys.executable,str(ROOT/"isaac/ral_graspability_train.py"),
                                str(campaign),"--device","cpu"],cwd=ROOT).returncode
            if rc2:
                status["status"]="TRAINING_DIAGNOSTIC_FAILED"
                write(campaign/"campaign_progress.json",status);return rc2
    status["status"]="BOUNDED_CAMPAIGN_COMPLETE"
    write(campaign/"campaign_progress.json",status)
    summary(campaign)
    print("RAL_CAMPAIGN_COMPLETE",campaign,flush=True)
    return 0

if __name__=="__main__":raise SystemExit(main())
