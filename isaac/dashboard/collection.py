"""Read a collection batch or selected compressed trajectory without changing run files."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import subprocess


def read(path,default=None):
    try:
        return json.loads(path.read_text())
    except (OSError,ValueError):
        return default


def collection_runs(runs):
    return sorted((r for r in runs.glob("m2_*") if r.is_dir()),
                  key=lambda p:(p.stat().st_mtime,p.name),reverse=True)


def batches(run):
    found=[p for p in run.iterdir() if p.is_dir() and p.name.startswith(("bank_","crossed_","direct_"))]
    return sorted(found)


def batch_rows(batch,expected):
    result=read(batch/"result.json")
    progress=read(batch/"progress.json",{})
    rows=result["rows"] if result else [{"slot":i,"object_id":name,"label":None,
        "trials":progress.get("rows",[])[i] if i<len(progress.get("rows",[])) else []}
        for i,name in enumerate(expected)]
    return result,progress,rows


def clip_path(path,root):
    if not path:
        return None
    file=Path(path).resolve()
    media=root/"reports/media"
    runs=root/"runs"
    if file.is_file() and (file.is_relative_to(runs) or file.is_relative_to(media)):
        return file.relative_to(root).as_posix()
    return None


def status(runs,root,run_name,batch_name):
    all_runs=collection_runs(runs)
    if not all_runs:
        return {"runs":[],"run":None}
    run=next((r for r in all_runs if r.name==run_name),all_runs[0])
    plan=read(run/"COLLECTION_CONFIG.json",{})
    cameras=read(run/"CAMERAS.json",{k:plan[k] for k in ("wrist_resolution","external_resolution") if k in plan})
    expected=plan.get("object_ids")
    if not expected:
        bindings=read(run/"object_batch.json",[])
        manifest=read(run/"ASSET_MANIFEST.json",{})
        objects={r["usd_path"]:r["object_id"] for r in manifest.get("objects",[])}
        expected=[objects.get(x["usd_path"],str(x["id"])) for x in bindings]
    bank=read(run/"BANK.json",{})
    all_batches=batches(run)
    pick=next((b for b in all_batches if b.name==batch_name),all_batches[-1] if all_batches else None)
    cells=[]
    selected=None
    completed=Counter()
    per_object=defaultdict(Counter)
    no_candidates=0
    clips=[]
    for b in all_batches:
        data,progress,rows=batch_rows(b,expected)
        counts=dict(Counter(str(r["label"]) for r in rows if r["label"] is not None))
        if data:
            completed.update(counts)
            no_candidates+=sum(r.get("verdict")=="NO_LEGAL_CANDIDATE" for r in rows)
            for row in rows:
                if not row.get("object_id") or row.get("verdict")=="NOT_SCHEDULED":
                    continue
                count=per_object[row["object_id"]]
                if row["label"]==1:
                    count["success"]+=1
                elif row["label"]==0 and row.get("physical_attempts",0)>0:
                    count["executed_failure"]+=1
                elif row.get("verdict")=="NO_LEGAL_CANDIDATE":
                    count["no_candidate"]+=1
                else:
                    count["indeterminate"]+=1
        episode=data.get("episode",{}) if data else read(b/"plan.json",{})
        cells.append({"id":b.name,"done":bool(data),"counts":counts,"phase":episode.get("phase"),
                      "rank":progress.get("rank"),"size":len(rows)})
        if b==pick:
            output=[]
            for row in rows:
                trials=[{k:t.get(k) for k in ("rank","label","reason","height_min_m","bilateral_hold_ticks",
                                              "unsupported_hold_ticks","relative_slip_m")}|
                       {"has_trace":bool(t.get("executed") and t.get("trajectory")),
                        "video":clip_path(t.get("video"),root)} for t in row.get("trials",[])]
                output.append({"slot":row["slot"],"object_id":row.get("object_id"),"label":row.get("label"),
                               "verdict":row.get("verdict"),"trials":trials,
                               "physical_attempts":row.get("physical_attempts",
                                                            sum(t["has_trace"] for t in trials))})
                if trials:
                    clips.extend({"slot":row["slot"],"object_id":row.get("object_id"),
                                  "rank":t["rank"],"label":t["label"],"path":t["video"]}
                                 for t in trials if t["video"])
            selected={"id":b.name,"rows":output,"rank":progress.get("rank"),"phase":episode.get("phase"),
                      "done":bool(data),"clips":clips}
    condition="INVALID" if (run/"STOP.json").is_file() else "ERROR" if (run/"error.log").is_file() else (
        "COMPLETE" if (run/"BANK_COMPLETE.json").is_file() else "RECORDING")
    matched=read(run/"MATCHED_ORIENTATION_XY.json",{})
    return {"runs":[r.name for r in all_runs],"run":run.name,"status":condition,
            "physics":plan.get("physics") or ("cuda:0" if "gpu_" in run.name else "cpu"),
            "cameras":cameras,
            "planned":plan.get("planned_new_states"),"worlds":len(expected),
            "bank_counts":bank.get("counts",{}),"collected_counts":dict(completed),
            "no_legal_candidate_count":no_candidates,"object_coverage":dict(sorted(per_object.items())),
            "matched_orientation":matched,
            "batches":cells,"selected":selected}


def trace(runs,root,run_name,batch_name,slot,rank):
    run=next((r for r in collection_runs(runs) if run_name==r.name),None)
    batch=next((b for b in batches(run) if batch_name==b.name),None) if run else None
    if not batch:
        return None
    result=read(batch/"result.json")
    if result:
        rows={row["slot"]:row.get("trials",[]) for row in result["rows"]}
    else:
        rows=dict(enumerate(read(batch/"progress.json",{}).get("rows",[])))
    trial=next((t for t in rows.get(slot,[]) if t["rank"]==rank and t.get("executed")),None)
    if not trial or not trial.get("trajectory"):
        return None
    path=Path(trial["trajectory"]).resolve()
    if not path.is_relative_to(batch.resolve()) or path.suffix!=".npz" or not path.is_file():
        return None
    python=root.parent.parent/"envs/gomp/bin/python"
    helper=Path(__file__).with_name("read_trace.py")
    result=subprocess.run([str(python),str(helper),str(path),str(slot)],
                          capture_output=True,text=True,check=True,timeout=20)
    return json.loads(result.stdout)
