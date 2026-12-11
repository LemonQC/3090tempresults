"""Summarize the frozen 3090 pilot from physical result files."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tally(rows, k="label"):
    return {str(i):sum(row[k]==i for row in rows) for i in (1,0,-1)}


def direct_runs(runs, out):
    refs=("m1_cad_03", "m1_rgbd_01", "m4_direct_multiview_01")
    groups={}
    rows=[]
    attempts=[]
    states={}
    for run in refs:
        episode=runs/run/"direct_000"
        p=episode/"result.json"
        if not p.is_file():
            continue
        result=read(p)
        groups[run]={"labels":tally(result["rows"]), "wall_s":result["wall_s"],
                     "attempts":sum(r["physical_attempts"] for r in result["rows"]),
                     "eligible_ranks":{str(k):sum(any(x["label"]==1 and x["rank"]<=k for x in s["trials"])
                                                   for s in result["rows"]) for k in (1,3,5,10)}}
        with np.load(episode/"episode_initial_states.npz",allow_pickle=False) as a:
            states[run]={k:a[k] for k in a.files}
        for r in result["rows"]:
            rows.append({"run":run,"id":r["object_id"],"slot":r["slot"],"label":r["label"],
                         "reason":r["verdict"],"physical_attempts":r["physical_attempts"],
                         "wrist_depth_pixels":r.get("wrist_foreground_pixels"),
                         "external_depth_pixels":r.get("external_foreground_pixels"),
                         "evidence":str(p.relative_to(runs))})
            for t in r["trials"]:
                v=t.get("video")
                attempts.append({"run":run,"id":r["object_id"],"slot":r["slot"],"rank":t["rank"],
                    "label":t["label"],"executed":t["executed"],"reason":t["reason"],
                    "lift_min_m":t["height_min_m"],"bilateral_ticks":t["bilateral_hold_ticks"],
                    "unsupported_ticks":t["unsupported_hold_ticks"],"relative_slip_m":t["relative_slip_m"],
                    "relative_rotation_deg":t["relative_rotation_deg"],"restore_max":t["restore_max"],
                    "trajectory":str(Path(t["trajectory"]).relative_to(runs)) if t["trajectory"] else "",
                    "video":str(Path(v).relative_to(runs)) if v else ""})
    csv_write(out/"DIRECT_PHYSICAL_STATES.csv",rows)
    csv_write(out/"DIRECT_PHYSICAL_ATTEMPTS.csv",attempts)
    base=states.get(refs[0],{})
    return {k:v|{"initial_state_max_error_vs_cad":{f:float(np.max(np.abs(a-base[f]))) for f,a in states[k].items()}}
            for k,v in groups.items()}


def banks(runs, out):
    groups={}
    rows=[]
    for name in ("m2_bank_01", "m2_reverse_levels_01"):
        p=runs/name/"BANK.json"
        if not p.is_file():
            continue
        bank=read(p)
        groups[name]={"labels":bank["counts"],"deduplicated_positives":len(bank["positive"]),
                     "per_object":bank["object_counts"],
                     "reverse_labels":tally([r for r in bank["rows"] if r["parent"]])}
        for r in bank["rows"]:
            src=Path(r["source_result"])
            if src.is_relative_to(runs/name) or name=="m2_bank_01":
                phase=read(src)["episode"]
                rows.append({"run":name,"id":r["object_id"],"slot":r["slot"],"phase":r["phase"],
                             "is_verified_parent":bool(r["parent"]),"parent":r["parent"],
                             "level":phase.get("perturbation_level",[None]*len(phase["object_ids"]))[r["slot"]],
                             "state_id":r.get("state_id",f'{r["snapshot_sha256"]}/{r["slot"]}'),"label":r["label"],
                             "reason":r["verdict"],"attempts":r["physical_attempts"],
                             "evidence":str(src.relative_to(runs))})
    csv_write(out/"BANK_PHYSICAL_STATES.csv",rows)
    return groups


def recovery_runs(runs,out):
    summaries={}
    episodes=[]
    updates=[]
    for name in ("m3_recovery_01","m3_resume_01","m4_ppo_standard_01"):
        p=runs/name/"RECOVERY_COMPLETE.json"
        if not p.is_file():
            continue
        completed=read(p)
        methods={}
        for row in completed["episodes"]:
            method=row["episode"]["method"]
            evidence=row["grasp_evidence"]
            episodes.append({"run":name,"method":method,"update":row["episode"].get("update"),
                             "id":row["object_id"],"initial_direct_label":row["baseline_direct_label"],
                             "contact":row["contact"],"contact_effect":row["contact_effect"],
                             "translation_m":row["object_translation_m"],"rotation_deg":row["object_rotation_deg"],
                             "safe_observation":row["reobserved"],"verification_label":row["physical_grasp_label"],
                             "continuous_recovery":row["continuous_recovery"],"physical_attempts":row["physical_attempts"],
                             "safety_violation":row["safety_violation"],"verdict":row["verification_status"],
                             "grasp_record":str(Path(evidence).relative_to(runs)) if evidence else "",
                             "initial_direct_record":str(Path(row["paired_source"]).relative_to(runs))})
            methods.setdefault(method,[]).append(row)
        summaries[name]={k:{"n_hard":len(v),"labels":tally(v,"physical_grasp_label"),
                           "reobserved":sum(a["reobserved"] for a in v),
                           "real_contact":sum(a["contact"] for a in v),
                           "physically_recovered":sum(a["verified_recovery"] for a in v),
                           "continuous_recovery":sum(a["continuous_recovery"] for a in v),
                           "attempts":sum(a["physical_attempts"] for a in v)} for k,v in methods.items()}
        config=read(runs/name/"RUN_CONFIG.json")
        resumed=config.get("resume_from")
        start_update=int(Path(resumed).parent.name.rsplit("_",1)[1]) if resumed else 0
        for row in read(runs/name/"PPO_LOG.json"):
            if row["update"]<=start_update:
                continue
            updates.append({"run":name,**{k:v for k,v in row.items() if k!="losses"},
                            "value_function":row["losses"]["value_function"],
                            "surrogate":row["losses"]["surrogate"],"entropy":row["losses"]["entropy"]})
    csv_write(out/"RECOVERY_EPISODES.csv",episodes)
    csv_write(out/"PPO_UPDATES.csv",updates)
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    runs=a.runs.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=read(runs/"m0_full_manifest_01/ASSET_MANIFEST.json")
    audit=read(runs/"m0_gpu_asset_audit_01/summary.json")
    assets={k:audit[k] for k in ("expected","passed","failed","settle_window_s")}
    assets["inventory"]=manifest["counts"]
    assets["by_source_and_split"]=dict(Counter(
        f'{r["source"]}/{x["split"]}/{r["status"]}'
        for r,x in zip(audit["objects"],manifest["objects"],strict=True)))
    full=runs/"m0_kit_shape_audit_01/CROSS_SPLIT_GEOMETRY.json"
    shape=read(full if full.is_file() else runs/"m0_full_manifest_01/CROSS_SPLIT_GEOMETRY.json")
    assets["geometry_screen"]={"loaded":shape["shapes_loaded"],"cross_split_pairs":shape["cross_split_pairs"],
                              "flags":len(shape["near_shape_candidates"]),"missing":shape["errors"]}
    total={"assets":assets,"direct":direct_runs(runs,a.out),"banks":banks(runs,a.out),"recovery":recovery_runs(runs,a.out)}
    (a.out/"PILOT_SCORECARD.json").write_text(json.dumps(total,indent=2)+"\n")


if __name__=="__main__":
    main()
