#!/usr/bin/env python3
"""Aggregate closed-loop qualification results and execution-window GPU samples."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean,median


def gpu_samples(path,start,end):
    rows=[]
    if not path.is_file():
        return rows
    with path.open() as f:
        for r in csv.reader(f):
            try:
                stamp=datetime.strptime(r[0].strip(),"%Y/%m/%d %H:%M:%S.%f").timestamp()
                index=int(r[1]);util=float(r[2]);mem=float(r[3])
                if index==0 and start<=stamp<=end:
                    rows.append((util,mem))
            except (ValueError,IndexError):
                continue
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    a=p.parse_args()
    results=[]
    for out in sorted(a.run.glob("worlds_*"),key=lambda x:int(x.name.rsplit("_",1)[-1]) if x.is_dir() else -1):
        if not out.is_dir():
            continue
        n=int(out.name.rsplit("_",1)[-1])
        sf=out/"summary.json"
        if not sf.is_file():
            results.append(dict(worlds=n,status="INCOMPLETE_OR_FAILED",summary_missing=True,
                                kinematics=json.loads((out/"kinematics.json").read_text()) if (out/"kinematics.json").exists() else None))
            continue
        report=json.loads(sf.read_text())
        if report.get("protocol")!="sr5_closed_loop_dls_v4":
            raise RuntimeError("Refusing to mix a replay or unrelated benchmark")
        rr=report["results"]
        samples=[]
        for r in rr:
            samples+=gpu_samples(a.run/f"worlds_{n}_gpu.csv",r["started_unix_s"],r["finished_unix_s"])
        rates=[r["success_rate"] for r in rr]
        time=sum(r["seconds"] for r in rr)
        total=sum(r["physical_success"] for r in rr)
        results.append(dict(worlds=n,status=report["status"],object_id=report["object_id"],
            input_kind=report.get("input_kind","frozen_known_positive"),fixture=report.get("fixture"),
            source_slot=report["source_slot"],repeats=len(rr),total_attempts=n*len(rr),physical_success=total,
            minimum_repeat_success_rate=min(rates),all_worlds_passed=report["all_worlds_passed"],
            unsafe_worlds=sum(r["unsafe_worlds"] for r in rr),scene_setup_seconds=report.get("scene_setup_seconds"),
            execution_seconds=time,verified_grasps_s=total/max(time,1e-6),
            world_physics_steps_s=sum(r["world_physics_steps"] for r in rr)/max(time,1e-6),
            gpu_samples=len(samples),gpu_util_mean_pct=round(mean(s[0] for s in samples),2) if samples else None,
            gpu_util_median_pct=median(s[0] for s in samples) if samples else None,
            gpu_util_peak_pct=max((s[0] for s in samples),default=None),
            gpu_memory_peak_mib=max((s[1] for s in samples),default=None),
            peak_torch_allocated_bytes=max(r["peak_torch_allocated_bytes"] for r in rr),
            stage_counts=[{k:r[k] for k in ("initial_valid","pregrasp","approach","bilateral_closed","lifted","physical_success")} for r in rr]))
    print(json.dumps(dict(protocol="sr5_closed_loop_scale_report_v1",rendering=False,action_trace_replay=False,
                          formal_ready=False,results=results,largest_passed_worlds=max((r["worlds"] for r in results if r["status"]=="PASS"),default=0)),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
