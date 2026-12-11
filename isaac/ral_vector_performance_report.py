#!/usr/bin/env python3
"""Summarize recorded visual benchmark stages against timestamped GPU samples.

Works with old and new runs, including an incomplete ladder. GPU utilization
is device-wide time-active percentage, not SM occupancy. No fake readings.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean,median


def read(path):
    return json.loads(path.read_text()) if path.is_file() and path.stat().st_size else None


def samples(path,start,end):
    result=[]
    if path.is_file():
        with path.open() as stream:
            for row in csv.reader(stream):
                try:
                    stamp=datetime.strptime(row[0].strip(),"%Y/%m/%d %H:%M:%S.%f").timestamp()
                    if int(row[1])!=0 or not start<=stamp<=end:continue
                    result.append((float(row[2]),float(row[3]),float(row[4])))
                except (ValueError,IndexError):
                    continue
    return result


def report(root):
    items=[]
    for d in sorted(root.iterdir(),key=lambda p:int(p.name.split("_")[-1]) if p.name.startswith("worlds_") and p.is_dir() else 0):
        if not d.is_dir() or not (d.name=="reference" or d.name.startswith("worlds_")):continue
        s=read(d/"summary.json")
        tune=read(d/"render_chunk_tuning.json")
        optimization=read(d/"renderer_optimization.json")
        qualification=read(d/"renderer_qualification.json")
        sampling=read(d/"sampling_quality.json")
        if not s:
            items.append(dict(stage=d.name,status="INCOMPLETE_OR_FAILED",live=read(d/"live_visual.json"),render_chunk_tuning=tune,renderer_qualification=qualification,sampling_quality=sampling))
            continue
        phases=[]
        for p in s.get("phases",[]):
            rows=samples(root/(d.name+"_gpu.csv"),p["started_unix_s"],p["finished_unix_s"])
            phases.append(dict(p,gpu_samples=len(rows),
                gpu_util_mean_pct=round(mean(r[0] for r in rows),2) if rows else None,
                gpu_util_median_pct=median(r[0] for r in rows) if rows else None,
                gpu_util_peak_pct=max((r[0] for r in rows),default=None),
                gpu_memory_peak_mib=max((r[1] for r in rows),default=None),
                gpu_memory_total_mib=max((r[2] for r in rows),default=None)))
        by_mode={p["mode"]:p for p in phases}
        phys=by_mode.get("physics_only",{}).get("world_control_steps_s")
        vision=by_mode.get("physics_and_partial_depth",{}).get("world_control_steps_s")
        items.append(dict(stage=d.name,status=s["status"],worlds=s["worlds"],
             setup_s=s.get("scene_setup_seconds"),chunk=s.get("render_chunk_worlds"),
             vertices=s.get("vertices"),triangles=s.get("triangles"),phases=phases,
             renderer_profile=s.get("renderer_profile","full_mesh"),
             sampling_profile=s.get("sampling_profile","uniform_v1"),sampling_quality=sampling,
             working_vertices=s.get("working_vertices",s.get("vertices")),
             working_triangles=s.get("working_triangles",s.get("triangles")),
             renderer_optimization=optimization,renderer_qualification=qualification,
             physics_to_visual_throughput_ratio=phys/vision if phys and vision else None,
             render_chunk_tuning=tune))
    return dict(protocol="ral_vector_performance_report_v1",run=str(root),results=items,
        scope="Measured phase windows only. Scripted physics plus visual observations, no PPO optimization or grasp execution.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.run),indent=2,allow_nan=False))
