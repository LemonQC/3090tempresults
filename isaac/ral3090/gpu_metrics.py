"""Aggregate nvidia-smi samples only over completed GPU PhysX replay windows."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median


def replay_metrics(directory):
    summary = json.loads((directory/"summary.json").read_text())
    if (directory/"STOP.json").exists() or not summary["finite"] or summary["failed_dynamic_anchors"]:
        raise ValueError(f"{directory} does not have a validated replay")
    if summary["table_contact_worlds"] != summary["worlds"]:
        raise ValueError(f"{directory} did not reproduce tabletop support across the replay cohort")
    metrics = []
    with directory.with_name(f"{directory.name}_utilization.csv").open() as stream:
        for recorded,utilization,memory in csv.reader(stream):
            epoch = datetime.strptime(recorded,"%Y/%m/%d %H:%M:%S.%f").timestamp()
            if summary["started_unix_s"] <= epoch <= summary["finished_unix_s"]:
                metrics.append((int(utilization),int(memory)))
    if not metrics:
        raise ValueError(f"{directory} has no matching GPU samples")
    util,memory = zip(*metrics,strict=True)
    return {"run":directory.name, "worlds":summary["worlds"],
            "dls_mode":summary.get("dls_mode","substep"),"wall_s":summary["seconds"],
            "scene_setup_s":summary.get("scene_setup_seconds"),
            "control_ticks":summary["control_steps"],"physics_substeps_per_control":summary["substeps_per_control"],
            "world_control_steps_s":summary["world_control_steps_per_s"],
            "world_physics_steps_s":summary["world_physics_steps_per_s"],
            "gpu_samples":len(metrics),"gpu_util_mean_pct":mean(util),
            "gpu_util_median_pct":median(util),"gpu_util_peak_pct":max(util),"gpu_memory_peak_mib":max(memory),
            "table_contact_worlds":summary["table_contact_worlds"],
            "bilateral_hold_worlds":summary["both_fingers_hold_worlds"],
            "strict_known_trace_hold_worlds":summary["contact_based_hold_diagnostic"],
            "world_transfer_error_m":summary["initial_world_transfer_error_m"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    rows=[replay_metrics(d.resolve()) for d in a.runs]
    target=a.out.with_suffix(".tmp")
    with target.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    target.replace(a.out)


if __name__=="__main__":
    main()
