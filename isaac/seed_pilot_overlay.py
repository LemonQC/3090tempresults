#!/usr/bin/env python3
"""Opt-in sampling pilot overlay for shared collector dc3d2ad.
No change to grasp labels, controllers, stability or physical success gates.
Apply ONLY to an isolated export, not the shared checkout.
"""
import argparse
import ast
from pathlib import Path


def replace_once(text, old, new, name):
    if text.count(old) != 1:
        raise RuntimeError(f"Pinned source mismatch at {name}: {text.count(old)} matches")
    return text.replace(old, new, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scripts', type=Path)
    a = p.parse_args()
    collect = a.scripts / 'ral_isaac_state_collect.py'
    bank = a.scripts / 'ral_isaac_state_bank.py'
    c, b = collect.read_text(), bank.read_text()
    c = replace_once(c, 'AppLauncher.add_app_launcher_args(p)',
        'p.add_argument("--seed-guided-pilot", action="store_true", help="Bounded offline seed/random/perturbation sampling pilot")\nAppLauncher.add_app_launcher_args(p)', 'CLI')
    c = replace_once(c, '    if a.robot_dynamics=="gomp" and (a.grasp_controller!="joint"',
        '    if a.seed_guided_pilot and (not joint_collection_pilot or a.resume or a.rounds<4):\n        raise ValueError("Seed-guided pilot requires fresh bounded offline joint/GOMP labeled collection, >=4 rounds")\n    if a.robot_dynamics=="gomp" and (a.grasp_controller!="joint"', 'pilot guard')
    b = replace_once(b, '    cf=a.out/"collection_config.json"',
        '    if a.seed_guided_pilot:\n        config["sampling_pilot"]="seed3_then_alternate_random_and_positive_pose_reset_v1"\n    cf=a.out/"collection_config.json"', 'configuration')
    b = replace_once(b, '            progress("random_release_and_settle")',
        '            progress("sample_and_settle" if a.seed_guided_pilot else "random_release_and_settle")', 'progress')
    old = '''            valid,settle_report=drop(rng,r,requested)
            print("RAL_DISCOVERY_MASK",dict(round=r,requested=int(requested.sum()),settled=int(valid.sum()),easy_skipped=n-int(requested.sum())),flush=True)
            base=a.out/"batches"/f"r{r:07d}_random";base.mkdir(parents=True,exist_ok=True)
            random_states,snap=evaluate(base,valid,"random_drop",[None]*n,a.seed+r*1000,settle_report)
            recorded=[i for i in case.writers]
            case.close(random_states)
            states=list(random_states);transitions=[]'''
    new = '''            # Fresh bounded offline pilot: seed exploration, independent random
            # exploration, and resets derived from earlier verified positives.
            # A reset is NOT a robot action; every child is physically relabeled.
            kind="random_drop"
            selected=[None]*n
            planned="random_drop"
            if a.seed_guided_pilot and r<3:
                planned=kind="seed_pose"
            elif a.seed_guided_pilot and (r-3)%2==1:
                planned="random_pose_reset"
                positives={}
                for previous in sorted(done_dir.glob("round_*.json")):
                    for rec in read(previous)["states"]:
                        if rec["label"]=="POSITIVE" and rec.get("physical_success"):
                            positives.setdefault(rec["object_id"],[]).append(rec)
                for i,row in enumerate(rows):
                    pool=positives.get(row["object_id"],[])
                    if pool:
                        selected[i]=pool[int(rng.integers(len(pool)))]
                if any(rec is not None for rec in selected):
                    kind="random_pose_reset"
                    requested=torch.tensor([rec is not None for rec in selected],dtype=torch.bool,device=device)
                # If no verified parent exists, preserve global exploration.
            base=a.out/"batches"/f"r{r:07d}_{'random' if kind=='random_drop' else kind}"
            base.mkdir(parents=True,exist_ok=True)
            parent_ids=[rec["state_id"] if rec is not None else None for rec in selected]
            transitions=[]
            if kind=="seed_pose":
                valid,settle_report,faces,initial=seed_placement(r,requested)
                write(base/"seed_placement.json",dict(geometry_prior_only=True,faces=faces,release_pose_local=cpu(torch.cat((initial[:,:3]-o,initial[:,3:]),1))))
            elif kind=="random_pose_reset":
                parent_snap=snapshot()
                for i,rec in enumerate(selected):
                    if rec is None:continue
                    pose=t(rec["pose_local"]);pose[:3]+=o[i]
                    parent_snap["pose"][i]=pose
                    parent_snap["joints"][i]=t(rec["joint_pos"])
                valid,shift,rot,settle_report=random_perturb(parent_snap,parent_ids,base,rng)
            else:
                valid,settle_report=drop(rng,r,requested)
            if a.seed_guided_pilot:
                write(base/"sampling.json",dict(planned=planned,actual=kind,requested=cpu(requested),accepted=cpu(valid),env_ids=envs,object_ids=[x["object_id"] for x in rows],parent_ids=parent_ids))
            print("RAL_DISCOVERY_MASK",dict(round=r,requested=int(requested.sum()),settled=int(valid.sum()),easy_skipped=n-int(requested.sum()),source=kind),flush=True)
            random_states,snap=evaluate(base,valid,kind,parent_ids,a.seed+r*1000,settle_report)
            recorded=[i for i in case.writers]
            case.close(random_states)
            states=list(random_states)
            if kind=="random_pose_reset":
                child_by={s["env"]:s for s in states}
                for i,parent in enumerate(parent_ids):
                    if parent is None:continue
                    child=child_by.get(envs[i])
                    transitions.append(dict(parent_state_id=parent,child_state_id=child["state_id"] if child else None,
                        object_id=rows[i]["object_id"],env=envs[i],accepted=bool(valid[i]),shift_m=float(shift[i]),rotation_rad=float(rot[i]),
                        child_label=child["label"] if child else None,kind="random_pose_reset",physical_transition=False,
                        trace=str((base/"random_pose_reset.json").relative_to(a.out)),trace_env_index=i))'''
    b = replace_once(b, old, new, 'sampling loop')
    b = replace_once(b, 'random_requested=int(requested.sum()),wall_seconds=time.time()-start,stable_random=int(valid.sum())))',
        'random_requested=int(requested.sum()) if kind=="random_drop" else 0,wall_seconds=time.time()-start,stable_random=int(valid.sum()) if kind=="random_drop" else 0,seed_requested=int(requested.sum()) if kind=="seed_pose" else 0,perturb_requested=int(requested.sum()) if kind=="random_pose_reset" else 0,sampling_source=kind))', 'round accounting')
    for path, content in ((collect, c), (bank, b)):
        ast.parse(content, filename=str(path))
    collect.write_text(c)
    bank.write_text(b)
    print('Seed-guided pilot overlay applied; Python syntax validated.')


if __name__ == '__main__':
    main()
