#!/usr/bin/env python3
"""Summarize committed pilot rounds, including skipped/unstable placements."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    a = p.parse_args()
    root = a.dataset
    sources = defaultdict(Counter)
    objects = defaultdict(Counter)
    pairs = defaultdict(Counter)
    trials = Counter()
    per_source_trials = defaultdict(Counter)
    rounds = sorted((root / 'rounds').glob('round_*.json'))
    details = []
    camera = defaultdict(Counter)
    camera_ranges = defaultdict(lambda: defaultdict(list))
    eligible_wrist = 0
    for file in rounds:
        rr = read(file)
        r = rr['round']
        candidates = list((root / 'batches').glob(f'r{r:07d}_*/sampling.json'))
        if len(candidates) != 1:
            raise RuntimeError(f'Expected one sampling record for committed round {r}: {candidates}')
        sample = read(candidates[0])
        kind = sample['actual']
        observation = candidates[0].with_name('observation.json')
        if observation.exists():
            obs = read(observation)
            eligible_wrist += obs.get('eligible', 0)
            for view in obs.get('views', []):
                name = view['camera']
                cam = camera[name]
                cam['observed'] += 1
                cam['points_ge_128'] += int(view['points'] >= 128)
                alignment = view.get('alignment')
                cam['alignment_ge_95pct'] += int(alignment is not None and alignment >= .95)
                if 'pose_sync_ok' in view:
                    cam['pose_checked'] += 1
                    cam['pose_sync_pass'] += int(view['pose_sync_ok'])
                for key in ('points', 'alignment', 'pose_error_m', 'pose_error_rad'):
                    val = view.get(key)
                    if isinstance(val, (float, int)) and math.isfinite(val):
                        camera_ranges[name][key].append(val)
        states = {s['env']: s for s in rr['states']}
        for env, oid, requested, accepted in zip(sample['env_ids'], sample['object_ids'], sample['requested'], sample['accepted']):
            groups = (sources[kind], objects[oid], pairs[(oid,kind)])
            state = states.get(env)
            if bool(accepted) != (state is not None):
                raise RuntimeError(f'Sample/state mismatch round={r} env={env}')
            for group in groups:
                group['slots'] += 1
                group['requested'] += int(requested)
                group['accepted'] += int(accepted)
                group['not_requested'] += int(not requested)
                group['not_accepted'] += int(requested and not accepted)
                if state:
                    group[state['label']] += 1
                    group['unknown'] += int(state['label'] not in ('POSITIVE','HARD_BOUNDED'))
            if state:
                for trial in state.get('trials',[]):
                    status = trial['status']
                    trials[status] += 1
                    per_source_trials[kind][status] += 1
        details.append({'round':r,'planned':sample['planned'],'actual':kind,'requested':sum(sample['requested']), 'accepted':sum(sample['accepted'])})
    def stats(c):
        c = dict(c)
        pos, hard, unk = (c.get(k,0) for k in ('POSITIVE','HARD_BOUNDED','unknown'))
        c.update(positive=pos,hard=hard,unknown=unk)
        c['positive_per_requested'] = pos/c['requested'] if c.get('requested') else None
        c['positive_per_verified_label'] = pos/(pos+hard) if pos+hard else None
        c['label_yield_per_requested'] = (pos+hard)/c['requested'] if c.get('requested') else None
        return c
    camera_summary = {}
    for name, counts in camera.items():
        camera_summary[name] = dict(counts)
        for key, values in camera_ranges[name].items():
            camera_summary[name][key+'_range'] = [min(values), max(values)]
    out = dict(protocol='ral_seed_pilot_report_v2',dataset=str(root),formal_ready=False,planned_rounds=9,committed_rounds=len(rounds),
               camera_summary=camera_summary,eligible_wrist_inputs=eligible_wrist,
               camera_gate=read(root/'camera_gate.json') if (root/'camera_gate.json').exists() else None,
               wrist_mount=read(root/'wrist_mount.json') if (root/'wrist_mount.json').exists() else None,
               fatal=read(root/'fatal.json') if (root/'fatal.json').exists() else None,
               by_source={k:stats(v) for k,v in sources.items()},by_object={k:stats(v) for k,v in objects.items()},
               by_object_source={f'{oid}/{kind}':stats(v) for (oid,kind),v in pairs.items()},trial_status=dict(trials),
               trial_status_by_source={k:dict(v) for k,v in per_source_trials.items()},rounds=details,
               notes=['not_accepted includes instability or unchanged perturbation; not a negative label',
                      'random_pose_reset is not an executed nonprehensile action',
                      'No PPO; sampling groups are diagnostic, not a matched causal comparison.'])
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
