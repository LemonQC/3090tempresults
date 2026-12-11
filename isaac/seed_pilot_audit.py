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
    config=read(root/'collection_config.json') if (root/'collection_config.json').exists() else {}
    qualification=read(root/'visual_integration_qualification.json') if (root/'visual_integration_qualification.json').exists() else None
    overall=Counter()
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
    committed_batches=set()
    for file in rounds:
        rr = read(file)
        r = rr['round']
        candidates = list((root / 'batches').glob(f'r{r:07d}_*/sampling.json'))
        if len(candidates) != 1:
            raise RuntimeError(f'Expected one sampling record for committed round {r}: {candidates}')
        sample = read(candidates[0])
        committed_batches.add(candidates[0].parent)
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
            groups = (overall, sources[kind], objects[oid], pairs[(oid,kind)])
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
                    attempted=state.get('trials',[])
                    group['has_eligible_candidate']+=int(state.get('eligible_count',0)>0)
                    group['candidate_attempted']+=int(bool(attempted))
                    group['candidate_attempts']+=len(attempted)
                    # Rank is position in the filtered execution order, never
                    # the raw network row number. Stop at the first success.
                    successful=[int(t.get('execution_rank',i+1))
                                for i,t in enumerate(attempted)
                                if t.get('physical_success')]
                    first=min(successful,default=None)
                    if state['label']=='POSITIVE' and first is None:
                        raise RuntimeError(f'Positive without a successful executed candidate: {state["state_id"]}')
                    if first is not None and state['label']!='POSITIVE':
                        raise RuntimeError(f'Success evidence conflicts with label: {state["state_id"]}')
                    for k in (1,5,10):
                        group[f'success_at_{k}']+=int(first is not None and first<=k)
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
        # Report both full scheduled-task and conditional stable-state
        # denominators. Unknown is NOT silently labeled negative.
        for k in (1,5,10):
            wins=c.get(f'success_at_{k}',0)
            c[f'success_at_{k}']=wins
            c[f'success_at_{k}_per_requested']=wins/c['requested'] if c.get('requested') else None
            c[f'success_at_{k}_per_stable']=wins/c['accepted'] if c.get('accepted') else None
        c['sampling_status']=('POSITIVE_AND_BOUNDED_HARD_OBSERVED' if pos and hard else
                             'NO_HARD_OBSERVED_IN_BOUNDED_PILOT' if pos else
                             'BOUNDED_HARD_WITHOUT_POSITIVE' if hard else 'UNRESOLVED')
        return c
    camera_summary = {}
    for name, counts in camera.items():
        camera_summary[name] = dict(counts)
        for key, values in camera_ranges[name].items():
            camera_summary[name][key+'_range'] = [min(values), max(values)]
    incomplete=[]
    for folder in sorted((root/'batches').glob('r*')):
        if not folder.is_dir() or folder in committed_batches:
            continue
        entry={'batch':folder.name,'committed':False}
        for name in ('sampling','support_gate','observation','settling'):
            path=folder/(name+'.json')
            if path.exists():
                try:entry[name]=read(path)
                except (OSError,ValueError):entry[name+'_unreadable']=True
        entry['completed_trial_files']=len(list(folder.glob('trial_*.json')))
        incomplete.append(entry)
    out = dict(protocol='ral_seed_pilot_report_v3',dataset=str(root),formal_ready=False,
               planned_rounds=config.get('planned_rounds',(qualification or {}).get('planned_rounds',9)),
               committed_rounds=len(rounds),configuration=config,visual_integration_qualification=qualification,
               overall=stats(overall),incomplete_batches=incomplete,
               native_contact_bindings=read(root/'native_contact_bindings.json') if (root/'native_contact_bindings.json').exists() else None,
               support_gate=read(root/'support_gate.json') if (root/'support_gate.json').exists() else None,
               live_progress=read(root/'live_progress.json') if (root/'live_progress.json').exists() else None,
               camera_summary=camera_summary,eligible_wrist_inputs=eligible_wrist,
               camera_gate=read(root/'camera_gate.json') if (root/'camera_gate.json').exists() else None,
               wrist_mount=read(root/'wrist_mount.json') if (root/'wrist_mount.json').exists() else None,
               fatal=read(root/'fatal.json') if (root/'fatal.json').exists() else None,
               by_source={k:stats(v) for k,v in sources.items()},by_object={k:stats(v) for k,v in objects.items()},
               by_object_source={f'{oid}/{kind}':stats(v) for (oid,kind),v in pairs.items()},trial_status=dict(trials),
               trial_status_by_source={k:dict(v) for k,v in per_source_trials.items()},rounds=details,
               notes=['not_accepted includes instability or unchanged perturbation; not a negative label',
                      'random_pose_reset is not an executed nonprehensile action',
                      'No PPO; sampling groups are diagnostic, not a matched causal comparison.',
                      'Success@K counts the first verified physical success in filtered execution order.',
                      'No-hard-observed is a bounded observation, not a universal claim or a per-object D requirement.',
                      'Uncommitted batches are diagnostic only; they never contribute to state counts.'])
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
