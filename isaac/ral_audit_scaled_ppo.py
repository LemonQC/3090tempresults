#!/usr/bin/env python3
"""Compact complete-run audit, no simulation or model execution."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
from statistics import mean

def read(path):return json.loads(path.read_text())

def audit(root):
    progress=read(root/"training_progress.json")
    plan=read(root/"ppo_config.json")
    mapping=read(root/"dataset/world_mapping.json")
    envs=mapping["env_ids"];objects=mapping["objects"]
    n=plan["worlds"]
    assert len(envs)==len(objects)==n and len(set(envs))==n
    index={e:i for i,e in enumerate(envs)}
    totals=Counter();by_object=defaultdict(Counter);by_block=defaultdict(Counter)
    labels=Counter();trials=Counter();success_lineages=Counter()
    wins=[];updates=[]
    prev_steps=0;prev_time=None;last_recovery=None
    for k in range(1,int(progress["completed_updates"])+1):
        ep=root/"dataset/ppo_episodes"/f"update_{k:05d}"
        u=read(root/"updates"/f"update_{k:08d}.json")
        e=read(ep/"ppo_outcome.json");s=read(ep/"states.json")["states"]
        opt=read(ep/"optimizer_evidence.json")
        delta=u["environment_steps"]-prev_steps
        if delta!=opt["actual_transitions"] or delta!=sum(e["manipulation_steps"]):
            raise ValueError("Transition accounting mismatch at update "+str(k))
        if not math.isfinite(opt["parameter_l2_change"]) or opt["parameter_l2_change"]<=0:
            raise ValueError("Missing measured parameter update")
        schedule=e.get("scheduled_verification",[True]*n)
        fields=dict(replayed=e["replay_accepted"],precontact=e.get("precontact_accepted",e["replay_accepted"]),
                    contact=e.get("contact_observed",[False]*n),motion=e.get("policy_motion_effect",[False]*n),
                    verified_task=schedule,safe_endpoint=e["safe_endpoint"],physical_A=e["verified_success"],
                    recovered=e.get("recovered",[False]*n))
        if any(len(v)!=n for v in fields.values()):raise ValueError("World alignment mismatch")
        block=by_block[(k-1)//10+1]
        for i,oid in enumerate(objects):
            a=by_object[oid]
            counts=Counter(scheduled_worlds=1,active_steps=e["manipulation_steps"][i])
            for key,v in fields.items():counts[key]+=int(bool(v[i]))
            counts["verifier_replayed"]+=int(bool(schedule[i] and fields["replayed"][i]))
            counts["verifier_precontact"]+=int(bool(schedule[i] and fields["precontact"][i]))
            counts["verifier_contact"]+=int(bool(schedule[i] and fields["contact"][i]))
            counts["verifier_motion"]+=int(bool(schedule[i] and fields["motion"][i]))
            a.update(counts);totals.update(counts);block.update(counts)
        if sum(fields["physical_A"])!=u["physical_successes"] or (("recovered" in e) and sum(fields["recovered"])!=u["recovery_successes"]):
            raise ValueError("Physical success ledger mismatch")
        block["continuous"]+=int(e.get("continuous_first_rank_successes",0))
        totals["continuous"]+=int(e.get("continuous_first_rank_successes",0))
        if u["recovery_successes"]:last_recovery=k
        for r in s:
            i=index[r["env"]]
            if r["object_id"]!=objects[i] or not schedule[i] or r["parent_state_id"]!=e["source_ids"][i]:
                raise ValueError("Physical endpoint mismatch")
            labels[r["label"]]+=1;by_object[objects[i]]["label_"+r["label"]]+=1
            for t in r["trials"]:trials[t["status"]]+=1
            if fields["recovered"][i]:
                win=r["success_evidence"]
                success_lineages[r["parent_state_id"]]+=1
                wins.append(dict(update=k,env=r["env"],object_id=r["object_id"],source=r["parent_state_id"],
                    endpoint_translation_m=e["endpoint_translation_m"][i],endpoint_rotation_deg=math.degrees(e["endpoint_rotation_rad"][i]),
                    lift_m=win["min_hold_lift_m"],hold_steps=win["hold_steps"],
                    continuous=bool(win.get("initial_state_reused") and win["execution_rank"]==1)))
        updates.append(dict(update=k,steps=u["environment_steps"],steps_s=u["environment_steps_s"],
                            return_mean=u["mean_episode_return"],physical_A=u["physical_successes"],
                            recovery=u["recovery_successes"],entropy=u["entropy"]))
        prev_steps=u["environment_steps"]
    out=dict(protocol="ral_scaled_ppo_audit_v1",run=root.name,status=progress["phase"],updates=len(updates),
             totals=dict(totals),objects={k:dict(v) for k,v in sorted(by_object.items())},
             blocks={str(k):dict(v) for k,v in sorted(by_block.items())},
             endpoint_labels=dict(labels),trial_statuses=dict(trials),successful_lineages=dict(success_lineages),
             recovery_cases=wins,last_recovery_update=last_recovery,curves=updates,
             scope="Training subset; motion-associated physical success is not causal proof vs matched no-op.")
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();report=audit(a.run.resolve())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:report[k] for k in ("status","updates","totals","objects","endpoint_labels","trial_statuses","last_recovery_update")},indent=2))
