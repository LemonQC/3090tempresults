"""Atomic scalar reporting for the new vectorized visual PPO learner.

This is a logging contract, not a learner. Call only after a real rollout
and optimizer update, using measured statistics. No synthetic metrics or
graspability estimates may be reported as physical success.
"""
import json
import math
import os
from pathlib import Path
import time
import uuid

PROTOCOL="ral_visual_ppo_progress_v1"


def _write(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def progress(run, *, phase, completed_updates, planned_updates, environment_steps):
    """Publish a heartbeat during rollout, optimization, evaluation or idle."""
    if phase not in ("initializing","rollout","optimization","evaluation","complete","failed"):
        raise ValueError("Unknown PPO phase")
    if not all(isinstance(x,int) and not isinstance(x,bool) for x in (completed_updates,planned_updates,environment_steps)):
        raise ValueError("Integer progress counters required")
    if not 0<=completed_updates<=planned_updates or planned_updates<1 or environment_steps<0:
        raise ValueError("Invalid PPO counters")
    _write(Path(run)/"training_progress.json",dict(protocol=PROTOCOL,phase=phase,
           completed_updates=completed_updates,planned_updates=planned_updates,
           environment_steps=environment_steps,unix_s=time.time()))


def record_update(run, *, update, planned_updates, environment_steps, environment_steps_s,
                  mean_episode_return, mean_episode_length_steps, policy_loss, value_loss, entropy,
                  physical_successes=None, physical_tasks=None,
                  recovery_successes=None, recovery_tasks=None):
    """One actual PPO update; missing physical evaluation remains null.

    Mean episodic return/length may be null if no episode terminated during
    this rollout. Physical counts must be actual matched grasp evaluations.
    They are not the proportion of predictions over a probability threshold.
    """
    def number(name,x,minimum=None,optional=False):
        if optional and x is None:return None
        if isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x):
            raise ValueError("Nonfinite or absent PPO metric: "+name)
        if minimum is not None and x<minimum:raise ValueError("Invalid PPO metric: "+name)
        return float(x)
    if not all(isinstance(x,int) and not isinstance(x,bool) for x in (update,planned_updates,environment_steps)):
        raise ValueError("Integer PPO counters required")
    if not 1<=update<=planned_updates or environment_steps<1:
        raise ValueError("Invalid update index")
    def counts(a,b):
        if a is None and b is None:return None,None
        if not isinstance(a,int) or not isinstance(b,int) or isinstance(a,bool) or isinstance(b,bool) or not 0<=a<=b or b<1:
            raise ValueError("Physical success requires measured numerator/denominator")
        return a,b
    ps,pt=counts(physical_successes,physical_tasks)
    rs,rt=counts(recovery_successes,recovery_tasks)
    row=dict(protocol=PROTOCOL,update=update,planned_updates=planned_updates,
        environment_steps=environment_steps,unix_s=time.time(),
        environment_steps_s=number("steps/s",environment_steps_s,0),
        mean_episode_return=number("return",mean_episode_return,optional=True),
        mean_episode_length_steps=number("episode length",mean_episode_length_steps,0,True),
        policy_loss=number("policy loss",policy_loss),
        value_loss=number("value loss",value_loss,0),entropy=number("entropy",entropy),
        physical_successes=ps,physical_tasks=pt,recovery_successes=rs,recovery_tasks=rt)
    run=Path(run)
    target=run/"updates"/f"update_{update:08d}.json"
    if target.exists():raise FileExistsError("Committed PPO update may not be overwritten")
    if update>1:
        previous=target.with_name(f"update_{update-1:08d}.json")
        if not previous.is_file():raise ValueError("Missing previous committed PPO update")
        old=json.loads(previous.read_text())
        if environment_steps<=old["environment_steps"]:raise ValueError("Environment steps must increase")
    _write(target,row)
    progress(run,phase="complete" if update==planned_updates else "rollout",
             completed_updates=update,planned_updates=planned_updates,environment_steps=environment_steps)
    return row
