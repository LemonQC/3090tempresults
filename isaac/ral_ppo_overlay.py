"""Connect the new live PPO learner to the pinned isolated V3 scene.

Apply after all existing V3 and camera-calibration overlays. No edits to
the source repository or to the old privileged-state recovery learner.
"""
import ast
import sys
from pathlib import Path
from seed_pilot_overlay import replace_once

def audit_scale_guards(source_text):
    """Exercise the actual generated startup predicates without importing Isaac."""
    from types import SimpleNamespace
    tree=ast.parse(source_text)
    messages=("Live PPO requires a bounded V3 scene", "Scene world count exceeds",
              "Visual v2 is restricted", "Visual v3 requires",
              "DLS v4 is restricted", "Seed-guided pilot requires",
              "GOMP dynamics requires", "Joint IK requires",
              "One reserved native-camera world per PPO asset")
    predicates={}
    joint=None
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="joint_collection_pilot" for x in node.targets):
            joint=node.value
        if not isinstance(node,ast.If):continue
        for stmt in node.body:
            if isinstance(stmt,ast.Raise) and isinstance(stmt.exc,ast.Call) and stmt.exc.args:
                arg=stmt.exc.args[0]
                if isinstance(arg,ast.Constant) and isinstance(arg.value,str):
                    for key in messages:
                        if arg.value.startswith(key):predicates[key]=node.test
    if joint is None or set(predicates)!=set(messages):
        raise RuntimeError("Generated startup scale audit could not locate all guards: "+str(set(messages)-set(predicates)))
    def evaluate(expr,scope):
        return eval(compile(ast.fix_missing_locations(ast.Expression(expr)),"<scale-guard>","eval"),{},scope)
    def check(n,verify=8,ppo=True,asset_count=4):
        a=SimpleNamespace(num_envs=n,ral_ppo_verify_worlds=verify,
            ral_recovery_bank=Path(__file__) if ppo else None,ral_ppo_updates=100,ral_ppo_horizon=120,
            ral_visual_v3=True,ral_visual_v2=True,ral_dls_v4=True,seed_guided_pilot=True,
            case_envs=0,rounds=5,grasp_controller="joint",robot_dynamics="gomp",
            replay_spec=None,candidate_replay=None,regression_file=None,positive_replay=None,
            from_positive=None,first_positive=False,seed_first=False,online=False,resume=False,
            collection_reset=False,reverse_per_positive=0,drop_mode="support",archive_mode="labeled",
            joint_gravity_comp=False,jaw_effort=35.)
        scope=dict(a=a,source=Path("robot.urdf"),ids=list(range(asset_count)))
        scope["joint_collection_pilot"]=evaluate(joint,scope)
        return [key for key in messages if evaluate(predicates[key],scope)]
    for n in (8,16,64,128,256,512):
        if check(n):raise RuntimeError(f"Generated PPO startup guard rejects {n} worlds: {check(n)}")
    for args in ((513,), (512,33), (8,9), (512,8,False), (512,2,True,4)):
        if not check(*args):raise RuntimeError(f"Generated startup guard admitted invalid size: {args}")
    if check(8,ppo=False) or check(16,ppo=False):
        raise RuntimeError("Existing V3 collection scale regressed")
    print("PASS generated PPO/collector startup guards: 8..512 PPO, bounded camera subset, ordinary V3 unchanged",flush=True)

def apply(folder):
    cp=folder/"ral_isaac_state_collect.py"
    bp=folder/"ral_isaac_state_bank.py"
    c=cp.read_text();b=bp.read_text()
    c=replace_once(c,'AppLauncher.add_app_launcher_args(p)',
        'p.add_argument("--ral-recovery-bank",type=Path)\n'
        'p.add_argument("--ral-ppo-updates",type=int,default=10)\n'
        'p.add_argument("--ral-ppo-horizon",type=int,default=120)\n'
        'p.add_argument("--ral-ppo-verify-worlds",type=int,default=16)\n'
        'p.add_argument("--ral-probe-rounds",type=int,default=0)\n'
        'AppLauncher.add_app_launcher_args(p)',"live PPO CLI")
    c=replace_once(c,'a.out.mkdir(parents=True,exist_ok=True)',
        'a.out.mkdir(parents=True,exist_ok=True)\n'
        'if a.ral_recovery_bank is not None and (not a.ral_visual_v3 or a.num_envs not in (8,16,64,128,256,512) or not 1<=a.ral_ppo_verify_worlds<=min(32,a.num_envs) or a.case_envs!=0 or not a.ral_recovery_bank.is_file() or not 1<=a.ral_ppo_updates<=1000 or not 10<=a.ral_ppo_horizon<=300):\n'
        '    raise ValueError("Live PPO requires a bounded V3 scene, qualified D bank, 1..1000 updates, 10..300 horizon")\n'
        'if a.ral_probe_rounds and (a.ral_recovery_bank is None or a.num_envs not in (8,16) or a.ral_ppo_verify_worlds!=a.num_envs or not 1<=a.ral_probe_rounds<=16):\n'
        '    raise ValueError("Paired probe requires 8/16 native-camera worlds and 1..16 rounds")',
        "PPO bounded integration guard")
    # Only this explicit PPO branch permits the expanded scene. Preserve
    # all other V3 collection safeguards and the original native physics.
    c=replace_once(c,'if not 1<=a.num_envs<=32: raise ValueError("Individual-camera collector: use 1..32 environments")',
        'if not 1<=a.num_envs<=(512 if a.ral_recovery_bank is not None else 32): raise ValueError("Scene world count exceeds the selected collector/PPO mode")',
        "explicit PPO exception to global 32-world camera guard")
    c=replace_once(c,'a.num_envs<=(16 if a.ral_visual_v2 and a.ral_dls_v4 and a.seed_guided_pilot else 8)',
        'a.num_envs<=(512 if a.ral_recovery_bank is not None else 16 if a.ral_visual_v2 and a.ral_dls_v4 and a.seed_guided_pilot else 8)',
        "expanded PPO scene guard")
    c=replace_once(c,'a.num_envs not in (8,16) or (not a.ral_visual_v3 and a.rounds!=5)',
        '(a.num_envs not in (8,16) and a.ral_recovery_bank is None) or (not a.ral_visual_v3 and a.rounds!=5)',
        "explicit PPO exception to native collector size")
    c=replace_once(c,'    if len(set(ids))!=len(ids) or len(ids)>a.num_envs:raise ValueError("One or more worlds per distinct object required")',
        '    if len(set(ids))!=len(ids) or len(ids)>a.num_envs:raise ValueError("One or more worlds per distinct object required")\n'
        '    if a.ral_recovery_bank is not None and len(ids)>a.ral_ppo_verify_worlds:raise ValueError("One reserved native-camera world per PPO asset required")',
        "verify camera coverage of all selected assets")
    c=replace_once(c,'        env=f"/World/envs/env_{i:06d}"\n        wrist=env+"/Robot/ral_optical"',
        '        if a.ral_recovery_bank is not None and i>=min(n,a.ral_ppo_verify_worlds):continue\n'
        '        env=f"/World/envs/env_{i:06d}"\n        wrist=env+"/Robot/ral_optical"',
        "native cameras only for reserved verification worlds")
    c=replace_once(c,'        write(a.out/"robot_usd_diagnostics.json",dict(source=str(source),worlds=diagnostics))',
        '        if i==n-1 or len(roots)!=1 or len(bodies)<8 or len(js)<8:\n'
        '            write(a.out/"robot_usd_diagnostics.json",dict(source=str(source),worlds=diagnostics))',
        "avoid quadratic repeated scene inventory writes")
    # Reuse exact V3 executor and its already-created GraspNet daemon. The
    # outer collector's no_grad decorator is overridden only for PPO update.
    b=replace_once(b,'    try:\n        if a.from_positive:return from_positive_collect()',
        '    try:\n'
        '        if a.ral_probe_rounds:\n'
        '            from ral_paired_recovery_probe import run as run_probe\n'
        '            return run_probe(a,sim,robot,obj,ctl,cameras,envs,order,o,rows,dt,guard,\n'
        '                reset,wait_settled,world_pose,local_pose,clearance,bounds,stable,physics,jaw,\n'
        '                grasp_phase,evaluate,snapshot,support_peak,write,stats,progress_context,case)\n'
        '        if a.ral_recovery_bank is not None:\n'
        '            from ral_live_visual_ppo import run as run_visual_ppo\n'
        '            return run_visual_ppo(a,sim,robot,obj,ctl,cameras,envs,order,o,rows,dt,guard,\n'
        '                reset,wait_settled,world_pose,local_pose,clearance,bounds,stable,physics,jaw,\n'
        '                grasp_phase,evaluate,snapshot,support_peak,write,stats,progress_context)\n'
        '        if a.from_positive:return from_positive_collect()',
        "route after native scene and daemon setup")
    # Collect tabletop contact witness also while the native manipulation
    # guard is active, without changing the V3 collection physics.
    b=replace_once(b,'            if guard.active:\n                guard.capture()',
        '            if guard.active:\n                guard.capture()\n'
        '                if a.ral_recovery_bank is not None:\n'
        '                    support_peak.copy_(torch.maximum(support_peak,guard.support_forces()))',
        "live manipulation support witness")
    # Probe recording hooks are inactive in both ordinary V3 and live PPO.
    b=replace_once(b,'    case=CaseVideo(a,sim,cameras,envs,rows,dt)',
        '    case=CaseVideo(a,sim,cameras,envs,rows,dt)\n'
        '    if a.ral_probe_rounds:\n'
        '        from ral_paired_probe_video import ProbeVideo\n'
        '        case=ProbeVideo(a,sim,cameras,envs,rows,dt,robot,ctl,o,contract_hash,stats)',
        "explicit probe video bridge")
    b=replace_once(b,'            case.mark(f"candidate {k+1}: physical execution")',
        '            if a.ral_probe_rounds and k==0:case.bind_endpoint(snap,want,reused)\n'
        '            case.mark(f"candidate {k+1}: physical execution")',
        "bind first uninterrupted grasp")
    b=replace_once(b,'            if a.first_positive and any(w is not None for w in wins):break',
        '            if a.ral_probe_rounds and k==0:case.finish_first(snap,obs,trials,wins,options,source_support,reused)\n'
        '            if a.first_positive and any(w is not None for w in wins):break',
        "publish only verified continuous first-attempt video")
    # Diagnostic-only fixed candidates supplied per world, in current world
    # coordinates. Preserve the historical single-world replay API.
    b=replace_once(b,'''        if regression_candidate is not None:
            if n!=1:raise RuntimeError("Regression must use exactly one world")
            recorded=regression_candidate if isinstance(regression_candidate,list) else [regression_candidate]
            options=[recorded] if bool(valid[0]) else [[]]''',
        '''        if regression_candidate is not None:
            if isinstance(regression_candidate,dict) and "calibration_per_world" in regression_candidate:
                import os
                if not a.ral_probe_rounds or os.environ.get("RAL_RECOVERY_DIAGNOSTIC_MODE")!="calibration":
                    raise RuntimeError("Batched fixed candidates are diagnostic-only")
                recorded=regression_candidate["calibration_per_world"]
                if len(recorded)!=n:raise RuntimeError("Fixed candidate batch mismatch")
                options=[[recorded[i]] if bool(valid[i]) and envs[i] in refs and recorded[i] is not None else [] for i in range(n)]
            else:
                if n!=1:raise RuntimeError("Regression must use exactly one world")
                recorded=regression_candidate if isinstance(regression_candidate,list) else [regression_candidate]
                options=[recorded] if bool(valid[0]) else [[]]''',"isolated batched positive replay")
    ast.parse(c);ast.parse(b)
    audit_scale_guards(c)
    cp.write_text(c);bp.write_text(b)

if __name__=="__main__":apply(Path(sys.argv[1]))
