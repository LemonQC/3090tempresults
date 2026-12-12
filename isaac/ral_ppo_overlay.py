"""Connect the new live PPO learner to the pinned isolated V3 scene.

Apply after all existing V3 and camera-calibration overlays. No edits to
the source repository or to the old privileged-state recovery learner.
"""
import ast
import sys
from pathlib import Path
from seed_pilot_overlay import replace_once

def apply(folder):
    cp=folder/"ral_isaac_state_collect.py"
    bp=folder/"ral_isaac_state_bank.py"
    c=cp.read_text();b=bp.read_text()
    c=replace_once(c,'AppLauncher.add_app_launcher_args(p)',
        'p.add_argument("--ral-recovery-bank",type=Path)\n'
        'p.add_argument("--ral-ppo-updates",type=int,default=10)\n'
        'p.add_argument("--ral-ppo-horizon",type=int,default=120)\n'
        'p.add_argument("--ral-ppo-verify-worlds",type=int,default=16)\n'
        'AppLauncher.add_app_launcher_args(p)',"live PPO CLI")
    c=replace_once(c,'a.out.mkdir(parents=True,exist_ok=True)',
        'a.out.mkdir(parents=True,exist_ok=True)\n'
        'if a.ral_recovery_bank is not None and (not a.ral_visual_v3 or a.num_envs not in (8,16,64,128,256,512) or not 1<=a.ral_ppo_verify_worlds<=min(32,a.num_envs) or a.case_envs!=0 or not a.ral_recovery_bank.is_file() or not 1<=a.ral_ppo_updates<=1000 or not 10<=a.ral_ppo_horizon<=300):\n'
        '    raise ValueError("Live PPO requires a bounded V3 scene, qualified D bank, 1..1000 updates, 10..300 horizon")',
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
    ast.parse(c);ast.parse(b)
    cp.write_text(c);bp.write_text(b)

if __name__=="__main__":apply(Path(sys.argv[1]))
