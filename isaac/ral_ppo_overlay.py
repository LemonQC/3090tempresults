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
        'AppLauncher.add_app_launcher_args(p)',"live PPO CLI")
    c=replace_once(c,'a.out.mkdir(parents=True,exist_ok=True)',
        'a.out.mkdir(parents=True,exist_ok=True)\n'
        'if a.ral_recovery_bank is not None and (not a.ral_visual_v3 or a.num_envs!=8 or not a.ral_recovery_bank.is_file() or not 1<=a.ral_ppo_updates<=1000 or not 10<=a.ral_ppo_horizon<=300):\n'
        '    raise ValueError("Live PPO requires eight-world V3 scene, qualified D bank, 1..1000 updates, 10..300 horizon")',
        "PPO bounded integration guard")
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
