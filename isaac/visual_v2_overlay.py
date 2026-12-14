#!/usr/bin/env python3
"""Opt-in v2 diagnostic; apply after both pinned visual overlays."""
import argparse
import ast
from pathlib import Path
from seed_pilot_overlay import replace_once


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scripts",type=Path)
    a=p.parse_args()
    collect=a.scripts/"ral_isaac_state_collect.py"
    bank=a.scripts/"ral_isaac_state_bank.py"
    c,b=collect.read_text(),bank.read_text()
    c=replace_once(c,"p.add_argument(\"--ral-dls-v4\", action=\"store_true\", help=\"Experimental strict native-contact Cartesian SR5 executor\")","p.add_argument(\"--ral-dls-v4\", action=\"store_true\", help=\"Experimental strict native-contact Cartesian SR5 executor\")\np.add_argument(\"--ral-visual-v2\", action=\"store_true\", help=\"Bounded visual waypoint pregrasp and scale diagnostic\")","v2 mode")
    c=replace_once(c,"and a.num_envs<=8 and a.rounds<=240 and a.reverse_per_positive==0","and a.num_envs<=(16 if a.ral_visual_v2 and a.ral_dls_v4 and a.seed_guided_pilot else 8) and a.rounds<=240 and a.reverse_per_positive==0","bounded 16-world opt-in")
    c=replace_once(c,"    if a.ral_dls_v4 and not a.seed_guided_pilot:","    if a.ral_visual_v2 and (not a.ral_dls_v4 or not a.seed_guided_pilot or a.num_envs not in (8,16) or a.rounds!=5):\n        raise ValueError(\"Visual v2 is restricted to the fresh 8/16-world five-round offline DLS pilot\")\n    if a.ral_dls_v4 and not a.seed_guided_pilot:","v2 guard")
    b=replace_once(b,"        write(a.out/\"live_progress.json\",data)\n        print(\"RAL_LIVE\",json.dumps(data),flush=True)","        if a.ral_visual_v2 and kw.get(\"substage\")==\"motion_progress\" and kw.get(\"control_step\",0)%24:\n            return\n        write(a.out/\"live_progress.json\",data)\n        print(\"RAL_LIVE\",json.dumps(data),flush=True)\n        if a.ral_visual_v2 and kw.get(\"substage\") not in (\"motion_progress\",\"waypoint_motion\"):\n            with (a.out/\"perf_events.jsonl\").open(\"a\") as event_file:\n                event_file.write(json.dumps(data)+\"\\n\")","compact performance events")
    b=replace_once(b,"        case.mark(name+\" | Cartesian DLS\")\n        progress(name,controller=\"cartesian_dls_v4\",active=int(active.sum()))\n        return move_pose","        if a.ral_visual_v2 and name==\"pregrasp\":\n            from ral_pregrasp_waypoints import move_pregrasp\n            case.mark(name+\" | checked IK waypoint tracking\")\n            progress(name,controller=\"branch_continuous_ik_waypoints_v1\",active=int(active.sum()))\n            return move_pregrasp(goal_p=gp,goal_q=gq,active=active,\n                read_pose=read_pose,read_joints=lambda:robot.data.joint_pos[:,ctl.arm_ids],\n                limits=lim,advance=advance,physics_dt=dt,clearance=clearance,unsafe=guard.faults,\n                kin=joint_ik,origins=o,\n                progress=lambda substage,**kw:progress(name,controller=\"branch_continuous_ik_waypoints_v1\",substage=substage,**kw))\n        case.mark(name+\" | Cartesian DLS\")\n        progress(name,controller=\"cartesian_dls_v4\",active=int(active.sum()))\n        return move_pose","pregrasp follows solved waypoints")
    b=replace_once(b,"                if any(rec is not None for rec in selected):\n                    kind=\"random_pose_reset\"\n                    requested=torch.tensor([rec is not None for rec in selected],dtype=torch.bool,device=device)","                if a.ral_visual_v2 and not all(rec is not None for rec in selected):\n                    # Do not idle all objects without a verified parent or\n                    # force a difficult pose; retain an unbiased full batch.\n                    selected=[None]*n\n                if any(rec is not None for rec in selected):\n                    kind=\"random_pose_reset\"\n                    requested=torch.tensor([rec is not None for rec in selected],dtype=torch.bool,device=device)","avoid partially idle parent reset")
    b=replace_once(b,"            for i in torch.where(want)[0].cpu().tolist():\n                status=","            contact_details=guard.fault_details() if a.ral_visual_v2 else {}\n            for i in torch.where(want)[0].cpu().tolist():\n                status=","contact pair report")
    b=replace_once(b,"                trials[i].append(rec)\n                if status!=\"RESET_MISMATCH\":stats[\"candidate_attempts\"]+=1","                if a.ral_visual_v2:\n                    rec[\"unsafe_contact_pairs\"]=contact_details.get(str(envs[i]),[])\n                    rec[\"pregrasp_path_admitted\"]=bool(stages[0][\"precheck_pass\"][i])\n                    rec[\"pregrasp_controller\"]=stages[0][\"controller\"]\n                    if stages[0].get(\"diagnostic\"):\n                        rec[\"pregrasp_diagnostics\"]={k:stages[0][k][i] for k in (\"selected_route\",\"direct_admitted\",\"direct_failure\",\"high_failure\",\"planned_duration_s\",\"final_position_error_m\",\"final_rotation_error_rad\",\"peak_joint_reference_error_rad\")}\n                trials[i].append(rec)\n                if status!=\"RESET_MISMATCH\":stats[\"candidate_attempts\"]+=1","trial admission provenance")
    b=replace_once(b,"    if a.seed_guided_pilot:\n        config[\"sampling_pilot\"]=","    if a.ral_visual_v2:\n        config.update(executor_protocol=\"ik_waypoint_pregrasp_dls_v2\",grasp_controller_revision=\"ik_waypoint_pregrasp_dls_v2\",\n                      pregrasp_joint_speed_rad_s=.9,pregrasp_waypoint_joint_jump_rad=.85,\n                      parent_reset_policy=\"full_batch_or_global_random\",performance_events=\"perf_events.jsonl\")\n    if a.seed_guided_pilot:\n        config[\"sampling_pilot\"]=","v2 provenance")
    b=replace_once(b,"grasp_controller=\"cartesian_dls_v4\" if a.ral_dls_v4 else a.grasp_controller,","grasp_controller=\"ik_waypoint_pregrasp_dls_v2\" if a.ral_visual_v2 else \"cartesian_dls_v4\" if a.ral_dls_v4 else a.grasp_controller,","state provenance")
    helper=Path(__file__).with_name("ral_pregrasp_waypoints.py").read_text()
    for path,source in ((collect,c),(bank,b),(a.scripts/"ral_pregrasp_waypoints.py",helper)):
        ast.parse(source,filename=str(path))
        path.write_text(source)
    print("Visual v2 overlay applied; Python syntax validated.")


if __name__=="__main__":
    main()
