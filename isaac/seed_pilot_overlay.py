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
        '    if a.seed_guided_pilot:\n        config["sampling_pilot"]="seed3_then_alternate_random_and_positive_pose_reset_v3_native_nms"\n    cf=a.out/"collection_config.json"', 'configuration')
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
    c = replace_once(c, "(\"wrist\",wrist+\"/WristCamera\",(0.,0.,0.),(0.,1.,0.,0.),\"opengl\")", "(\"wrist\",(env if a.seed_guided_pilot else wrist)+\"/WristCamera\",(0.,0.,0.),(0.,1.,0.,0.),\"opengl\")", "detach wrist render camera")
    b = replace_once(b, "    def observe(folder,valid,snap):", "    # Isaac 5.0/Fabric can return the imported optical link bind pose from\n    # Camera.data even when the rendered image follows the moving articulation.\n    # Resolve the true ROS optical frame from the live PhysX link pose.\n    # A fixed-joint URDF chain is used only if the optical link is not a body.\n    wrist_mount=None\n    if a.seed_guided_pilot:\n        import xml.etree.ElementTree as ET\n        from isaaclab.utils.math import convert_camera_frame_orientation_convention\n        from ral_isaac_sr5_control import quat_mul\n        link=\"ral_optical\"\n        transform=np.eye(4,dtype=np.float64)\n        joints_by_child={}\n        for joint in ET.parse(a.robot_urdf).getroot().findall(\"joint\"):\n            child=joint.find(\"child\")\n            if child is not None:\n                joints_by_child[child.get(\"link\")]=joint\n        visited=set()\n        while link not in robot.body_names:\n            if link in visited or link not in joints_by_child:\n                raise RuntimeError(\"Cannot resolve optical frame in verified URDF\")\n            visited.add(link)\n            joint=joints_by_child[link]\n            if joint.get(\"type\")!=\"fixed\":\n                raise RuntimeError(\"Optical frame is not rigidly mounted to a live link\")\n            origin=joint.find(\"origin\")\n            xyz=[float(x) for x in (origin.get(\"xyz\",\"0 0 0\") if origin is not None else \"0 0 0\").split()]\n            roll,pitch,yaw=[float(x) for x in (origin.get(\"rpy\",\"0 0 0\") if origin is not None else \"0 0 0\").split()]\n            cr,sr=math.cos(roll),math.sin(roll)\n            cp,sp=math.cos(pitch),math.sin(pitch)\n            cy,sy=math.cos(yaw),math.sin(yaw)\n            rot=np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],\n                          [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],\n                          [-sp,cp*sr,cp*cr]])\n            local=np.eye(4)\n            local[:3,:3]=rot\n            local[:3,3]=xyz\n            transform=local@transform\n            link=joint.find(\"parent\").get(\"link\")\n        body_id=robot.body_names.index(link)\n        offset=t(transform[:3,3]).expand(n,-1)\n        offset_q=quat_from_matrix(t(transform[:3,:3])).expand(n,-1)\n        wrist_mount=(body_id,offset,offset_q)\n        write(a.out/\"wrist_mount.json\",dict(protocol=\"physx_optical_sync_v2\",optical_link=\"ral_optical\",live_link=link,\n              live_link_index=body_id,link_to_optical=transform.tolist(),render_camera=\"detached_world_pose\",\n              pose_position_tolerance_m=.002,pose_rotation_tolerance_rad=.01))\n\n    def publish_wrist_poses(valid):\n        body_id,offset,offset_q=wrist_mount\n        # Link frame (not center of mass), matching calibrated SR5 kinematics.\n        body=robot.data.body_link_pose_w[:,body_id] if hasattr(robot.data,\"body_link_pose_w\") else robot.data.body_state_w[:,body_id,:7]\n        pos=body[:,:3]+quat_apply(body[:,3:7],offset)\n        ros_q=quat_mul(body[:,3:7],offset_q)\n        if not bool(torch.isfinite(pos).all() and torch.isfinite(ros_q).all()):\n            raise RuntimeError(\"Nonfinite live wrist optical pose\")\n        gl_q=convert_camera_frame_orientation_convention(ros_q,origin=\"ros\",target=\"opengl\")\n        for i,e in enumerate(envs):\n            if bool(valid[i]):\n                view=cameras[e,\"wrist\"]._view\n                # Same publication mechanism as the old 3090 PhysicalSR5.\n                view.set_world_poses(pos[i:i+1],gl_q[i:i+1],usd=True)\n                view.set_world_poses(pos[i:i+1],gl_q[i:i+1],usd=False)\n        return pos,ros_q\n\n    def observe(folder,valid,snap):", "live wrist pose provider")
    b = replace_once(b, "        for _ in range(4):sim.render()", "        expected_wrist=publish_wrist_poses(valid) if wrist_mount is not None else None\n        for _ in range(4):sim.render()", "publish before rendering")
    b = replace_once(b, "                R=matrix_from_quat(d.quat_w_ros[0]).cpu().numpy()", "                R=matrix_from_quat(d.quat_w_ros[0]).cpu().numpy()\n                pose_audit={}\n                pose_ok=True\n                if name==\"wrist\" and expected_wrist is not None:\n                    ep,eq=expected_wrist\n                    pe=float((d.pos_w[0]-ep[i]).norm())\n                    ae=float(orientation_error(eq[i:i+1],d.quat_w_ros[0:1]).norm())\n                    pose_ok=math.isfinite(pe) and math.isfinite(ae) and pe<=.002 and ae<=.01\n                    pose_audit=dict(pose_sync_ok=pose_ok,pose_error_m=pe,pose_error_rad=ae,\n                        expected_position_local=cpu(ep[i]-o[i]),expected_rotation_ros=cpu(matrix_from_quat(eq[i])),\n                        camera_pose_source=\"published_live_physx_link_readback\")", "verify readback")
    b = replace_once(b, "if name==\"wrist\" and len(pc) and alignment>=.95:", "if name==\"wrist\" and pose_ok and len(pc) and alignment>=.95:", "preserve alignment gate")
    b = replace_once(b, "rotation_ros=R.tolist())\n                obs.append", "rotation_ros=R.tolist(),**pose_audit)\n                obs.append", "record diagnostics")
    b = replace_once(b, "            if a.first_positive and any(b[\"label\"]==\"POSITIVE\" for b in states):", "            if a.seed_guided_pilot:\n                # Abort after two observed batches with no eligible wrist\n                # input; do not spend the remaining budget on broken cameras.\n                observed_rounds=[]\n                for ff in sorted(done_dir.glob(\"round_*.json\"),reverse=True):\n                    rr=read(ff)\n                    ss=rr[\"states\"]\n                    if ss:\n                        observed_rounds.append(ss)\n                    if len(observed_rounds)>=2:break\n                if len(observed_rounds)==2 and all(all(s[\"label\"]==\"UNKNOWN_OBSERVATION\" for s in ss) for ss in observed_rounds):\n                    report=aggregate();report[\"status\"]=\"CAMERA_GATE_FAILED\"\n                    write(a.out/\"summary.json\",report)\n                    write(a.out/\"camera_gate.json\",dict(status=\"FAILED\",reason=\"Two observed batches with zero eligible wrist inputs\",round=r))\n                    return 2\n            if a.first_positive and any(b[\"label\"]==\"POSITIVE\" for b in states):", "fail fast after committed rounds")
    worker = a.scripts / 'ral_isaac_graspnet_worker.py'
    w = replace_once(worker.read_text(), "        from graspnet import GraspNet,pred_decode", "        # Explicit extra dependency roots, after the existing CUDA runtime.\n        # The collector intentionally clears PYTHONPATH for its worker.\n        import os\n        for extra in os.environ.get(\"RAL_GRASPNET_EXTRA_PATHS\",\"\").split(os.pathsep):\n            if extra and Path(extra).is_dir():\n                sys.path.append(str(Path(extra).resolve()))\n        from graspnet import GraspNet,pred_decode", 'isolated GraspNet dependency roots')
    w = replace_once(w, "        from graspnetAPI import GraspGroup", "        from ral_grasp_group import GraspGroup", 'use minimal native-NMS adapter')
    w = replace_once(w, 'postprocess="width_filter_nms_collision_sort")',
        'postprocess="width_filter_nms_collision_sort",grasp_group_backend="ral_adapter_official_grasp_nms_1.0.2")', 'postprocessing provenance')
    adapter = a.scripts / 'ral_grasp_group.py'
    adapter_source = Path(__file__).with_name('ral_grasp_group.py').read_text()
    for path, content in ((collect, c), (bank, b), (worker, w), (adapter, adapter_source)):
        ast.parse(content, filename=str(path))
    collect.write_text(c)
    bank.write_text(b)
    worker.write_text(w)
    adapter.write_text(adapter_source)
    print('Seed-guided pilot overlay applied; Python syntax validated.')


if __name__ == '__main__':
    main()
