"""Closed-loop 6-DoF grasp qualification on cloned native GPU SR5 scenes.

Inputs are either a hash-verified historical positive or an explicit physical
calibration fixture with geometry-derived candidate poses. Neither uses an
action trace. Each world independently computes live DLS actions. No cameras,
GraspNet, or dataset labels.
"""
from time import perf_counter, time
import math
import json
import torch
import numpy as np

from srnew.io import atomic_json
from ral_dls_motion import move_pose, interpolate, qmul, qinv, qapply, rot_error, qnorm
from ral_native_guard import NativeGuard


@torch.no_grad()
def run(env, robot, obj, out, source, winner, trial, source_slot, robot_ids,
        object_ids, reset, expected_object, expected_object_q, dt, repeats, min_success_rate=.95, setup_seconds=None,
        fixture=None):
    from isaaclab.utils.math import quat_from_matrix
    from srnew.planner import BASE, ObservablePlanner

    device=env.device
    n=robot.num_instances
    ids=robot_ids.tolist()
    obj_index={int(e):i for i,e in enumerate(object_ids.tolist())}
    order=torch.tensor([obj_index[e] for e in ids],device=device)
    origin=env.scene.env_origins[robot_ids]
    base=torch.as_tensor(BASE,device=device,dtype=torch.float32)
    arm_ids=[robot.joint_names.index(f"joint{i}") for i in range(1,7)]
    jaws=[robot.joint_names.index(f"ral_{side}_jaw") for side in ("left","right")]
    palm=robot.body_names.index("ral_tcp")
    jac_id=palm-1 if robot.is_fixed_base else palm
    if not robot.is_fixed_base or jac_id<0:
        raise RuntimeError("Expected fixed-base SR5 TCP Jacobian")
    lim=robot.data.soft_joint_pos_limits[:,arm_ids]
    allmask=torch.ones(n,dtype=torch.bool,device=device)
    def t(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
    def cpu(x):return x.detach().cpu().tolist()
    def count(x):return int(x.sum())
    def finite_list(x):
        return [float(v) if math.isfinite(float(v)) else None for v in cpu(x)]
    def pose():
        x=robot.data.body_link_pose_w[:,palm] if hasattr(robot.data,"body_link_pose_w") else robot.data.body_state_w[:,palm,:7]
        return x[:,:3],x[:,3:7]
    def joints():return robot.data.joint_pos[:,arm_ids]
    def jac():
        return robot.root_physx_view.get_jacobians()[:,jac_id,:,:][:,:,arm_ids]
    def object_pose():return obj.data.root_pose_w[order]
    if not jac().is_cuda:
        raise RuntimeError("Closed-loop Jacobian is not on CUDA")
    if fixture is None:
        initial_file=source/"episode_initial_states.npz"
        with np.load(initial_file,allow_pickle=False) as saved:
            initial_tcp=t(saved["tcp"][source_slot])
        reference_pos=origin+base+initial_tcp[:3,3]
        reference_q=quat_from_matrix(initial_tcp[:3,:3]).expand(n,-1)
    else:
        reference_pos=fixture["home_pose"][:,:3]
        reference_q=qnorm(fixture["home_pose"][:,3:7])
    def refresh():
        env.sim.forward()
        env.scene.update(dt)
    reset()
    refresh()
    p,q=pose()
    pe=(p-reference_pos).norm(dim=-1)
    ae=rot_error(reference_q,q).norm(dim=-1)
    if float(pe.max())>.003 or float(ae.max())>.025:
        raise RuntimeError(f"Frozen TCP coordinate mismatch: {float(pe.max())} m / {float(ae.max())} rad")
    # Numerically validate the live PhysX TCP Jacobian at the frozen start.
    # State writes are calibration/reset only, never part of a grasp trajectory.
    q0=robot.data.joint_pos.clone()
    p_home,q_home=pose();p_home=p_home.clone();q_home=q_home.clone()
    j0=jac().clone()
    cols=[];eps=.002
    for jid in arm_ids:
        vals=[]
        for sign in (1.,-1.):
            x=q0.clone();x[:,jid]+=sign*eps
            robot.write_joint_state_to_sim(x,torch.zeros_like(x))
            robot.set_joint_position_target(x)
            env.scene.write_data_to_sim()
            refresh()
            p,q=pose();vals.append((p.clone(),q.clone()))
        (pp,qp),(pm,qm)=vals
        cols.append(torch.cat(((pp-pm)/(2*eps),rot_error(qp,qm)/(2*eps)),-1))
    jfd=torch.stack(cols,-1)
    rel=(j0-jfd).norm(dim=(1,2))/jfd.norm(dim=(1,2)).clamp_min(1e-6)
    from ral_sr5_joint_ik import JointIK
    calibration=dict(max_tcp_error_m=float(pe.max()),max_tcp_error_rad=float(ae.max()),
                    max_jacobian_relative_error=float(rel.max()),worlds=n,
                    tcp_reference_kind="frozen_previous_physical_snapshot" if fixture is None else "reset_repeatability_at_calibrated_home")
    atomic_json(out/"kinematics.json",calibration)
    if not bool(torch.isfinite(rel).all() and (rel<.15).all()):
        raise RuntimeError("Live TCP Jacobian failed finite differences")
    kin=JointIK(q0[:,arm_ids],p_home-origin,q_home,jfd,lim)
    fk_checks=[]
    for delta in ([.18,-.22,.31,.17,-.19,.25],[-.27,.34,-.20,-.33,.28,-.41]):
        x=q0.clone()
        x[:,arm_ids]=(x[:,arm_ids]+t(delta)).clamp(min=lim[...,0],max=lim[...,1])
        robot.write_joint_state_to_sim(x,torch.zeros_like(x))
        robot.set_joint_position_target(x)
        env.scene.write_data_to_sim();refresh()
        pp,pq=pose()
        fp,fq,fj=kin.fk(x[:,arm_ids],torch.arange(n,device=device))
        fe=(fp-(pp-origin)).norm(dim=-1)
        re=rot_error(fq,pq).norm(dim=-1)
        je=(fj-jac()).norm(dim=(1,2))/jac().norm(dim=(1,2)).clamp_min(1e-6)
        fk_checks.append(dict(max_position_error_m=float(fe.max()),max_rotation_error_rad=float(re.max()),
                              max_jacobian_relative_error=float(je.max())))
    calibration["fk_checks"]=fk_checks
    reset();refresh()
    # Negative control: reject a target well outside the SR5 reach, without
    # sending any physical command. This is a solver rejection test only.
    p_test,q_test=pose();impossible=p_test-origin+t([2.0,0.,0.])
    _,reachable,_,_,_=kin.solve(impossible,q_test,joints(),allmask)
    calibration["unreachable_rejected"]=n-count(reachable)
    atomic_json(out/"kinematics.json",calibration)
    if any(k["max_position_error_m"]>=.003 or k["max_rotation_error_rad"]>=.02 or k["max_jacobian_relative_error"]>=.10 for k in fk_checks) or bool(reachable.any()):
        raise RuntimeError("FK cross-check or unreachable negative control failed")
    guard=NativeGuard(robot,obj,env.scene.stage,dt,ObservablePlanner().kin.joints,
                      table_body_paths=env.scene["table"].root_physx_view.prim_paths)
    if guard.ids!=ids:raise RuntimeError("Safety slot binding changed")
    atomic_json(out/"contact_bindings.json",guard.bindings)
    if fixture is None:
        candidate=trial["candidate"]
        goal_p=origin+base+t(candidate["target_position_m"])
        rotation=t(candidate["target_rotation"])
        goal_q=quat_from_matrix(rotation).expand(n,-1)
        direction=rotation[:,2].expand(n,-1)
        pre_p=goal_p-.10*direction
        lift_p=goal_p.clone();lift_p[:,2]+=.10
    else:
        from ral_fixture_gate import fixture_position_checks
        candidate=dict(source="fixture_geometry_and_live_settled_pose",
                       width_m=fixture["spec"]["size_m"][0],
                       offset_above_object_center_m=fixture["spec"]["target_offset_above_center_m"],
                       pregrasp_distance_m=.10,lift_distance_m=.10)
    reports=[]
    step_count=0
    last_target=joints().clone()
    phase_state={"phase":"initialization","repeat":-1,"active":n}
    last_heartbeat=0.
    first_advance=True

    def heartbeat(substage,force=True,**extra):
        nonlocal last_heartbeat
        now=perf_counter()
        if not force and now-last_heartbeat<2.:
            return
        payload=dict(phase_state,substage=substage,worlds=n,
                     world_physics_steps=step_count*n,updated_unix_s=time())
        payload.update(extra)
        atomic_json(out/"live_control.json",payload)
        print("RAL_CONTROL_HEARTBEAT",json.dumps(payload,allow_nan=False),flush=True)
        last_heartbeat=now

    def advance(target,steps,settle_force_peak=None):
        nonlocal step_count,last_target,first_advance
        last_target=target
        robot.set_joint_position_target(target,joint_ids=arm_ids)
        env.scene.write_data_to_sim()
        if first_advance:
            heartbeat("first_physics_step_begin")
        for j in range(steps):
            env.sim.step(render=False)
            step_count+=1
            if first_advance and j==0:
                heartbeat("first_contact_capture_begin")
            guard.capture()
            if first_advance and j==0:
                heartbeat("first_contact_capture_end")
            if settle_force_peak is not None:
                # Record contact at every physics tick (a sleeping object can
                # have zero force at the slower control sampling interval).
                ff=guard.support_forces()
                if ff.shape!=settle_force_peak.shape:
                    raise RuntimeError("Support filter dimensions changed")
                settle_force_peak.copy_(torch.maximum(settle_force_peak,ff))
        env.scene.update(dt*steps)
        heartbeat("physics_advance_end",force=first_advance)
        first_advance=False
    def precheck(p0,q0,p1,q1,mask):
        qprev=joints().clone()
        ok=mask.clone();knots=[]
        for frac in (.25,.5,.75,1.):
            p,q=interpolate(p0,q0,p1,q1,torch.full((n,),frac,device=device))
            heartbeat("path_ik_knot_begin",fraction=frac,ik_active=count(ok))
            start_ik=perf_counter()
            def ik_progress(stage,**details):
                heartbeat(stage,fraction=frac,**details)
            sol,solved,pe,ae,it=kin.solve(p-origin,q,qprev,ok,progress=ik_progress)
            heartbeat("path_ik_knot_end",fraction=frac,solved=count(solved),
                      iterations=it,ik_wall_s=perf_counter()-start_ik)
            ok &= solved
            qprev=torch.where(ok[:,None],sol,qprev)
            knots.append(dict(fraction=frac,passed=count(ok),position_error_max_m=float(pe.max()),
                              rotation_error_max_rad=float(ae.max())))
            if not bool(ok.any()):break
        return ok,dict(path_knots=knots)
    def move(name,p,q,active):
        start=perf_counter()
        mask,diag=move_pose(name=name,goal_p=p,goal_q=q,active=active,
            read_pose=pose,read_joints=joints,read_jacobian=jac,limits=lim,
            advance=advance,physics_dt=dt,unsafe=guard.faults,precheck=precheck,
            progress=lambda stage,**details:heartbeat(stage,**details))
        diag["wall_seconds"]=perf_counter()-start
        return mask,diag
    def mark(stage,rep,active):
        nonlocal first_advance
        phase_state.update(phase=stage,repeat=rep,active=count(active))
        first_advance=True
        heartbeat("phase_begin")
        print("RAL_CLOSED_LOOP",stage,"repeat",rep,"active",count(active),"worlds",n,flush=True)
    for rep in range(repeats):
        guard.end()
        transfer=reset();refresh()
        step_count=0
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();started=time();start=perf_counter()
        # A newly released calibration fixture must physically settle. A
        # sleeping body can report zero instantaneous contact force, so
        # remember a support witness over the settling period, while still
        # requiring a final stable tabletop pose. No fabricated grasp label.
        robot.set_joint_position_target(t(.04).expand(n,2),joint_ids=jaws)
        fixed_home=joints().clone()
        expected=origin+expected_object
        settle_sub=max(1,round(.025/dt))
        settle_dt=dt*settle_sub
        required=max(1,math.ceil(.5/settle_dt))
        streak=torch.zeros(n,dtype=torch.long,device=device)
        support_witness=torch.zeros(n,dtype=torch.bool,device=device)
        support_peak=torch.zeros_like(guard.support_forces())
        net_peak=torch.zeros(n,device=device)
        anchor=object_pose().clone()
        release_pose=anchor.clone()
        max_settle=max(required,math.ceil(2./settle_dt))
        mark("settle",rep,allmask)
        for settle_tick in range(max_settle):
            advance(fixed_home,settle_sub,support_peak)
            x0=object_pose().clone()
            dp=(x0[:,:3]-expected).norm(dim=-1)
            dr=rot_error(expected_object_q.expand(n,-1),x0[:,3:7]).norm(dim=-1)
            speed=obj.data.root_vel_w[order]
            lin=speed[:,:3].norm(dim=-1)
            ang=speed[:,3:].norm(dim=-1)
            net_peak=torch.maximum(net_peak,guard.support_net_force())
            # Table is the first verified native rigid body filter. The
            # floor cannot count as valid initial support.
            support_witness=torch.isfinite(support_peak[:,0])&(support_peak[:,0]>.01)
            fresh=streak==0
            anchor=torch.where(fresh[:,None],x0,anchor)
            drift=(x0[:,:3]-anchor[:,:3]).norm(dim=-1)
            drift_angle=rot_error(anchor[:,3:7],x0[:,3:7]).norm(dim=-1)
            finite=torch.isfinite(x0).all(-1)&torch.isfinite(speed).all(-1)&torch.isfinite(support_peak).all(-1)
            # A newly dropped box is not a frozen replay: the real contact
            # surface and solver equilibrium need not coincide with the
            # ideal visual center. Preserve strict XY placement and measure
            # the rotated box bottom independently. The existing physical
            # collector uses a 20 mm tabletop proximity gate plus native
            # support and settling. Do not relax frozen-state replay.
            checks=dict(finite=finite,orientation=dr<=math.radians(3.),
                        linear_velocity=lin<=.01,angular_velocity=ang<=.08,
                        drift=drift<=.002,rotation_drift=drift_angle<=math.radians(2.))
            xy_error=(x0[:,:2]-expected[:,:2]).norm(dim=-1)
            z_error=x0[:,2]-expected[:,2]
            bottom_gap=None
            if fixture is None:
                checks["position"]=dp<=.003
            else:
                xy_ok,bottom_ok,ground_ok,bottom_gap=fixture_position_checks(
                    x0,expected,origin,t(fixture["spec"]["size_m"]),
                    fixture["spec"]["table_top_local_m"],support_peak)
                checks.update(position_xy=xy_ok,tabletop_bottom=bottom_ok,not_ground_supported=ground_ok)
            stable=torch.stack(list(checks.values())).all(0)
            streak=torch.where(stable,streak+1,torch.zeros_like(streak))
            if bool(((streak>=required)&support_witness).all()):break
        initial_ok=(streak>=required)&support_witness
        settle_diag=dict(repeat=rep,worlds=n,settling_seconds=(settle_tick+1)*settle_dt,
            required_stable_samples=required,initial_valid=count(initial_ok),
            checks_passed={k:count(v) for k,v in checks.items()},
            stable_window_passed=count(streak>=required),table_support_witness=count(support_witness),
            position_error_m=finite_list(dp),horizontal_error_m=finite_list(xy_error),
            signed_z_error_m=finite_list(z_error),tabletop_bottom_gap_m=finite_list(bottom_gap) if bottom_gap is not None else None,
            position_protocol="fixture_xy_3mm_bottom_20mm_with_native_table_support" if fixture is not None else "frozen_xyz_3mm",
            orientation_error_rad=finite_list(dr),
            linear_velocity_m_s=finite_list(lin),angular_velocity_rad_s=finite_list(ang),
            translation_drift_m=finite_list(drift),rotation_drift_rad=finite_list(drift_angle),
            stable_samples=cpu(streak),table_peak_force_n=finite_list(support_peak[:,0]),
            support_filter_peak_force_n=[finite_list(support_peak[:,j]) for j in range(support_peak.shape[1])],
            object_net_force_peak_n=finite_list(net_peak),
            expected_xyz_local_m=cpu(expected-origin),release_xyz_local_m=cpu(release_pose[:,:3]-origin),
            final_xyz_local_m=cpu(x0[:,:3]-origin),final_quaternion=cpu(x0[:,3:7]),
            contact_bindings=guard.bindings)
        atomic_json(out/f"settling_{rep:02d}.json",settle_diag)
        print("RAL_SETTLING",json.dumps(settle_diag,allow_nan=False),flush=True)
        if fixture is not None:
            goal_p=x0[:,:3].clone()
            goal_p[:,2]+=fixture["spec"]["target_offset_above_center_m"]
            goal_q=fixture["grasp_q"]
            direction=qapply(goal_q,t([0.,0.,1.]).expand(n,-1))
            pre_p=goal_p-.10*direction
            lift_p=goal_p.clone();lift_p[:,2]+=.10
        guard.begin()
        mark("pregrasp",rep,initial_ok)
        pre,d0=move("pregrasp",pre_p,goal_q,initial_ok)
        mark("approach",rep,pre)
        approach,d1=move("approach",goal_p,goal_q,pre)
        displaced=(object_pose()[:,:3]-x0[:,:3]).norm(dim=-1)
        close_start=approach&(displaced<=.025)&~guard.faults()
        mark("close",rep,close_start)
        close_wall=perf_counter()
        # Keep the arm at the achieved pose while the two jaw drives close.
        fixed=joints().clone()
        kmax=max(1,int(math.ceil(1./.025)))
        sub=max(1,round(.025/dt))
        for k in range(kmax*2 if bool(close_start.any()) else 0):
            amount=.04*max(0.,1.-(k+1)/kmax)
            j=torch.where(close_start[:,None],t(amount).expand(n,2),robot.data.joint_pos[:,jaws])
            robot.set_joint_position_target(j,joint_ids=jaws)
            advance(fixed,sub)
        ff,support=guard.forces()
        closed=close_start&(ff>.1).all(-1)&~guard.faults()
        close_seconds=perf_counter()-close_wall
        mark("lift",rep,closed)
        lifted,d2=move("lift",lift_p,goal_q,closed)
        mark("hold",rep,lifted)
        hold_start=perf_counter()
        valid=lifted.clone();n_hold=int(math.ceil(1./dt))
        min_lift=torch.full((n,),float("inf"),device=device)
        max_slip=torch.zeros(n,device=device);max_angle=torch.zeros(n,device=device)
        min_force=torch.full((n,2),float("inf"),device=device)
        support_seen=torch.zeros(n,dtype=torch.bool,device=device)
        p,q=pose();x=object_pose()
        rel0=qapply(qinv(q),x[:,:3]-p)
        rq0=qnorm(qmul(qinv(q),x[:,3:7]))
        held_target=joints().clone()
        for _ in range(n_hold if bool(lifted.any()) else 0):
            advance(held_target,1)
            p,q=pose();x=object_pose()
            rel=qapply(qinv(q),x[:,:3]-p)
            rq=qnorm(qmul(qinv(q),x[:,3:7]))
            ff,support=guard.forces()
            height=x[:,2]-x0[:,2]
            slip=(rel-rel0).norm(dim=-1)
            angle=rot_error(rq,rq0).norm(dim=-1)
            min_lift=torch.minimum(min_lift,height)
            max_slip=torch.maximum(max_slip,slip)
            max_angle=torch.maximum(max_angle,angle)
            min_force=torch.minimum(min_force,ff)
            support_seen|=support>.01
            valid &= torch.isfinite(x).all(-1)&torch.isfinite(ff).all(-1)&torch.isfinite(support)&(height>=.08)&(slip<=.012)&(angle<=math.radians(15.))&(ff>.1).all(-1)&(support<=.01)&~guard.faults()
        unsafe=guard.faults().clone()
        guard.end()
        valid &= ~unsafe
        torch.cuda.synchronize();seconds=perf_counter()-start;finished=time()
        report=dict(repeat=rep,worlds=n,initial_valid=count(initial_ok),settling_checks=settle_diag["checks_passed"],
                    stable_window_passed=settle_diag["stable_window_passed"],table_support_witness=settle_diag["table_support_witness"],pregrasp=count(pre),
                    approach=count(approach),approach_displaced=count(approach&~close_start),
                    bilateral_closed=count(closed),lifted=count(lifted),physical_success=count(valid),
                    success_rate=count(valid)/n,unsafe_worlds=count(unsafe),
                    support_contact_during_hold=count(support_seen&lifted),
                    world_physics_steps=step_count*n,seconds=seconds,started_unix_s=started,finished_unix_s=finished,
                    world_physics_steps_s=step_count*n/max(seconds,1e-6),
                    verified_grasps_s=count(valid)/max(seconds,1e-6),
                    peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                    transfer_error_m=transfer,close_wall_s=close_seconds,
                    hold_wall_s=perf_counter()-hold_start,stages=[d0,d1,d2],
                    per_world=dict(success=cpu(valid),unsafe=cpu(unsafe),initial_valid=cpu(initial_ok),
                                   initial_support_witness=cpu(support_witness),
                                   initial_position_error_m=finite_list(dp),initial_horizontal_error_m=finite_list(xy_error),
                                   initial_signed_z_error_m=finite_list(z_error),
                                   initial_tabletop_bottom_gap_m=finite_list(bottom_gap) if bottom_gap is not None else None,
                                   initial_rotation_error_rad=finite_list(dr),
                                   initial_stable_samples=cpu(streak),initial_pose_local=cpu(torch.cat((x0[:,:3]-origin,x0[:,3:7]),1)),
                                   target_tcp_local=cpu(goal_p-origin),target_tcp_quat=cpu(goal_q),
                                   min_lift_m=finite_list(min_lift),max_slip_m=finite_list(max_slip),
                                   max_rotation_rad=finite_list(max_angle)))
        atomic_json(out/f"repeat_{rep:02d}.json",report)
        reports.append({k:v for k,v in report.items() if k not in ("stages","per_world")})
        print("RAL_CLOSED_LOOP_RESULT",reports[-1],flush=True)
    passed=all(r["success_rate"]>=min_success_rate and not r["unsafe_worlds"] for r in reports)
    summary=dict(status="PASS" if passed else "FAIL",protocol="sr5_closed_loop_dls_v4",
                 rendering=False,graspnet=False,action_trace_replay=False,formal_ready=False,
                 worlds=n,repeats=repeats,source=str(source) if source is not None else None,source_slot=source_slot,scene_setup_seconds=setup_seconds,
                 fixture=fixture["spec"] if fixture is not None else None,
                 input_kind="physical_calibration_fixture" if fixture is not None else "frozen_known_positive",
                 object_id=winner["object_id"],candidate_rank=trial["rank"] if trial is not None else None,
                 candidate=candidate,minimum_success_rate=min_success_rate,
                 all_worlds_passed=all(r["physical_success"]==n for r in reports),
                 results=reports,scope="Physical calibration fixture with varied XY/yaw and independent live DLS; not visual dataset collection or cross-object generalization." if fixture is not None else "Cloned frozen known-positive case; independent live DLS in every world; not visual dataset collection or cross-object generalization.")
    atomic_json(out/"summary.json",summary)
    if not passed:
        if not any(r["initial_valid"] for r in reports):
            raise RuntimeError("SETTLING_GATE_FAILED: no initial states admitted; inspect RAL_SETTLING and settling_*.json. No grasp was attempted.")
        raise RuntimeError("Closed-loop physical grasp qualification failed; inspect repeat and summary JSON")
