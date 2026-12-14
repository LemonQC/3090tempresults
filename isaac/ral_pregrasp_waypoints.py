"""Branch-continuous, IK-guided pregrasp for the isolated visual pilot.

This is a bounded waypoint tracker, not a global collision-free planner.
Approach and lift retain the qualified Cartesian DLS controller.
"""
import math
import os
import torch
from ral_dls_motion import interpolate, rot_error


@torch.no_grad()
def move_pregrasp(*,goal_p,goal_q,active,read_pose,read_joints,limits,advance,
                  physics_dt,clearance,unsafe,kin,origins,progress=None,
                  num_knots=4,joint_speed=.9,max_joint_jump=.85):
    if not 4<=num_knots<=12 or not 0<joint_speed<=1.5 or not 0<max_joint_jump<=.85:
        raise ValueError('Invalid bounded waypoint policy')
    device=active.device
    n=len(active)
    ids=torch.arange(n,device=device)
    p0,q0=read_pose()
    p0=p0.clone();q0=q0.clone()
    start=read_joints().clone()
    diagnostic=os.environ.get("RAL_RECOVERY_DIAGNOSTIC_MODE","") in ("calibration","recovery")
    if diagnostic:num_knots=12
    def cpu(x):return x.detach().cpu().tolist()
    def report(stage,**kw):
        if progress is not None:progress(stage,**kw)
    def make_plan(requested_mask,route):
        qprev=start.clone()
        ok=requested_mask.clone()
        qrefs=[start]
        knots=[]
        first_failure=["not_requested" if not x else None for x in cpu(requested_mask)]
        # Preserve the same joint, clearance and duration limits for every
        # fallback. IK already has eight deterministic starts.
        lift0=p0.clone();lift1=goal_p.clone()
        z=torch.maximum(torch.maximum(p0[:,2],goal_p[:,2]),origins[:,2]+.32)
        lift0[:,2]=z;lift1[:,2]=z
        for k in range(1,num_knots+1):
            frac=k/num_knots
            if route=="high":
                if frac<=1/3:
                    pp,qq=interpolate(p0,q0,lift0,q0,torch.full((n,),frac*3,device=device))
                elif frac<=2/3:
                    pp,qq=interpolate(lift0,q0,lift1,goal_q,torch.full((n,),frac*3-1,device=device))
                else:
                    pp,qq=interpolate(lift1,goal_q,goal_p,goal_q,torch.full((n,),frac*3-2,device=device))
            else:
                pp,qq=interpolate(p0,q0,goal_p,goal_q,torch.full((n,),frac,device=device))
            requested=ok.clone()
            if bool(ok.any()):
                report("waypoint_ik_begin",fraction=frac,active=int(ok.sum()))
                sol,solved,pe,ae,it=kin.solve(pp-origins,qq,qprev,ok)
                dq=sol-qprev
                jump=dq.abs().amax(1)
                geometry=torch.isfinite(sol).all(1)&(sol>=limits[...,0]).all(1)&(sol<=limits[...,1]).all(1)&(clearance(pp,qq)>=.001)
                min_clear=torch.full((n,),float("inf"),device=device)
                # Screen sampled FK between joint references. Native contacts
                # during actual execution remain mandatory for all links.
                for t in (.25,.5,.75,1.):
                    fp,fq,_=kin.fk(qprev+t*dq,ids)
                    z=clearance(fp+origins,fq)
                    min_clear=torch.minimum(min_clear,z)
                    geometry &= torch.isfinite(z)&(z>=.001)
                if diagnostic:
                    for i in torch.where(requested&~(solved&geometry&(jump<=max_joint_jump)))[0].cpu().tolist():
                        first_failure[i]="ik_unsolved" if not bool(solved[i]) else "clearance_or_joint_limits" if not bool(geometry[i]) else "joint_jump"
                ok &= solved&geometry&(jump<=max_joint_jump)
                qprev=torch.where(ok[:,None],sol,qprev)
                knots.append(dict(fraction=frac,requested=cpu(requested),ik_solved=cpu(solved),
                    pass_mask=cpu(ok),ik_position_error_m=cpu(pe),ik_rotation_error_rad=cpu(ae),
                    max_joint_jump_rad=cpu(jump),sampled_min_clearance_m=cpu(min_clear),
                    iterations=it))
                report("waypoint_ik_end",fraction=frac,admitted=int(ok.sum()))
            qrefs.append(qprev.clone())
        refs=torch.stack(qrefs,1)
        segment_time=(1.5*(refs[:,1:]-refs[:,:-1]).abs().amax(2)/joint_speed).clamp_min(.10)
        duration=segment_time.cumsum(1)[:,-1]
        admissible=ok&torch.isfinite(duration)&(duration<=7.)
        if diagnostic:
            for i in torch.where(ok&~admissible)[0].cpu().tolist():first_failure[i]="duration_budget"
        return refs,segment_time,duration,admissible,knots,first_failure

    refs,segment_time,duration,admissible,knots,direct_failure=make_plan(active,"direct")
    direct_admitted=admissible.clone()
    high_failure=["not_requested"]*n
    high_knots=[]
    selected=["direct" if x else "none" for x in cpu(admissible)]
    if diagnostic and bool((active&~admissible).any()):
        alternative,alt_time,alt_duration,alt_ok,high_knots,high_failure=make_plan(active&~admissible,"high")
        refs=torch.where(alt_ok[:,None,None],alternative,refs)
        segment_time=torch.where(alt_ok[:,None],alt_time,segment_time)
        duration=torch.where(alt_ok,alt_duration,duration)
        admissible|=alt_ok
        for i in torch.where(alt_ok)[0].cpu().tolist():selected[i]="high"
    ends=segment_time.cumsum(1)
    begins=ends-segment_time
    live=admissible.clone()
    substeps=max(1,round(.025/physics_dt))
    dt=substeps*physics_dt
    budget=math.ceil((float(duration[live].max())+2.)/dt) if bool(live.any()) else 0
    bad=torch.zeros_like(active)
    unsafe_seen=torch.zeros_like(active)
    limit_seen=torch.zeros_like(active)
    streak=torch.zeros(n,dtype=torch.long,device=device)
    min_z=torch.full((n,),float("inf"),device=device)
    max_track=torch.zeros(n,device=device)
    steps=0
    for k in range(budget):
        p,q=read_pose();cur=read_joints()
        z=clearance(p,q)
        min_z=torch.where(live,torch.minimum(min_z,z),min_z)
        unsafe_seen |= live&(unsafe()|~torch.isfinite(z)|(z<-.003))
        bad |= live&(~torch.isfinite(cur).all(1)|~torch.isfinite(p).all(1)|~torch.isfinite(q).all(1))
        live &= ~unsafe_seen&~bad
        if not bool(live.any()):break
        elapsed=(k+1)*dt
        seg=(elapsed>=ends).sum(1).clamp(max=num_knots-1)
        f=((elapsed-begins[ids,seg])/segment_time[ids,seg]).clamp(0.,1.)
        f=f*f*(3.-2.*f)
        ref=refs[ids,seg]+f[:,None]*(refs[ids,seg+1]-refs[ids,seg])
        max_track=torch.where(live,torch.maximum(max_track,(ref-cur).abs().amax(1)),max_track)
        cmd=ref.clamp(min=cur-.08,max=cur+.08)
        lo,hi=limits[...,0],limits[...,1]
        limit_seen |= live&((cmd<lo)|(cmd>hi)).any(1)
        cmd=cmd.clamp(min=lo,max=hi)
        advance(torch.where(live[:,None],cmd,cur),substeps)
        steps+=substeps
        p,q=read_pose();z=clearance(p,q)
        min_z=torch.where(live,torch.minimum(min_z,z),min_z)
        unsafe_seen |= live&(unsafe()|~torch.isfinite(z)|(z<-.003))
        live &= ~unsafe_seen
        pe=(p-goal_p).norm(dim=1);ae=rot_error(goal_q,q).norm(dim=1)
        reached=live&(elapsed>=duration)&(pe<.006)&(ae<.05)
        streak=torch.where(reached,streak+1,torch.zeros_like(streak))
        if (k+1)%24==0:
            report("waypoint_motion",control_step=k+1,control_budget=budget,
                   active=int(live.sum()),reached=int((streak>=4).sum()))
        if (k+1)%4==0 and bool((~live|(streak>=4)).all()):break
    p,q=read_pose()
    pe=(p-goal_p).norm(dim=1);ae=rot_error(goal_q,q).norm(dim=1)
    result=live&(streak>=4)&(pe<.006)&(ae<.05)
    return result,dict(phase="pregrasp",controller="branch_continuous_ik_waypoints_v1",
        requested=cpu(active),precheck_pass=cpu(admissible),success=cpu(result),unsafe=cpu(unsafe_seen),
        numerical_failure=cpu(bad),joint_limit_touched=cpu(limit_seen),
        final_position_error_m=cpu(pe),final_rotation_error_rad=cpu(ae),
        peak_joint_reference_error_rad=cpu(max_track),
        min_finger_z_m=[float(x) if math.isfinite(x) else None for x in cpu(min_z)],
        control_substeps=substeps,physics_steps=steps,path_knots=knots,
        waypoint_joint_speed_rad_s=joint_speed,max_waypoint_joint_jump_rad=max_joint_jump,
        waypoint_count=num_knots,diagnostic=diagnostic,selected_route=selected,
        direct_admitted=cpu(direct_admitted),direct_failure=direct_failure,high_failure=high_failure,
        high_path_knots=high_knots,planned_duration_s=cpu(duration))
