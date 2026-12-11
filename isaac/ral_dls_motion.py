"""Batched Cartesian SR5 DLS motion (simulation only).

The caller owns the physical scene, collision sensors and jaw control.
No tensor pose writes, no per-environment IK loop, no object teleportation.
All pose and Jacobian frames must be the same world frame.
"""
import math
import torch


def qnorm(q):
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def qmul(a, b):
    w, v = a[..., :1], a[..., 1:]
    x, u = b[..., :1], b[..., 1:]
    return torch.cat((w*x-(v*u).sum(-1,keepdim=True), w*u+x*v+torch.cross(v,u,dim=-1)), -1)


def qinv(q):
    return torch.cat((q[..., :1],-q[..., 1:]),-1)/q.square().sum(-1,keepdim=True).clamp_min(1e-12)


def qapply(q,v):
    w,u=q[..., :1],q[...,1:]
    return v+2*torch.cross(u,torch.cross(u,v,dim=-1)+w*v,dim=-1)


def rot_error(goal, now):
    q=qnorm(qmul(goal,qinv(now)))
    q=torch.where(q[:,:1]<0,-q,q)
    v=q[:,1:]; n=v.norm(dim=-1,keepdim=True)
    angle=2*torch.atan2(n,q[:,:1].clamp_min(1e-9))
    return v*angle/n.clamp_min(1e-9)


def interpolate(p0,q0,p1,q1,f):
    f=f.reshape(-1,1).clamp(0,1)
    q0,q1=qnorm(q0),qnorm(q1)
    dot=(q0*q1).sum(-1,keepdim=True)
    q1=torch.where(dot<0,-q1,q1)
    theta=torch.acos(dot.abs().clamp(0,1))
    den=theta.sin().clamp_min(1e-7)
    curved=((1-f)*theta).sin()/den*q0+(f*theta).sin()/den*q1
    linear=(1-f)*q0+f*q1
    q=qnorm(torch.where(theta<1e-4,linear,curved))
    return p0+f*(p1-p0),q


def clip_norm(v, cap):
    return v*(cap/v.norm(dim=-1,keepdim=True).clamp_min(1e-9)).clamp(max=1.)


def dls_step(jac, ep, er, damping=.05, max_joint_step=.045):
    # A common GPU batch; weighted orientation keeps units well-conditioned.
    weight=jac.new_tensor([1.,1.,1.,.5,.5,.5])
    j=jac*weight[None,:,None]
    jt=j.transpose(-1,-2)
    e=torch.cat((clip_norm(ep,.020),clip_norm(er,.050)),-1)*weight
    eye=torch.eye(6,device=jac.device,dtype=jac.dtype)
    x,info=torch.linalg.solve_ex(j@jt+damping**2*eye,e.unsqueeze(-1))
    dq=(jt@x).squeeze(-1)
    ok=(info==0)&torch.isfinite(dq).all(-1)
    dq=torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.)
    # Scale the vector rather than clipping axes independently.
    dq=dq*(max_joint_step/dq.abs().amax(-1,keepdim=True).clamp_min(1e-9)).clamp(max=1.)
    return dq,ok


@torch.no_grad()
def move_pose(*, name, goal_p, goal_q, active, read_pose, read_joints,
              read_jacobian, limits, advance, physics_dt, clearance=None,
              unsafe=None, precheck=None, linear_speed=.16, angular_speed=1.0,
              control_period=.025, max_motion_s=7., settle_s=2.,
              position_tol=.006, rotation_tol=.05, progress=None):
    """Execute Cartesian waypoint following, tracking with live joint readback.

    advance(target_joints, physics_substeps) must run actual simulation.
    precheck (optional) checks sampled IK feasibility before motion.
    unsafe() may return a latched native contact mask in robot tensor order.
    """
    requested=active.clone()
    p0,q0=read_pose(); p0=p0.clone(); q0=qnorm(q0.clone())
    goal_p=goal_p.clone(); goal_q=qnorm(goal_q.clone())
    n=len(active); device=active.device
    dtype=goal_p.dtype
    finite=torch.isfinite(goal_p).all(-1)&torch.isfinite(goal_q).all(-1)
    admissible=requested&finite
    precheck_diag={}
    if precheck is not None and bool(admissible.any()):
        admissible,precheck_diag=precheck(p0,q0,goal_p,goal_q,admissible)
        admissible=admissible&requested&finite
    qcur=read_joints().clone()
    target=qcur.clone()
    duration=torch.maximum((goal_p-p0).norm(dim=-1)/linear_speed,
                           rot_error(goal_q,q0).norm(dim=-1)/angular_speed).clamp_min(.15)
    admissible &= torch.isfinite(duration)&(duration<=max_motion_s)
    live=admissible.clone()
    substeps=max(1,round(control_period/physics_dt))
    dt=substeps*physics_dt
    budget=int(math.ceil((float(duration[live].max())+settle_s)/dt)) if bool(live.any()) else 0
    unsafe_seen=torch.zeros_like(active)
    bad=torch.zeros_like(active)
    limit_seen=torch.zeros_like(active)
    min_clearance=torch.full((n,),float("inf"),device=device,dtype=dtype)
    max_track=torch.zeros(n,device=device,dtype=dtype)
    streak=torch.zeros(n,device=device,dtype=torch.long)
    steps=0
    if progress is not None:
        progress("motion_loop_begin",control_budget=budget,admitted=int(live.sum()))
    for k in range(budget):
        p,q=read_pose(); joints=read_joints()
        if unsafe is not None:
            unsafe_seen |= live&unsafe()
        if clearance is not None:
            z=clearance(p,q)
            min_clearance=torch.where(live,torch.minimum(min_clearance,z),min_clearance)
            unsafe_seen |= live&(~torch.isfinite(z)|(z<-.003))
        bad |= live&(~torch.isfinite(joints).all(-1)|~torch.isfinite(p).all(-1)|~torch.isfinite(q).all(-1))
        live &= ~unsafe_seen&~bad
        f=((k+1)*dt/duration).clamp(0,1)
        ref_p,ref_q=interpolate(p0,q0,goal_p,goal_q,f)
        ep,er=ref_p-p,rot_error(ref_q,q)
        max_track=torch.where(live,torch.maximum(max_track,ep.norm(dim=-1)),max_track)
        if progress is not None and k==0:
            progress("first_live_dls_begin",control_step=1)
        dq,ok=dls_step(read_jacobian(),ep,er,max_joint_step=min(.045,1.5*dt))
        if progress is not None and k==0:
            progress("first_live_dls_end",control_step=1)
        bad |= live&~ok
        live &= ok
        proposed=joints+dq
        lo,hi=limits[...,0],limits[...,1]
        limit_seen |= live&((proposed<lo)|(proposed>hi)).any(-1)
        proposed=proposed.clamp(min=lo,max=hi)
        target=torch.where(live[:,None],proposed,joints)
        advance(target,substeps)
        steps+=substeps
        p,q=read_pose()
        if unsafe is not None:
            unsafe_seen |= live&unsafe()
        if clearance is not None:
            z=clearance(p,q)
            min_clearance=torch.where(live,torch.minimum(min_clearance,z),min_clearance)
            unsafe_seen |= live&(~torch.isfinite(z)|(z<-.003))
        live &= ~unsafe_seen
        pe=(p-goal_p).norm(dim=-1)
        ae=rot_error(goal_q,q).norm(dim=-1)
        at_goal=live&(f>=1)&(pe<position_tol)&(ae<rotation_tol)
        streak=torch.where(at_goal,streak+1,torch.zeros_like(streak))
        if progress is not None and (k+1)%8==0:
            progress("motion_progress",control_step=k+1,control_budget=budget,
                     active=int(live.sum()),reached=int((streak>=4).sum()))
        # Avoid a host sync at every physics tick.
        if (k+1)%4==0 and bool((~live|(streak>=4)).all()):
            break
    p,q=read_pose()
    pe=(p-goal_p).norm(dim=-1); ae=rot_error(goal_q,q).norm(dim=-1)
    success=live&(streak>=4)&(pe<position_tol)&(ae<rotation_tol)
    def cpu(x): return x.detach().cpu().tolist()
    clear=[float(x) if math.isfinite(x) else None for x in cpu(min_clearance)]
    return success,dict(phase=name,controller="cartesian_dls_v4",requested=cpu(requested),
        precheck_pass=cpu(admissible),success=cpu(success),unsafe=cpu(unsafe_seen),
        numerical_failure=cpu(bad),joint_limit_touched=cpu(limit_seen),
        final_position_error_m=cpu(pe),final_rotation_error_rad=cpu(ae),
        peak_waypoint_tracking_error_m=cpu(max_track),min_finger_z_m=clear,
        control_substeps=substeps,physics_steps=steps,**precheck_diag)
