#!/usr/bin/env python3
"""CPU-only numerical and mask tests. NOT a simulated or real robot test."""
import math
import torch
from ral_dls_motion import move_pose, dls_step, interpolate, rot_error


def main():
    torch.set_num_threads(2)
    torch.manual_seed(309072)
    for n in (1,8,32,128,512):
        # An artificial decoupled Cartesian plant. The test exercises the exact
        # controller's batch solve, pose interpolation, masks and fault handling.
        # It deliberately does not claim SR5 kinematic or physical validation.
        x=torch.zeros(n,6)
        ids=torch.arange(n)
        active=torch.ones(n,dtype=torch.bool)
        blocked=(ids%11==3)
        unsafe=(ids%13==5)&~blocked
        target=torch.zeros(n,3)
        target[:,0]=torch.linspace(.015,.08,n)
        target[:,1]=torch.linspace(-.025,.025,n)
        angle=torch.linspace(-.15,.15,n)
        qgoal=torch.stack((torch.cos(angle/2),torch.zeros(n),torch.zeros(n),torch.sin(angle/2)),-1)
        jac=torch.eye(6).expand(n,-1,-1).clone()
        limits=torch.tensor([-1.,1.]).expand(n,6,2).clone()
        def pose():
            q=torch.stack((torch.cos(x[:,5]/2),torch.zeros(n),torch.zeros(n),torch.sin(x[:,5]/2)),-1)
            return x[:,:3].clone(),q
        steps=0
        def advance(q,substeps):
            nonlocal steps
            for _ in range(substeps):
                x.add_(.8*(q-x))
                steps+=1
        def precheck(p0,q0,p1,q1,mask):
            return mask&~blocked,{}
        success,diag=move_pose(name="test",goal_p=target,goal_q=qgoal,active=active,
            read_pose=pose,read_joints=lambda:x,read_jacobian=lambda:jac,limits=limits,
            advance=advance,physics_dt=.0125,precheck=precheck,unsafe=lambda:unsafe)
        expected=~blocked&~unsafe
        assert torch.equal(success,expected),(n,diag)
        assert bool((x[blocked|unsafe]==0).all()),"Rejected worlds received motion"
        p,q=pose()
        assert bool(((p[expected]-target[expected]).norm(dim=-1)<.006).all())
        assert bool((rot_error(qgoal[expected],q[expected]).norm(dim=-1)<.05).all())
        # A grossly impossible motion is rejected by the bounded time gate;
        # no actuator command is sent.
        prior=steps
        success,diag=move_pose(name="out_of_budget",goal_p=p+torch.tensor([10.,0.,0.]),goal_q=q,
            active=active,read_pose=pose,read_joints=lambda:x,read_jacobian=lambda:jac,
            limits=limits,advance=advance,physics_dt=.0125)
        assert not bool(success.any()) and steps==prior
        # A singular, finite Jacobian must produce a finite bounded DLS step.
        dq,ok=dls_step(torch.zeros_like(jac),torch.ones(n,3),torch.ones(n,3))
        assert bool(ok.all()) and bool(torch.isfinite(dq).all()) and bool((dq==0).all())
        # Shortest-path quaternion interpolation handles antipodal storage.
        _,mid=interpolate(p,q,p,-q,torch.full((n,),.5))
        assert bool((rot_error(q,mid).norm(dim=-1)<1e-5).all())
        print(f"PASS CPU DLS logic n={n} active_success={int(expected.sum())} blocked={int(blocked.sum())} unsafe={int(unsafe.sum())}",flush=True)
    # The procedural fixture is not a replay of an exact 3-D resting pose.
    # Test the separate geometry gate across a 512-world batch.
    from ral_fixture_gate import fixture_position_checks
    n=512
    origins=torch.zeros(n,3)
    origins[:,0]=torch.arange(n)*2.
    origins[:,2]=.5
    expected=origins+torch.tensor([.50,0.,.03])
    pose=torch.cat((expected.clone(),torch.tensor([1.,0.,0.,0.]).expand(n,-1)),1)
    pose[:,2]+=.006
    force=torch.tensor([.8,0.]).expand(n,-1).clone()
    pose[0,0]+=.010
    pose[1,2]+=.025
    force[2,1]=.8
    xy,bottom,ground,gap=fixture_position_checks(pose,expected,origins,torch.tensor([.04,.04,.06]),0.,force)
    assert not xy[0] and bool(xy[1:].all())
    assert not bottom[1] and bool(bottom[torch.arange(n)!=1].all())
    assert not ground[2] and bool(ground[torch.arange(n)!=2].all())
    assert torch.allclose(gap[3:],torch.full((n-3,),.006),atol=1e-6)
    print("PASS CPU fixture XY, rotated bottom, ground rejection n=512; native support and stability checked separately",flush=True)
    print("CPU_DLS_UNIT_TESTS_PASS; not physical SR5 validation",flush=True)


if __name__=="__main__":
    main()
