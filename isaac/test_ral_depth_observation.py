#!/usr/bin/env python3
"""CPU deployment-contract tests; optional CUDA raster/occlusion tests."""
import argparse
import math
import torch
from ral_depth_observation import DepthCalibration,DepthObservation


def cpu_tests():
    T=((1.,0.,0.,.1),(0.,1.,0.,-.2),(0.,0.,1.,.3),(0.,0.,0.,1.))
    cal=DepthCalibration(4,2,4.,4.,2.,1.,T,depth_unit_m=.001)
    obs=DepthObservation(cal,width=4,height=2,num_points=512,
                         crop_min=(-2.,-2.,-2.),crop_max=(2.,2.,3.),device="cpu")
    raw=torch.zeros((3,2,4),dtype=torch.int32)
    raw[0,0,1]=1000;raw[1,1,3]=1500
    real=obs(raw,generator=torch.Generator().manual_seed(7))
    sim=obs.from_metric_depth(raw.float()*.001,generator=torch.Generator().manual_seed(7))
    assert torch.equal(real["point_valid"],sim["point_valid"])
    assert torch.allclose(real["points_base_m"],sim["points_base_m"])
    a=torch.tensor([.1-.5/4.,-.2-.5/4.,1.3])
    b=torch.tensor([.1+1.5/4.*1.5,-.2+.5/4.*1.5,1.8])
    assert torch.allclose(real["points_base_m"][0],a.expand(512,-1),atol=1e-6)
    assert torch.allclose(real["points_base_m"][1],b.expand(512,-1),atol=1e-6)
    assert not bool(real["point_valid"][2].any()) and not bool(real["points_base_m"][2].any())
    assert real["visible_pixels"].tolist()==[1,1,0]
    # Pixel-index-centre calibration (e.g. a driver using integer coordinates)
    # converts to the same normalized projection convention after resizing.
    driver=DepthCalibration(4,2,4.,4.,1.5,.5,T,depth_unit_m=.001,pixel_center_offset=0.)
    assert driver.boundary_intrinsics(2,1)==cal.boundary_intrinsics(2,1)
    reduced=DepthObservation(driver,width=2,height=1,num_points=16,
        crop_min=(-2.,-2.,-2.),crop_max=(2.,2.,3.))
    assert reduced.metric_depth(raw).shape==(3,1,2)
    bad=torch.tensor([[[float("nan"),float("inf"),-1.,0.],[4.,.001,0.,0.]]])
    assert int(obs.from_metric_depth(bad)["visible_pixels"][0])==0
    # Actor preprocessing is shared with deployment; no privileged object
    # pose is present. Reject sparse frames despite sampling with replacement.
    from ral_policy_observation import ExternalDepthActorAdapter,MotionContract
    adapter=ExternalDepthActorAdapter(obs)
    q=torch.zeros((3,6))
    actor=adapter(raw,q,q,q)
    assert actor["proprioception"].shape==(3,18)
    assert not bool(actor["policy_input_valid"].any())
    rich=torch.full((1,8,8),1000,dtype=torch.int32)
    c2=DepthCalibration(8,8,8.,8.,4.,4.,T,depth_unit_m=.001)
    o2=DepthObservation(c2,width=8,height=8,num_points=512,
                        crop_min=(-2.,-2.,-2.),crop_max=(2.,2.,3.))
    q2=torch.zeros((1,6))
    actor=ExternalDepthActorAdapter(o2)(rich,q2,q2,q2)
    assert bool(actor["policy_input_valid"][0])
    decoded=MotionContract().decode(torch.ones((1,6)))
    assert abs(float(decoded[:,:3].norm())-.01)<1e-6
    assert abs(float(decoded[:,3:].norm())-.03)<1e-6
    # Foreground sampling uses only calibrated base-frame depth geometry.
    # Synthetic near/far surfaces test sampling, not object recognition.
    z=torch.ones((3,8,8))
    z[0,:2,:2]=.5
    z[2]=0.
    identity=tuple(tuple(x) for x in torch.eye(4).tolist())
    cf=DepthCalibration(8,8,8.,8.,4.,4.,identity)
    focused=DepthObservation(cf,width=8,height=8,num_points=128,
        crop_min=(-2.,-2.,.03),crop_max=(2.,2.,3.),
        focus_z_range_m=(.4,.6),focus_fraction=.75)
    ff=focused.from_metric_depth(z,generator=torch.Generator().manual_seed(7),diagnostic_indices=True)
    assert ff["focus_pixels"].tolist()==[4,0,0]
    assert torch.allclose(ff["points_base_m"][0,:96,2],torch.full((96,),.5))
    assert torch.allclose(ff["points_base_m"][1,:,2],torch.ones(128))
    assert not bool(ff["point_valid"][2].any())
    assert (ff["sample_pixel_indices"][2]==-1).all()
    assert ff["observation_valid"].tolist()==[True,True,False]
    # Identical real-depth and simulated-depth inputs yield identical samples.
    rcal=DepthCalibration(8,8,8.,8.,4.,4.,identity,depth_unit_m=.001)
    real_focus=DepthObservation(rcal,width=8,height=8,num_points=128,
        crop_min=(-2.,-2.,.03),crop_max=(2.,2.,3.),
        focus_z_range_m=(.4,.6),focus_fraction=.75)
    rr=real_focus((z*1000).int(),generator=torch.Generator().manual_seed(7))
    assert torch.equal(rr["points_base_m"],ff["points_base_m"])
    from ral_nvdr_optimized import compact_mesh,quaternion_matrix
    import numpy as np
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0]],dtype=np.float32)
    f=np.array([[0,1,2],[3,4,2]],dtype=np.int32)
    vv,ff,stats=compact_mesh(v,f)
    assert len(vv)==3 and len(ff)==1 and stats["max_vertex_shift_m"]==0
    v[3]=[.001,0,0]
    vv,ff,stats=compact_mesh(v,f,.003)
    assert len(vv)==3 and len(ff)==1 and stats["max_vertex_shift_m"]<=.001
    from ral_dls_motion import qapply
    qq=torch.tensor([[1.,0,0,0],[.70710678,0,0,.70710678]])
    vec=torch.tensor([[.2,.4,.6],[.3,-.4,.2]])
    assert torch.allclose((quaternion_matrix(qq)@vec[...,None])[...,0],qapply(qq,vec),atol=1e-6)
    print("PASS CPU deployment depth contract, exact mesh welding, bounded clustering and quaternion matrix transform",flush=True)


def cuda_tests(backend):
    from ral_nvdr_scene import NvdrDepthRenderer,poses_in_base
    dev=torch.device("cuda:0")
    T=tuple(tuple(x) for x in torch.eye(4).tolist())
    cal=DepthCalibration(64,48,48.,48.,32.,24.,T)
    obs=DepthObservation(cal,width=64,height=48,num_points=128,
        crop_min=(-2.,-2.,.03),crop_max=(2.,2.,3.),device=dev)
    # A near square occludes a larger far square. No full geometry cloud
    # or hidden-point sampling may appear in the output.
    near=torch.tensor([[-.14,-.14,0],[.14,-.14,0],[.14,.14,0],[-.14,.14,0]],device=dev)
    far=torch.tensor([[-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0]],device=dev)
    tri=torch.tensor([[0,1,2],[0,2,3],[4,5,6],[4,6,7]],device=dev,dtype=torch.int32)
    ren=NvdrDepthRenderer([(0,near),(1,far)],tri,obs,backend=backend,chunk_worlds=4)
    pose=torch.tensor([[[0.,0.,.8,1,0,0,0],[0.,0.,1.5,1,0,0,0]]],device=dev).repeat(4,1,1)
    pose[1,0,0]=1.5
    pose[2,0,2]=1.0
    pose[3,0,1]=1.5
    d=ren.depth(pose)
    assert torch.allclose(d[:,24,32],torch.tensor([.8,1.5,1.,1.5],device=dev),atol=1e-4)
    state=ren.observe(pose)
    assert state["points_base_m"].shape==(4,128,3)
    assert bool(state["observation_valid"].all())
    # Base frame invariance, independent of world-origin translation.
    base=torch.tensor([[2.,3.,4.,1,0,0,0]],device=dev).repeat(4,1)
    world=pose.clone();world[:,:,:3]+=base[:,None,:3]
    assert torch.allclose(poses_in_base(world,base),pose,atol=1e-6)
    from ral_nvdr_optimized import CachedNvdrDepthRenderer
    cached=CachedNvdrDepthRenderer([(0,near),(1,far)],tri,obs,static_ids=(1,),object_id=0,
                                    backend=backend,chunk_worlds=4)
    full,full_body=ren.depth(pose,return_body=True)
    fast,fast_body=cached.depth(pose,return_body=True)
    assert torch.allclose(full,fast,atol=1e-5)
    assert torch.equal(full_body,fast_body)
    assert fast_body[:,24,32].tolist()==[0,1,0,1]
    moved=pose.clone();moved[:,1,2]+=.01
    try:cached.depth(moved)
    except RuntimeError:pass
    else:raise AssertionError("Moving static geometry must invalidate its cache")
    cached.invalidate_static()
    assert torch.allclose(ren.depth(moved),cached.depth(moved),atol=1e-5)
    print("PASS CUDA raster depth, cached static occlusion parity, body diagnostics, cache invalidation, base frame",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cuda",action="store_true")
    p.add_argument("--backend",choices=("cuda","gl"),default="cuda")
    a=p.parse_args()
    cpu_tests()
    if a.cuda:cuda_tests(a.backend)
