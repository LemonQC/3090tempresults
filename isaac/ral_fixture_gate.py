"""Physical placement gate for newly released calibration fixtures.

A nominal Z is not an exact frozen-state target. Require a finite rotated
box near the tabletop, preserved XY, and no ground support. The caller
also requires native table support and a continuous stability window.
"""
import torch
from ral_dls_motion import qapply, qnorm


def fixture_position_checks(pose,expected,origins,size,table_top_local,support_peak):
    n=len(pose)
    signs=pose.new_tensor([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                           [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])
    corners=(signs*size/2).unsqueeze(0).expand(n,-1,-1)
    q=qnorm(pose[:,3:7])
    relative=qapply(q[:,None,:].expand(-1,8,-1),corners)
    bottom=pose[:,2]-origins[:,2]+relative[:,:,2].amin(dim=1)
    gap=bottom-table_top_local
    xy=(pose[:,:2]-expected[:,:2]).norm(dim=-1)
    xy_ok=torch.isfinite(xy)&(xy<=.003)
    bottom_ok=torch.isfinite(gap)&(gap.abs()<=.020)
    ground_ok=torch.isfinite(support_peak).all(-1)&(support_peak[:,1:]<=.01).all(-1)
    return xy_ok,bottom_ok,ground_ok,gap
