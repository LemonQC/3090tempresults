"""Deployment-facing depth observation contract (PyTorch only).

Input: rectified optical-axis depth, metres after depth_unit_m conversion.
Optical axes: +X right, +Y down, +Z forward. Output XYZ in robot base
frame. No mesh, simulator segmentation, object pose, or labels enter this
preprocessor. The real camera must use measured intrinsics/extrinsics.
"""
from dataclasses import dataclass
import json
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DepthCalibration:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_to_base: tuple
    depth_unit_m: float = 1.
    pixel_center_offset: float = .5
    near_m: float = .03
    far_m: float = 3.

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            doc=json.load(f)
        return cls(**doc)

    def boundary_intrinsics(self, width, height):
        # Convert driver pixel-index centres (offset=0) or boundary-coordinate
        # centres (offset=.5) to the same convention, then scale intrinsics.
        sx=width/self.width;sy=height/self.height
        return (self.fx*sx,self.fy*sy,
                (self.cx+.5-self.pixel_center_offset)*sx,
                (self.cy+.5-self.pixel_center_offset)*sy)

    def transform(self, device):
        T=torch.as_tensor(self.camera_to_base,device=device,dtype=torch.float32)
        if T.shape!=(4,4) or not bool(torch.isfinite(T).all()):
            raise ValueError("Invalid optical-to-base transform")
        R=T[:3,:3]
        if not bool(torch.allclose(T[3],T.new_tensor([0,0,0,1]),atol=1e-5)
                    and torch.allclose(R.T@R,torch.eye(3,device=T.device,dtype=T.dtype),atol=1e-4)
                    and (torch.det(R)-1).abs()<1e-4):
            raise ValueError("Optical-to-base must be a proper rigid transform")
        if not all(math.isfinite(v) for v in (self.fx,self.fy,self.cx,self.cy,self.depth_unit_m,self.near_m,self.far_m,self.pixel_center_offset)) or self.pixel_center_offset not in (0.,.5) or min(self.width,self.height,self.fx,self.fy,self.depth_unit_m,self.near_m)<=0 or self.far_m<=self.near_m:
            raise ValueError("Invalid camera calibration")
        return T


class DepthObservation:
    def __init__(self, calibration, *, width=160,height=120,num_points=512,
                 crop_min=(.15,-.35,-.03),crop_max=(.90,.35,.42),
                 device="cpu",focus_z_range_m=None,focus_fraction=.75):
        if width<1 or height<1 or num_points<1:
            raise ValueError("Invalid observation shape")
        self.calibration=calibration
        self.width=width;self.height=height;self.num_points=num_points
        self.device=torch.device(device)
        self.T=calibration.transform(self.device)
        self.device=self.T.device
        self.fx,self.fy,self.cx,self.cy=calibration.boundary_intrinsics(width,height)
        v,u=torch.meshgrid(torch.arange(height,device=self.device,dtype=torch.float32)+.5,
                          torch.arange(width,device=self.device,dtype=torch.float32)+.5,indexing="ij")
        self.rays=torch.stack(((u-self.cx)/self.fx,(v-self.cy)/self.fy,torch.ones_like(u)),-1).reshape(-1,3)
        self.lo=torch.tensor(crop_min,device=self.device,dtype=torch.float32)
        self.hi=torch.tensor(crop_max,device=self.device,dtype=torch.float32)
        if not bool((self.hi>self.lo).all()):
            raise ValueError("Invalid fixed workspace crop")
        # Optional sensor-only stratification. z is in the calibrated robot
        # base frame; the plane/height bounds are fixed before an episode.
        # Never supply target truth masks or a hidden object-dependent crop.
        self.focus_z_range_m=None
        self.focus_points=0
        if focus_z_range_m is not None:
            lo,hi=map(float,focus_z_range_m)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo<hi and 0<focus_fraction<1 and num_points>=2):
                raise ValueError("Invalid foreground sampling region")
            self.focus_z_range_m=(lo,hi)
            self.focus_points=min(num_points-1,max(1,round(num_points*focus_fraction)))

    def metric_depth(self, depth):
        """Real driver or native simulated camera input. No resizing of K by guess."""
        x=torch.as_tensor(depth,device=self.device)
        if x.ndim==2:x=x[None]
        if x.ndim!=3 or tuple(x.shape[-2:])!=(self.calibration.height,self.calibration.width):
            raise ValueError("Depth shape differs from calibrated native resolution")
        x=x.float()*self.calibration.depth_unit_m
        if tuple(x.shape[-2:])!=(self.height,self.width):
            # Nearest-exact avoids blending foreground and background depths.
            x=F.interpolate(x[:,None],size=(self.height,self.width),mode="nearest-exact")[:,0]
        return x

    def dense(self, metric_depth):
        """Accept already-metric raster at policy resolution; used by BOTH paths."""
        if metric_depth.ndim!=3 or tuple(metric_depth.shape[-2:])!=(self.height,self.width):
            raise ValueError("Expected B,H,W metric depth at policy resolution")
        if metric_depth.device!=self.device:
            raise ValueError("Depth is not on the observation device")
        z=metric_depth.float().flatten(1)
        valid=torch.isfinite(z)&(z>=self.calibration.near_m)&(z<=self.calibration.far_m)
        z=torch.where(valid,z,torch.zeros_like(z))
        xyz=(z[...,None]*self.rays)@self.T[:3,:3].T+self.T[:3,3]
        valid &= (xyz>=self.lo).all(-1)&(xyz<=self.hi).all(-1)
        return xyz,valid

    def _sample_indices(self,valid,num_points,generator):
        # Uniform sampling WITH replacement over valid pixels only.
        # No epsilon mass on background, no per-world Python loop.
        cdf=valid.to(torch.int32).cumsum(1,dtype=torch.int32)
        count=cdf[:,-1].to(torch.long)
        u=torch.rand((len(valid),num_points),device=self.device,generator=generator)
        choice=(u*count.clamp_min(1)[:,None]).long()+1
        index=torch.searchsorted(cdf.contiguous(),choice.to(torch.int32).contiguous()).clamp(max=valid.shape[1]-1)
        return index,count

    def from_metric_depth(self, metric_depth, *, generator=None, diagnostic_indices=False):
        xyz,valid=self.dense(metric_depth)
        focus_count=None
        if self.focus_points:
            z=xyz[...,2]
            lo,hi=self.focus_z_range_m
            foreground=valid&(z>=lo)&(z<=hi)
            # If foreground is empty, sample the measured scene instead of
            # inventing target points. Keep a separate observed count.
            focus_count=foreground.sum(1)
            source=torch.where((focus_count>0)[:,None],foreground,valid)
            focus,_=self._sample_indices(source,self.focus_points,generator)
            context,count=self._sample_indices(valid,self.num_points-self.focus_points,generator)
            index=torch.cat((focus,context),1)
        else:
            index,count=self._sample_indices(valid,self.num_points,generator)
        points=xyz.gather(1,index[...,None].expand(-1,-1,3))
        mask=(count>0)[:,None].expand(-1,self.num_points)
        points=torch.where(mask[...,None],points,torch.zeros_like(points))
        result={"points_base_m":points,"point_valid":mask,
                "visible_pixels":count,"observation_valid":count>=16}
        if focus_count is not None:
            result["focus_pixels"]=focus_count
        if diagnostic_indices:
            # Not part of the policy input; used to audit visible-pixel
            # coverage against the renderer's independent body-ID diagnostic.
            result["sample_pixel_indices"]=torch.where(mask,index,torch.full_like(index,-1))
        return result

    def __call__(self, depth, *, generator=None):
        return self.from_metric_depth(self.metric_depth(depth),generator=generator)


def add_simulated_depth_noise(metric_depth, *, sigma_m=0.,relative_sigma=0.,dropout=0.,generator=None):
    """Optional, SIM ONLY. Real depths are not corrupted a second time."""
    if min(sigma_m,relative_sigma,dropout)<0 or dropout>=1:
        raise ValueError("Invalid depth noise settings")
    valid=torch.isfinite(metric_depth)&(metric_depth>0)
    x=torch.where(valid,metric_depth,torch.zeros_like(metric_depth))
    if sigma_m or relative_sigma:
        x=x+torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=generator)*(sigma_m+relative_sigma*x)
    if dropout:
        valid &= torch.rand(x.shape,device=x.device,generator=generator)>=dropout
    return torch.where(valid,x.clamp_min(0),torch.zeros_like(x))
