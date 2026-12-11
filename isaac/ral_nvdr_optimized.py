"""Render-only optimizations for fixed external RGB-D cameras.

Keep the native rigid-body physics, actual object mesh and sensor contract
unchanged. Static visual geometry is rasterized once and depth-composited.
Optional millimetre-scale welding of moving robot visual meshes requires
separate depth/visibility qualification; it never changes a collision mesh.
"""
from collections import defaultdict
import math
import numpy as np
import torch

from ral_dls_motion import qnorm
from ral_nvdr_scene import NvdrDepthRenderer
from ral_depth_observation import add_simulated_depth_noise


def compact_mesh(vertices, faces, voxel_m=0.):
    """Exact duplicate welding, or bounded voxel clustering in link frame.

    Returns a separate visual-only mesh and auditable reduction statistics.
    No convex hull or complete-CAD point cloud substitution is performed.
    """
    v=np.asarray(vertices,dtype=np.float32)
    f=np.asarray(faces,dtype=np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError("Expected Vx3 vertices and Fx3 triangles")
    if len(v)==0 or len(f)==0 or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
        raise ValueError("Invalid mesh")
    if not math.isfinite(voxel_m) or voxel_m<0:
        raise ValueError("Invalid clustering resolution")
    if voxel_m:
        key=np.floor(v.astype(np.float64)/voxel_m).astype(np.int64)
        _,inverse=np.unique(key,axis=0,return_inverse=True)
        inverse=inverse.reshape(-1)
        count=np.bincount(inverse)
        sums=np.stack([np.bincount(inverse,weights=v[:,axis]) for axis in range(3)],axis=1)
        points=(sums/count[:,None]).astype(np.float32)
    else:
        points,inverse=np.unique(v,axis=0,return_inverse=True)
        inverse=inverse.reshape(-1)
    shift=float(np.linalg.norm(v-points[inverse],axis=1).max())
    mapped=inverse[f]
    keep=(mapped[:,0]!=mapped[:,1])&(mapped[:,1]!=mapped[:,2])&(mapped[:,2]!=mapped[:,0])
    mapped=mapped[keep]
    if not len(mapped):
        raise RuntimeError("Mesh clustering removed every triangle")
    # Two-sided depth rasterization: duplicate faces with the same geometric
    # vertices do not contribute a new surface, regardless of winding.
    _,unique=np.unique(np.sort(mapped,axis=1),axis=0,return_index=True)
    mapped=mapped[np.sort(unique)]
    used,reindex=np.unique(mapped.reshape(-1),return_inverse=True)
    reindex=reindex.reshape(-1,3)
    points=points[used]
    return np.ascontiguousarray(points,np.float32),np.ascontiguousarray(reindex,np.int32),dict(
        input_vertices=len(v),input_triangles=len(f),vertices=len(points),triangles=len(reindex),
        voxel_m=float(voxel_m),max_vertex_shift_m=shift)


def partition_meshes(vertices,triangles,static_ids,object_id,robot_voxel_m):
    """Partition by actual rigid-body owner, not by shape labels or pose."""
    faces=triangles.detach().cpu().numpy()
    nverts=[len(v) for _,v in vertices]
    ends=np.cumsum(nverts)
    owners=np.searchsorted(ends,faces,side="right")
    if not (owners==owners[:,:1]).all() or owners.max()>=len(vertices):
        raise RuntimeError("Unexpected triangle ownership")
    groups={"static":[],"dynamic":[]}
    summary=[]
    for j,(body,v) in enumerate(vertices):
        offset=0 if j==0 else int(ends[j-1])
        local_faces=faces[owners[:,0]==j]-offset
        kind="static" if body in static_ids else "dynamic"
        # Only moving robot visual meshes are approximated, never the object,
        # table, or fixed base. Small gripper meshes are also exact.
        voxel=robot_voxel_m if kind=="dynamic" and body!=object_id and len(v)>=500 else 0.
        vv,ff,stats=compact_mesh(v.detach().cpu().numpy(),local_faces,voxel)
        summary.append(dict(body=int(body),kind=kind,**stats))
        groups[kind].append((body,torch.as_tensor(vv,device=v.device),ff))
    def assemble(items):
        result=[];faces=[];offset=0
        for body,v,f in items:
            result.append((body,v))
            faces.append(f+offset)
            offset+=len(v)
        if not result:raise RuntimeError("Expected nonempty static and dynamic geometry")
        return result,torch.as_tensor(np.concatenate(faces),device=triangles.device,dtype=torch.int32).contiguous()
    return assemble(groups["static"]),assemble(groups["dynamic"]),summary


def quaternion_matrix(q):
    """WXYZ, maps column vectors from link to base frame."""
    w,x,y,z=qnorm(q).unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


class MatrixNvdrDepthRenderer(NvdrDepthRenderer):
    def _camera_vertices(self,pose):
        # Compute one rigid transform per link and clone, not a quaternion
        # cross-product for every vertex. Matmul broadcasts the shared mesh.
        T=self.obs.T
        rotation=quaternion_matrix(pose[...,3:7]).transpose(-2,-1)@T[:3,:3]
        translation=(pose[...,:3]-T[:3,3])@T[:3,:3]
        return torch.cat([v@rotation[:,i]+translation[:,i,None,:] for i,v in self.vertices],dim=1)


class CachedNvdrDepthRenderer:
    def __init__(self,vertices,triangles,observation,*,static_ids,object_id,
                 robot_voxel_m=0.,backend="cuda",chunk_worlds=16):
        if object_id in static_ids or not static_ids:
            raise ValueError("Only fixed environment geometry may be cached")
        fixed,moving,stats=partition_meshes(vertices,triangles,static_ids,object_id,robot_voxel_m)
        self.obs=observation
        self.static_ids=tuple(i for i,_ in fixed[0])
        self.static=MatrixNvdrDepthRenderer(*fixed,observation,backend=backend,chunk_worlds=1)
        self.dynamic=MatrixNvdrDepthRenderer(*moving,observation,backend=backend,chunk_worlds=chunk_worlds)
        self._static_pose=None
        self._static_depth=None
        self._static_body=None
        self.working_vertices=sum(len(v) for _,v in moving[0])
        self.working_triangles=len(moving[1])
        self.stats=dict(profile="cached_exact" if robot_voxel_m==0 else "cached_robot_3mm",
                        robot_voxel_m=robot_voxel_m,static_ids=list(self.static_ids),
                        static_vertices=sum(len(v) for _,v in fixed[0]),
                        static_triangles=len(fixed[1]),dynamic_vertices=self.working_vertices,
                        dynamic_triangles=self.working_triangles,meshes=stats,
                        physics_meshes_changed=False,object_mesh_approximated=False)
    @property
    def chunk(self):return self.dynamic.chunk
    @chunk.setter
    def chunk(self,value):self.dynamic.chunk=value

    def invalidate_static(self):
        """Call when calibration or fixed scene geometry is rebuilt."""
        self._static_pose=self._static_depth=self._static_body=None

    @torch.no_grad()
    def _prepare_static(self,pose):
        fixed=pose[:,self.static_ids,:]
        expected=fixed[:1] if self._static_pose is None else self._static_pose
        position_error=(fixed[...,:3]-expected[...,:3]).abs().amax()
        q=qnorm(fixed[...,3:7])
        q0=qnorm(expected[...,3:7])
        # Quaternion sign invariant; use vector differences for small angles.
        rotation_error=torch.minimum((q-q0).norm(dim=-1),(q+q0).norm(dim=-1)).amax()
        ok=torch.isfinite(fixed).all()&(position_error<=.0002)&(rotation_error<=.0001)
        if not bool(ok):
            raise RuntimeError("Cached geometry is not fixed in the camera/base frame; invalidate or use full renderer")
        if self._static_pose is None:
            self._static_pose=fixed[:1].clone()
            self._static_depth,self._static_body=self.static.depth(pose[:1],return_body=True)

    @torch.no_grad()
    def _compose(self,pose,return_body=False):
        moving=self.dynamic.depth(pose,return_body=return_body)
        if return_body:d,owner=moving
        else:d=moving
        static=self._static_depth
        front=(d>0)&((static<=0)|(d<static))
        result=torch.where(front,d,static)
        if return_body:return result,torch.where(front,owner,self._static_body)
        return result

    @torch.no_grad()
    def depth(self,pose,*,return_body=False):
        self._prepare_static(pose)
        return self._compose(pose,return_body)

    @torch.no_grad()
    def observe(self,pose,*,noise=None,generator=None):
        self._prepare_static(pose)
        out=defaultdict(list)
        for begin in range(0,len(pose),self.chunk):
            depth=self._compose(pose[begin:begin+self.chunk])
            if noise:depth=add_simulated_depth_noise(depth,generator=generator,**noise)
            state=self.obs.from_metric_depth(depth,generator=generator)
            for k,v in state.items():out[k].append(v)
        return {k:torch.cat(v,dim=0) for k,v in out.items()}
