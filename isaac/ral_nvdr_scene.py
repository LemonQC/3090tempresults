"""Homogeneous batched visual USD scene -> nvdiffrast optical-axis depth.

Meshes are loaded once from one native scene clone, in their rigid-body
frames, including visible robot links and tabletop. Runtime uses only live
GPU link/root transforms; no per-world USD traversal, no RGB, no semantic
mask in the policy input. Meshes are simulation geometry, not actor input.
"""
from collections import defaultdict
from time import perf_counter
import numpy as np
import torch
from ral_dls_motion import qapply, qinv, qmul, qnorm


def _triangulate(counts,indices):
    if len(counts)==0 or sum(counts)!=len(indices) or min(counts)<3:
        raise RuntimeError("Invalid USD polygon topology")
    if all(x==3 for x in counts):
        return np.asarray(indices,dtype=np.int32).reshape(-1,3)
    result=[];start=0
    for c in counts:
        face=indices[start:start+c];start+=c
        result.extend((face[0],face[j],face[j+1]) for j in range(1,c-1))
    return np.asarray(result,dtype=np.int32)


def load_rigid_visual_meshes(stage,roots,body_paths,device):
    """Collect visible meshes once, preserving USD scale and rigid origins.

    USD matrices act on row vectors. Remove scale only from the rigid-body
    frame, NOT from the geometry: this matters for millimetre-scale assets.
    """
    from pxr import Usd,UsdGeom,Gf
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    body_paths=list(map(str,body_paths))
    owners={p:i for i,p in enumerate(body_paths)}
    transforms=[]
    for p in body_paths:
        prim=stage.GetPrimAtPath(p)
        if not prim.IsValid():
            raise RuntimeError("Missing native body prim "+p)
        matrix=cache.GetLocalToWorldTransform(prim)
        a=np.asarray(matrix,dtype=np.float64)
        # Polar decomposition keeps proper rigid orientation even if USD
        # authored a non-unit scale. Geometry retains its true metre scale.
        u,_,vt=np.linalg.svd(a[:3,:3])
        rot=u@vt
        if np.linalg.det(rot)<=0:
            raise RuntimeError("Reflected rigid frame "+p)
        transforms.append((a[3,:3].copy(),rot))
    groups=defaultdict(list);inventory=[];excluded=[];unbound=[]
    for root in roots:
        prim=stage.GetPrimAtPath(root)
        if not prim.IsValid():raise RuntimeError("Missing scene root "+root)
        for g in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
            if not (g.IsA(UsdGeom.Mesh) or g.IsA(UsdGeom.Cube)):
                continue
            imageable=UsdGeom.Imageable(g)
            path=str(g.GetPath())
            if imageable.ComputeVisibility()==UsdGeom.Tokens.invisible or imageable.ComputePurpose() in (UsdGeom.Tokens.guide,UsdGeom.Tokens.proxy):
                excluded.append(path);continue
            if any(x.lower() in ("collision","collisions","collisionmeshes","collision_meshes") for x in path.split("/")):
                excluded.append(path);continue
            parent=g
            while parent.IsValid() and str(parent.GetPath()) not in owners:
                parent=parent.GetParent()
            if not parent.IsValid():
                unbound.append(path);continue
            i=owners[str(parent.GetPath())]
            if g.IsA(UsdGeom.Mesh):
                m=UsdGeom.Mesh(g)
                v=np.asarray(m.GetPointsAttr().Get(),dtype=np.float64)
                counts=list(m.GetFaceVertexCountsAttr().Get())
                indices=list(m.GetFaceVertexIndicesAttr().Get())
                f=_triangulate(counts,indices)
            else:
                half=float(UsdGeom.Cube(g).GetSizeAttr().Get())/2
                v=np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                            [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]],dtype=np.float64)*half
                f=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                            [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]],dtype=np.int32)
            if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not len(f) or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
                raise RuntimeError("Invalid visible geometry "+path)
            mat=np.asarray(cache.GetLocalToWorldTransform(g),dtype=np.float64)
            world=v@mat[:3,:3]+mat[3,:3]
            pos,rot=transforms[i]
            # row world = local @ rot + pos.
            local=(world-pos)@rot.T
            groups[i].append((local.astype(np.float32),f))
            inventory.append(dict(path=path,body=body_paths[i],vertices=len(v),triangles=len(f)))
    if unbound:
        raise RuntimeError("Visible geometry not bound to a physical link: "+str(unbound[:8]))
    vertices=[];faces=[];offset=0
    for i in sorted(groups):
        local=[];count=0
        for v,f in groups[i]:
            local.append(v);faces.append(f+offset+count);count+=len(v)
        vertices.append((i,torch.as_tensor(np.concatenate(local),device=device)))
        offset+=count
    if not vertices or not faces:
        raise RuntimeError("No visible geometry for lightweight rendering")
    tri=torch.as_tensor(np.concatenate(faces),dtype=torch.int32,device=device).contiguous()
    return vertices,tri,dict(meshes=inventory,excluded_visual_paths=excluded,
                             body_groups=[body_paths[i] for i,_ in vertices],
                             vertices=offset,triangles=len(tri))


def poses_in_base(body_pose,base_pose):
    # B,G,7 and B,7, WXYZ. Preserve link rather than COM transforms.
    inv=qinv(qnorm(base_pose[:,3:7]))[:,None,:]
    p=qapply(inv.expand(-1,body_pose.shape[1],-1),body_pose[:,:,:3]-base_pose[:,None,:3])
    q=qnorm(qmul(inv.expand(-1,body_pose.shape[1],-1),body_pose[:,:,3:7]))
    return torch.cat((p,q),-1)


class NvdrDepthRenderer:
    def __init__(self,vertices,triangles,observation,*,backend="cuda",chunk_worlds=16):
        import nvdiffrast.torch as dr
        if chunk_worlds<1 or backend not in ("cuda","gl"):
            raise ValueError("Invalid rasterizer configuration")
        self.dr=dr;self.vertices=vertices;self.triangles=triangles
        self.obs=observation;self.chunk=chunk_worlds
        self.backend=backend
        self.ctx=(dr.RasterizeCudaContext(device=observation.device) if backend=="cuda"
                  else dr.RasterizeGLContext(device=observation.device))
        self.near=observation.calibration.near_m;self.far=observation.calibration.far_m
        self._triangle_body=None

    def _camera_vertices(self,pose):
        T=self.obs.T
        cam=[]
        for i,v in self.vertices:
            q=qnorm(pose[:,i,3:7])[:,None,:].expand(-1,len(v),-1)
            p=qapply(q,v[None].expand(len(pose),-1,-1))+pose[:,i,None,:3]
            cam.append((p-T[:3,3])@T[:3,:3])
        return torch.cat(cam,dim=1)

    def triangle_body(self):
        # Diagnostics only; actor input remains unsegmented metric depth.
        if self._triangle_body is None:
            ends=torch.tensor(np.cumsum([len(v) for _,v in self.vertices]),
                              device=self.triangles.device,dtype=torch.long)
            groups=torch.tensor([i for i,_ in self.vertices],device=ends.device,dtype=torch.long)
            index=torch.bucketize(self.triangles.long().contiguous(),ends,right=True)
            if not bool((index==index[:,:1]).all()):
                raise RuntimeError("A triangle spans independent rigid bodies")
            self._triangle_body=groups[index[:,0]]
        return self._triangle_body

    @torch.no_grad()
    def depth(self,pose,*,return_body=False):
        """Render metric optical Z, top-left image origin, zero background.

        Optional body IDs are for renderer qualification only, never the actor.
        """
        if pose.ndim!=3 or pose.shape[-1]!=7 or len(pose)>self.chunk:
            raise ValueError("Expected a bounded batch of link-frame poses")
        camera=self._camera_vertices(pose)
        x,y,z=camera.unbind(-1)
        w,h=self.obs.width,self.obs.height
        near,far=self.near,self.far
        clip=torch.stack((2*self.obs.fx/w*x+(2*self.obs.cx/w-1)*z,
                          -2*self.obs.fy/h*y+(1-2*self.obs.cy/h)*z,
                          (far+near)/(far-near)*z-2*far*near/(far-near),
                          z),-1).contiguous()
        # Instanced mode: every scene has identical mesh topology. The
        # triangle tensor is shared, unlike packed duplication per world.
        rast,_=self.dr.rasterize(self.ctx,clip,self.triangles,resolution=(h,w),grad_db=False)
        zz,_=self.dr.interpolate(z[...,None].contiguous(),rast,self.triangles)
        d=zz[...,0]
        valid=(rast[...,3]>0)&torch.isfinite(d)&(d>=near)&(d<=far)
        depth=torch.where(valid,d,torch.zeros_like(d)).flip(1).contiguous()
        if not return_body:return depth
        ix=(rast[...,3].long()-1).clamp(0,len(self.triangles)-1)
        owners=self.triangle_body()[ix]
        owners=torch.where(valid,owners,torch.full_like(owners,-1)).flip(1).contiguous()
        return depth,owners

    @torch.no_grad()
    def observe(self,pose,*,noise=None,generator=None):
        from ral_depth_observation import add_simulated_depth_noise
        accum=defaultdict(list)
        for begin in range(0,len(pose),self.chunk):
            d=self.depth(pose[begin:begin+self.chunk])
            if noise:d=add_simulated_depth_noise(d,generator=generator,**noise)
            obs=self.obs.from_metric_depth(d,generator=generator)
            for k,v in obs.items():accum[k].append(v)
        return {k:torch.cat(v,0) for k,v in accum.items()}
