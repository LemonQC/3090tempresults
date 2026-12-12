"""Batched nvdiffrast observations in the SAME V3 physical collection scene.

Group worlds by immutable asset ID. Native wrist/external cameras exist
only in reserved verification worlds. Compare each asset's depth against
its real native RGB-D camera before using its lightweight renderer.
"""
import numpy as np
import torch
from ral_nvdr_scene import load_rigid_visual_meshes
from ral_nvdr_optimized import CachedNvdrDepthRenderer, quaternion_matrix

class V3VectorObservation:
    def __init__(self,sim,robot,obj,cameras,envs,order,origins,rows,obs,dt,chunk=128):
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdGeom, Usd
        from isaaclab.utils.math import quat_from_matrix
        self.sim=sim;self.robot=robot;self.obj=obj;self.cameras=cameras
        self.envs=envs;self.order=order;self.o=origins;self.obs=obs;self.dt=dt
        self.device=origins.device;self.n=len(envs);self.ng=len(robot.body_names)
        stage=get_current_stage()
        cache=UsdGeom.XformCache(Usd.TimeCode.Default())
        objpaths=list(map(str,obj.root_physx_view.prim_paths))
        links=robot.root_physx_view.link_paths
        self.groups={};self.inventory={}
        for oid in sorted({r["object_id"] for r in rows}):
            ids=[i for i,r in enumerate(rows) if r["object_id"]==oid]
            ref=[i for i in ids if (envs[i],"external") in cameras]
            if not ref:raise RuntimeError("No native verification camera for "+oid)
            i=ref[0];prefix=f"/World/envs/env_{envs[i]:06d}"
            paths=list(map(str,links[i]))
            if [p.rsplit("/",1)[-1] for p in paths]!=list(robot.body_names):
                raise RuntimeError("Native link order mismatch")
            table=prefix+"/Table"
            # Static table authored transform in the environment frame.
            m=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(table)),dtype=np.float64)
            u,_,v=np.linalg.svd(m[:3,:3]);rot=u@v
            if np.linalg.det(rot)<=0:raise RuntimeError("Invalid table rigid frame")
            tp=torch.as_tensor(m[3,:3],device=self.device,dtype=torch.float32)-origins[i]
            tq=quat_from_matrix(torch.as_tensor(rot.T,device=self.device,dtype=torch.float32))
            table_pose=torch.cat((tp,tq)).expand(len(ids),1,7)
            vertices,tri,inv=load_rigid_visual_meshes(stage,
                [prefix+"/Robot",prefix+"/Object",table],paths+[objpaths[int(order[i])],table],self.device)
            static=(self.ng+1,robot.body_names.index("xMateSR5_base"))
            r=CachedNvdrDepthRenderer(vertices,tri,obs,static_ids=static,object_id=self.ng,
                robot_voxel_m=.003,backend="cuda",chunk_worlds=chunk)
            # Exact fallback if the simplified visual geometry cannot match
            # native depth. Object mesh is exact in both profiles.
            self.groups[oid]=dict(ids=torch.tensor(ids,device=self.device),indices=ids,ref=ref,
                table=table_pose,renderer=r,vertices=vertices,tri=tri,static=static)
            self.inventory[oid]=dict(original_vertices=inv["vertices"],original_triangles=inv["triangles"],
                working_vertices=r.working_vertices,working_triangles=r.working_triangles,
                worlds=len(ids),native_reference_worlds=len(ref))
        self.qualified=False

    def poses(self):
        # Base of this specific pinned V3 scene is the environment origin,
        # identity rotation. Never substitute a CAD object pose for depth.
        links=getattr(self.robot.data,"body_link_pose_w",None)
        if links is None:links=self.robot.data.body_state_w[...,:7]
        root=getattr(self.obj.data,"root_link_pose_w",None)
        if root is None:root=self.obj.data.root_pose_w
        out=torch.cat((links,root[self.order,None,:]),1).clone()
        out[...,:3]-=self.o[:,None,:]
        return out

    def native_depth(self,i):
        cam=self.cameras[self.envs[i],"external"]
        cam.update(self.dt,force_recompute=True);d=cam.data
        cal=self.obs.calibration
        K=d.intrinsic_matrices[0]
        want=K.new_tensor([[cal.fx,0,cal.cx],[0,cal.fy,cal.cy],[0,0,1]])
        if (float((K-want).abs().max())>1. or
            float((d.pos_w[0]-self.o[i]-self.obs.T[:3,3]).norm())>.002 or
            float((quaternion_matrix(d.quat_w_ros[0])-self.obs.T[:3,:3]).abs().max())>.005):
            raise RuntimeError("Native camera differs from qualified external calibration")
        return self.obs.metric_depth(d.output["distance_to_image_plane"][0,...,0][None])

    @torch.no_grad()
    def qualify(self,ready):
        self.sim.render()
        p=self.poses()
        report={}
        for oid,g in self.groups.items():
            # Prefer a verified stable world. The comparison is independent
            # of grasp labels; all groups must match native depth.
            ref=[i for i in g["ref"] if bool(ready[i])] or g["ref"][:1]
            ref=ref[:2]
            ix=torch.tensor(ref,device=self.device)
            pose=torch.cat((p[ix],g["table"][:len(ref)]),1)
            native=torch.cat([self.native_depth(i) for i in ref])
            def measure(renderer):
                depth,owner=renderer.depth(pose,return_body=True)
                _,a=self.obs.dense(native);_,b=self.obs.dense(depth)
                overlap=a&b;union=a|b
                diff=(native-depth).abs().flatten(1)
                iou=overlap.sum(1)/union.sum(1).clamp_min(1)
                within=((diff<=.02)&overlap).sum(1)/overlap.sum(1).clamp_min(1)
                mae=torch.where(overlap,diff,torch.zeros_like(diff)).sum(1)/overlap.sum(1).clamp_min(1)
                objpix=b&(owner.flatten(1)==self.ng)
                objerr=torch.where(objpix,diff,torch.zeros_like(diff)).sum(1)/objpix.sum(1).clamp_min(1)
                # Do not let thousands of tabletop pixels hide a missing
                # object. Compare native depth at rendered object pixels too.
                passed=(iou>=.95)&(within>=.95)&(mae<=.008)&(objpix.sum(1)>=4)&(objerr<=.012)
                return dict(passed=bool(passed.all()),crop_iou=iou.cpu().tolist(),
                    within_20mm=within.cpu().tolist(),mae_m=mae.cpu().tolist(),
                    object_pixels=objpix.sum(1).cpu().tolist(),object_depth_mae_m=objerr.cpu().tolist(),
                    profile=renderer.stats["profile"])
            result=measure(g["renderer"])
            if not result["passed"]:
                exact=CachedNvdrDepthRenderer(g["vertices"],g["tri"],self.obs,
                    static_ids=g["static"],object_id=self.ng,robot_voxel_m=0.,
                    backend="cuda",chunk_worlds=g["renderer"].chunk)
                result=measure(exact)
                g["renderer"]=exact
            report[oid]=result
            self.inventory[oid].update(working_vertices=g["renderer"].working_vertices,
                                       working_triangles=g["renderer"].working_triangles)
        self.qualified=all(x["passed"] for x in report.values())
        return dict(status="PASS" if self.qualified else "FAIL",comparisons=report,
                    geometry=self.inventory,scope="Per-asset native simulated depth parity at sampled starting poses; not real sensor validation.")

    @torch.no_grad()
    def observe(self):
        if not self.qualified:raise RuntimeError("Unqualified V3 visual scene")
        p=self.poses();out={}
        for g in self.groups.values():
            ids=g["ids"]
            data=g["renderer"].observe(torch.cat((p[ids],g["table"]),1))
            for k,v in data.items():
                if k not in out:out[k]=torch.empty((self.n,*v.shape[1:]),device=v.device,dtype=v.dtype)
                out[k][ids]=v
        return out
