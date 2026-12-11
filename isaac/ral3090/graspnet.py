"""GraspNet inference in its existing CUDA runtime and explicit PGIA mapping."""
import hashlib
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from srnew.io import atomic_json
from srnew.planner import BASE

STACK = Path(os.environ.get("RAL_GRASPNET_STACK", "/data/GraspPushFlicks"))
WEIGHTS = STACK/"assets/models/graspnet/checkpoint-rs.tar"
EXPECTED = "60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868"


class GraspNet:
    def __init__(self,out):
        self.root = Path(out)/f"ipc_{uuid4().hex[:10]}"
        self.root.mkdir(parents=True)
        assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == EXPECTED
        python = STACK/".conda/isaac-apfg/bin/python"
        env = {k:v for k,v in os.environ.items() if k not in ("LD_PRELOAD","PYTHONPATH","LD_LIBRARY_PATH")}
        env["LD_LIBRARY_PATH"]=str(python.parents[1]/"lib")
        self.log = (self.root/"worker.log").open("w")
        self.worker=subprocess.Popen([str(python),str(Path(__file__).with_name("worker.py")),
                                      str(STACK),str(self.root)],env=env,stdout=self.log,stderr=subprocess.STDOUT)
        try:
            self.wait(self.root/"ready.json",180)
        except BaseException:
            self.close()
            raise

    def wait(self,p,timeout,error=None):
        end=time.monotonic()+timeout
        while not p.is_file():
            if error is not None and error.is_file():
                raise RuntimeError(error.read_text())
            if time.monotonic()>end or self.worker.poll() is not None:
                raise RuntimeError(f"Real GraspNet failed or timed out. See {self.root/'worker.log'}")
            time.sleep(.03)

    def predict(self,cloud):
        token=uuid4().hex
        path=self.root/(token+"_cloud.npz")
        np.savez_compressed(path,cloud=np.asarray(cloud,np.float32))
        atomic_json(self.root/"request.json",{"token":token,"cloud":str(path)})
        done=self.root/(token+".done")
        self.wait(done,180,self.root/(token+".error"))
        with np.load(self.root/(token+"_raw.npz"),allow_pickle=False) as z:
            return [z[f"g{i}"].copy() for i in range(len(cloud))],str(path)

    def close(self):
        (self.root/"STOP").touch()
        try:
            self.worker.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait(timeout=5)
        self.log.close()


def external_cloud(sim, observation):
    import torch

    depth=observation["external_depth_m"]
    pos=observation["external_camera_position_scene_m"]
    r=observation["external_camera_rotation_optical_to_scene"]
    intr=observation["external_intrinsics"]
    v,u=np.indices(depth.shape[1:])
    frames=sim.fk(torch.from_numpy(sim.q()),torch.from_numpy(sim.jaws()))
    boxes=sim.cloud
    output=[]
    for i,z in enumerate(depth):
        fx,fy,cx,cy=intr[i,0,0],intr[i,1,1],intr[i,0,2],intr[i,1,2]
        xyz=np.stack([(u+.5-cx)*z/fx,(v+.5-cy)*z/fy,z],axis=-1)
        scene=xyz@r[i].T+pos[i]
        good=np.isfinite(z)&(z>.01)&(z<3.)
        good &= (scene[...,0]>.30)&(scene[...,0]<.75)&(np.abs(scene[...,1])<.35)
        good &= (scene[...,2]>sim.env.table_height+.005)&(scene[...,2]<.35)
        p=scene[good]
        retain=np.ones(len(p),bool)
        for n,link in enumerate(boxes.link_names):
            t=frames[link][i].numpy()
            local=(p-t[:3,3])@t[:3,:3]
            retain &= ~((local>=boxes.low[n].numpy()-.001)&(local<=boxes.high[n].numpy()+.001)).all(1)
        output.append(p[retain]-BASE)
    return output


def optical_inputs(sim,kind,seed,mesh_point_seeds=None):
    import trimesh

    observation=sim.observe()
    camera=sim.env.scene["wrist_camera"]
    origin=sim.env.scene.env_origins.cpu().numpy()
    camera_base=camera.data.pos_w.cpu().numpy()-origin-BASE
    q=camera.data.quat_w_ros.cpu().numpy()
    optical=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    if kind=="wrist":
        camera_base,optical=sim.wrist_optical_frame()
    observation["wrist_intrinsics"]=camera.data.intrinsic_matrices.cpu().numpy()
    observation["wrist_camera_position_base_m"]=camera_base
    observation["wrist_camera_rotation_optical_to_base"]=optical
    other=(external_cloud(sim,observation) if kind!="wrist"
           else [np.empty((0,3),dtype=np.float32) for _ in range(sim.n)])
    observation["external_foreground_pixels"]=np.array([len(p) for p in other])
    if kind=="cad":
        poses=sim.labels_state()
        clouds=[]
        for i,(v,f) in enumerate(zip(sim.env.obj_verts_list,sim.env.obj_faces_list,strict=True)):
            mesh=trimesh.Trimesh(vertices=v.cpu().numpy(),faces=f.cpu().numpy(),process=False)
            point_seed=mesh_point_seeds[i] if mesh_point_seeds is not None else seed+i
            raw,_=trimesh.sample.sample_surface(mesh,4096,seed=point_seed)
            r=Rotation.from_quat(poses[i,[4,5,6,3]])
            clouds.append(r.apply(raw)+poses[i,:3])
        points=np.stack(clouds)
        observed=np.full(sim.n,4096)
    elif kind=="wrist":
        points=observation["points_base_m"]
        observed=observation["foreground_pixels"]
    else:
        observed=observation["foreground_pixels"]+observation["external_foreground_pixels"]
        def sampled(cloud, count):
            if not len(cloud):
                return np.empty((0,3))
            return cloud[np.linspace(0,len(cloud)-1,count).astype(int)]

        fused=[]
        for i in range(sim.n):
            wrist=observation["points_base_m"][i] if observation["foreground_pixels"][i] else np.empty((0,3))
            combined=np.concatenate([sampled(wrist,512),sampled(other[i],512)])
            fused.append(sampled(combined,1024) if len(combined) else np.zeros((1024,3)))
        points=np.stack(fused)
    return (points-camera_base[:,None])@optical,camera_base,optical,observed,observation


def rank_pgias(raw,center,optical,sim,limit):
    mapping=np.array([[0,0,1],[1,0,0],[0,1,0]],dtype=float)
    pool=[]
    for i,m in enumerate(raw):
        proposals=[]
        rejected={"network_invalid":0,"near_duplicate":0,"width":0,"unreachable":0,"table":0}
        for index in np.argsort(-m[:,0],kind="stable"):
            row=m[index]
            r=row[4:13].reshape(3,3)
            if not np.isfinite(row[:16]).all() or row[0]<=0 or np.linalg.det(r)<=0 or np.max(np.abs(r.T@r-np.eye(3)))>1e-3:
                rejected["network_invalid"]+=1
                continue
            # Preserve the validated PGIA executor clearance and approach.
            if not .012<=row[1]<=.073:
                rejected["width"]+=1
                continue
            frame=optical[i]@r
            rot=frame@mapping
            p=optical[i]@row[13:16]+center[i]+(row[3]-.0165)*frame[:,0]
            if any(np.linalg.norm(p-v[0])<.01 and Rotation.from_matrix(rot@v[1].T).magnitude()<.30 for v in proposals):
                rejected["near_duplicate"]+=1
                continue
            proposals.append((p,rot,row,int(index)))
            if len(proposals)==80:
                break
        chosen=[]
        if proposals:
            p,r,x,idx=map(np.stack,zip(*proposals))
            init=np.tile(sim.q()[i],(len(p),1))
            pre=p-.10*r[:,:,2]
            qa,pre_ok,*_=sim.planner.solve(pre,r,init)
            qb,end_ok,*_=sim.planner.solve(p,r,qa)
            margin=np.minimum(sim.planner.table_margin(qa),sim.planner.table_margin(qb))
            for j in range(len(p)):
                if not (pre_ok[j] and end_ok[j]):
                    rejected["unreachable"]+=1
                elif margin[j]<.001:
                    rejected["table"]+=1
                else:
                    chosen.append({"target_position_m":p[j].tolist(),"target_rotation":r[j].tolist(),
                                   "width_m":float(x[j,1]),"confidence":float(x[j,0]),"raw_index":int(idx[j]),
                                   "plan_table_margin_m":float(margin[j])})
            chosen=chosen[:limit]
        pool.append((chosen,rejected))
    return pool
