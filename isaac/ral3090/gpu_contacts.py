"""Native CUDA contact pairs for the physical SR5 labeler and safety monitor."""
import re

import numpy as np
import torch


def slot(path):
    return int(re.search(r"/env_(\d+)/",path)[1])


class CudaContacts:
    def __init__(self, sim):
        from isaacsim.core.simulation_manager import SimulationManager

        env=sim.env
        physics=env.sim.get_physics_context()
        robot=sim.robot.root_physx_view
        joints=robot.get_dof_positions()
        poses=sim.obj.root_physx_view.get_transforms()
        if (not physics.is_gpu_dynamics_enabled() or physics.get_broadphase_type()!="GPU" or
                not joints.is_cuda or not poses.is_cuda or joints.shape[0]!=sim.n or poses.shape[0]!=sim.n):
            raise RuntimeError("Not all native PhysX slots are on CUDA")
        view=SimulationManager.get_physics_sim_view()
        root="/World/envs/env_*"
        self.ground=tuple(p for p in (
            "/World/GroundPlane/GroundPlane/CollisionMesh","/World/GroundPlane/GroundPlane/CollisionPlane",
        ) if env.scene.stage.GetPrimAtPath(p))
        if not self.ground:
            raise RuntimeError("Ground collision paths do not match the qualified scene")
        self.dt=env.physics_dt
        self.n=sim.n
        target=f"{root}/Object"
        left=f"{root}/Robot/ral_left_finger"
        right=f"{root}/Robot/ral_right_finger"
        table=f"{root}/Table/Thor_table"
        self.views=[]
        for sensor,other in ((left,[target]),(right,[target]),(target,[table,*self.ground])):
            pair=view.create_rigid_contact_view(sensor,other)
            ids=[slot(p) for p in pair.sensor_paths]
            if sorted(ids)!=list(range(sim.n)) or pair.filter_count!=len(other):
                raise RuntimeError(f"Unpaired native contact slots for {sensor}")
            self.views.append((pair,torch.as_tensor(ids,device=env.device).argsort()))
        links={slot(paths[0]):list(paths) for paths in robot.link_paths}
        if sorted(links)!=list(range(sim.n)):
            raise RuntimeError("CUDA safety contact view cannot bind every robot slot")
        bodies=[p for i in range(sim.n) for p in links[i]]
        filters={}
        mask=[]
        for body in bodies:
            world=slot(body)
            base=f"/World/envs/env_{world}"
            filters[body]=[f"{base}/Object",f"{base}/Table/Thor_table",*self.ground,*links[world]]
            label=body.rsplit("/",1)[-1]
            cluster=sim.fixed_clusters.get(label,body)
            mount=label=="xMateSR5_base"
            tool=any(t in label.lower() for t in ("jaw","finger","gripper","pgia"))
            jaw=any(t in label.lower() for t in ("jaw","finger"))
            unsafe=[not tool,*([not mount]*(1+len(self.ground)))]
            for other in links[world]:
                other_label=other.rsplit("/",1)[-1]
                other_cluster=sim.fixed_clusters.get(other_label,other)
                adjacent=cluster==other_cluster or frozenset((cluster,other_cluster)) in sim.adjacent_clusters
                jaw_pair=jaw and any(t in other_label.lower() for t in ("jaw","finger"))
                unsafe.append(not (mount or adjacent or jaw_pair))
            mask.append(unsafe)
        view_filters=[filters[p] for p in bodies]
        self.capacity=len(bodies)*64
        self.safety=view.create_rigid_contact_view(bodies,view_filters,max_contact_data_count=self.capacity)
        live_bodies=list(self.safety.sensor_paths)
        if live_bodies!=bodies or self.safety.filter_count!=len(view_filters[0]):
            raise RuntimeError("CUDA safety contact view changed the exact ordered filter binding")
        self.bodies=bodies
        self.filters=view_filters
        self.disallowed=torch.as_tensor(mask,device=env.device)
        self.bad=torch.zeros_like(self.disallowed)
        self.overflow=torch.zeros((),dtype=torch.bool,device=env.device)

    def begin(self):
        self.bad.zero_()
        self.overflow.zero_()

    def capture(self):
        _,_,_,_,counts,indices=self.safety.get_contact_data(dt=self.dt)
        counts=counts.to(torch.int32)
        indices=indices.to(torch.int32)
        self.bad |= (counts>0)&self.disallowed
        self.overflow |= ((counts>0)&(indices+counts>=self.capacity)).any()

    def read(self,sim):
        if bool(self.overflow):
            raise RuntimeError("GPU safety contact data reached capacity")
        bad=self.bad.detach().cpu().numpy()
        for i,j in zip(*np.nonzero(bad),strict=True):
            a,b=self.bodies[i],self.filters[i][j]
            world=slot(a)
            sim.unsafe[world]=True
            key=(world,*sorted((a,b)))
            if key not in sim.safety_logged:
                sim.safety_logged.add(key)
                sim.contact_events.append({"env":world,"time_s":sim.time_s,"a":a,"b":b,
                                           "unsafe":True,"type":"CUDA_CONTACT_COUNT"})
        force=[view.get_contact_force_matrix(dt=self.dt)[order].norm(dim=-1).detach().cpu().numpy()
               for view,order in self.views]
        if not all(np.isfinite(item).all() for item in force):
            raise RuntimeError("CUDA PhysX returned nonfinite contact readback")
        palm_contact=np.c_[force[0][:,0]>0.,force[1][:,0]>0.]
        table_contact=force[2][:,0]>0.
        support=force[2]>0.
        sim.active_contacts.clear()
        for world in range(self.n):
            root=f"/World/envs/env_{world}"
            target=f"{root}/Object"
            for side,hit in zip(("left","right"),palm_contact[world],strict=True):
                if hit:
                    sim.active_contacts[(world,f"{root}/Robot/ral_{side}_finger",target)]=1
            for other,hit in zip((f"{root}/Table/Thor_table",*self.ground),support[world],strict=True):
                if hit:
                    sim.active_contacts[(world,target,other)]=1
        return {"native_jaw_contact":palm_contact,"native_table_contact":table_contact,
                "native_contact_force_N":np.c_[force[0][:,0],force[1][:,0],force[2][:,0]],
                "native_safety_contact":bad.reshape(self.n,-1).any(axis=1)}


def compare_hold_readback(trace,slot):
    """Compare executor input and native contact readback at the same physical samples."""
    contact_rows=[v for v in trace if v["v_active"][slot] and v["phase"] in ("close","lift","hold")]
    hold=[v for v in contact_rows if v["phase"]=="hold"]
    missed=sum(bool(np.all(v["native_jaw_contact"][slot]) and not np.all(v["v_contacts"][slot]))
               for v in contact_rows)
    used_hold=sum(bool(np.all(v["v_contacts"][slot])) for v in hold)
    native_hold=sum(bool(np.all(v["native_jaw_contact"][slot])) for v in hold)
    native_table=sum(bool(v["native_table_contact"][slot]) for v in hold)
    return {"hold_samples":len(hold),"callback_bilateral_samples":used_hold,
            "native_bilateral_samples":native_hold,"native_table_contact_samples":native_table,
            "missing_callback_bilateral_samples":missed}
