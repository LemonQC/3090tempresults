"""Native PhysX batch contact monitor for SR5 (simulation only).
Exact slot bindings, no CPU loop during physics stepping. Unknown bindings
or overflow are fatal, never treated as physical graspability evidence.
"""
import re
import torch


def slot(path):
    m=re.search(r"/env_(\d+)(?:/|$)",str(path))
    if not m:
        raise RuntimeError("No environment slot in "+str(path))
    return int(m[1])


class NativeGuard:
    def __init__(self, robot, obj, stage, dt, joint_rows, table_body_paths=None):
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Usd, UsdPhysics
        self.device=robot.device
        self.dt=dt
        self.n=robot.num_instances
        root=SimulationManager.get_physics_sim_view()
        robot_paths=list(robot.root_physx_view.prim_paths)
        obj_paths=list(obj.root_physx_view.prim_paths)
        ids=[slot(p) for p in robot_paths]
        self.ids=ids
        if len(ids)!=self.n or len(set(ids))!=self.n:
            raise RuntimeError("Robot view is not a one-to-one batch")
        targets={slot(p):str(p) for p in obj_paths}
        links={slot(paths[0]):list(map(str,paths)) for paths in robot.root_physx_view.link_paths}
        if set(targets)!=set(ids) or set(links)!=set(ids):
            raise RuntimeError("Native object/robot slot binding differs")
        parents={}
        def find(x):
            parents.setdefault(x,x)
            while parents[x]!=x:
                x=parents[x]
            return x
        for j in joint_rows:
            find(j["parent"]);find(j["child"])
            if j["kind"]=="fixed":
                parents[find(j["child"])]=find(j["parent"])
        adjacent={frozenset((find(j["parent"]),find(j["child"]))) for j in joint_rows}
        ground=[p for p in ("/World/GroundPlane/GroundPlane/CollisionMesh",
                            "/World/GroundPlane/GroundPlane/CollisionPlane") if stage.GetPrimAtPath(p).IsValid()]
        tables={}
        for e in ids:
            # The legacy GOMP scene uses env_0/..., the shared collector
            # uses env_000000/...; derive exact paths from the articulation.
            prefix=str(robot_paths[ids.index(e)]).split("/Robot",1)[0]
            table=stage.GetPrimAtPath(prefix+"/Table")
            if not table.IsValid():
                raise RuntimeError("Missing table for "+prefix)
            colliders=[]
            for prim in Usd.PrimRange(table,Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                parent=prim
                while parent.IsValid() and str(parent.GetPath()).startswith(str(table.GetPath())):
                    if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                        break
                    parent=parent.GetParent()
                colliders.append(str(parent.GetPath()) if parent.IsValid() and parent.HasAPI(UsdPhysics.RigidBodyAPI)
                                 and str(parent.GetPath()).startswith(str(table.GetPath())) else str(prim.GetPath()))
            tables[e]=sorted(set(colliders))+ground
            if not tables[e]:
                raise RuntimeError("No table/support collider in "+prefix)
        # The historical 3090 GPU audit verified /Table/Thor_table using the
        # native rigid-body view. Prefer that authoritative body binding when
        # it is available rather than discovering collision shape paths.
        if table_body_paths is not None:
            physical={slot(p):str(p) for p in table_body_paths}
            if set(physical)!=set(ids) or len(table_body_paths)!=self.n:
                raise RuntimeError("Physical table view does not cover each environment")
            tables={e:[physical[e],*ground] for e in ids}
        self.tables=tables
        counts={len(tables[e])-len(ground) for e in ids}
        if len(counts)!=1 or min(counts)<1:
            raise RuntimeError("Expected uniform nonempty table filters")
        self.table_filter_count=counts.pop()
        def pair(sensors,filters,patterns=None):
            view=root.create_rigid_contact_view(*patterns) if patterns is not None else root.create_rigid_contact_view(sensors,filters)
            seen=list(map(str,view.sensor_paths))
            if set(seen)!=set(sensors) or len(seen)!=len(sensors) or view.filter_count!=len(filters[0]):
                raise RuntimeError("Contact view binding mismatch: "+str(sensors[:1]))
            order=torch.as_tensor([seen.index(p) for p in sensors],device=self.device)
            return view,order
        # Use the previously validated broadcast wildcard filter API for the
        # standard legacy scene. Exact per-body lists remain necessary for
        # the full robot safety monitor and nonstandard scene layouts.
        prefix="/World/envs/env_*"
        def canonical(paths,suffix):
            return all(re.fullmatch(r"/World/envs/env_\d+"+re.escape(suffix),p) for p in paths)
        target_paths=[targets[e] for e in ids]
        legacy=canonical(target_paths,"/Object") and canonical([tables[e][0] for e in ids],"/Table/Thor_table") and all(tables[e][1:]==ground for e in ids)
        self.grip=[]
        for side in ("left","right"):
            sensors=[]
            for e in ids:
                found=[p for p in links[e] if p.rsplit("/",1)[-1]=="ral_"+side+"_finger"]
                if len(found)!=1:
                    raise RuntimeError("Cannot bind calibrated jaw "+side)
                sensors.append(found[0])
            suffix="/Robot/ral_"+side+"_finger"
            patterns=(prefix+suffix,[prefix+"/Object"]) if legacy and canonical(sensors,suffix) else None
            self.grip.append(pair(sensors,[[targets[e]] for e in ids],patterns))
        support_patterns=(prefix+"/Object",[prefix+"/Table/Thor_table",*ground]) if legacy else None
        self.support=pair(target_paths,[tables[e] for e in ids],support_patterns)
        bodies=[];filters=[];disallowed=[]
        for e in ids:
            for p in links[e]:
                label=p.rsplit("/",1)[-1];group=find(label)
                mount=label in ("world","xMateSR5_base") or group==find("xMateSR5_base")
                finger=("finger" in label.lower() or "jaw" in label.lower())
                bodies.append(p)
                filters.append([targets[e],*tables[e],*links[e]])
                allowed_self=[]
                for other in links[e]:
                    ol=other.rsplit("/",1)[-1];og=find(ol)
                    jaw_pair=finger and ("finger" in ol.lower() or "jaw" in ol.lower())
                    allowed_self.append(group==og or frozenset((group,og)) in adjacent or jaw_pair)
                disallowed.append([not finger,*([not mount]*len(tables[e])),*[not x for x in allowed_self]])
        self.capacity=len(bodies)*64
        self.safety=root.create_rigid_contact_view(bodies,filters,max_contact_data_count=self.capacity)
        if list(map(str,self.safety.sensor_paths))!=bodies or self.safety.filter_count!=len(filters[0]):
            raise RuntimeError("Native safety view reordered per-body filters")
        self.disallowed=torch.tensor(disallowed,dtype=torch.bool,device=self.device)
        self.bad_pairs=torch.zeros_like(self.disallowed)
        self.body_paths=bodies
        self.filter_paths=filters
        self.unsafe=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        self.overflow=torch.zeros((),dtype=torch.bool,device=self.device)
        self.active=False
        self.nlinks=len(bodies)//self.n
        self.bindings=dict(worlds=self.n,table_filter_example=tables[ids[0]],robot_links_per_world=self.nlinks,
                           contact_capacity=self.capacity,support_binding="legacy_wildcard" if legacy else "exact_per_body",
                           table_source="native_rigid_body_view" if table_body_paths is not None else "USD_collision_ancestors",
                           support_sensor_example=str(self.support[0].sensor_paths[0]),
                           table_filter_count=self.table_filter_count,ground_filter_count=len(ground),
                           scope="native contacts; fixed/adjacent self-pairs excluded; no geometric collision-free guarantee")

    def begin(self):
        self.unsafe.zero_();self.bad_pairs.zero_();self.overflow.zero_();self.active=True

    def end(self):
        self.active=False

    def capture(self):
        if not self.active:return
        _,_,_,_,counts,indices=self.safety.get_contact_data(dt=self.dt)
        counts=counts.to(torch.int32);indices=indices.to(torch.int32)
        bad=(counts>0)&self.disallowed
        self.bad_pairs |= bad
        self.unsafe |= bad.reshape(self.n,-1).any(-1)
        self.overflow |= ((counts>0)&(indices+counts>=self.capacity)).any()

    def faults(self):
        return self.unsafe | self.overflow

    def fault_details(self):
        result={str(e):[] for e in self.ids}
        for i,j in torch.nonzero(self.bad_pairs,as_tuple=False).cpu().tolist():
            a,b=self.body_paths[i],self.filter_paths[i][j]
            result[str(slot(a))].append([a,b])
        return result

    def _force_norms(self,pair):
        view,order=pair
        return view.get_contact_force_matrix(dt=self.dt)[order].norm(dim=-1)

    def support_forces(self):
        # Keep the table and ground separate. Ground support alone never
        # qualifies a tabletop fixture, and neither is ignored during hold.
        return self._force_norms(self.support)

    def table_witness(self, peak):
        # A ground contact or nonfinite native force never qualifies a table
        # fixture. Use the observed maximum across physical settling ticks,
        # not a single possibly sleeping body's instantaneous force.
        if peak.shape != (self.n,self.support[0].filter_count):
            raise RuntimeError("Unexpected support force dimensions")
        return (torch.isfinite(peak).all(dim=1)&
                (peak[:,:self.table_filter_count]>.01).any(dim=1)&
                (peak[:,self.table_filter_count:]<=.01).all(dim=1))

    def support_net_force(self):
        view,order=self.support
        return view.get_net_contact_forces(dt=self.dt)[order].norm(dim=-1)

    def forces(self):
        g=torch.stack([self._force_norms(p)[:,0] for p in self.grip],dim=1)
        support=self.support_forces().amax(dim=1)
        return g,support
