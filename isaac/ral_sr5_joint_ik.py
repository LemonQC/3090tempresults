"""Offline kinematic IK from the calibrated six-revolute SR5 home Jacobian.
No simulator state writes or physical steps in the solver. Validate against
independent PhysX configurations before use. World XYZ, WXYZ quaternion.
"""
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
from ral_dls_motion import rot_error as orientation_error

class JointIK:
    def __init__(self, home, p, q, jac, limits):
        self.home=home.clone()
        self.p=p.clone()
        self.r=matrix_from_quat(q).clone()
        self.limits=limits.clone()
        w=jac[:,3:,:].transpose(1,2)
        norm=w.norm(dim=-1,keepdim=True)
        if not bool(torch.isfinite(jac).all() and ((norm-1).abs()<.02).all()):
            raise ValueError("JointIK requires six unit revolute axes")
        self.w=w/norm
        self.axis_p=p[:,None,:]+torch.cross(self.w,jac[:,:3,:].transpose(1,2),dim=-1)
        self.eye=torch.eye(3,device=p.device,dtype=p.dtype)
        self.eye6=torch.eye(6,device=p.device,dtype=p.dtype)

    def fk(self,q,ids):
        # Product of exponentials, expressed around the measured home pose.
        angles=q-self.home[ids]
        w0=self.w[ids];a0=self.axis_p[ids]
        r=self.eye.expand(len(q),3,3).clone()
        t=torch.zeros_like(q[:,:3])
        ws=[];ps=[]
        for j in range(6):
            w=w0[:,j];a=a0[:,j]
            ws.append((r@w.unsqueeze(-1)).squeeze(-1))
            ps.append((r@a.unsqueeze(-1)).squeeze(-1)+t)
            x,y,z=w.unbind(-1);zero=torch.zeros_like(x)
            k=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(-1,3,3)
            th=angles[:,j,None,None]
            u=self.eye+th.sin()*k+(1-th.cos())*(k@k)
            delta=a-(u@a.unsqueeze(-1)).squeeze(-1)
            t=t+(r@delta.unsqueeze(-1)).squeeze(-1)
            r=r@u
        p=(r@self.p[ids].unsqueeze(-1)).squeeze(-1)+t
        rot=r@self.r[ids]
        w=torch.stack(ws,1);a=torch.stack(ps,1)
        jv=torch.cross(w,p[:,None,:]-a,dim=-1)
        jac=torch.cat((jv,w),-1).transpose(1,2)
        return p,quat_from_matrix(rot),jac

    def solve(self, gp, gq, current, active, *, max_worlds=128, progress=None):
        """Bound solver batches without reducing seed count or IK tolerance.

        All scene worlds still execute physics concurrently. Only offline
        multi-start path admission is split into at most 128 worlds (1024
        seeds) per numerical solve. The original solve is preserved for
        batches at or below this limit.
        """
        n=len(current);dev=current.device
        if len(self.home)!=n or max_worlds<1:
            raise ValueError("Invalid IK batch or chunk size")
        results=[]
        for begin in range(0,n,max_worlds):
            end=min(n,begin+max_worlds)
            idx=torch.arange(begin,end,device=dev)
            if progress is not None:
                progress("ik_chunk_begin",begin=begin,end=end,worlds=n)
            r=self._solve_chunk(gp[begin:end],gq[begin:end],current[begin:end],active[begin:end],idx)
            results.append(r)
            if progress is not None:
                progress("ik_chunk_end",begin=begin,end=end,worlds=n,iterations=r[4],
                         solved=int(r[1].sum()))
        return (*[torch.cat([r[i] for r in results],dim=0) for i in range(4)],
                max(r[4] for r in results))

    def _solve_chunk(self, gp, gq, current, active, idx):
        n=len(current);dev=current.device
        local=torch.arange(n,device=dev)
        # Deterministic alternate initializations, no manipulation heuristics.
        shifts=current.new_tensor([[0,0,0,0,0,0],[0,.45,-.45,0,0,0],
            [0,-.45,.45,0,0,0],[0,0,0,1.2,0,-1.2],[0,0,0,-1.2,0,1.2],
            [.5,0,0,0,0,0],[-.5,0,0,0,0,0]])
        seeds=len(shifts)+1
        ids=idx.repeat_interleave(seeds)
        local_ids=local.repeat_interleave(seeds)
        init=torch.cat((current[:,None,:],self.home[idx,None,:]+shifts[None]),1)
        lo=self.limits[ids,:,0];hi=self.limits[ids,:,1]
        q=init.reshape(-1,6).clamp(min=lo,max=hi)
        pgoal=gp[local_ids];rgoal=gq[local_ids];start=current[local_ids]
        best=q.clone();bc=torch.full((len(q),),float("inf"),device=dev)
        weight=q.new_tensor([1,1,1,.3,.3,.3])
        for k in range(120):
            p,r,j=self.fk(q,ids)
            ep=pgoal-p;er=orientation_error(rgoal,r)
            pe=ep.norm(dim=1);ae=er.norm(dim=1)
            cost=pe+.15*ae
            better=cost<bc
            best=torch.where(better[:,None],q,best);bc=torch.where(better,cost,bc)
            done=(pe<.0015)&(ae<.012)
            if k%8==0 and bool((done.reshape(n,seeds).any(1)|~active).all()):break
            jw=j*weight[None,:,None];jt=jw.transpose(1,2)
            v=torch.cat((ep,er),1)*weight
            sol,info=torch.linalg.solve_ex(jw@jt+.025**2*self.eye6,v.unsqueeze(-1))
            dq=(jt@sol).squeeze(-1)
            dq=torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.18,.18)
            q=torch.where((done|(info!=0)|~active[local_ids])[:,None],q,(q+dq).clamp(min=lo,max=hi))
        p,r,_=self.fk(best,ids)
        pe=(p-pgoal).norm(dim=1);ae=orientation_error(rgoal,r).norm(dim=1)
        ok=(pe<.003)&(ae<.025)&torch.isfinite(best).all(1)
        # Prefer a nearby configuration among valid solutions.
        cost=torch.where(ok,(best-start).norm(dim=1),1e3+pe+ae).reshape(n,seeds)
        sel=local*seeds+cost.argmin(1)
        return best[sel],ok[sel]&active,pe[sel],ae[sel],k+1
