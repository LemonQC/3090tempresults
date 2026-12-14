"""Vectorized visual PPO on the exact V3 collection/verification scene.

Grouped GPU depth at 10 Hz; reserved native-camera worlds provide physical
GraspNet terminal evidence. The actor only sees sensed depth/proprioception.
Recovery requires actual contact, material object change and strict A.
Unverified endpoints are not assigned physical outcome labels.
"""
import json
import math
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus
from ral_depth_observation import DepthCalibration,DepthObservation
from ral_policy_observation import ExternalDepthActorAdapter,MotionContract
from ral_dls_motion import dls_step,qnorm,qmul,rot_error
from ral_graspability_train import physical_label,PROOF
from ral_gomp_split import sha,validation_ids
from ral_ppo_progress import progress,record_update


class VisualActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(3,32),nn.ELU(),nn.Linear(32,64),nn.ELU(),nn.Linear(64,128),nn.ELU())
        self.actor=nn.Sequential(nn.Linear(146,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,6))
        self.critic=nn.Sequential(nn.Linear(32,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,1))
        self.log_std=nn.Parameter(torch.full((6,),math.log(.65)))

    def distribution(self,points,mask,prop):
        points=(points-points.new_tensor([.54,0.,.15]))/.35
        feat=self.encoder(points).masked_fill(~mask[...,None],-1e4).amax(dim=1)
        feat=torch.where(mask.any(dim=1,keepdim=True),feat,torch.zeros_like(feat))
        mean=self.actor(torch.cat((feat,prop),-1))
        return Normal(mean,self.log_std.clamp(-3.,.5).exp().expand_as(mean))

    def value(self,priv):return self.critic(priv).squeeze(-1)

    @staticmethod
    def log_prob(dist,latent):
        # Store the sampled Gaussian latent so saturation does not corrupt
        # the PPO ratio. Executed commands are tanh(latent), then norm-capped.
        return (dist.log_prob(latent)-2*(math.log(2.)-latent-softplus(-2*latent))).sum(-1)


def save_checkpoint(path,model,optimizer,update,config):
    tmp=path.with_suffix(".tmp")
    torch.save(dict(protocol="ral_live_visual_ppo_v1",model=model.state_dict(),optimizer=optimizer.state_dict(),
                    update=update,config=config),tmp)
    os.replace(tmp,path)


@torch.no_grad()
def run(a,sim,robot,obj,ctl,cameras,envs,order,o,rows,dt,guard,
        reset,wait_settled,world_pose,local_pose,clearance,bounds,stable,physics,jaw,
        grasp_phase,evaluate,snapshot,support_peak,write,stats,progress_context):
    root=a.out.parent
    n=len(envs);device=robot.device;updates=a.ral_ppo_updates;horizon=a.ral_ppo_horizon
    samples=json.loads(a.ral_recovery_bank.read_text())
    if samples.get("protocol")!="ral_verified_recovery_starts_v1" or samples.get("diagnostic_mode"):
        raise ValueError("PPO requires the original training bank, not a diagnostic bank")
    pools={}
    for s in samples["records"]:
        if s["object_id"] in validation_ids() or physical_label(s)!=0:
            raise ValueError("Recovery needs strictly verified Seen training D")
        if sha(s["source_round"])!=s["source_round_sha256"]:
            raise RuntimeError("Source committed evidence changed")
        pools.setdefault(s["object_id"],[]).append(s)
    for row in rows:
        if not pools.get(row["object_id"]) or any(s["asset_sha256"]!=row["source_sha256"] for s in pools[row["object_id"]]):
            raise RuntimeError("Missing matched D snapshots for object "+row["object_id"])
    proof=json.loads((PROOF/"reference_metrics.json").read_text())
    cal=DepthCalibration.from_json(PROOF/"depth_calibration.json")
    obs=DepthObservation(cal,width=160,height=120,num_points=512,crop_min=proof["crop_min"],
             crop_max=proof["crop_max"],focus_z_range_m=proof["sampling"]["focus_z_range_m"],device=device)
    motion=MotionContract()
    sub=round(motion.control_period_s/dt)
    if sub<4 or abs(sub*dt-motion.control_period_s)>1e-7:raise RuntimeError("Incompatible physics period")
    rng=np.random.default_rng(a.seed+4321)
    torch.manual_seed(a.seed+4321)
    model=VisualActorCritic().to(device)
    # Start exploration from a measured left-side approach, with a modest
    # initial +x push bias. This is trainable, not a privileged teacher.
    model.actor[-1].bias[0]=.25
    verification_mask=torch.tensor([(e,"wrist") in cameras and (e,"external") in cameras for e in envs],
                                   device=device,dtype=torch.bool)
    verifier_count=int(verification_mask.sum())
    if verifier_count<1:raise RuntimeError("No scheduled physical verification worlds")
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    qhome=robot.data.default_joint_pos.clone()
    qhome[:,ctl.jaw_ids]=.04
    lim=robot.data.soft_joint_pos_limits[:,ctl.arm_ids]
    home_p=o+torch.tensor([.56,0.,.30],device=device)
    from isaaclab.utils.math import quat_from_matrix,matrix_from_quat
    down=quat_from_matrix(torch.tensor([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,-1.]],device=device).expand(n,-1,-1))
    def t(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    def cpu(x):return x.detach().cpu().tolist()
    prior=torch.zeros((n,6),device=device)
    from ral_v3_vector_observation import V3VectorObservation
    vector=None
    def observation():
        if vector is None:raise RuntimeError("Visual renderer has not been qualified")
        points=vector.observe()
        q=robot.data.joint_pos[:,ctl.arm_ids]
        dq=robot.data.joint_vel[:,ctl.arm_ids]
        actor=ExternalDepthActorAdapter.from_points(points,q,dq,prior)
        # Critic knows whether a sampled world will receive the physical
        # terminal verification reward. The actor never receives this flag.
        priv=torch.cat((actor["proprioception"],local_pose(),obj.data.root_vel_w[order],
                        verification_mask[:,None].float()),-1)
        valid=actor["policy_input_valid"]&torch.isfinite(priv).all(1)
        priv=torch.nan_to_num(priv,nan=0.,posinf=0.,neginf=0.)
        return actor["points_base_m"],actor["point_valid"],actor["proprioception"],priv,valid

    def material_change(start,end):
        dp=(end[:,:3]-start[:,:3]).norm(dim=1)
        dr=rot_error(end[:,3:7],start[:,3:7]).norm(dim=1)
        return dp,dr

    def sensor_precontact(active):
        # Fixed sensor-based approach, before the learned action sequence.
        # The robot starts at its calibrated home pose, above the tabletop.
        # Use only measured partial XYZ and known table/workspace geometry.
        pc,mask,_,_,valid=observation()
        z=pc[...,2];table=float(proof["sampling"]["focus_z_range_m"][0])-.006
        fg=mask&(z>table+.006)&(z<table+.20)&(pc[...,0]>.23)&(pc[...,0]<.89)&(pc[...,1].abs()<.30)
        count=fg.sum(1)
        def quantile(values,frac):
            ordered=values.masked_fill(~fg,float("inf")).sort(dim=1).values
            idx=((count-1).clamp_min(0).float()*frac).long()
            return ordered.gather(1,idx[:,None])[:,0]
        x=quantile(pc[...,0],.10)
        y=quantile(pc[...,1],.50)
        h=quantile(z,.60)
        ok=active&valid&(count>=8)&torch.isfinite(x)&torch.isfinite(y)&torch.isfinite(h)
        low=torch.stack(((x-.045).clamp(.23,.85),y.clamp(-.29,.29),(h+.018).clamp(table+.05,table+.14)),1)+o
        # Avoid propagating nonfinite coordinates into the IK batch.
        low=torch.where(ok[:,None],low,home_p)
        high=low.clone();high[:,2]=torch.maximum(high[:,2],torch.full_like(high[:,2],table+.26))
        ok,_=grasp_phase("ppo_sensor_precontact_high",high,down,ok,80)
        ok,_=grasp_phase("ppo_sensor_precontact_low",low,down,ok,80)
        return ok&~guard.faults(),count

    def potential():
        p,_,_=ctl.tcp_pose()
        lo,hi=bounds(world_pose())
        center=(lo+hi)*.5
        # Reach shaping is not a prescribed final pose or a success label.
        distance=(p-center).norm(dim=1)
        return -distance.clamp(0,.6)
    def safe_object():
        p=local_pose();lo,hi=bounds(p)
        return torch.isfinite(p).all(1)&(p[:,0]>.17)&(p[:,0]<1.12)&(p[:,1].abs()<.34)&(lo[:,2]>-.04)&(hi[:,2]<.40)
    def move(action,active):
        nonlocal prior
        delta=motion.decode(action)
        p0,q0,_=ctl.tcp_pose()
        target_p=p0+delta[:,:3]
        # Conservative fixed workspace; actual finger/table contact is
        # still checked using the native guard every physics tick.
        local=target_p-o
        local=local.clamp(min=t([.19,-.33,.035]),max=t([.91,.33,.43]))
        target_p=local+o
        v=delta[:,3:];angle=v.norm(dim=1,keepdim=True)
        dqrot=torch.cat(((angle/2).cos(),v*torch.sin(angle/2)/angle.clamp_min(1e-9)),1)
        target_q=qnorm(qmul(dqrot,q0))
        good=active.clone()
        # Four 25ms inner feedback updates for 80 Hz native physics.
        stride=max(1,round(.025/dt))
        remaining=sub
        contact=torch.zeros(n,device=device,dtype=torch.bool)
        while remaining:
            k=min(stride,remaining)
            p,q,off=ctl.tcp_pose()
            cur=robot.data.joint_pos[:,ctl.arm_ids]
            inc,ok=dls_step(ctl.jacobian(off),target_p-p,rot_error(target_q,q),max_joint_step=.035)
            good &= ok & ~guard.faults() & (clearance(p,q)>-.003) & safe_object()
            goal=(cur+inc).clamp(min=lim[...,0],max=lim[...,1])
            robot.set_joint_position_target(torch.where(good[:,None],goal,cur),joint_ids=ctl.arm_ids)
            for _ in range(k):physics()
            ff,_=guard.forces()
            contact |= good&torch.isfinite(ff).all(1)&(ff.amax(1)>.1)
            remaining-=k
        prior=torch.where(active[:,None],action,prior)
        p,q,_=ctl.tcp_pose()
        return good&~guard.faults()&(clearance(p,q)>-.003)&safe_object(),contact
    def refit(storage):
        # Executed active transitions only. Early unsafe episodes terminate
        # at the violating action; padded worlds never update the actor.
        p,m,pr,priv,latent,old_log,old_v,reward,valid,done=[torch.stack(storage[k]) for k in
            ("points","mask","prop","priv","latent","log","value","reward","valid","done")]
        adv=torch.zeros_like(reward);last=torch.zeros(n,device=device)
        steps=len(reward)
        for k in reversed(range(steps)):
            nxt=old_v[k+1] if k+1<steps else torch.zeros_like(last)
            nonterminal=(~done[k]).float()
            delta=reward[k]+.99*nxt*nonterminal-old_v[k]
            last=(delta+.99*.95*nonterminal*last)*valid[k].float()
            adv[k]=last
        ret=adv+old_v
        ix=valid.flatten().nonzero().flatten()
        if len(ix)<8:raise RuntimeError("Insufficient actual PPO rollout transitions")
        advantage=adv.flatten()[ix]
        verified=verification_mask[None].expand(steps,-1).flatten()[ix]
        # Equal total objective weight to the reserved physical-reward
        # cohort and the remaining contact-exploration cohort. No fake
        # negative terminal reward for an endpoint that was never checked.
        weights=torch.ones_like(advantage)
        if bool(verified.any()) and bool((~verified).any()):
            weights=torch.where(verified,.5/verified.sum().float(),.5/(~verified).sum().float())
            weights*=len(ix)
        mean=(weights*advantage).sum()/weights.sum()
        std=((weights*(advantage-mean).square()).sum()/weights.sum()).sqrt()
        advantage=(advantage-mean)/std.clamp_min(1e-6)
        # T,N leading dimensions; flatten only the batch dimensions.
        arrays=[p.flatten(0,1)[ix],m.flatten(0,1)[ix],pr.flatten(0,1)[ix],priv.flatten(0,1)[ix],
                latent.flatten(0,1)[ix],old_log.flatten()[ix],ret.flatten()[ix],advantage,weights]
        losses=[]
        with torch.enable_grad():
            for _ in range(4):
                for ids in torch.randperm(len(ix),device=device).split(512 if n>=64 else 128):
                    pc,ma,po,pv,z,ol,r,ad,w=(x[ids] for x in arrays)
                    dist=model.distribution(pc,ma,po)
                    lp=model.log_prob(dist,z)
                    ratio=(lp-ol).clamp(-20,20).exp()
                    avg=lambda x:(w*x).sum()/w.sum().clamp_min(1e-6)
                    pl=-avg(torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad))
                    vl=.5*avg((model.value(pv)-r).square())
                    ent=avg(dist.entropy().sum(-1)) # base Gaussian entropy diagnostic
                    loss=pl+.5*vl-.002*ent
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),.5)
                    optimizer.step()
                    losses.append([float(pl.detach()),float(vl.detach()),float(ent.detach())])
        return np.mean(losses,axis=0).tolist(),int(len(ix))
    config=dict(protocol="ral_live_visual_ppo_v1",worlds=n,updates=updates,horizon=horizon,
        observation="calibrated external RGB-D only; 512 focused points plus arm proprioception and previous action",
        critic="privileged object pose and velocity",action="bounded six-dimensional base Cartesian increments",
        reward="strict A after measured contact/material change +10 (reserved verification worlds only), unsafe -4, time -.01, reach potential, bounded first-contact and movement exploration; unverified endpoints receive no physical outcome label",
        native_verification_worlds=verifier_count,renderer="grouped V3 GPU depth, per-object native parity required",
        exploration="sensor-only left-side precontact and trainable push bias",
        max_manipulation_s=horizon*motion.control_period_s,grasp_budget=a.top_k,
        starts_sha256=sha(a.ral_recovery_bank),objects=sorted(pools),training_only=True,
        physics="same pinned V3 native PhysX scene",policy_resolution=[160,120],
        native_external_camera_resolution=[640,480],graspability_model_use="not used as moving-arm reward before qualification")
    write(root/"ppo_config.json",config)
    total_steps=0;completed=0
    progress(root,phase="initializing",completed_updates=0,planned_updates=updates,environment_steps=0)
    try:
        for update in range(1,updates+1):
            started=time.monotonic()
            progress_context.update(round=update,batch="ppo_rollout")
            choice=[pools[row["object_id"]][int(rng.integers(len(pools[row["object_id"]])))] for row in rows]
            pose=t([s["pose_local"] for s in choice]);pose[:,:3]+=o
            joints=t([s["joint_pos"] for s in choice])
            guard.end()
            reset(pose,joints,0)
            ready,settle=wait_settled(torch.ones(n,device=device,dtype=torch.bool),window_s=.5,timeout_s=6.)
            dp=(world_pose()[:,:3]-pose[:,:3]).norm(dim=1)
            dr=rot_error(pose[:,3:7],world_pose()[:,3:7]).norm(dim=1)
            jerr=(robot.data.joint_pos-joints).abs().amax(1)
            ready &= (dp<=.003)&(dr<=math.radians(3))&(jerr<=.04)&guard.table_witness(support_peak)
            write(root/f"start_{update:05d}.json",dict(states=[s["state_id"] for s in choice],
                    accepted=cpu(ready),position_error_m=cpu(dp),rotation_error_rad=cpu(dr),joint_error=cpu(jerr),
                    support_witness=cpu(guard.table_witness(support_peak)),settling=settle))
            if not bool(ready.any()):raise RuntimeError("No verified D replay passed; no PPO update fabricated")
            if vector is None:
                print("RAL_PPO_VECTOR_RENDERER_SETUP",n,"native cameras",verifier_count,flush=True)
                vector=V3VectorObservation(sim,robot,obj,cameras,envs,order,o,rows,obs,dt,chunk=128)
                qualification=vector.qualify(ready)
                write(root/"renderer_qualification.json",qualification)
                print("RAL_PPO_RENDERER_QUALIFICATION",json.dumps(qualification),flush=True)
                if qualification["status"]!="PASS":raise RuntimeError("V3 visual renderer did not match native depth; inspect qualification")
            initial=world_pose().clone()
            guard.begin();prior.zero_()
            jaw(0.,ready)
            for _ in range(round(.5/dt)):physics()
            alive=ready&~guard.faults()
            alive,foreground_count=sensor_precontact(alive)
            rollout_start=world_pose().clone()
            prep_dp,prep_dr=material_change(initial,rollout_start)
            # Exclude a start accidentally changed by the fixed approach.
            alive &= (prep_dp<.003)&(prep_dr<math.radians(3))
            start_valid=alive.clone()
            touched=torch.zeros(n,device=device,dtype=torch.bool)
            best_movement=torch.zeros(n,device=device)
            if not bool(alive.any()):raise RuntimeError("No safe sensor-guided precontact; inspect physical setup")
            print("RAL_PPO_PRECONTACT",update,"accepted",int(ready.sum()),"active",int(alive.sum()),flush=True)
            storage={k:[] for k in ("points","mask","prop","priv","latent","log","value","reward","valid","done")}
            returns=torch.zeros(n,device=device);length=torch.zeros(n,dtype=torch.long,device=device)
            progress(root,phase="rollout",completed_updates=completed,planned_updates=updates,environment_steps=total_steps)
            active_count=0
            for k in range(horizon):
                pc,ma,prop,priv,valid=observation()
                live=alive&valid
                # If a live frame becomes invalid, terminate the preceding
                # transition instead of bootstrapping through an absent input.
                if k:
                    failed=alive&~valid
                    storage["done"][-1]|=failed
                    storage["reward"][-1]-=4*failed.float()
                    returns-=4*failed.float()
                old=potential()
                dist=model.distribution(pc,ma,prop);latent=dist.sample()
                action=latent.tanh()
                new,contact=move(action,live)
                unsafe=live&~new
                first_contact=contact&~touched&new
                touched |= contact
                dp_now,dr_now=material_change(rollout_start,world_pose())
                movement=((dp_now/.04+dr_now/math.radians(30)).clamp(0.,1.))*touched.float()
                # One bounded exploration bonus; oscillation cannot farm it.
                gain=(movement-best_movement).clamp_min(0.)*new.float()
                best_movement=torch.maximum(best_movement,movement*new.float())
                rew=(-.01+2.*(potential()-old)-.002*action.square().sum(-1))*live.float()-4.*unsafe.float()+.2*first_contact.float()+.5*gain
                rew=torch.nan_to_num(rew,nan=-4.,posinf=-4.,neginf=-4.)
                done=(~new)|(k==horizon-1)
                for name,val in zip(storage,(pc,ma,prop,priv,latent,model.log_prob(dist,latent),model.value(priv),rew,live,done)):
                    storage[name].append(val.clone())
                returns+=rew;length+=live.long();alive=new
                executed=int(live.sum());active_count+=executed
                if not bool(alive.any()):
                    print("RAL_PPO_ROLLOUT",update,k+1,horizon,"all worlds terminated",flush=True)
                    break
                if (k+1)%10==0:
                    progress(root,phase="rollout",completed_updates=completed,planned_updates=updates,environment_steps=total_steps+active_count)
                    print("RAL_PPO_ROLLOUT",update,k+1,horizon,"active",int(alive.sum()),flush=True)
            # Grasp from the *live* manipulated endpoint. Return to the
            # calibrated observation pose without resetting the object.
            progress(root,phase="evaluation",completed_updates=completed,planned_updates=updates,environment_steps=total_steps+active_count)
            before_withdraw=world_pose().clone()
            dp_roll,dr_roll=material_change(rollout_start,before_withdraw)
            changed=touched&((dp_roll>=.004)|(dr_roll>=math.radians(5)))
            # Only reserved native-camera worlds are physically verified.
            # Non-reserved trajectories end with shaping only, never D/U labels.
            scheduled_live=alive&verification_mask
            eligible=scheduled_live.clone()
            now,qq,_=ctl.tcp_pose()
            high=now.clone();high[:,2]=torch.maximum(high[:,2],torch.full_like(high[:,2],.28))
            eligible,_=grasp_phase("ppo_withdraw",high,qq,eligible,80)
            eligible,_=grasp_phase("ppo_return_home",home_p,down,eligible,80)
            jaw(.04,eligible)
            for _ in range(round(.6/dt)):physics()
            eligible &= ~guard.faults()
            guard.end()
            supported,settle=wait_settled(eligible,window_s=.5,timeout_s=4.)
            # Final object change must survive withdrawal and settling.
            endpoint=world_pose().clone()
            dp_end,dr_end=material_change(initial,endpoint)
            recovery_effect=changed&((dp_end>=.004)|(dr_end>=math.radians(5)))
            supported &= guard.table_witness(support_peak)
            settle["accepted"]=cpu(supported)
            folder=a.out/"ppo_episodes"/f"update_{update:05d}"
            folder.mkdir(parents=True,exist_ok=False)
            records=[]
            if bool(supported.any()):
                records,_=evaluate(folder,supported,"ppo_live_endpoint",[s["state_id"] for s in choice],
                                   a.seed+update,settle)
            else:write(folder/"states.json",dict(states=[],reason="No safe settled endpoint"))
            success=torch.zeros(n,device=device,dtype=torch.bool)
            for rec in records:
                i=envs.index(rec["env"])
                if physical_label(rec)==1:success[i]=True
            success &= supported & start_valid & verification_mask
            recovered=success&recovery_effect
            # Late terminal verification/withdrawal outcome is attributed to
            # the last executed manipulation action, not padded transitions.
            for i in range(n):
                if length[i]>0:
                    k=int(length[i])-1
                    terminal=10. if bool(recovered[i]) else (-4. if bool(scheduled_live[i]) and not bool(supported[i]) else 0.)
                    storage["reward"][k][i]+=terminal;returns[i]+=terminal
                    storage["done"][k][i]=True
            write(folder/"ppo_outcome.json",dict(source_ids=[s["state_id"] for s in choice],
                replay_accepted=cpu(ready),manipulation_steps=cpu(length),verified_success=cpu(success),
                safe_endpoint=cpu(supported),actual_physical_successes=int(success.sum()),scheduled_tasks=verifier_count,
                total_training_worlds=n,scheduled_verification=cpu(verification_mask),
                contact_observed=cpu(touched),policy_motion_effect=cpu(changed),endpoint_recovery_effect=cpu(recovery_effect),
                rollout_translation_m=cpu(dp_roll),rollout_rotation_rad=cpu(dr_roll),
                endpoint_translation_m=cpu(dp_end),endpoint_rotation_rad=cpu(dr_end),
                precontact_accepted=cpu(start_valid),foreground_pixels_sampled=cpu(foreground_count),
                genuine_motion_recoveries=int(recovered.sum()),recovered=cpu(recovered),
                continuous_first_rank_successes=sum(bool(recovered[envs.index(r["env"])]) and physical_label(r)==1 and r.get("first_success_rank")==1 and r["success_evidence"].get("initial_state_reused") is True for r in records),
                scope="Training-only sampled verification; physical A without motion evidence is not D-to-A recovery. Unverified endpoints are not failures."))
            progress(root,phase="optimization",completed_updates=completed,planned_updates=updates,environment_steps=total_steps+active_count)
            before_params=torch.cat([p.detach().flatten() for p in model.parameters()])
            loss,used=refit(storage)
            after_params=torch.cat([p.detach().flatten() for p in model.parameters()])
            parameter_change=float((after_params-before_params).norm())
            if not math.isfinite(parameter_change) or parameter_change<=0:
                raise RuntimeError("No finite PPO parameter update")
            write(folder/"optimizer_evidence.json",dict(parameter_l2_change=parameter_change,actual_transitions=used,
                policy_loss=loss[0],value_loss=loss[1],base_gaussian_entropy=loss[2]))
            if used!=active_count:raise RuntimeError("PPO transition accounting mismatch")
            total_steps+=used
            elapsed=time.monotonic()-started
            save_checkpoint(root/"policy.pt",model,optimizer,update,config)
            record_update(root,update=update,planned_updates=updates,environment_steps=total_steps,
                environment_steps_s=used/max(elapsed,1e-6),mean_episode_return=float(returns[start_valid].mean()) if bool(start_valid.any()) else None,
                mean_episode_length_steps=float(length[start_valid].float().mean()) if bool(start_valid.any()) else None,
                policy_loss=loss[0],value_loss=loss[1],entropy=loss[2],physical_successes=int(success.sum()),physical_tasks=verifier_count,
                recovery_successes=int(recovered.sum()),recovery_tasks=verifier_count)
            completed=update
            print("RAL_PPO_UPDATE",update,"steps",total_steps,"physical grasps",int(success.sum()),"motion recoveries",int(recovered.sum()),"/",verifier_count,"contact worlds",int(touched.sum()),"loss",loss,flush=True)
        write(a.out/"summary.json",dict(status="VISUAL_PPO_COMPLETE",updates=completed,environment_steps=total_steps,formal_ready=False))
        return 0
    except BaseException:
        write(root/"ppo_error.json",dict(traceback=traceback.format_exc()))
        progress(root,phase="failed",completed_updates=completed,planned_updates=updates,environment_steps=total_steps)
        raise

def self_test():
    """Actual PyTorch gradient and action-contract smoke test, no simulated metrics."""
    torch.manual_seed(309173)
    model=VisualActorCritic()
    pc=torch.randn(8,512,3)*.03+torch.tensor([.54,0.,.15])
    mask=torch.ones((8,512),dtype=torch.bool)
    prop=torch.zeros(8,18);priv=torch.zeros(8,32)
    opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    with torch.no_grad():
        dist=model.distribution(pc,mask,prop);z=dist.sample()
        old=model.log_prob(dist,z)
        value=model.value(priv)
    dist=model.distribution(pc,mask,prop)
    ratio=(model.log_prob(dist,z)-old).exp()
    assert torch.allclose(ratio,torch.ones_like(ratio),atol=1e-6)
    a=MotionContract().decode(z.tanh())
    assert bool((a[:,:3].norm(dim=1)<=.010001).all() and (a[:,3:].norm(dim=1)<=.030001).all())
    loss=-model.log_prob(dist,z).mean()+.5*(model.value(priv)-1).square().mean()
    before=torch.cat([p.detach().flatten() for p in model.parameters()])
    opt.zero_grad();loss.backward();opt.step()
    after=torch.cat([p.detach().flatten() for p in model.parameters()])
    assert bool(torch.isfinite(after).all()) and float((after-before).norm())>0
    print("PASS visual actor/critic, squashed action log probability, actual optimizer parameter update (CPU regression only)",flush=True)

if __name__=="__main__":self_test()
