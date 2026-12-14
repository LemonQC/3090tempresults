"""Small matched physical experiment: direct/no-op versus short sensor-guided sweep.

This is training-data discovery, NOT a learned PPO result or an official
Seen/Unseen evaluation. Each branch uses the same per-world measured
initial state and inference seed. Direct A/U are not relabeled as hard.
"""
import json
import math
import os
from collections import Counter,defaultdict
from pathlib import Path
import torch
from ral_depth_observation import DepthCalibration,DepthObservation
from ral_dls_motion import rot_error
from ral_graspability_train import physical_label,PROOF
from ral_gomp_split import sha,validation_ids


@torch.no_grad()
def run(a,sim,robot,obj,ctl,cameras,envs,order,o,rows,dt,guard,reset,
        wait_settled,world_pose,local_pose,clearance,bounds,stable,physics,jaw,
        grasp_phase,evaluate,snapshot,support_peak,write,stats,progress_context,case):
    root=a.out.parent;device=robot.device;n=len(envs)
    if n not in (8,16) or any((e,"external") not in cameras or (e,"wrist") not in cameras for e in envs):
        raise ValueError("Paired probe requires 8/16 native-camera worlds")
    mode=os.environ.get("RAL_RECOVERY_DIAGNOSTIC_MODE","")
    if mode=="calibration":
        from ral_recovery_calibration import run_calibration
        return run_calibration(a,robot,envs,o,rows,guard,reset,wait_settled,world_pose,
            evaluate,snapshot,support_peak,write,stats,case)
    if mode not in ("","recovery"):raise ValueError("Invalid recovery diagnostic mode")
    bank=json.loads(a.ral_recovery_bank.read_text())
    if mode=="recovery" and bank.get("diagnostic_mode")!="recovery":
        raise ValueError("Recovery diagnostic requires its isolated source bank")
    pools=defaultdict(list)
    if bank.get("protocol")!="ral_verified_recovery_starts_v1":raise ValueError("Invalid source bank")
    for rec in bank["records"]:
        if rec["object_id"] in validation_ids() or physical_label(rec)!=0 or sha(rec["source_round"])!=rec["source_round_sha256"]:
            raise ValueError("Unverified initial D state")
        pools[rec["object_id"]].append(rec)
    for row in rows:
        if not pools[row["object_id"]] or any(rec["asset_sha256"]!=row["source_sha256"] for rec in pools[row["object_id"]]):
            raise ValueError("Asset mismatch in start bank")
    cal=DepthCalibration.from_json(PROOF/"depth_calibration.json")
    proof=json.loads((PROOF/"reference_metrics.json").read_text())
    # Native resolution here; no actor access to object masks, pose or CAD.
    depth=DepthObservation(cal,width=640,height=480,num_points=512,
        crop_min=proof["crop_min"],crop_max=proof["crop_max"],device=device)
    from isaaclab.utils.math import quat_from_matrix
    down=quat_from_matrix(torch.tensor([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,-1.]],device=device).expand(n,-1,-1))
    def t(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    def cpu(x):return x.detach().cpu().tolist()
    def boolean(x):return bool(x)
    def displacement(p,q):
        return (p[:,:3]-q[:,:3]).norm(dim=1),rot_error(p[:,3:7],q[:,3:7]).norm(dim=1)
    home=o+t([.56,0.,.30])
    all_worlds=torch.ones(n,dtype=torch.bool,device=device)
    def replay(pose,joints,requested):
        guard.end()
        reset(pose,joints,0)
        ready,settle=wait_settled(requested,window_s=.5,timeout_s=6.)
        dp,dr=displacement(world_pose(),pose)
        jerr=(robot.data.joint_pos-joints).abs().amax(1)
        ready &= (dp<=.003)&(dr<=math.radians(3))&(jerr<=.04)&guard.table_witness(support_peak)
        settle["accepted"]=cpu(ready)
        return ready,settle,dict(dp_m=cpu(dp),dr_rad=cpu(dr),joint_error=cpu(jerr))
    def targets(directions,requested,variant):
        sim.render()
        zimages=[]
        for e in envs:
            cam=cameras[e,"external"];cam.update(dt,force_recompute=True)
            zimages.append(cam.data.output["distance_to_image_plane"][0,...,0])
        metric=depth.metric_depth(torch.stack(zimages))
        pc,mask=depth.dense(metric)
        # Estimate the object from the calibrated tabletop crop while
        # the arm is above 0.26 m. Use native partial surface only.
        fg=mask&(pc[...,2]>.006)&(pc[...,2]<.20)&(pc[...,0]>.23)&(pc[...,0]<.89)&(pc[...,1].abs()<.30)
        d=directions
        side=torch.stack((-d[:,1],d[:,0]),1)
        along=(pc[...,:2]*d[:,None]).sum(-1)
        across=(pc[...,:2]*side[:,None]).sum(-1)
        counts=fg.sum(1)
        def quant(v,frac):
            ordered=v.masked_fill(~fg,float("inf")).sort(dim=1).values
            idx=((counts-1).clamp_min(0).float()*frac).long()
            return ordered.gather(1,idx[:,None])[:,0]
        lo=quant(along,.08);hi=quant(along,.90)
        cy=quant(across,.50);height=quant(pc[...,2],.65 if variant==0 else .85)
        ok=requested&(counts>=32)&torch.isfinite(lo)&torch.isfinite(hi)&torch.isfinite(cy)&torch.isfinite(height)
        margin=.060
        near_xy=d*(lo-margin)[:,None]+side*cy[:,None]
        # Different short endpoint budgets, rather than repeatedly
        # moving for 120 PPO steps after a potentially favorable state.
        travel=(hi-lo).clamp(.012,.14)*(.30 if variant==0 else .65)+margin
        end_xy=near_xy+d*travel[:,None]
        z=(height+.012).clamp(.038,.15)
        near=torch.cat((near_xy,z[:,None]),1)+o
        end=torch.cat((end_xy,z[:,None]),1)+o
        def in_workspace(p):
            p=p-o
            return (p[:,0]>=.22)&(p[:,0]<=.89)&(p[:,1].abs()<=.30)&torch.isfinite(p).all(1)
        ok &= in_workspace(near)&in_workspace(end)
        near=torch.where(ok[:,None],near,home)
        end=torch.where(ok[:,None],end,home)
        high=near.clone();high[:,2]=torch.maximum(high[:,2],torch.full_like(z,.28))
        return ok,high,near,end,counts

    def indexed(records):
        result={}
        for rec in records:
            i=envs.index(rec["env"])
            if i in result or rec["object_id"]!=rows[i]["object_id"]:raise RuntimeError("Probe state alignment")
            result[i]=rec
        return result

    def verify(folder,mask,kind,parents,seed,settle):
        settle=dict(settle,accepted=cpu(mask))
        if bool(mask.any()):
            rec,snap=evaluate(folder,mask,kind,parents,seed,settle)
        else:
            folder.mkdir(parents=True,exist_ok=True)
            write(folder/"states.json",dict(states=[]))
            rec=[];snap=snapshot()
        return indexed(rec),snap

    totals=Counter();objects=defaultdict(Counter)
    case.guard=guard
    plan=dict(protocol="ral_matched_short_probe_v2" if mode=="recovery" else "ral_matched_short_probe_v1",rounds=a.ral_probe_rounds,worlds=n,
        source_bank_sha256=sha(a.ral_recovery_bank),assets=sorted(pools),
        direct_and_intervention_same_seed=True,scope=("Discovery, not PPO; matched start, duration-matched idle branch plus settling overhead." if mode=="recovery" else "Discovery, not PPO; matched initial state, no equal-duration idle control."),
        directions=["+x","-x","+y","-y"],short_travel_variants=2,diagnostic_mode=mode or None,
        pregrasp_planner="bounded_direct_and_high_route" if mode else "legacy")
    write(root/"probe_config.json",plan)
    def save_progress(rounds,status):
        write(root/"probe_progress.json",dict(protocol=plan["protocol"],status=status,completed_rounds=rounds,
            planned_rounds=a.ral_probe_rounds,totals=dict(totals),objects={k:dict(v) for k,v in objects.items()},
            videos=case.saved))
    save_progress(0,"RUNNING")
    try:
        for r in range(a.ral_probe_rounds):
            folder=a.out/"paired_probes"/f"round_{r:04d}"
            folder.mkdir(parents=True,exist_ok=False)
            progress_context.update(round=r,batch="paired_probe")
            selected=[];replicas=Counter();directions=[]
            for row in rows:
                oid=row["object_id"];j=replicas[oid];replicas[oid]+=1
                selected.append(pools[oid][(r+j)%len(pools[oid])])
                directions.append(((1,0),(-1,0),(0,1),(0,-1))[(r+j)%4])
            pose=t([rec["pose_local"] for rec in selected]);pose[:,:3]+=o
            joints=t([rec["joint_pos"] for rec in selected])
            parents=[rec["state_id"] for rec in selected]
            seed=a.seed+1000+r
            ready,settle,replay_log=replay(pose,joints,all_worlds)
            direct,initial=verify(folder/f"direct_{r:04d}",ready,"probe_direct",parents,seed,settle)
            # Only fresh, fully qualified direct D is a hard start.
            dmask=torch.tensor([i in direct and physical_label(direct[i])==0 for i in range(n)],device=device,dtype=torch.bool)
            ready2,settle2,matched=replay(initial["pose"],initial["joints"],dmask)
            start=snapshot()
            intervention_start_steps=stats["physics_steps"]
            ok,high,near,end,foreground=targets(t(directions),ready2,r//4%2)
            choices=torch.where(ok)[0].cpu().tolist()
            # Prefer 048, which has demonstrated physical recoverability,
            # but rotate video attempts across the other objects as well.
            if choices:
                preferred=[i for i in choices if rows[i]["object_id"]=="gomp_seen_048"] if r%2==0 else choices
                i=(preferred or choices)[r%len(preferred or choices)]
                case.start_probe(direct[i],start,i,f"{root.name}:{r}:{envs[i]}")
            start_pose=world_pose().clone()
            guard.begin();case.contact_peak.zero_();case.steps=0
            jaw(0.,ok)
            for _ in range(round(.5/dt)):physics()
            alive=ok&~guard.faults()
            alive,stage1=grasp_phase("probe_high",high,down,alive,80)
            alive,stage2=grasp_phase("probe_precontact",near,down,alive,80)
            pre=world_pose().clone();pre_dp,pre_dr=displacement(start_pose,pre)
            alive &= (pre_dp<.003)&(pre_dr<math.radians(3))
            admitted=alive.clone()
            case.track_contact=True
            alive,stage3=grasp_phase("probe_short_sweep",end,down,alive,80)
            case.track_contact=False
            touched=case.contact_peak>.1
            moved=world_pose().clone()
            dp,dr=displacement(pre,moved)
            effect=alive&touched&((dp>=.004)|(dr>=math.radians(5)))
            now,q,_=ctl.tcp_pose()
            retreat=now.clone();retreat[:,2]=torch.maximum(retreat[:,2],torch.full((n,),.29,device=device))
            alive,stage4=grasp_phase("probe_withdraw",retreat,q,alive,80)
            alive,stage5=grasp_phase("probe_return_home",home,down,alive,80)
            jaw(.04,alive)
            for _ in range(round(.6/dt)):physics()
            alive &= ~guard.faults()
            guard.end()
            settled,settle3=wait_settled(alive,window_s=.5,timeout_s=6.)
            settled &= guard.table_witness(support_peak)
            end_dp,end_dr=displacement(start_pose,world_pose())
            changed=effect&((end_dp>=.004)|(end_dr>=math.radians(5)))
            intervention_ticks=(stats["physics_steps"]-intervention_start_steps)//n
            if case.recorder is not None and not bool((settled&changed)[case.slot]):
                case.discard("No safe lasting contact-induced change")
            # Even unchanged safe endpoints are evaluated; they are
            # useful for measuring baseline repeatability, but NOT motion wins.
            post,_=verify(folder/f"intervention_{r:04d}",settled,"probe_intervention",
                [direct[i]["state_id"] if i in direct else None for i in range(n)],seed,settle3)
            case.close()
            # Preserve intervention evidence before any subsequent idle
            # simulation or evaluator activity.
            intervention_contact_peak=case.contact_peak.clone()
            idle={};idle_log=None;idle_extra_ticks=0
            if mode=="recovery":
                # Restore the same measured direct snapshot, do not issue any
                # manipulation command, then run the same number of physics ticks.
                idle_ready,idle_settle,idle_log=replay(initial["pose"],initial["joints"],ready2)
                guard.begin()
                for _ in range(intervention_ticks if bool(idle_ready.any()) else 0):physics()
                idle_ready &= ~guard.faults()
                guard.end()
                before_idle_settle=stats["physics_steps"]
                idle_ready,idle_settle=wait_settled(idle_ready,window_s=.5,timeout_s=6.)
                idle_extra_ticks=(stats["physics_steps"]-before_idle_settle)//n
                idle_ready &= guard.table_witness(support_peak)
                idle,_=verify(folder/f"idle_{r:04d}",idle_ready,"probe_idle",
                    [direct[i]["state_id"] if i in direct else None for i in range(n)],seed,idle_settle)
            ledger=[]
            for i,oid in enumerate(row["object_id"] for row in rows):
                dl=physical_label(direct[i]) if i in direct else None
                pl=physical_label(post[i]) if i in post else None
                recovered=dl==0 and pl==1 and bool(changed[i])
                row=dict(env=envs[i],object_id=oid,source_state_id=parents[i],
                    direct_state_id=direct[i]["state_id"] if i in direct else None,
                    intervention_state_id=post[i]["state_id"] if i in post else None,
                    direct_label="A" if dl==1 else "D" if dl==0 else "U",
                    intervention_label="A" if pl==1 else "D" if pl==0 else "U",
                    direct_replay=bool(ready[i]),matched_replay=bool(ready2[i]),precontact=bool(admitted[i]),
                    safe_endpoint=bool(settled[i]),direction=list(directions[i]),contact=bool(touched[i]),
                    contact_peak_n=float(intervention_contact_peak[i]),endpoint_translation_m=float(end_dp[i]),
                    endpoint_rotation_deg=float(torch.rad2deg(end_dr[i])),motion_effect=bool(changed[i]),
                    recovery=bool(recovered),continuous_recovery=bool(recovered and post[i]["first_success_rank"]==1
                        and post[i]["success_evidence"].get("initial_state_reused") is True))
                if mode=="recovery":
                    il=physical_label(idle[i]) if i in idle else None
                    row.update(idle_evaluated=i in idle,idle_label="A" if il==1 else "D" if il==0 else "U",
                               idle_state_id=idle[i]["state_id"] if i in idle else None,
                               controlled_recovery=bool(recovered and il==0))
                ledger.append(row)
                count=Counter(scheduled=1,direct_replay=int(row["direct_replay"]),matched_replay=int(row["matched_replay"]),
                    direct_A=int(dl==1),direct_D=int(dl==0),direct_U=int(dl is None),
                    precontact=int(row["precontact"]),safe_endpoint=int(row["safe_endpoint"]),
                    contact=int(row["contact"]),motion=int(row["motion_effect"]),
                    post_A=int(pl==1),post_D=int(pl==0),post_U=int(pl is None),
                    recovery=int(row["recovery"]),continuous=int(row["continuous_recovery"]))
                if mode=="recovery":
                    count.update(idle_evaluated=int(row["idle_evaluated"]),idle_A=int(row["idle_label"]=="A"),
                                 idle_D=int(row["idle_label"]=="D"),controlled_recovery=int(row["controlled_recovery"]))
                totals.update(count);objects[oid].update(count)
            write(folder/"pair_ledger.json",dict(round=r,seed=seed,rows=ledger,direct_replay=replay_log,
                matched_replay=matched,idle_replay=idle_log,intervention_ticks=intervention_ticks,
                idle_extra_settling_ticks=idle_extra_ticks,foreground_pixels=cpu(foreground),stages=[stage1,stage2,stage3,stage4,stage5]))
            save_progress(r+1,"RUNNING")
            print("RAL_PAIRED_PROBE",r+1,json.dumps(dict(totals)),flush=True)
        save_progress(a.ral_probe_rounds,"COMPLETE")
        write(a.out/"summary.json",dict(status="PAIRED_PROBE_COMPLETE",rounds=a.ral_probe_rounds,counts=dict(totals),formal_ready=False))
        return 0
    except BaseException:
        completed=len(list((a.out/"paired_probes").glob("round_*/pair_ledger.json")))
        save_progress(completed,"FAILED")
        raise
    finally:
        case.track_contact=False
        case.close()
