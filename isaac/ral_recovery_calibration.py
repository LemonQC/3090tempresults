"""Isolated positive-state calibration, never a PPO training or test cohort."""
import json
import math
from collections import Counter,defaultdict
import torch
from ral_dls_motion import rot_error
from ral_graspability_train import physical_label
from ral_gomp_split import sha,validation_ids


@torch.no_grad()
def run_calibration(a,robot,envs,o,rows,guard,reset,wait_settled,world_pose,
                    evaluate,snapshot,support_peak,write,stats,case):
    n=len(envs);device=robot.device;root=a.out.parent
    bank=json.loads(a.ral_recovery_bank.read_text())
    if bank.get("protocol")!="ral_verified_recovery_starts_v1" or bank.get("diagnostic_mode")!="calibration":
        raise ValueError("Wrong positive calibration bank")
    pools=defaultdict(list)
    for rec in bank["positive_records"]:
        if rec["object_id"] in validation_ids() or physical_label(rec)!=1 or sha(rec["source_round"])!=rec["source_round_sha256"]:
            raise ValueError("Unverified positive source")
        g=rec.get("successful_grasp") or {}
        if len(g.get("tcp_local",[]))!=3 or not all(math.isfinite(x) for x in g["tcp_local"]):
            raise ValueError("Missing calibrated local TCP")
        pools[rec["object_id"]].append(rec)
    for row in rows:
        if not pools[row["object_id"]] or any(s["asset_sha256"]!=row["source_sha256"] for s in pools[row["object_id"]]):
            raise ValueError("Positive bank asset mismatch")
    # Keep an explicit finite cohort so later rounds actually repeat states.
    pools={k:v[:3] for k,v in pools.items()}
    total=Counter();by_source=defaultdict(Counter);by_object=defaultdict(Counter)
    plan=dict(protocol="ral_positive_replay_calibration_v1",rounds=a.ral_probe_rounds,worlds=n,
              source_bank_sha256=sha(a.ral_recovery_bank),objects=sorted(pools),
              cohort={k:[s["state_id"] for s in v] for k,v in pools.items()},
              fixed_threshold=.9,vision_threshold=.8,min_distinct_sources=5,
              min_repeats_per_source=2,scope="Development only; fixed candidate replay versus fresh wrist GraspNet")
    write(root/"probe_config.json",plan)
    def cpu(x):return x.detach().cpu().tolist()
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    def replay(pose,joints,requested):
        guard.end();reset(pose,joints,0)
        ready,settle=wait_settled(requested,window_s=.5,timeout_s=6.)
        actual=world_pose()
        dp=(actual[:,:3]-pose[:,:3]).norm(dim=1)
        dr=rot_error(actual[:,3:7],pose[:,3:7]).norm(dim=1)
        dq=(robot.data.joint_pos-joints).abs().amax(1)
        ready &= (dp<=.003)&(dr<=math.radians(3))&(dq<=.04)&guard.table_witness(support_peak)
        settle["accepted"]=cpu(ready)
        return ready,settle,dict(position_m=cpu(dp),rotation_rad=cpu(dr),joint_rad=cpu(dq))
    def verify(folder,mask,kind,parents,seed,settle,fixed=None):
        if not bool(mask.any()):
            folder.mkdir(parents=True,exist_ok=True);write(folder/"states.json",dict(states=[]))
            return {},snapshot()
        rec,snap=evaluate(folder,mask,kind,parents,seed,settle,regression_candidate=fixed)
        result={}
        for state in rec:
            i=envs.index(state["env"])
            if i in result or state["object_id"]!=rows[i]["object_id"]:raise RuntimeError("Calibration state alignment")
            result[i]=state
        return result,snap
    def progress(completed,status):
        fixed=total["fixed_A"]/max(1,total["scheduled"])
        vision=total["vision_A"]/max(1,total["scheduled"])
        repeated=sum(v["scheduled"]>=plan["min_repeats_per_source"] for v in by_source.values())
        gate=bool(completed==a.ral_probe_rounds and repeated>=plan["min_distinct_sources"] and fixed>=.9 and vision>=.8)
        report=dict(protocol=plan["protocol"],status=status,completed_rounds=completed,
                    planned_rounds=a.ral_probe_rounds,counts=dict(total),fixed_success_rate=fixed,
                    vision_success_rate=vision,distinct_sources=len(by_source),repeated_sources=repeated,
                    calibration_gate_pass=gate,objects={k:dict(v) for k,v in by_object.items()},
                    sources={k:dict(v) for k,v in by_source.items()},formal_ready=False)
        write(root/"probe_progress.json",report)
        return report
    completed=0;progress(0,"RUNNING")
    try:
        for r in range(a.ral_probe_rounds):
            folder=a.out/"paired_probes"/f"round_{r:04d}"
            folder.mkdir(parents=True,exist_ok=False)
            replicas=Counter();selected=[]
            for row in rows:
                oid=row["object_id"];j=replicas[oid];replicas[oid]+=1
                selected.append(pools[oid][(r+j)%len(pools[oid])])
            parents=[s["state_id"] for s in selected]
            pose=tensor([s["pose_local"] for s in selected]);pose[:,:3]+=o
            joints=tensor([s["joint_pos"] for s in selected])
            requested=torch.ones(n,dtype=torch.bool,device=device)
            seed=a.seed+1000+r
            ready,settle,replay1=replay(pose,joints,requested)
            measured=snapshot()
            candidates=[]
            for i,s in enumerate(selected):
                g=dict(s["successful_grasp"])
                g["tcp"]=cpu(tensor(g["tcp_local"])+o[i])
                candidates.append(g)
            fixed,_=verify(folder/f"fixed_{r:04d}",ready,"calibration_fixed",parents,seed,settle,
                          {"calibration_per_world":candidates})
            ready2,settle2,replay2=replay(measured["pose"],measured["joints"],ready)
            vision,_=verify(folder/f"vision_{r:04d}",ready2,"calibration_vision",parents,seed,settle2)
            ledger=[]
            for i,s in enumerate(selected):
                f=physical_label(fixed[i]) if i in fixed else None
                v=physical_label(vision[i]) if i in vision else None
                count=Counter(scheduled=1,fixed_replay=int(ready[i]),vision_replay=int(ready2[i]),
                              fixed_A=int(f==1),vision_A=int(v==1),both_A=int(f==1 and v==1),
                              fixed_U=int(f is None),vision_U=int(v is None),vision_D=int(v==0))
                total.update(count);by_source[s["state_id"]].update(count);by_object[s["object_id"]].update(count)
                ledger.append(dict(env=envs[i],source_state_id=parents[i],object_id=s["object_id"],
                                   fixed_state_id=fixed[i]["state_id"] if i in fixed else None,
                                   vision_state_id=vision[i]["state_id"] if i in vision else None,
                                   fixed_label="A" if f==1 else "U",vision_label="A" if v==1 else "D" if v==0 else "U",
                                   fixed_replay=bool(ready[i]),vision_replay=bool(ready2[i])))
            write(folder/"calibration_ledger.json",dict(round=r,seed=seed,rows=ledger,fixed_replay=replay1,vision_replay=replay2))
            completed=r+1
            print("RAL_POSITIVE_CALIBRATION",completed,json.dumps(dict(total)),flush=True)
            progress(completed,"RUNNING")
        report=progress(completed,"COMPLETE")
        report["status"]="GRASP_CALIBRATION_COMPLETE"
        write(a.out/"summary.json",report)
        return 0
    except BaseException:
        progress(completed,"FAILED")
        raise
    finally:case.close()
