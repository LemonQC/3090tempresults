#!/usr/bin/env python3
"""Train a sensor-only graspability PointNet from committed physical A/D.

CPU by default, so the collector can own the GPU. This is a provisional
supervised model for the fixed-home-pose validation protocol, NOT PPO.
Unknown states, uncommitted batches, and unseen objects are never labels.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ral_depth_observation import DepthCalibration,DepthObservation
from ral_gomp_split import split,validation_ids

ROOT=Path(__file__).resolve().parent
PROOF=ROOT/"reports/vector_benchmark/run_20261211T151219_unx6S3/reference"

def read(p):return json.loads(Path(p).read_text())
def atomic_json(p,data):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,p)

def valid_trial(t):
    def finite_range(k,lo,hi):
        x=t.get(k)
        return isinstance(x,(int,float)) and math.isfinite(x) and lo<=x<=hi
    return (t.get("native_guard") is True and t.get("unsafe_native") is False
            and t.get("initial_support_witness") is True
            and t.get("source_support_witness") is True
            and t.get("replay_support_witness") is True
            and finite_range("reset_position_error_m",0,.003)
            and finite_range("reset_rotation_error_rad",0,math.radians(3)))

def physical_label(s):
    """Recheck trial evidence rather than trust a label string."""
    trials=s.get("trials",[])
    if s.get("source_support_witness") is not True:
        return None
    wrist=next((v for v in s.get("observation",[]) if v.get("camera")=="wrist"),{})
    if wrist.get("pose_sync_ok") is not True or (wrist.get("alignment") or 0)<.95:
        return None
    if [t.get("execution_rank") for t in trials]!=list(range(1,len(trials)+1)):
        return None
    if s.get("label")=="POSITIVE" and s.get("physical_success") is True:
        for t in trials:
            if t.get("status")!="PHYSICAL_GRASP_SUCCESS" or t.get("physical_success") is not True or not valid_trial(t):
                continue
            fields=(("min_hold_lift_m",.08,1.),("max_hold_slip_m",0,.012),
                    ("max_hold_relative_rotation_rad",0,math.radians(15)),("max_hold_support_n",0,.01))
            def within(k,lo,hi):
                x=t.get(k)
                return isinstance(x,(int,float)) and math.isfinite(x) and lo<=x<=hi
            force=t.get("min_hold_finger_forces_n") or []
            if (all(within(*x) for x in fields) and t.get("hold_steps",0)>=80
                    and len(force)==2 and all(isinstance(f,(int,float)) and math.isfinite(f) and f>.1 for f in force)
                    and within("approach_displacement_m",0,.025)):
                return 1
    if s.get("label")=="HARD_BOUNDED" and s.get("physical_success") is False:
        eligible=s.get("eligible_count",0)
        failed={"APPROACH_DISPLACED","NO_BILATERAL_CONTACT","LIFT_OR_HOLD_FAILED"}
        if 2<=eligible<=10 and len(trials)==eligible and all(valid_trial(t) and t.get("status") in failed
                                                        and t.get("physical_success") is False for t in trials):
            return 0
    return None

class GraspabilityPointNet(nn.Module):
    """Shared deployment input: Bx512x3 base-frame metres and validity mask."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,64),
                                   nn.ReLU(),nn.Linear(64,128),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,points,mask):
        # Fixed workspace scaling, not per-object centroid or CAD scale.
        x=(points-points.new_tensor([.54,0.,.15]))/.35
        f=self.encoder(x)
        f=f.masked_fill(~mask[...,None],-1e4).amax(dim=1)
        f=torch.where(mask.any(dim=1,keepdim=True),f,torch.zeros_like(f))
        return self.head(f).squeeze(-1)

def read_sample(root,state,calib,adapter):
    name=state.get("views",{}).get("external")
    if not name:raise ValueError("Missing external archive")
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Archive path outside committed dataset")
    meta=next(v for v in state["observation"] if v["camera"]=="external")
    T=np.asarray(calib.camera_to_base)
    K=np.asarray(meta["intrinsics"])
    R=np.asarray(meta["rotation_ros"])
    p=np.asarray(meta["position_local"])
    if (np.max(np.abs(K-np.array([[calib.fx,0,calib.cx],[0,calib.fy,calib.cy],[0,0,1]])))>1.
            or np.linalg.norm(p-T[:3,3])>.002
            or np.max(np.abs(R-T[:3,:3]))>.005):
        raise ValueError("External camera calibration mismatch")
    with np.load(path,allow_pickle=False) as data:
        # Absolutely no target_points_local, target_mask or segmentation.
        depth=data["depth_m"].astype(np.float32)
    seed=int(hashlib.sha256(state["state_id"].encode()).hexdigest()[:15],16)
    sample=adapter(depth,generator=torch.Generator().manual_seed(seed))
    if not bool(sample["observation_valid"][0]):
        raise ValueError("Invalid external depth")
    return sample["points_base_m"][0],sample["point_valid"][0]

def load_dataset(campaign):
    d=split();allowed={o["object_id"]:o["source_sha256"] for o in d["objects"] if o["split"]=="seen"}
    holdout=validation_ids()
    proof=read(PROOF/"reference_metrics.json")
    assert proof["status"]=="PASS" and proof["sampling"]["status"]=="PASS"
    cal=DepthCalibration.from_json(PROOF/"depth_calibration.json")
    adapter=DepthObservation(cal,width=160,height=120,num_points=512,
        crop_min=proof["crop_min"],crop_max=proof["crop_max"],device="cpu",
        focus_z_range_m=proof["sampling"]["focus_z_range_m"])
    sets={"train":[],"validation":[]}
    skipped=Counter();labels=Counter();objects=Counter();seen_states=set()
    for run in sorted(campaign.glob("run_*/dataset")):
        cp=run/"collection_config.json"
        if not cp.is_file():continue
        config=read(cp)
        if config.get("campaign_protocol")!="gomp_seen_collection_v1" or config.get("executor_protocol")!="ik_waypoint_pregrasp_dls_v3" or config.get("top_k")!=10:
            raise ValueError("Unexpected collection protocol in "+str(run))
        for file in sorted((run/"rounds").glob("round_*.json")):
            for s in read(file)["states"]:
                oid=s["object_id"]
                if oid not in allowed or s["asset_sha256"]!=allowed[oid]:
                    raise ValueError("Unseen or changed asset in training data: "+oid)
                if s["state_id"] in seen_states:raise ValueError("Duplicate state identity")
                seen_states.add(s["state_id"])
                labels[s["label"]]+=1;objects[oid]+=1
                label=physical_label(s)
                if label is None:
                    skipped["unknown_or_insufficient_evidence"]+=1;continue
                try:points,mask=read_sample(run,s,cal,adapter)
                except (OSError,ValueError,KeyError,StopIteration) as exc:
                    skipped[str(exc)[:160]]+=1;continue
                key="validation" if oid in holdout else "train"
                sets[key].append((points,mask,label,oid,s["state_id"]))
    return sets,dict(raw_labels=dict(labels),objects_with_stable_states=dict(objects),rejected=dict(skipped),
                     validation_ids=sorted(holdout),calibration=read(PROOF/"depth_calibration.json"),
                     sampling=proof["sampling"],crop_min=proof["crop_min"],crop_max=proof["crop_max"])

def pack(rows,device):
    return (torch.stack([r[0] for r in rows]).to(device),
            torch.stack([r[1] for r in rows]).to(device),
            torch.tensor([r[2] for r in rows],dtype=torch.float32,device=device))

@torch.no_grad()
def metrics(model,batch):
    p,m,y=batch
    prob=torch.cat([model(p[i:i+128],m[i:i+128]).sigmoid() for i in range(0,len(y),128)])
    pred=prob>=.5
    pos=y==1;neg=y==0
    tpr=float(pred[pos].float().mean());tnr=float((~pred[neg]).float().mean())
    # Mann-Whitney AUC with half credit for ties.
    a=prob[pos];b=prob[neg]
    auc=sum(float(((x[:,None]>b[None]).float()+.5*(x[:,None]==b[None]).float()).sum())
            for x in a.split(128))/(len(a)*len(b))
    return dict(brier=float((prob-y).square().mean()),accuracy=float((pred==pos).float().mean()),
                balanced_accuracy=.5*(tpr+tnr),sensitivity=tpr,specificity=tnr,auroc=auc,
                n=len(y),positive=int(pos.sum()),bounded_negative=int(neg.sum()))

def train(campaign,epochs=20,device="cpu",exploratory=False):
    torch.set_num_threads(2)
    torch.manual_seed(309072)
    data,report=load_dataset(campaign)
    count={k:{str(c):sum(r[2]==c for r in v) for c in (0,1)} for k,v in data.items()}
    coverage={k:{str(c):len({r[3] for r in v if r[2]==c}) for c in (0,1)} for k,v in data.items()}
    report.update(protocol="ral_home_graspability_pointnet_v1",class_counts=count,
                  object_coverage=coverage,ppo_training=False,scope="Provisional home-pose physical-grasp probability; unseen excluded; moving-arm and deployment qualification still required.")
    minimum_validation=2 if exploratory else 3
    report.update(exploratory=exploratory,minimum_validation_per_class=minimum_validation)
    enough=all(count["train"][str(c)]>=12 and coverage["train"][str(c)]>=2 and count["validation"][str(c)]>=minimum_validation for c in (0,1))
    out=campaign/"graspability_training.json"
    live=campaign/"graspability_live.json"
    if not enough:
        report.update(status="WAITING_FOR_PHYSICAL_A_D",minimum_train_per_class=12,
                      minimum_train_objects_per_class=2,minimum_validation_per_class=minimum_validation)
        atomic_json(out,report)
        atomic_json(live,dict(status=report["status"],unix_s=time.time(),class_counts=count,history=[]))
        print("RAL_GRASPABILITY",report["status"],count,flush=True)
        return report
    train_batch=pack(data["train"],device);val=pack(data["validation"],device)
    model=GraspabilityPointNet().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loss_fn=nn.BCEWithLogitsLoss()
    # Refit on the growing immutable bank rather than replaying an optimizer
    # trained against a stale data distribution. Never use unseen to tune.
    generator=torch.Generator().manual_seed(309072)
    best=None;best_brier=float("inf");history=[]
    atomic_json(live,dict(status="TRAINING",epoch=0,epochs=epochs,unix_s=time.time(),class_counts=count,history=[]))
    for epoch in range(epochs):
        model.train()
        index=torch.randperm(len(train_batch[2]),generator=generator).to(device)
        losses=[]
        for ix in index.split(64):
            p,m,y=(v[ix] for v in train_batch)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(p,m),y)
            loss.backward();opt.step();losses.append(float(loss))
        model.eval()
        score=metrics(model,val)
        history.append(dict(epoch=epoch+1,loss=sum(losses)/len(losses),**score))
        atomic_json(live,dict(status="TRAINING",epoch=epoch+1,epochs=epochs,unix_s=time.time(),class_counts=count,history=history))
        if score["brier"]<best_brier:
            best_brier=score["brier"]
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    result=metrics(model,val)
    ids=sorted(r[4] for v in data.values() for r in v)
    digest=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    tmp=campaign/"graspability_model.tmp"
    dest=campaign/"graspability_model.pt"
    torch.save(dict(protocol="ral_home_graspability_pointnet_v1",state_dict=best,
        data_sha256=digest,observation_contract=report,validation=result,
        qualified_for_ppo=False),tmp)
    os.replace(tmp,dest)
    report.update(status="TRAINED_PROVISIONAL",data_sha256=digest,validation=result,history=history,
                  checkpoint=dest.name,qualified_for_ppo=False)
    atomic_json(out,report)
    atomic_json(live,dict(status=report["status"],epoch=epochs,epochs=epochs,unix_s=time.time(),class_counts=count,history=history))
    print("RAL_GRASPABILITY",report["status"],count,result,flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path);p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    p.add_argument("--exploratory",action="store_true",help="Allow a 2-per-class internal validation pilot; never qualify the model for PPO/deployment from that tiny split")
    a=p.parse_args()
    if not 1<=a.epochs<=100:raise ValueError("Invalid epochs")
    train(a.campaign.resolve(),a.epochs,a.device,a.exploratory)
