"""Bridge the existing continuous recovery recorder to native V3 probe execution.

Only small scripted *training-data discovery* probes use this bridge.
These clips must never be presented as learned PPO successes.
"""
import math
from pathlib import Path
import numpy as np
import torch
from ral_graspability_train import physical_label,valid_trial
from ral_grasp_validation_contract import make_job,result_label
from ral_recovery_video import RecoveryVideoRecorder,VideoIdentity,_eligible_metadata,MAX_VIDEOS


class ProbeVideo:
    enabled=False  # Do not enter the historical CaseVideo recording branches.
    active=False

    def __init__(self,a,sim,cameras,envs,rows,dt,robot,ctl,o,contract_hash,stats):
        self.a,self.sim,self.cameras,self.envs,self.rows=a,sim,cameras,envs,rows
        self.dt,self.robot,self.ctl,self.o,self.contract_hash,self.stats=dt,robot,ctl,o,contract_hash,stats
        self.generation=0;self.recorder=None;self.slot=None;self.final_job=None
        self.phase="initial";self.steps=0;self.guard=None;self.track_contact=False
        self.contact_peak=torch.zeros(len(envs),device=robot.device)
        self.saved=[]
        # .../<checkout>/unified_4090/recovery_probe/run_*/dataset
        self.gallery=a.out.parent.parent.parent/"recovery_gallery"

    def tick(self):return self.stats["physics_steps"]//len(self.envs)

    def snapshot_dict(self,snap,i):
        p=snap["pose"][i].detach().clone();p[:3]-=self.o[i]
        cpu=lambda x:x.detach().cpu().tolist()
        return dict(object_pose_base_wxyz=cpu(p),object_velocity=cpu(snap["vel"][i]),
            arm_joint_position=cpu(snap["joints"][i,self.ctl.arm_ids]),
            arm_joint_velocity=cpu(snap["jvel"][i,self.ctl.arm_ids]),
            jaw_position=cpu(snap["joints"][i,self.ctl.jaw_ids]))

    def record_snapshot(self,state):
        def select(values,ids):return [values[j] for j in ids]
        return dict(object_pose_base_wxyz=state["pose_local"],object_velocity=state["object_velocity"],
            arm_joint_position=select(state["joint_pos"],self.ctl.arm_ids),
            arm_joint_velocity=select(state["joint_velocity"],self.ctl.arm_ids),
            jaw_position=select(state["joint_pos"],self.ctl.jaw_ids))

    def job_report(self,state,*,snapshot=None):
        label=physical_label(state)
        if label not in (0,1):raise ValueError("Unqualified physical state")
        job=make_job(asset_id=state["object_id"],asset_sha256=state["asset_sha256"],
            scene_contract_sha256=self.contract_hash,
            snapshot=self.record_snapshot(state) if snapshot is None else snapshot,candidate_budget=self.a.top_k)
        trial_list=[]
        # A D report has all eligible physical trials; A for a clip is the
        # first live trial only. Do not discard earlier failed ranks.
        for t in state["trials"]:
            row=dict(rank=t["execution_rank"],status=t["status"],executed=valid_trial(t),
                forbidden_contact=t.get("unsafe_native") is not False)
            if t.get("physical_success") is True:
                f=t["min_hold_finger_forces_n"]
                row["evidence"]=dict(hold_seconds=t["hold_steps"]*self.dt,
                    min_lift_m=t["min_hold_lift_m"],min_left_force_n=f[0],min_right_force_n=f[1],
                    max_support_n=t["max_hold_support_n"],max_slip_m=t["max_hold_slip_m"],
                    max_relative_rotation_rad=t["max_hold_relative_rotation_rad"])
            trial_list.append(row)
        report=dict(job_id=job["job_id"],scene_contract_sha256=self.contract_hash,
            qualified_physical_executor=True,
            replay=dict(accepted=True,position_error_m=max(t["reset_position_error_m"] for t in state["trials"]),
                rotation_error_rad=max(t["reset_rotation_error_rad"] for t in state["trials"]),
                native_table_support_witness=True),wrist_rgbd_inference_valid=True,
            eligible_candidates=state["eligible_count"],trials=trial_list,
            original_state=state)
        if result_label(job,report)!=("A" if label else "D"):
            raise ValueError("Physical report conversion failed")
        return job,report

    def discard(self,reason):
        if self.recorder is not None:
            print("RAL_PROBE_VIDEO_DISCARD",reason,flush=True)
            try:self.recorder.discard()
            except Exception as exc:print("RAL_PROBE_VIDEO_CLOSE_ERROR",repr(exc),flush=True)
        self.recorder=None;self.final_job=None;self.slot=None

    def start_probe(self,baseline,snap,i,episode):
        if self.recorder is not None:self.discard("new probe")
        try:
            if len(_eligible_metadata(self.gallery))>=MAX_VIDEOS:return
            job,report=self.job_report(baseline)
            self.slot=i;self.phase="initial";self.steps=0;self.final_job=None
            self.recorder=RecoveryVideoRecorder(self.gallery,
                VideoIdentity(episode,baseline["object_id"],"seen","RAL scripted discovery probe (not learned PPO)"),
                initial_job=job,initial_report=report,live_snapshot=self.snapshot_dict(snap,i),
                physics_dt=self.dt,initial_step=self.tick(),reset_generation=self.generation,max_seconds=120.)
            self.capture()
            self.phase="manipulation"
        except Exception as exc:self.discard(repr(exc))

    def capture(self):
        r=self.recorder
        if r is None or not r.due(self.tick()):return
        self.sim.render()
        cam=self.cameras[self.envs[self.slot],"external"]
        cam.update(0.,force_recompute=True)
        rgb=cam.data.output["rgb"][0,:,:,:3].detach().cpu().numpy()
        if rgb.dtype!=np.uint8:
            if not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>255:raise ValueError("Bad native RGB")
            if rgb.max()<=1.:rgb=rgb*255.
            rgb=rgb.astype(np.uint8)
        r.capture(rgb,physics_step=self.tick(),reset_generation=self.generation,phase=self.phase)

    def step(self):
        # Independent of video selection, log physical fingertip contact
        # throughout the commanded sweep for ALL active worlds.
        if self.track_contact:
            f,_=self.guard.forces()
            finite=torch.where(torch.isfinite(f),f,torch.zeros_like(f))
            self.contact_peak.copy_(torch.maximum(self.contact_peak,finite.amax(1)))
            self.steps+=1
        if self.recorder is not None:
            try:self.capture()
            except Exception as exc:self.discard(repr(exc))

    def mark(self,name):
        if name.startswith("episode reset"):
            self.generation+=1
            self.discard("explicit physics-state reset")
        if self.recorder is None:return
        if self.final_job is not None:
            if name.startswith("lift"):self.phase="lift"
            elif "physical hold" in name:self.phase="hold"

    def bind_endpoint(self,snap,want,reused):
        if self.recorder is None:return
        i=self.slot
        if not reused or not bool(want[i]):self.discard("first attempt did not reuse live endpoint");return
        try:
            state=self.snapshot_dict(snap,i)
            row=self.rows[i]
            self.final_job=make_job(asset_id=row["object_id"],asset_sha256=row["source_sha256"],
                scene_contract_sha256=self.contract_hash,snapshot=state,candidate_budget=self.a.top_k)
            self.recorder.bind_grasp_start(self.final_job,state,physics_step=self.tick(),reset_generation=self.generation)
            self.phase="grasp"
        except Exception as exc:self.discard(repr(exc))

    def finish_first(self,snap,obs,trials,wins,options,source_support,reused):
        if self.recorder is None:return
        i=self.slot
        try:
            if not reused or wins[i] is None or self.final_job is None:
                raise ValueError("No continuous first-attempt success")
            s=dict(object_id=self.rows[i]["object_id"],asset_sha256=self.rows[i]["source_sha256"],
                label="POSITIVE",physical_success=True,trials=trials[i],eligible_count=len(options[i]),
                source_support_witness=bool(source_support[i]),observation=[v for v in obs if v["env"]==self.envs[i]])
            job,report=self.job_report(s,snapshot=self.snapshot_dict(snap,i))
            report["execution_continuity"]=dict(recording_id=self.recorder.continuity_id,
                reset_generation_start=self.recorder.reset_generation,reset_generation_end=self.generation,
                live_first_attempt=True,winning_rank=1,actual_manipulation_steps=int(self.steps))
            dest=self.recorder.finish(final_job=job,final_report=report,physics_step=self.tick(),
                reset_generation=self.generation,manipulation_steps=int(self.steps),forbidden_contact=False)
            if dest:
                self.saved.append(str(dest));print("RAL_PROBE_VIDEO_SAVED",dest,flush=True)
            self.recorder=None;self.final_job=None;self.slot=None
        except Exception as exc:self.discard(repr(exc))

    def close(self,*args,**kwargs):self.discard("probe/collector finished")
