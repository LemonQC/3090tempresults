"""Shared RSL-RL PPO and physically verified SR5 recovery."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus
from tensordict import TensorDict

from srnew.grasp import Direct, pads
from srnew.io import atomic_json
from srnew.planner import BASE
from .bank import dedup, symmetries
from .graspnet import GraspNet
from .orientation_bank import encoded_symmetries, orientation_bank_audit
from .physics import PhysicalSR5, camera_sizes
from .pilot import verify, video


class SharedPolicy(nn.Module):
    is_recurrent = False

    def __init__(self, state_size, mujoco_objective=False):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3, 32), nn.ELU(), nn.Linear(32, 64),
                                    nn.ELU(), nn.Linear(64, 64))
        self.actor = nn.Sequential(nn.Linear(64 + state_size, 128), nn.ELU(),
                                   nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 6))
        self.critic = nn.Sequential(nn.Linear(64 + state_size, 128), nn.ELU(),
                                    nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 1))
        self.log_std = nn.Parameter(torch.full((6,), float(np.log(.30))))
        self.mujoco_objective = mujoco_objective

    def features(self, obs):
        return torch.cat((self.points(obs["points"]).amax(dim=1), obs["state"]), dim=-1)

    def act(self, obs, **kwargs):
        mean = self.actor(self.features(obs))
        self.distribution = Normal(mean, self.log_std.exp().expand_as(mean))
        return self.distribution.sample().tanh()

    def deterministic(self, obs):
        return self.actor(self.features(obs)).tanh()

    def evaluate(self, obs, **kwargs):
        return self.critic(self.features(obs))

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        if self.mujoco_objective:
            return self.distribution.entropy().sum(-1)
        latent = self.distribution.rsample()
        return self.distribution.entropy().sum(-1) + self.log_jacobian(latent).sum(-1)

    @staticmethod
    def log_jacobian(latent):
        return 2 * (np.log(2.) - latent - softplus(-2 * latent))

    def get_actions_log_prob(self, action):
        latent = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
        return (self.distribution.log_prob(latent) - self.log_jacobian(latent)).sum(-1)

    def reset(self, dones):
        pass

    def update_normalization(self, obs):
        pass


def save_torch(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def save_trace(path, trace, contacts):
    if trace:
        fields = set.intersection(*(set(t) for t in trace))
        np.savez_compressed(path, **{k: np.stack([r[k] for r in trace]) for k in sorted(fields)})
    atomic_json(path.with_suffix(".contacts.json"), contacts)


class Recovery:
    def __init__(self, sim, settings, net, out, bank, slots, *, objective="isaac_pilot",
                 paired_starts=None, symmetry=None):
        self.sim = sim
        self.settings = settings
        self.net = net
        self.out = out
        self.bank = bank
        self.slots = slots
        self.kind = bank.get("observation","cad")
        self.paired_starts = paired_starts
        self.mujoco_objective = objective=="mujoco_orientation"
        self.rng = np.random.default_rng(settings["seed"] + 420)
        self.symmetry = symmetry if symmetry is not None else symmetries(sim)
        self.snapshots = {}
        self.device = "cuda:0"
        rng = np.random.default_rng(settings["seed"] + 721)
        cloud, center = [], []
        for verts in sim.env.obj_verts_list:
            v = verts.cpu().numpy()
            cloud.append(v[rng.choice(len(v), 128)] / .15)
            center.append((v.min(0)+v.max(0))*.5)
        self.points = torch.tensor(np.stack(cloud)[slots], device=self.device, dtype=torch.float32)
        self.centers = np.stack(center)

    def fixtures(self, phase):
        choices = []
        for i in self.slots:
            source=self.bank["negative"] if self.paired_starts is None else self.paired_starts
            pool = [r for r in source if r["slot"] == i]
            preferred = [r for r in pool if bool(r["parent"]) == (phase == "reverse")]
            choices.append((preferred or pool)[self.rng.integers(len(preferred or pool))])
        return choices

    def import_bank_update(self, bank_file):
        encoded = bank_file.read_bytes()
        incoming = json.loads(encoded)
        if incoming.get("physical_evidence_only") is not True:
            raise ValueError("Live PPO bank requires committed physical verification")
        def key(row):
            return row["snapshot_sha256"], row.get("source_slot",row["slot"])

        added = {}
        pool_size = {}
        for field,label in (("positive",1),("negative",0)):
            previous = {key(r):r for r in self.bank[field]}
            for row in incoming[field]:
                if (row["label"]!=label or self.settings["assets"][row["slot"]]!=row["object_id"] or
                        not Path(row["source_result"]).is_file()):
                    raise ValueError(f"Invalid {field} row supplied by the physical bank")
                previous.setdefault(key(row),row)
            combined = list(previous.values())
            if label==1:
                combined = dedup(combined,self.symmetry)
            added[field] = len(combined)-len(self.bank[field])
            pool_size[field] = len(combined)
            self.bank[field] = combined
        return {"source":str(bank_file), "sha256":sha256(encoded).hexdigest(),
                "new_states":added,"train_pool":pool_size,
                "active_slots":self.slots.tolist(), "source_counts":incoming["counts"]}

    def reset(self, choices, out, *, render=True):
        sim = self.sim
        state = sim.snapshot()
        transfers = []
        for row in choices:
            source = Path(row["snapshot"])
            if source not in self.snapshots:
                if sha256(source.read_bytes()).hexdigest() != row["snapshot_sha256"]:
                    raise RuntimeError(f"Changed reset snapshot {source}")
                self.snapshots[source] = torch.load(source, map_location="cpu", weights_only=False)
            saved = self.snapshots[source]
            i = row["slot"]
            j = row.get("source_slot",i)
            target_table = state["scene"]["rigid_object"]["table"]["root_pose"][i,:3]
            source_table = saved["scene"]["rigid_object"]["table"]["root_pose"][j,:3].to(target_table.device)
            shift = target_table - source_table
            transfers.append({"slot":i, "source_slot":j, "object":row["object_id"], "translation_m":shift.tolist()})
            for domain, name in (("articulation", "robot"), ("rigid_object", "object")):
                for k, t in state["scene"][domain][name].items():
                    t[i] = saved["scene"][domain][name][k][j].to(t.device)
                    if k=="root_pose":
                        t[i,:3] += shift
            for k in ("joint_position_target", "joint_velocity_target", "action_raw", "initial_xy", "episode_length"):
                state[k][i] = saved[k][j].to(state[k].device)
            for k, t in state["ik"].items():
                if t.ndim and len(t) == sim.n:
                    t[i] = saved["ik"][k][j].to(t.device)
        error = sim.restore(state)
        self.start = sim.labels_state()
        measured = np.array([r["object_pose_velocity"] for r in choices])
        audit = float(np.max(np.abs(self.start[self.slots] - measured)))
        if audit >= 1e-5:
            raise RuntimeError(f"Reset replay mismatch {audit}")
        self.tcp0 = sim.tcp()
        self.restore_count = sim.snapshot_restores
        orientation = self.distance()*20. if self.mujoco_objective else np.zeros(sim.n)
        self.initial_orientation_deg = [float(orientation[i]) if self.mujoco_objective and
            any(r["slot"]==i for r in self.bank["positive"]) else None for i in range(sim.n)]
        self.active = np.zeros(sim.n, dtype=bool)
        self.active[self.slots] = True
        sim.trace.clear()
        sim.contact_events.clear()
        sim.contact_logged.clear()
        self.recent = np.zeros((sim.n, 6), np.float32)
        if render:
            sim.start_video(self.slots)
        self.direct = Direct(sim)
        for _ in range(8):
            self.direct.step("manipulation_clamp", self.active, jaw=0.)
        waypoint = self.start[:, :3].copy()
        tip = self.start[:, [4, 5, 6, 3]]
        for i, verts in enumerate(sim.env.obj_verts_list):
            back = Rotation.from_quat(tip[i]).apply(verts.cpu().numpy())[:, 0].min()
            waypoint[i, 0] += back - .020
        waypoint[:, 2] = np.clip(waypoint[:, 2], sim.env.table_height+.045, sim.env.table_height+.10)
        self.active &= self.direct.move("manipulation_approach", waypoint, self.tcp0[:, :3, :3],
                                        self.active, 65, .12)
        self.touched = np.zeros(sim.n, dtype=bool)
        self.invalid = np.zeros(sim.n, dtype=bool)
        self.reward_components = []
        atomic_json(out/"reset_audit.json", {"snapshot_max_error": error, "bound_object_state_max_error": audit,
                    "transferred_origins":transfers,
                    "slot_bindings": [{"slot": r["slot"], "object_id": r["object_id"], "source": r["source_result"],
                                       "state_id": r.get("state_id", f'{r["snapshot_sha256"]}/{r["slot"]}'),
                                       "direct_label": r["label"], "reverse": bool(r["parent"])} for r in choices],
                    "approach": self.direct.stages})

    def distance(self):
        """Position and symmetry-aware pose distance to verified same-object experiences."""
        obj = self.sim.labels_state()
        values = np.zeros(self.sim.n, dtype=np.float32)
        for i in self.slots:
            support = [r["object_pose_velocity"] for r in self.bank["positive"] if r["slot"] == i]
            if not support:
                continue
            references = np.array(support)
            cur = Rotation.from_quat(obj[i, [4,5,6,3]])
            ref = Rotation.from_quat(references[:, [4,5,6,3]])
            angle = np.min([(cur * (ref * s).inv()).magnitude() for s in self.symmetry[i]], axis=0)
            if self.mujoco_objective:
                values[i] = np.min(angle)/np.deg2rad(20.)
            else:
                delta = np.linalg.norm(references[:, :2] - obj[i, :2], axis=-1)/.10
                values[i] = np.min(delta + angle/np.pi)
        return values

    def reach(self):
        sim = self.sim
        obj = sim.labels_state()
        center = Rotation.from_quat(obj[:, [4,5,6,3]]).apply(self.centers) + obj[:, :3]
        origins = sim.env.scene.env_origins.cpu().numpy() + BASE
        fingers = pads(sim,self.direct.ids,self.direct.offsets).mean(1) - origins
        return np.linalg.norm(center-fingers,axis=1)

    def obs(self):
        s = self.sim
        obj = s.labels_state()
        tcp = s.tcp()
        available = np.array([any(r["slot"] == i for r in self.bank["positive"])
                              for i in range(s.n)], dtype=np.float32)
        state = np.c_[(obj[:, :3]-tcp[:, :3, 3])/.20, (obj[:, 2]-s.env.table_height)/.15,
                      obj[:, 3:13], tcp[:, :3, :].reshape(s.n, -1), s.q()/np.pi,
                      s.robot.data.joint_vel[:, s.joint_ids].cpu().numpy() / 5.,
                      s.jaws()/.04, self.recent, self.distance(), available]
        return TensorDict({"state": torch.as_tensor(state[self.slots], device=self.device, dtype=torch.float32),
                           "points": self.points}, batch_size=[len(self.slots)])

    def step(self, cmd, *, shape):
        sim = self.sim
        before = self.distance() if shape else 0.
        reach_before = self.reach() if shape and self.mujoco_objective else 0.
        action = np.zeros((sim.n, 6), dtype=np.float32)
        action[self.slots] = cmd
        action[~self.active] = 0.
        motion = action * np.asarray([.4,.4,.4,.6,.6,.6], dtype=np.float32)
        tcp = sim.tcp()
        # Clamp downward commands at the same clearance floor in every arm.
        motion[tcp[:, 2, 3] < sim.env.table_height+.035, 2] = np.maximum(
            motion[tcp[:, 2, 3] < sim.env.table_height+.035, 2], 0.)
        self.direct.step("interaction", self.active, motion, jaw=0.)
        self.recent = action
        self.touched |= np.asarray(sim.trace[-1]["v_contacts"]).any(1) & self.active
        p = sim.labels_state()
        out_of_bounds = ((p[:,0] < .49) | (p[:,0] > .85) | (np.abs(p[:,1]) > .23) |
                         (p[:,2] < sim.env.table_height-.025) | ~np.isfinite(p).all(1))
        bad = self.active & (sim.unsafe | out_of_bounds)
        costs = (.01 + .005*(action**2).sum(-1))*self.active
        orient = np.zeros(sim.n, dtype=np.float32)
        reach = np.zeros(sim.n, dtype=np.float32)
        if shape:
            clip = 2. if self.mujoco_objective else 1.
            orient = .35 * np.clip(before - self.distance(), -clip, clip) * self.active
            if self.mujoco_objective:
                reach = .4 * np.clip((reach_before-self.reach())/.10,-1.,1.) * self.active
        reward = orient + reach - costs
        if self.mujoco_objective:
            reward = np.where(bad,-4.,reward)
        else:
            reward -= 4.*bad
        self.reward_components.append(np.c_[orient, reach, costs, bad, reward, self.active][self.slots])
        self.invalid |= bad
        self.active &= ~bad
        return reward[self.slots].astype(np.float32)

    def geometry_action(self):
        obj = self.sim.labels_state()
        tcp = self.sim.tcp()
        planar = obj[:, :2] - tcp[:, :2, 3]
        direction = planar / np.maximum(np.linalg.norm(planar, axis=-1, keepdims=True), .01)
        action = np.c_[.65 * direction, np.zeros((self.sim.n, 4))].astype(np.float32)
        return action[self.slots]

    def finish(self, choices, out, episode, *, grasp_video_slots=None, skip_unchanged=False):
        sim = self.sim
        after = sim.labels_state()
        final_orientation_deg = self.distance()*20. if self.mujoco_objective else np.zeros(sim.n)
        delta = np.linalg.norm(after[:, :3]-self.start[:, :3], axis=1)
        angle = np.rad2deg((Rotation.from_quat(after[:, [4,5,6,3]]) *
                           Rotation.from_quat(self.start[:, [4,5,6,3]]).inv()).magnitude())
        now = sim.tcp()
        safe = self.active.copy()
        high = now[:, :3, 3].copy()
        high[:,2] = np.maximum(high[:,2], .22)
        safe &= self.direct.move("withdraw", high, now[:, :3, :3], safe, 55, .12)
        safe &= self.direct.move("return_view", self.tcp0[:, :3, 3], self.tcp0[:, :3, :3], safe, 60, .12)
        settled = np.ones((5, sim.n), dtype=bool)
        for tick in range(10):
            self.direct.step("postmanipulation_settle", safe)
            v = sim.labels_state()
            settled[tick%5] = ((np.linalg.norm(v[:,7:10], axis=-1)<.01) &
                               (np.linalg.norm(v[:,10:13], axis=-1)<.10))
        if sim.snapshot_restores != self.restore_count:
            raise RuntimeError("Unexpected reset during the manipulation/withdrawal trajectory")
        save_trace(out/"manipulation.npz", sim.trace, sim.contact_events)
        for i,frames in sim.finish_video().items():
            video(frames,out/f"slot_{i:02d}_manipulation.mp4",sim.video_fps)
        trial_out = out/"grasp"
        supported = np.zeros(sim.n, dtype=bool)
        supported[self.slots] = True
        ready = safe & settled.all(0) & ~sim.unsafe
        contact_effects = self.touched & ((delta>=.004) | (angle>=3.))
        unchanged = supported & ready & ~contact_effects if skip_unchanged else np.zeros(sim.n, dtype=bool)
        ready &= ~unchanged
        if ready.any():
            result = verify(sim, self.net, self.settings, self.kind, trial_out, ready, episode,
                            continuous=True, eligible=supported & ~unchanged, video_slots=grasp_video_slots)
            rows = result["rows"]
        else:
            rows = [dict(slot=i, object_id=k, label=-1, trials=[], physical_attempts=0,
                         verdict="NO_SAFE_REOBSERVATION") for i,k in enumerate(episode["object_ids"])]
            result = {}
        rewards = np.zeros(len(self.slots), dtype=np.float32)
        ledger = []
        for j, (i, source) in enumerate(zip(self.slots, choices, strict=True)):
            row = rows[i]
            contact_effect = bool(contact_effects[i])
            wins = [x for x in row["trials"] if x["label"]==1]
            continuous = bool(wins and wins[0]["continuous_postmanipulation"])
            success = bool(contact_effect and row["label"]==1)
            if success:
                rewards[j] = 10.
            initial_angle = self.initial_orientation_deg[i]
            entry = dict(slot=int(i), object_id=source["object_id"], baseline_direct_label=source["label"],
                         paired_source=source["source_result"], episode=episode, contact=bool(self.touched[i]),
                         object_translation_m=float(delta[i]), object_rotation_deg=float(angle[i]),
                         initial_experience_angle_deg=initial_angle,
                         orientation_gain_deg=(initial_angle-float(final_orientation_deg[i])
                                               if initial_angle is not None else None),
                         contact_effect=contact_effect, reobserved=bool(ready[i]),
                         technically_invalid=bool(row["label"]<0 and not unchanged[i]),
                         safety_violation=bool(self.invalid[i] or sim.unsafe[i]), physical_grasp_label=row["label"],
                         verification_status="NO_MANIPULATION_EFFECT" if unchanged[i] else row["verdict"],
                         physical_attempts=row["physical_attempts"],
                         verified_recovery=success, continuous_recovery=bool(success and continuous),
                         retried_from_restored_endpoint=bool(wins and not continuous),
                         grasp_evidence=str(trial_out/"result.json") if result else None)
            ledger.append(entry)
        atomic_json(out/"episode.json", ledger)
        print("RAL_RECOVERY", json.dumps(ledger, allow_nan=False), flush=True)
        return ledger, rewards, result

    def update_experience(self, result, ledger, out):
        if not result:
            return {"new_positives": 0, "new_negatives": 0, "unknown": 0}
        byslot = {r["slot"]:r for r in ledger}
        pending = []
        for row in result["rows"]:
            i = row["slot"]
            if i not in byslot or not byslot[i]["reobserved"]:
                continue
            r = row | {"phase":"discovery", "parent":None,
                       "source_result":byslot[i]["grasp_evidence"], "snapshot":result["snapshot"],
                       "snapshot_sha256":result["snapshot_sha256"]}
            pending.append(r)
        old = len(self.bank["positive"])
        positives = dedup(self.bank["positive"] + pending, self.symmetry)
        self.bank["positive"] = positives
        # Do not admit post-contact tool/pose snapshots directly into the
        # reset curriculum. Only direct-after-drop failures populate it.
        atomic_json(out/"DISCOVERY_BANK.json", {"positive":positives, "observed":pending})
        return {"new_positives":len(positives)-old, "new_negatives":sum(r["label"]==0 for r in pending),
                "unknown":sum(r["label"]<0 for r in pending)}


def recover(settings, manifest, out, bank_path, updates, horizon, methods, resume=None,
            objective="isaac_pilot", bank_feed=None, physics="cpu", paired_only=False, *, initialize_from=None):
    from rsl_rl.algorithms import PPO

    bank = json.loads(bank_path.read_text())
    camera_args=camera_sizes(settings)
    legacy_cameras={"wrist_size":(128,96),"external_size":(256,192) if physics=="cuda:0" else (512,384)}
    if paired_only and physics=="cuda:0":
        proof_path=bank_path.parent/"MATCHED_ORIENTATION_XY.json"
        proof=json.loads(proof_path.read_text()) if proof_path.is_file() else {}
        if proof.get("decision")!="POSE_HARD_CONFIRMED":
            atomic_json(out/"STOP.json",{"status":"BLOCKED","reason":"Same-position physical orientation control has not passed"})
            return
        config=json.loads((bank_path.parent/"COLLECTION_CONFIG.json").read_text())
        camera_args["wrist_size"]=tuple(config["wrist_resolution"])
        camera_args["external_size"]=tuple(config.get("external_resolution",legacy_cameras["external_size"]))
        legacy_cameras["wrist_size"]=camera_args["wrist_size"]
    if sum(m.startswith("ppo") for m in methods)>1:
        raise ValueError("Choose one PPO method per run")
    if resume and initialize_from:
        raise ValueError("Resume and weight initialization are mutually exclusive")
    initial_weights = None
    if initialize_from:
        checkpoint = torch.load(initialize_from, weights_only=False, map_location="cpu")
        initial_weights = checkpoint["policy"]
    saved = torch.load(resume, weights_only=False, map_location="cpu") if resume else None
    if saved:
        original_config = json.loads(Path(saved["config"]).read_text())
        if (original_config["horizon"]!=horizon or Path(original_config["bank"])!=bank_path or
                methods[0] not in original_config["methods"] or saved["update"]>=updates or
                objective!=original_config.get("objective","isaac_pilot") or
                paired_only!=original_config.get("paired_only",False) or
                physics!=original_config.get("physics_device","cpu")):
            raise ValueError("Resume requires matching bank, PPO method, reward objective and horizon, with a later update")
        camera_args={f"{name}_size":tuple(original_config.get(f"{name}_resolution",legacy_cameras[f"{name}_size"]))
                     for name in ("wrist","external")}
        discovery_path = resume.parent/"DISCOVERY_BANK.json"
        if "bank_state" in saved:
            bank.update(saved["bank_state"])
            slots = np.asarray(saved["slots"],dtype=int)
        elif discovery_path.is_file():
            bank["positive"] = json.loads(discovery_path.read_text())["positive"]
    if not saved or "slots" not in saved:
        source=orientation_bank_audit(bank,encoded_symmetries(bank))[0] if paired_only else bank["negative"]
        slots=np.array(sorted({r["slot"] for r in source}),dtype=int)
    if len(slots) < (1 if paired_only else 2) or not bank["positive"]:
        atomic_json(out/"STOP.json", {"status":"BLOCKED",
                    "reason":"Insufficient physical positive states and corresponding hard initial states"})
        return
    index = {a["object_id"]:a for a in manifest["objects"]}
    assets = [{"id":i, "usd_path":index[k]["usd_path"], "scale":index[k]["scale"]}
              for i,k in enumerate(settings["assets"])]
    sim = PhysicalSR5(assets, out, settings["seed"]+942,physics=physics,**camera_args)
    net = None
    try:
        paired_starts=None
        symmetry=None
        if paired_only:
            symmetry=symmetries(sim)
            paired_starts,selection=orientation_bank_audit(bank,symmetry)
            if saved and saved.get("paired_starts") is not None:
                paired_starts=saved["paired_starts"]
            slots=np.array(sorted({r["slot"] for r in paired_starts}),dtype=int)
            atomic_json(out/"ORIENTATION_TRAINING_SET.json",selection|{"active_slots":slots.tolist()})
            if not len(slots):
                atomic_json(out/"STOP.json",{"status":"BLOCKED",
                    "reason":"No executed reverse failure is separated from the physical positive orientation set"})
                return
        net = GraspNet(out)
        task = Recovery(sim, settings, net, out, bank, slots,objective=objective,
                        paired_starts=paired_starts,symmetry=symmetry)
        rng = np.random.default_rng(settings["seed"]+878)
        torch.manual_seed(settings["seed"])
        torch.cuda.manual_seed_all(settings["seed"])
        records = [] if not saved else saved.get("records", [])
        frozen = task.fixtures("ordinary")
        atomic_json(out/"RUN_CONFIG.json", {"inputs":"privileged_teacher", "horizon":horizon,
                    "seed":settings["seed"], "asset_bindings":settings["assets"],
                    "methods":methods, "objective":objective, "ppo_updates":updates,
                    "bank":str(bank_path), "slots":slots.tolist(),
                    "bank_feed":str(bank_feed) if bank_feed else None,
                    "physics":"CUDA PhysX" if physics=="cuda:0" else "CPU PhysX",
                    "physics_device":physics, "observation":task.kind,"paired_only":paired_only,
                    "wrist_resolution":camera_args["wrist_size"],"external_resolution":camera_args["external_size"],
                    "learner":"CUDA RSL-RL", "settling_policy":"live",
                    "exploratory_test_only":True, "resume_from":str(resume) if resume else None,
                    "initial_policy_weights":str(initialize_from) if initialize_from else None,
                    "reward":{"experience_potential":.35 if "ppo" in methods else 0.,
                              "reach":.4 if task.mujoco_objective and "ppo" in methods else 0.,
                              "actual_grasp":10., "time":.01, "action_l2":.005, "invalid":4.}})
        for method in methods:
            if method.startswith("ppo"):
                continue
            folder = out/method
            folder.mkdir()
            task.reset(frozen, folder)
            for _ in range(horizon):
                cmd = (rng.uniform(-.65,.65,(len(slots),6)).astype(np.float32)
                       if method=="random" else task.geometry_action())
                task.step(cmd, shape=False)
            rec, _, _ = task.finish(frozen, folder, {"object_ids":settings["assets"], "method":method})
            records += rec
        ppo_method = next((m for m in methods if m.startswith("ppo")), None)
        if ppo_method:
            dynamic = ppo_method=="ppo"
            record_training_video = settings.get("training_record_video", True)
            if not dynamic:
                task.bank["positive"] = []
            if saved:
                task.rng.bit_generator.state = saved["curriculum_rng"]
            ppo = None
            if saved:
                previous_log = resume.parent.parent/"PPO_LOG.json"
                history = [r for r in json.loads(previous_log.read_text()) if r["update"] <= saved["update"]]
            else:
                history = []
            start_update = saved["update"] if saved else 0
            for update in range(start_update+1, updates+1):
                tick = perf_counter()
                folder = out/f"ppo_{update:04d}"
                folder.mkdir()
                feed_update = task.import_bank_update(bank_feed) if bank_feed else {}
                if feed_update:
                    atomic_json(folder/"BANK_FEED.json",feed_update)
                choices = task.fixtures("reverse" if dynamic and update<=max(1,updates//2) else "ordinary")
                task.reset(choices, folder, render=record_training_video)
                obs = task.obs()
                if ppo is None:
                    policy = SharedPolicy(obs["state"].shape[-1],mujoco_objective=task.mujoco_objective)
                    if initial_weights is not None:
                        policy.load_state_dict(initial_weights, strict=True)
                    ppo = PPO(policy, num_learning_epochs=4, num_mini_batches=2, device=task.device,
                              learning_rate=3e-4, schedule="fixed", entropy_coef=.002, max_grad_norm=.5,
                              value_loss_coef=.25 if task.mujoco_objective else 1.,
                              use_clipped_value_loss=not task.mujoco_objective)
                    ppo.init_storage("rl", len(slots), horizon, obs, [6])
                    if saved:
                        policy.load_state_dict(saved["policy"])
                        ppo.optimizer.load_state_dict(saved["optimizer"])
                        torch.set_rng_state(saved["torch_rng"])
                        torch.cuda.set_rng_state_all(saved["cuda_rng"])
                before = torch.cat([p.detach().flatten() for p in policy.parameters()])
                for t in range(horizon):
                    with torch.no_grad():
                        actions = ppo.act(obs)
                        reward = task.step(actions.cpu().numpy(), shape=dynamic)
                        terminal = t==horizon-1
                        if terminal:
                            rec, actual, verified = task.finish(choices, folder, {
                                "object_ids":settings["assets"], "method":ppo_method, "update":update},
                                grasp_video_slots=None if record_training_video else (),
                                skip_unchanged=settings.get("training_skip_unchanged_grasps", False))
                            reward += actual
                            records += rec
                        obs = task.obs() if not terminal else obs
                        ppo.process_env_step(obs, torch.as_tensor(reward, device=task.device),
                                             torch.full((len(slots),), terminal, device=task.device), {})
                ppo.compute_returns(obs)
                losses = ppo.update()
                after = torch.cat([p.detach().flatten() for p in policy.parameters()])
                discovery = task.update_experience(verified, rec, folder) if dynamic else {
                    "new_positives":0, "new_negatives":0, "unknown":0}
                components = np.stack(task.reward_components)
                angles = [r["orientation_gain_deg"] for r in rec if r["orientation_gain_deg"] is not None]
                np.savez_compressed(folder/"reward_components.npz",dense=components,physical_terminal=actual,
                                    fields=np.array(["experience","reach","cost","illegal","dense_total","active"]))
                result = {"update":update, "interaction_transitions":update*horizon*len(slots),
                          "episode_rows":len(rec), "verification_attempts":sum(r["physical_attempts"] for r in rec),
                          "recovered":sum(r["verified_recovery"] for r in rec),
                          "continuous_recovery":sum(r["continuous_recovery"] for r in rec),
                          "parameter_l2_change":float(torch.linalg.vector_norm(after-before)),
                          "seconds":perf_counter()-tick, "losses":losses,
                          "mean_shaping":float(components[:,:,0].mean()),
                          "mean_reach":float(components[:,:,1].mean()),
                          "active_policy_ticks":int(components[:,:,5].sum()),
                          "mean_orientation_gain_deg":float(np.mean(angles)) if angles else None,
                          "sum_physical_reward":float(actual.sum()), **discovery}
                history.append(result)
                save_torch(folder/"policy.pt", {"policy":policy.state_dict(), "optimizer":ppo.optimizer.state_dict(),
                           "update":update, "config":str(out/"RUN_CONFIG.json"), "torch_rng":torch.get_rng_state(),
                           "cuda_rng":torch.cuda.get_rng_state_all(), "curriculum_rng":task.rng.bit_generator.state,
                           "records":records,"slots":slots.tolist(),"paired_starts":paired_starts,
                           "bank_state":{k:task.bank[k] for k in ("positive","negative")}})
                atomic_json(out/"PPO_LOG.json", history)
                print("RAL_PPO_UPDATE", json.dumps(result, allow_nan=False), flush=True)
        atomic_json(out/"RECOVERY_COMPLETE.json", {"episodes":records,
                    "physical_labels":dict(Counter(r["physical_grasp_label"] for r in records)),
                    "continuous_successes":sum(r["continuous_recovery"] for r in records)})
    finally:
        if net is not None:
            net.close()
        sim.close()
