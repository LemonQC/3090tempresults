"""Record genuine, continuous physical D->A recovery episodes.

Use only in a small native RGB evaluation scene, NOT in the high-throughput
depth-only training loop. The caller supplies live RGB readbacks, a monotonic
physics-step count and reset-generation counter from the physical executor.
This is a recorder/retention interface, not an implemented manipulation policy.

Nothing is published unless the independent initial direct-grasp report is D,
the live first post-manipulation grasp report is A, and no scene reset occurred
in the recorded trajectory. Recording starts AFTER replaying the initial D
state; the prior unsuccessful direct-grasp candidate search is separate.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

import numpy as np
from ral_grasp_validation_contract import canonical_hash, result_label

WIDTH, HEIGHT, FPS = 640, 480, 20
MAX_VIDEOS = 5
PHASES = ("initial", "manipulation", "grasp", "lift", "hold")
PROTOCOL = "ral_continuous_physical_recovery_video_v1"


def _finite_vector(value, length):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (length,) or not np.isfinite(a).all():
        raise ValueError("Invalid physical snapshot vector")
    return a


def _quaternion_distance(a, b):
    a, b = np.asarray(a), np.asarray(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if min(na, nb) < 1e-8:
        raise ValueError("Invalid snapshot quaternion")
    return float(2 * np.arccos(np.clip(abs(np.dot(a / na, b / nb)), 0., 1.)))


def _match_snapshot(expected, live):
    """Same object pose and arm/jaw state after a qualified physical replay."""
    p = _finite_vector(expected["object_pose_base_wxyz"], 7)
    q = _finite_vector(live["object_pose_base_wxyz"], 7)
    ja = _finite_vector(expected["arm_joint_position"], 6)
    jb = _finite_vector(live["arm_joint_position"], 6)
    fa = _finite_vector(expected["jaw_position"], 2)
    fb = _finite_vector(live["jaw_position"], 2)
    va = _finite_vector(live["object_velocity"], 6)
    vj = _finite_vector(live["arm_joint_velocity"], 6)
    metrics = dict(position_error_m=float(np.linalg.norm(p[:3] - q[:3])),
                   rotation_error_rad=_quaternion_distance(p[3:], q[3:]),
                   max_joint_error_rad=float(np.max(np.abs(ja - jb))),
                   max_jaw_error_m=float(np.max(np.abs(fa - fb))),
                   linear_speed_mps=float(np.linalg.norm(va[:3])),
                   angular_speed_radps=float(np.linalg.norm(va[3:])),
                   max_arm_speed_radps=float(np.max(np.abs(vj))))
    if not (metrics["position_error_m"] <= .003
            and metrics["rotation_error_rad"] <= math.radians(3)
            and metrics["max_joint_error_rad"] <= .04
            and metrics["max_jaw_error_m"] <= .002
            and metrics["linear_speed_mps"] <= .01
            and metrics["angular_speed_radps"] <= .1
            and metrics["max_arm_speed_radps"] <= .05):
        raise ValueError("Recorded start does not reproduce verified D: " + repr(metrics))
    return metrics


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path, value):
    path = Path(path)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _eligible_metadata(folder):
    """Only completed, hash-verified successes enter the public gallery."""
    folder = Path(folder)
    records = []
    for item in sorted(folder.glob("case_*/evidence.json")):
        doc = json.loads(item.read_text(encoding="utf-8"))
        movie = item.parent / "recovery.mp4"
        if (doc.get("protocol") == PROTOCOL and doc.get("status") == "VERIFIED_CONTINUOUS_D_TO_A"
                and doc.get("resolution") == [WIDTH, HEIGHT] and movie.is_file()
                and _sha(movie) == doc.get("video_sha256")):
            records.append((item.parent, doc))
    return records


def build_gallery(folder):
    """Static, offline HTML; no external assets, tracking, or internet server."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cases = _eligible_metadata(folder)
    cards = []
    def esc(x): return html.escape(str(x), quote=True)
    for case, d in cases:
        e = d["winning_grasp_evidence"]
        markers = " · ".join(f"{esc(k)} {float(v):.2f}s" for k, v in d["phase_start_s"].items())
        cards.append(f"""<article><div class="tag">D → A · 连续物理恢复</div>
<h2>{esc(d["object_id"])}</h2><p>{esc(d["method"])} · {esc(d["split"])} · {float(d["duration_s"]):.2f} s</p>
<video controls preload="metadata" playsinline width="640" height="480"><source src="{esc(case.name)}/recovery.mp4" type="video/mp4"></video>
<p class="markers">{markers}</p>
<p>稳定抬升 ≥ {float(e["min_lift_m"])*100:.2f} cm · 保持 {float(e["hold_seconds"]):.2f} s · 无复位</p>
<a href="{esc(case.name)}/evidence.json">查看物理验证证据</a></article>""")
    body = "\n".join(cards) if cards else '<section class="empty"><h2>尚无符合条件的连续恢复成功案例</h2><p>真实 D→A 成功并通过物理证据检查后，录像将在此显示。直接抓取成功、随机重置和技术性失败不会被当作恢复成功。</p></section>'
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAL · 物理恢复成功案例</title><style>
:root{{color-scheme:light dark;font-family:system-ui,sans-serif}}body{{margin:0;background:#101823;color:#eaf1f7}}
main{{max-width:1400px;margin:auto;padding:28px}}h1{{font-size:26px;margin:0 0 10px}}p{{line-height:1.5;color:#b9c8d9}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:20px}}
article,.empty{{background:#192535;border:1px solid #35465c;border-radius:12px;padding:16px}}
video{{width:100%;height:auto;aspect-ratio:4/3;background:#000;border-radius:8px}}
h2{{margin:8px 0;font-size:20px}}.tag{{color:#73dfbd;font-size:13px;font-weight:600}}.markers{{font-size:13px}}a{{color:#91c9ff}}
</style></head><body><main><h1>RAL 连续物理抓取恢复案例</h1>
<p>已验证成功录像：{len(cases)} / {MAX_VIDEOS} · 原生外部 RGB · 640×480 · 20 fps · 按仿真时间播放</p>
<div class="grid">{body}</div><p>初始不可抓取指固定候选预算下的物理失败，不代表数学意义上的全局不可抓取。视频是定性证据，不替代完整实验成功率。</p></main></body></html>"""
    tmp = folder / ".index.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, folder / "index.html")
    return len(cases)


@dataclass(frozen=True)
class VideoIdentity:
    episode_id: str
    object_id: str
    split: str
    method: str = "RAL"

    def __post_init__(self):
        if self.split not in ("seen", "unseen") or not self.episode_id or not self.method:
            raise ValueError("Explicit evaluation identity required")
        expected = "gomp_" + self.split + "_"
        if not self.object_id.startswith(expected):
            raise ValueError("Object identity does not match the declared split")


class RecoveryVideoRecorder:
    """A streaming single-world recorder with bounded storage.

    Call capture at every physics substep or when due() is True, using only
    that world's native external RGB. Start at initial_step, then exactly
    every 1/FPS seconds. No generated, repeated, resized, or stitched frames.
    The evaluation loop must increase reset_generation on EVERY state
    restoration, reset, or robot/object teleport (including other code paths).
    """
    def __init__(self, gallery, identity, *, initial_job, initial_report,
                 live_snapshot, physics_dt, initial_step, reset_generation,
                 max_seconds=120.):
        self.gallery = Path(gallery).resolve()
        self.gallery.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        if not 1. <= max_seconds <= 300.:
            raise ValueError("Invalid recording budget")
        if len(_eligible_metadata(self.gallery)) >= MAX_VIDEOS:
            raise RuntimeError("Gallery already contains five verified cases")
        if identity.object_id != initial_job["asset_id"]:
            raise ValueError("Initial object identity mismatch")
        if result_label(initial_job, initial_report) != "D":
            raise ValueError("Initial state must have independently verified bounded physical failure D")
        self.start_match = _match_snapshot(initial_job["snapshot"], live_snapshot)
        self.initial_job, self.initial_report = initial_job, initial_report
        self.live_snapshot_sha256 = canonical_hash(live_snapshot)
        self.physics_dt = float(physics_dt)
        if not math.isfinite(self.physics_dt) or self.physics_dt <= 0:
            raise ValueError("Invalid physics timestep")
        self.stride = round(1. / (FPS * self.physics_dt))
        if self.stride < 1 or abs(self.stride * self.physics_dt - 1. / FPS) > 1e-7:
            raise ValueError("20fps requires an integral number of physical substeps")
        self.initial_step = int(initial_step)
        self.next_step = int(initial_step)
        self.reset_generation = int(reset_generation)
        self.max_frames = math.ceil(max_seconds * FPS) + 1
        self.frame_count = 0
        self.phase_index = -1
        self.phase_start_s = {}
        self.hold_frames = 0
        self.closed = False
        self.continuity_id = uuid.uuid4().hex
        self.grasp_start_job_id = None
        self.grasp_start_step = None
        self.scratch = Path(tempfile.mkdtemp(prefix=".recording_", dir=self.gallery))
        self.path = self.scratch / "recovery.mp4"
        self.writer = None
        try:
            import imageio.v2 as imageio
            self.writer = imageio.get_writer(str(self.path), fps=FPS, codec="libx264",
                pixelformat="yuv420p", macro_block_size=1, ffmpeg_log_level="error",
                ffmpeg_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"])
        except BaseException:
            self.discard()
            raise

    def due(self, physics_step):
        return int(physics_step) == self.next_step

    def bind_grasp_start(self, final_job, live_snapshot, *, physics_step, reset_generation):
        """Bind the actual pregrasp state before executing the first candidate."""
        if self.closed or self.grasp_start_job_id is not None:
            raise RuntimeError("Grasp start already bound or recorder closed")
        if int(reset_generation) != self.reset_generation or self.phase_index != 1:
            raise ValueError("Expected uninterrupted manipulation before grasp")
        if (final_job["asset_id"],final_job["asset_sha256"],final_job["scene_contract_sha256"]) != (
                self.initial_job["asset_id"],self.initial_job["asset_sha256"],self.initial_job["scene_contract_sha256"]):
            raise ValueError("Grasp scene changed")
        if canonical_hash(live_snapshot) != final_job["snapshot_sha256"]:
            raise ValueError("Grasp job does not describe the live endpoint")
        self.grasp_start_job_id = final_job["job_id"]
        self.grasp_start_step = int(physics_step)

    def capture_native_rgb(self, sim, camera, slot, *, physics_step, reset_generation, phase):
        """Read a selected native Isaac Lab RGB camera only when a frame is due.

        Call once per physical substep; render only in the independent video
        evaluation scene. Never activate the camera in the training scene.
        """
        if int(reset_generation) != self.reset_generation:
            self.discard()
            raise RuntimeError("Physical state reset during recorded recovery")
        if int(physics_step) < self.next_step:
            return False
        if not self.due(physics_step):
            self.discard()
            raise RuntimeError("Missed scheduled native RGB frame")
        sim.render()
        camera.update(0., force_recompute=True)
        rgb = camera.data.output["rgb"][int(slot), :, :, :3].detach().cpu().numpy()
        self.capture(rgb, physics_step=physics_step, reset_generation=reset_generation, phase=phase)
        return True

    def capture(self, rgb, *, physics_step, reset_generation, phase):
        if self.closed:
            raise RuntimeError("Recorder is closed")
        if int(reset_generation) != self.reset_generation:
            self.discard()
            raise RuntimeError("Physical state reset during recorded recovery")
        step = int(physics_step)
        if step != self.next_step:
            self.discard()
            raise RuntimeError("Missing, repeated or off-grid live video frame")
        try:
            index = PHASES.index(phase)
        except ValueError:
            self.discard()
            raise
        if index >= 2 and (self.grasp_start_job_id is None or step < self.grasp_start_step):
            self.discard()
            raise RuntimeError("Grasp frames have no bound live endpoint")
        if index < self.phase_index or index > self.phase_index + 1:
            self.discard()
            raise RuntimeError("Video phases are not consecutive")
        if phase not in self.phase_start_s:
            self.phase_start_s[phase] = (step - self.initial_step) * self.physics_dt
        if self.frame_count >= self.max_frames:
            self.discard()
            raise RuntimeError("Recording exceeded the fixed video budget")
        rgb = np.asarray(rgb)
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            self.discard()
            raise ValueError("Expected actual 640x480 uint8 RGB, without resizing")
        self.writer.append_data(np.ascontiguousarray(rgb))
        self.phase_index = index
        self.frame_count += 1
        self.hold_frames += int(phase == "hold")
        self.next_step += self.stride

    def discard(self):
        if not self.closed:
            self.closed = True
            try:
                if self.writer is not None: self.writer.close()
            finally:
                shutil.rmtree(self.scratch, ignore_errors=True)

    def finish(self, *, final_job, final_report, physics_step, reset_generation,
               manipulation_steps, forbidden_contact=False):
        """Publish only on independent, qualified A with live first attempt.

        The final report's execution_continuity is written by the executor
        from its actual state-reset counter and live trajectory, not by this
        recorder. A successful candidate after restoring the endpoint may
        count in a different task metric, but cannot be this continuous clip.
        """
        if self.closed:
            raise RuntimeError("Recorder already closed")
        try:
            if int(reset_generation) != self.reset_generation or forbidden_contact:
                raise ValueError("Unsafe or reset recovery")
            if (final_job["asset_id"],final_job["asset_sha256"],final_job["scene_contract_sha256"]) != (
                    self.initial_job["asset_id"],self.initial_job["asset_sha256"],self.initial_job["scene_contract_sha256"]):
                raise ValueError("Physical scene identity changed")
            if final_job["job_id"] != self.grasp_start_job_id:
                raise ValueError("Final evidence does not match the recorded live grasp start")
            if result_label(final_job,final_report)!="A":
                raise ValueError("No verified final physical grasp")
            cont=final_report.get("execution_continuity",{})
            if (cont.get("recording_id") != self.continuity_id
                    or cont.get("reset_generation_start") != self.reset_generation
                    or cont.get("reset_generation_end") != self.reset_generation
                    or cont.get("live_first_attempt") is not True
                    or cont.get("winning_rank") != 1
                    or cont.get("actual_manipulation_steps") != manipulation_steps
                    or not isinstance(manipulation_steps,int) or manipulation_steps<1):
                raise ValueError("Missing continuous live execution evidence")
            if set(self.phase_start_s)!=set(PHASES) or self.hold_frames<FPS:
                raise ValueError("Incomplete video phases or less than one second recorded hold")
            last=self.next_step-self.stride
            if not last<=int(physics_step)<self.next_step:
                raise ValueError("Missing terminal video frames")
            trials=final_report["trials"]
            win=trials[0] if trials else {}
            if win.get("status")!="PHYSICAL_GRASP_SUCCESS" or win.get("rank")!=1 or win.get("executed") is not True:
                raise ValueError("First live grasp did not succeed")
            # Check rank one on its own, so a later successful candidate
            # cannot lend its evidence to the first failed attempt.
            rank_one=dict(final_report,trials=[win])
            if result_label(final_job,rank_one)!="A":
                raise ValueError("Rank-one grasp evidence is insufficient")
            self.writer.close()
            self.writer=None
            if not self.path.is_file() or self.path.stat().st_size==0:
                raise RuntimeError("No encoded video")
            import imageio.v2 as imageio
            with imageio.get_reader(str(self.path)) as reader:
                meta=reader.get_meta_data()
                if tuple(meta.get("size",()))!=(WIDTH,HEIGHT) or abs(float(meta.get("fps",0))-FPS)>.01:
                    raise RuntimeError("Encoded video resolution or rate mismatch")
                if reader.count_frames()!=self.frame_count:
                    raise RuntimeError("Encoded frame count mismatch")
            # Keep different verified starting states, up to five clips.
            # Distinct objects are preferred by the evaluation scheduler.
            cases=_eligible_metadata(self.gallery)
            if len(cases)>=MAX_VIDEOS or any(d["initial_job_id"]==self.initial_job["job_id"] for _,d in cases):
                self.discard()
                return None
            evidence=dict(protocol=PROTOCOL,status="VERIFIED_CONTINUOUS_D_TO_A",
                episode_id=self.identity.episode_id,object_id=self.identity.object_id,
                split=self.identity.split,method=self.identity.method,
                recorded_utc=datetime.now(timezone.utc).isoformat(),
                resolution=[WIDTH,HEIGHT],fps=FPS,frames=self.frame_count,
                duration_s=self.frame_count/FPS,phase_start_s=self.phase_start_s,
                initial_state_label="D",final_state_label="A",start_replay_match=self.start_match,
                live_start_snapshot_sha256=self.live_snapshot_sha256,
                initial_job_id=self.initial_job["job_id"],final_job_id=final_job["job_id"],
                grasp_start_step=self.grasp_start_step,initial_physics_step=self.initial_step,
                scene_contract_sha256=final_job["scene_contract_sha256"],
                execution_continuity=cont,winning_grasp_evidence=win["evidence"],
                video_sha256=_sha(self.path),
                scope="Native external RGB, physical episode only. Separate initial D test, no resets within clip.")
            _write_json(self.scratch/"evidence.json",evidence)
            _write_json(self.scratch/"initial_physical_report.json",dict(job=self.initial_job,report=self.initial_report))
            _write_json(self.scratch/"final_physical_report.json",dict(job=final_job,report=final_report))
            final=self.gallery/("case_"+self.identity.object_id+"_"+self.continuity_id[:10])
            os.replace(self.scratch,final)
            self.closed=True
            build_gallery(self.gallery)
            return final
        except BaseException:
            self.discard()
            raise

    def __enter__(self):return self
    def __exit__(self,*args):
        if not self.closed:self.discard()


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gallery",type=Path)
    a=p.parse_args()
    count=build_gallery(a.gallery)
    print(f"Gallery: {a.gallery.resolve() / 'index.html'} ({count} verified videos)")
