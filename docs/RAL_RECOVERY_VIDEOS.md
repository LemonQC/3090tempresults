# RAL qualitative evidence: continuous physical recovery

## Required result

Retain up to five actual 640x480, 20 fps native external RGB videos under
`unified_4090/recovery_gallery/`. Use the normal simulation clock, fixed
external viewpoint and a continuous trajectory. Prefer diverse objects and
starts. No video is valid merely because a learned graspability score rises.

The initial D label means bounded physical failure under the fixed candidate
protocol, not global ungraspability. It is verified in a separate direct
grasp experiment. Restore that initial state once, verify correspondence,
and only then begin the continuous recovery video. There is no reset or
teleport from its first frame until successful grasp, lift and hold.
Technical failures, unknowns, direct-only successes and random-pose reset
transitions are not qualifying cases.

The strict live first-attempt video subset is qualitative evidence, not a
replacement for the full matched Seen/Unseen evaluation denominator.
Successful later candidate replays must not be stitched onto a continuous
manipulation clip.

## Integration contract for the new visual PPO evaluation

Use the deployed actor observation and action contract; not the legacy
privileged CAD recovery actor. Train using lightweight depth at scale; for
a small dedicated evaluation scene turn on the native external RGB camera
at 640x480. In simulation, use the same qualified geometry, actor checkpoint,
object scale, initial state distribution and physics settings. The evaluation
driver owns the physical reset-generation counter and monotonically increasing
physics-step counter. Increment reset generation for every scene restoration
or teleport. Do not write a success report based on a video or on a proxy.

`isaac/ral_recovery_video.py` supplies:
- `VideoIdentity` and `RecoveryVideoRecorder`, which admit only independently
  checked D reports and matched initial live states;
- `capture_native_rgb`, called per physical substep in the small evaluation
  scene, sampling every 50 ms of simulation time;
- `bind_grasp_start`, called after continuous manipulation, using the fresh
  live endpoint snapshot and the exact final physical job identity;
- `finish`, which requires qualified A evidence, rank-one live execution,
  no forbidden contact, a complete five-phase recording, and unchanged
  reset generation. The physical executor writes the
  `execution_continuity` evidence, including the recording ID, reset
  generation at start/end, live-first-attempt flag, winning rank and number
  of actually executed manipulation steps. Failed recordings are discarded;
- an atomic case directory with MP4, evidence JSON and initial/final physical
  reports, plus a static browser gallery. The encoder rechecks actual
  resolution, frame rate and frame count before publication.

The interface is implemented; **new vectorized PPO evaluation has not yet
been wired to it**. There is no new verified D-to-A clip at this revision.
Do not enable the recorder in the current Seen collection campaign, which
does not execute a learned non-prehensile recovery trajectory. Do not use
synthetic or legacy direct-only videos to fill the gallery.

## View

After the evaluation publishes clips, from the 3090 checkout run:

```bash
bash isaac/serve_ral_recovery_gallery.sh
```

Open `http://127.0.0.1:8765/` in a browser on the server, or forward port
8765 over the existing SSH connection and open the same URL locally.
The web server is bound only to localhost. The page displays the original
native RGB videos and physical verification metadata; it stays empty until
qualified evidence exists. No videos or large sensor archives are pushed
to GitHub by the ordinary campaign report exporter.
