# Recovery diagnostic v2 — development only

The 2026-12-13 probe ran 64 trials on six unique source states; none produced D→A.
All 15 pregrasp failures were rejected by path admission, and ten unsafe contacts
were gripper body–object contacts. The existing IK solver already uses eight
initializations. Do not relax native safety checks or train PPO on these failures.

Run from the repository root, using the original local Seen campaign:

```bash
bash isaac/run_ral_paired_probe.sh "$CAMPAIGN" --diagnostic=calibration --worlds=8 --rounds=8
bash isaac/export_ral_paired_probe.sh
```

The calibration uses stored, independently verified A states. It replays each
recorded successful candidate in its current world, then replays the same
measured start with a fresh wrist RGB-D GraspNet inference. Both branches use
the same strict physical success predicate. All scheduled trials, including
replay failures, count in the denominator. The development gate is 90% fixed,
80% fresh, at least five distinct source states repeated at least twice.
Failure to meet the gate is a useful diagnostic, not evidence of ungraspability.

Only after inspecting the gate and failure cases:

```bash
bash isaac/run_ral_paired_probe.sh "$CAMPAIGN" --diagnostic=recovery --worlds=8 --rounds=8
bash isaac/export_ral_paired_probe.sh
```

The recovery mode prefers objects with both historical A and D, and uses a
separate source bank. It compares direct, intervention, and matched no-op
branches; the idle branch runs the measured intervention duration in physics
ticks, followed by an explicitly logged settling overhead. Raw recovery and
controlled recovery (direct D, idle D, post A, lasting physical change) are
reported separately. This is still a bounded discovery probe, not an efficacy
estimate. No action-space or reward changes are made to genuine PPO.

Both diagnostic modes use 12 direct IK knots, then a bounded high-route
fallback only for rejected worlds; the same existing joint-jump, duration,
clearance, tracking and native contact thresholds remain. Per-candidate
diagnostics record route and rejection category. The legacy collector and
PPO entry points keep their original settings. No collision-guard weakening.

Validation: launchers compile the generated source and run the existing scale
guard audit before starting Isaac. Real execution and physical calibration
must be verified on the GPU server. Do not interpret a successful process
exit alone as a passed calibration gate.
