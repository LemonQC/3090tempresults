# RAL vectorized vision / physical verification architecture

## Delivered in this revision

- `isaac/ral_depth_observation.py`: shared rectified metric-depth to
  base-frame partial-point-cloud adapter; calibrated intrinsics/extrinsics,
  valid-only sampling, explicit invalid-frame mask. No simulator imports.
- `isaac/ral_nvdr_scene.py`: GPU rasterization of visible robot, table and
  object geometry using live rigid-link transforms. No complete CAD cloud,
  object pose, or simulator segmentation is passed to an actor.
- `isaac/ral_policy_observation.py`: common external-depth/arm state/action
  history interface and bounded base-frame Cartesian delta requests.
- `isaac/ral_grasp_validation_contract.py`: independent simulation-worker
  job identity and A/D/U result evidence checks. The new worker/scheduler
  is not yet connected.
- `isaac/run_ral_vector_benchmark.sh`: preflight, native 640x480 depth
  crosscheck at eight environments, then 128/512/1024/2048 vector worlds
  with lightweight 160x120 depth and 512 valid-sampled points.
- `isaac/export_ral_vector_benchmark.sh`: small diagnostics and GPU logs.

Run from the existing 3090 checkout. No dependency install, environment
upgrade, or change to the shared 4090 worktree is performed. The small
native-depth comparison must pass before the large scene ladder is admitted.
A failed gate is a diagnostic result, not permission to loosen it silently.

This benchmark uses one real GOMP asset type per run, cloned native SR5
physics, and scripted joint targets. It measures physics and partial-depth
observation throughput only. It is not a full-policy PPO benchmark, a
mixed-object collection run, or a physical GraspNet grasp qualification.

## Next integration boundary

The existing V3 wrist-camera/GraspNet/DLS collector remains a diagnostic
reference. Do not interpret its unknown states as difficult labels.
The new grasp-validation pool must independently reproduce the job's
physical state, prove source/replay correspondence and support, infer
wrist-only candidates, execute the bounded candidate budget, and return
evidence-backed A/D/U. Batch jobs by asset and refill finished slots.
The prediction model is auxiliary; its prediction is never the final
physical task-success label. Freeze it within each PPO update cycle.

Train a visual Actor-Critic policy directly: actor uses only the shared
external-depth and arm-history observation; critic may use privileged
simulation state. No mandatory teacher/student distillation. Keep the
wrist camera at grasp checkpoints, not every control tick.

## Real-hardware portability gates

1. Measure actual external camera intrinsics and optical-to-SR5-base
   extrinsics, depth units and rectification. Do not deploy the simulation
   calibration file on hardware.
2. Verify depth availability, timing, occlusion, working distance, sensor
   noise and valid pixels against the same observation contract. Use
   representative real depth recordings to establish domain randomization.
3. Verify joint mapping, radians/rad/s, timestamp and action history
   alignment. Train and deploy with the identical frozen observation and
   action scales. Rotation increments use a base-frame rotation vector.
4. Integrate the real SR5 driver only after independent workspace, rate,
   joint-limit, collision and watchdog tests. The motion contract returns
   bounded requests and does not authorize actuator commands.
5. Validate the actual grasp verifier with measurable real outcomes.
   Simulation-native contact-force evidence is not assumed available
   from the real gripper. Test hardware in bounded, supervised stages.

The software interface is intended to be portable without redesigning the
actor. Successful simulation calibration does not prove zero-shot real
performance or certify hardware safety.
