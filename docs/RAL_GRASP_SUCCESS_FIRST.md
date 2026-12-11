# RAL research decision: grasp-success-first (2026-12-11)

This note supersedes any requirement in earlier pilot plans that every object
must have a positive/negative pair, a difficult orientation, or a mandatory
non-prehensile action.

## Objective

Maximize the probability of an actual stable grasp at the end of the task.
A successful direct grasp is a complete task success. For states where the
direct grasp is unsuccessful, a shared policy may push, nudge, translate,
rotate, flip, or otherwise change the object within the permitted workspace.
There is no prescribed target pose, required rotation, or required contact
motion. Already graspable objects must not be manipulated unnecessarily.

## State bank and scheduling

- Keep verified positive A, bounded physical failure D, and unknown U separate.
- A random reset/pose perturbation is an initialization distribution, never an
  executed robot action or a proof of a physical transition.
- Do not require a D sample for each object. Record per-object attempts,
  stable states, A/D/U, direct grasp successes, and coverage of placements.
- An object with no D observed after a bounded sampling budget can be screened
  as NO_HARD_OBSERVED. This is not a proof of universal graspability.
- Allocate fewer difficult-state searches to such objects; retain their A
  samples and periodic unbiased rechecks. Never exclude them from overall
  end-to-end evaluations.
- Objects with no positive, observation failures, control failures, no eligible
  candidates, or unsafe trajectories require separate diagnostics. Do not
  relabel technical failures as physical D.
- Maintain a separately frozen test distribution, including easy, difficult,
  and unknown outcomes.

## Policy and metrics (design, not implemented by this note)

Use a direct-grasp/stop decision, or an explicit direct-grasp-first wrapper,
with continuous non-prehensile motion only when appropriate. The main terminal
reward is actual successful grasp under a fixed protocol. Use step/action and
unsafe-state penalties; any learned graspability estimate is auxiliary, not
a success label. Freeze the estimate during each PPO update cycle and use
physical outcomes to update the bank between cycles. Do not require a minimum
object rotation or displacement as a condition for success.

Primary metric: number of successful complete tasks / all scheduled tasks.
Count initial direct successes and recovery successes once each. Also report
direct-only baseline, conditional recovery among initially verified failures,
unknown rate, unnecessary-manipulation rate, action/time budget, and extra
grasp-verification cost. Match test starts and budgets across methods.

## Camera roles

- Wrist RGB-D (640x480): acquire a point cloud before a direct grasp or a
  post-manipulation grasp attempt; run GraspNet on that point cloud.
- Fixed external RGB-D (640x480 in simulation): observe object and robot
  interaction for the visual manipulation policy. The intended PPO visual
  input is this fixed camera, with robot proprioception; do not require
  continuous wrist-camera rendering during manipulation.
- Privileged simulation PPO teacher may train without either rendered
  camera, using object geometry/state and proprioception. Distill or train
  a visual policy using the external camera later. Any learned graspability
  auxiliary model must be evaluated with the observation inputs actually
  available at deployment. Check that the physical external camera exposes
  depth before assuming external RGB-D at deployment.
- Current seed collector uses wrist-only GraspNet; its external view is an
  archive, not an implemented PPO policy input. The physics qualification
  benchmark intentionally disables both cameras.

## Current engineering priority

Validate the SR5 physical executor separately from learned candidate quality.
Use an explicitly specified simulated calibration fixture when historical
positive snapshots are unavailable. Proposed fixture targets are not labels:
each must pass actual grasp, lift, bilateral contact, unsupported hold, slip,
rotation and forbidden-contact checks. Scale from 8 to 512 physical worlds
only after the smaller scale passes. Report no-camera physics throughput
separately from 640x480 dual-camera collection throughput.
