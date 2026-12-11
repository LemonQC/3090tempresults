"""Shared, deployment-facing RAL actor observation and action contract.

This module deliberately imports neither Isaac Lab nor USD. In simulation,
privileged state may train a critic but must not be concatenated here.
It produces bounded motion *requests*, never commands a physical robot.
"""
from dataclasses import dataclass
import math
import torch

ARM_JOINT_NAMES=tuple(f"joint{i}" for i in range(1,7))
ACTOR_OBSERVATION_VERSION="ral_external_depth_arm_history_v1"
ACTION_VERSION="ral_base_frame_cartesian_delta_v1"


@dataclass(frozen=True)
class MotionContract:
    # Initial conservative simulation/deployment request limits. A real
    # driver must separately enforce measured hardware/workspace limits.
    translation_m: float=.01
    rotation_rad: float=.03
    control_period_s: float=.10

    def decode(self,normalized_action):
        if normalized_action.shape[-1]!=6 or not normalized_action.is_floating_point():
            raise ValueError("Expected six normalized Cartesian action values")
        if not bool(torch.isfinite(normalized_action).all()):
            raise ValueError("Nonfinite policy action")
        if min(self.translation_m,self.rotation_rad,self.control_period_s)<=0:
            raise ValueError("Invalid motion contract")
        a=normalized_action.clamp(-1,1)
        def cap(v,limit):
            return v/v.norm(dim=-1,keepdim=True).clamp_min(1.)*limit
        return torch.cat((cap(a[...,:3],self.translation_m),
                          cap(a[...,3:],self.rotation_rad)),-1)


def actor_observation(points_base_m,point_valid,arm_q,arm_dq,previous_action):
    """Accept ONLY sensor/proprioception/history inputs.

    All tensors use batch-first ordering. q and dq are radians and rad/s,
    ordered joint1..joint6. Previous action is the normalized action actually
    applied on the previous control step (zeros at reset). Point-valid mask
    distinguishes unavailable depth from a genuine point at the base origin.
    """
    if points_base_m.ndim!=3 or points_base_m.shape[-1]!=3:
        raise ValueError("Expected B,N,3 base-frame points")
    b,n,_=points_base_m.shape
    if point_valid.shape!=(b,n) or point_valid.dtype!=torch.bool:
        raise ValueError("Expected B,N boolean point validity")
    if any(x.shape!=(b,6) for x in (arm_q,arm_dq,previous_action)):
        raise ValueError("Expected B,6 arm state and action history")
    dev=points_base_m.device
    if any(x.device!=dev for x in (point_valid,arm_q,arm_dq,previous_action)):
        raise ValueError("Actor observation tensors must share a device")
    # A rejected depth frame cannot become a plausible-looking scene.
    finite=torch.isfinite(points_base_m).all(-1)
    valid=point_valid&finite
    xyz=torch.where(valid[...,None],points_base_m,torch.zeros_like(points_base_m))
    proprio=torch.cat((arm_q,arm_dq,previous_action),-1)
    state_valid=torch.isfinite(proprio).all(-1)
    proprio=torch.where(state_valid[:,None],proprio,torch.zeros_like(proprio))
    return dict(points_base_m=xyz,point_valid=valid,proprioception=proprio,
                policy_input_valid=(valid.sum(-1)>=16)&state_valid)


class ExternalDepthActorAdapter:
    """A common sensor adapter for sim and real rectified optical Z depth.

    The caller owns device timestamps, image rectification, depth scale,
    actual arm-joint mapping and sensor freshness. No hidden sim-state fallback.
    """
    def __init__(self,depth_observation):
        self.depth=depth_observation

    def __call__(self,raw_depth,arm_q,arm_dq,previous_action,*,generator=None):
        d=self.depth(raw_depth,generator=generator)
        return self.from_points(d,arm_q,arm_dq,previous_action)

    @staticmethod
    def from_points(depth_result,arm_q,arm_dq,previous_action):
        result=actor_observation(depth_result["points_base_m"],depth_result["point_valid"],
                                 arm_q,arm_dq,previous_action)
        # Sampling with replacement can turn a single visible pixel into 512
        # points. Preserve the original sensor-validity count, not merely N.
        result["policy_input_valid"] &= depth_result["observation_valid"]
        return result
