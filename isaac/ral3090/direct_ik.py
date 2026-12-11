"""Fast straight-line, endpoint-checked motion for SR5 grasp simulation."""

import numpy as np
from scipy.spatial.transform import Rotation

from srnew.grasp import Direct


class EndpointIKDirect(Direct):
    """Command the TCP directly toward a fixed pose using the native differential IK."""

    def move(self, name, target, r, active, cap, speed):
        sim = self.s
        start = len(sim.trace)
        valid = active & ~sim.unsafe
        ik_pos = np.zeros(sim.n)
        ik_rot = np.zeros(sim.n)
        endpoint_margin = np.zeros(sim.n)
        if valid.any():
            selected = np.flatnonzero(valid)
            end, ok, pe, re = sim.planner.solve(target[selected], r[selected], sim.q()[selected])
            ik_pos[selected], ik_rot[selected] = pe, re
            endpoint_margin[selected] = sim.planner.table_margin(end)
            valid[selected] &= ok & (endpoint_margin[selected] >= .001)
        position_tol, rotation_tol = .006, .1
        max_translation = speed * 1.5 * sim.env.step_dt
        max_rotation = 1.2 * sim.env.step_dt
        budget = min(cap, max(0, self.group_limit - len(sim.trace) - 24))
        for _ in range(budget):
            tcp = sim.tcp()
            delta = target - tcp[:, :3, 3]
            twist = Rotation.from_matrix(r @ np.swapaxes(tcp[:, :3, :3], 1, 2)).as_rotvec()
            distance, angle = np.linalg.norm(delta, axis=1), np.linalg.norm(twist, axis=1)
            keep = valid & ~sim.unsafe & ((distance >= position_tol) | (angle >= rotation_tol))
            if not keep.any():
                break
            delta *= np.minimum(1., max_translation / np.maximum(distance, 1e-8))[:, None]
            twist *= np.minimum(1., max_rotation / np.maximum(angle, 1e-8))[:, None]
            command = np.clip(np.c_[delta / .02, twist / .03], -1., 1.).astype(np.float32)
            command[~keep] = 0.
            self.step(name, keep, command, goal=target)
        tcp = sim.tcp()
        pe = np.linalg.norm(target - tcp[:, :3, 3], axis=1)
        re = Rotation.from_matrix(r @ np.swapaxes(tcp[:, :3, :3], 1, 2)).magnitude()
        reached = valid & ~sim.unsafe & (pe < position_tol) & (re < rotation_tol)
        self.stages.append({"stage": name, "begin_tick": start, "end_tick": len(sim.trace),
                            "attempted": active.tolist(), "reached": reached.tolist(),
                            "unsafe": sim.unsafe.tolist(), "endpoint_gate_passed": valid.tolist(),
                            "endpoint_table_margin_m": endpoint_margin.tolist(),
                            "endpoint_error_m": pe.tolist(), "endpoint_error_rad": re.tolist(),
                            "ik_prediction_error_m": ik_pos.tolist(), "ik_prediction_error_rad": ik_rot.tolist()})
        return reached
