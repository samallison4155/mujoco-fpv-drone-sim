"""Sequential 6-gate S-curve course tracker and trial outcome evaluator.

Highlights the active gate panel in MuJoCo, detects clean plane crossings
within each gate's opening, tracks collisions and action jerk, and reports
ACTIVE / COMPLETE / FAILED trial status.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from controller import quat_to_euler

# Colors for gate visual-only inner highlight panels
COLOR_ACTIVE = np.array([0.15, 0.95, 0.45, 0.34], dtype=np.float32)
COLOR_PENDING = np.array([0.45, 0.55, 0.70, 0.14], dtype=np.float32)
COLOR_CLEARED = np.array([0.12, 0.55, 0.30, 0.05], dtype=np.float32)


@dataclass
class GateSpec:
    name: str
    center: np.ndarray  # [x, y, z]
    yaw: float          # rad, normal direction points along (cos(yaw), sin(yaw))
    half_width: float   # m
    max_z: float        # m
    panel_geom_id: int

    @property
    def normal(self) -> np.ndarray:
        return np.array([np.cos(self.yaw), np.sin(self.yaw)], dtype=np.float64)

    @property
    def tangent(self) -> np.ndarray:
        return np.array([-np.sin(self.yaw), np.cos(self.yaw)], dtype=np.float64)


class GateCourse:
    """Tracks sequential progress through the 6-gate S-curve arena course."""

    MAX_TRIAL_TIME_S = 60.0

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.gates: list[GateSpec] = [
            GateSpec("gate1", np.array([10.0, 0.0, 1.47]), 0.0, 0.80, 2.18, self._panel_id("gate1_panel")),
            GateSpec("gate2", np.array([22.0, 6.0, 1.47]), 0.30, 0.80, 2.18, self._panel_id("gate2_panel")),
            GateSpec("gate3", np.array([35.0, 11.0, 1.47]), -0.15, 0.80, 2.18, self._panel_id("gate3_panel")),
            GateSpec("gate4", np.array([47.0, 2.0, 1.47]), -0.55, 0.80, 2.18, self._panel_id("gate4_panel")),
            GateSpec("gate5", np.array([56.0, -10.0, 1.47]), -0.25, 0.80, 2.18, self._panel_id("gate5_panel")),
            GateSpec("gate6", np.array([66.0, -4.0, 1.50]), 0.25, 0.83, 2.24, self._panel_id("gate6_panel")),
        ]
        self.waypoints = np.stack([g.center for g in self.gates], axis=0)
        self.drone_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.reset()

    def _panel_id(self, name: str) -> int:
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        return int(gid)

    def reset(self, start_time: float = 0.0) -> None:
        self.active_idx = 0
        self.gates_cleared = 0
        self.status = "ACTIVE"  # "ACTIVE", "COMPLETE", "FAILED"
        self.fail_reason = ""
        self.start_time = float(start_time)
        self.elapsed_s = 0.0
        self.collision_count = 0
        self._in_collision = False
        self._prev_pos: np.ndarray | None = None
        self._prev_cmd: np.ndarray | None = None
        self._jerk_sum = 0.0
        self._jerk_samples = 0
        self.update_highlights()

    @property
    def active_waypoint(self) -> np.ndarray:
        if self.active_idx < len(self.gates):
            return self.gates[self.active_idx].center
        return self.gates[-1].center

    @property
    def mean_action_jerk(self) -> float:
        if self._jerk_samples == 0:
            return 0.0
        return self._jerk_sum / self._jerk_samples

    def update_highlights(self, active_color_override: np.ndarray | None = None) -> None:
        """Update gate inner panel colors directly in model.geom_rgba."""
        active_rgba = active_color_override if active_color_override is not None else COLOR_ACTIVE
        for idx, gate in enumerate(self.gates):
            gid = gate.panel_geom_id
            if gid < 0:
                continue
            if idx < self.active_idx:
                self.model.geom_rgba[gid] = COLOR_CLEARED
            elif idx == self.active_idx:
                self.model.geom_rgba[gid] = active_rgba
            else:
                self.model.geom_rgba[gid] = COLOR_PENDING

    def _detect_collision(self, data: mujoco.MjData) -> bool:
        """Return True if the drone is currently in contact with any world geom."""
        for i in range(data.ncon):
            c = data.contact[i]
            b1 = int(self.model.geom_bodyid[c.geom1])
            b2 = int(self.model.geom_bodyid[c.geom2])
            if (b1 == self.drone_body_id and b2 == 0) or (b2 == self.drone_body_id and b1 == 0):
                return True
        return False

    def update(
        self,
        data: mujoco.MjData,
        cmd: np.ndarray,
        dt: float,
        active_color_override: np.ndarray | None = None,
    ) -> tuple[bool, str]:
        """Advance gate tracking for one step.

        Returns:
            (cleared_gate, status): True on the exact step a gate is cleared.
        """
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7]

        if self.status != "ACTIVE":
            self._prev_pos = pos
            return False, self.status

        self.elapsed_s = max(0.0, float(data.time) - self.start_time)

        # Accumulate action jerk (||delta_cmd|| / dt)
        if self._prev_cmd is not None and dt > 0.0:
            jerk = float(np.linalg.norm(cmd - self._prev_cmd) / dt)
            self._jerk_sum += jerk
            self._jerk_samples += 1
        self._prev_cmd = np.asarray(cmd, dtype=np.float64).copy()

        # Debounced collision counter
        colliding = self._detect_collision(data)
        if colliding and not self._in_collision:
            self.collision_count += 1
        self._in_collision = colliding

        # Crash / timeout failure checks
        roll, pitch, _ = quat_to_euler(quat)
        if (self.elapsed_s > 0.5 and pos[2] < 0.14) or abs(roll) > 1.25 or abs(pitch) > 1.25:
            self.status = "FAILED"
            self.fail_reason = "CRASH"
            self._prev_pos = pos
            return False, self.status

        if self.elapsed_s >= self.MAX_TRIAL_TIME_S:
            self.status = "FAILED"
            self.fail_reason = "TIMEOUT"
            self._prev_pos = pos
            return False, self.status

        cleared = False
        if self._prev_pos is not None and self.active_idx < len(self.gates):
            gate = self.gates[self.active_idx]
            d_prev = float(np.dot(self._prev_pos[0:2] - gate.center[0:2], gate.normal))
            d_curr = float(np.dot(pos[0:2] - gate.center[0:2], gate.normal))

            # Crossed gate plane in either direction within opening bounds
            if (d_prev <= 0.0 and d_curr > 0.0) or (d_prev >= 0.0 and d_curr < 0.0):
                alpha = abs(d_prev) / max(abs(d_prev) + abs(d_curr), 1e-6)
                cross_pos = self._prev_pos + alpha * (pos - self._prev_pos)
                lateral = abs(float(np.dot(cross_pos[0:2] - gate.center[0:2], gate.tangent)))
                if lateral <= gate.half_width and 0.15 <= cross_pos[2] <= gate.max_z:
                    self.active_idx += 1
                    self.gates_cleared += 1
                    cleared = True
                    self.update_highlights(active_color_override=active_color_override)
                    if self.gates_cleared >= len(self.gates):
                        self.status = "COMPLETE"

        self._prev_pos = pos
        return cleared, self.status
