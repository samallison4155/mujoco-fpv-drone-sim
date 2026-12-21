"""Decoupled MuJoCo quadrotor simulation environment.

Contains physics loading, local/relative observation extraction (including
nearest obstacle and target waypoint vectors), PID control, and neural policy
with zero viewer dependencies so headless tests can run directly from CLI.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from controller import CascadingPIDController, quat_to_euler
from policy import NeuralPolicy

DEFAULT_XML = Path(__file__).resolve().parent / "drone.xml"

# Default waypoint loop threading the arena's fly-through gates
ARENA_WAYPOINTS = np.array(
    [
        [10.0, 0.0, 2.2],    # Gate 1
        [26.0, 4.0, 2.4],    # Gate 2
        [12.0, 20.0, 2.2],   # Gate 3
        [-18.0, 0.0, 2.3],   # Gate 5
        [18.0, -20.0, 2.4],  # Gate 4
        [0.0, 0.0, 1.5],     # Home pad
    ],
    dtype=np.float64,
)


class DroneSimEnv:
    """Headless quadrotor environment wrapping MuJoCo + PID + NeuralPolicy."""

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_XML,
        hover_alt: float = 1.5,
        weights_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.hover_alt = float(hover_alt)

        total_mass = float(self.model.body_mass[1:].sum())
        gravity = float(abs(self.model.opt.gravity[2]))
        self.controller = CascadingPIDController(mass=total_mass, gravity=gravity)
        self.policy = NeuralPolicy(obs_dim=18, act_dim=4, weights_path=weights_path, mode="figure8", device=device)

        self._obstacles_xy, self._obstacles_r = self._extract_static_obstacles()
        self.waypoints = ARENA_WAYPOINTS.copy()
        self.wp_idx = 0

        self.mode = "MANUAL"  # "MANUAL" or "NEURAL"
        self.neural_start_time = 0.0
        self.reset(hover_alt=self.hover_alt)

    def _extract_static_obstacles(self) -> tuple[np.ndarray, np.ndarray]:
        """Cache static worldbody obstacle centers and effective horizontal radii."""
        centers = []
        radii = []
        skip_prefixes = ("floor", "home_pad", "fence_")
        for geom_id in range(self.model.ngeom):
            if self.model.geom_bodyid[geom_id] != 0:
                continue  # skip drone body geoms
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if name.startswith(skip_prefixes):
                continue
            pos = self.model.geom_pos[geom_id]
            size = self.model.geom_size[geom_id]
            gtype = self.model.geom_type[geom_id]
            if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                r = float(size[0])
            else:
                r = float(max(size[0], size[1]))
            centers.append([pos[0], pos[1]])
            radii.append(r)

        if not centers:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        return np.asarray(centers, dtype=np.float64), np.asarray(radii, dtype=np.float64)

    def reset(self, hover_alt: float | None = None) -> np.ndarray:
        """Reset drone cleanly to hover altitude with zero velocity."""
        if hover_alt is not None:
            self.hover_alt = float(hover_alt)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, self.hover_alt]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        self.controller.reset(target_z=self.hover_alt)
        self.wp_idx = 0
        mujoco.mj_forward(self.model, self.data)
        self.neural_start_time = float(self.data.time)
        return self.get_observation()

    def set_mode(self, mode: str) -> str:
        """Switch between MANUAL and NEURAL flight modes seamlessly."""
        mode = mode.upper()
        if mode not in ("MANUAL", "NEURAL"):
            raise ValueError(f"Unknown mode: {mode}")
        if mode != self.mode:
            self.mode = mode
            self.neural_start_time = float(self.data.time)
            self.controller.target_z = float(np.clip(self.data.qpos[2], 0.5, 12.0))
        return self.mode

    def toggle_mode(self) -> str:
        """Toggle between MANUAL and NEURAL mode."""
        return self.set_mode("NEURAL" if self.mode == "MANUAL" else "MANUAL")

    def get_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (pos, quat, vel_world, ang_vel_body)."""
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        vel_world = self.data.qvel[0:3].copy()
        ang_vel_body = self.data.qvel[3:6].copy()
        return pos, quat, vel_world, ang_vel_body

    def get_observation(self) -> np.ndarray:
        """Return 18-dim local/relative observation vector for BC training & inference.

        Features:
          [0]     altitude z (m)
          [1:4]   vx_body, vy_body, vz (m/s)
          [4:6]   roll, pitch (rad)
          [6:9]   wx, wy, wz body angular rates (rad/s)
          [9:12]  nearest obstacle relative (dx_body, dy_body, surface_dist)
          [12:16] target waypoint relative (dx_body, dy_body, dz, dist)
          [16:18] phase sin/cos (for fallback figure-eight timing)
        """
        pos, quat, vel_world, ang_vel_body = self.get_state()
        roll, pitch, yaw = quat_to_euler(quat)
        cy, sy = np.cos(yaw), np.sin(yaw)

        # Body-yaw-frame linear velocity
        vx_body = cy * vel_world[0] + sy * vel_world[1]
        vy_body = -sy * vel_world[0] + cy * vel_world[1]

        # Nearest static obstacle relative to drone in body-yaw frame
        if len(self._obstacles_xy) > 0:
            deltas = self._obstacles_xy - pos[0:2]
            center_dists = np.linalg.norm(deltas, axis=1)
            surf_dists = center_dists - self._obstacles_r
            idx = int(np.argmin(surf_dists))
            dx_w, dy_w = deltas[idx]
            obs_dx = cy * dx_w + sy * dy_w
            obs_dy = -sy * dx_w + cy * dy_w
            obs_dist = float(np.clip(surf_dists[idx], -1.0, 50.0))
        else:
            obs_dx, obs_dy, obs_dist = 50.0, 0.0, 50.0

        # Active target waypoint (advances automatically within 2.5m)
        wp = self.waypoints[self.wp_idx]
        wp_delta_w = wp - pos
        wp_dist = float(np.linalg.norm(wp_delta_w))
        if wp_dist < 2.5:
            self.wp_idx = (self.wp_idx + 1) % len(self.waypoints)
            wp = self.waypoints[self.wp_idx]
            wp_delta_w = wp - pos
            wp_dist = float(np.linalg.norm(wp_delta_w))

        wp_dx = cy * wp_delta_w[0] + sy * wp_delta_w[1]
        wp_dy = -sy * wp_delta_w[0] + cy * wp_delta_w[1]
        wp_dz = float(wp_delta_w[2])

        t_rel = float(self.data.time) - self.neural_start_time
        return np.array(
            [
                pos[2],
                vx_body,
                vy_body,
                vel_world[2],
                roll,
                pitch,
                ang_vel_body[0],
                ang_vel_body[1],
                ang_vel_body[2],
                obs_dx,
                obs_dy,
                obs_dist,
                wp_dx,
                wp_dy,
                wp_dz,
                wp_dist,
                np.sin(0.55 * t_rel),
                np.cos(0.55 * t_rel),
            ],
            dtype=np.float32,
        )

    def get_neural_command(self) -> np.ndarray:
        """Query the PyTorch MLP policy for a safe high-level velocity command."""
        obs = self.get_observation()
        t_rel = float(self.data.time) - self.neural_start_time
        return self.policy.predict(obs, t_rel)

    def step(self, cmd: np.ndarray, frame: str = "body_yaw") -> np.ndarray:
        """Advance simulation by one MuJoCo physics step using the PID controller."""
        pos, quat, vel_world, ang_vel_body = self.get_state()
        thrusts = self.controller.compute(
            pos=pos,
            quat=quat,
            vel_world=vel_world,
            ang_vel_body=ang_vel_body,
            cmd=cmd,
            dt=self.dt,
            frame=frame,
        )
        self.data.ctrl[:] = thrusts
        mujoco.mj_step(self.model, self.data)
        return thrusts
