"""Headless 5-second stability test for hover and NEURAL figure-eight flight.

Verifies per AGENTS.md rule 4:
  - Imports work cleanly on Apple Silicon (mujoco, torch, numpy, pynput).
  - Hover maintains stable 1.5m altitude with no NaNs, drift, or flipping.
  - NEURAL mode runs smoothly on PyTorch MPS (or CPU fallback).
"""

from __future__ import annotations

import numpy as np
import torch

from controller import quat_to_euler
from sim_env import DroneSimEnv


def run_hover_test(duration_s: float = 5.0, target_alt: float = 1.5) -> None:
    env = DroneSimEnv(hover_alt=target_alt)
    steps = int(duration_s / env.dt)
    zero_cmd = np.zeros(4, dtype=np.float64)

    zs = []
    xy_drifts = []
    max_tilt = 0.0

    for _ in range(steps):
        env.step(zero_cmd)
        pos, quat, vel, ang_vel = env.get_state()
        assert np.all(np.isfinite(pos)), "NaN/Inf detected in position!"
        assert np.all(np.isfinite(vel)), "NaN/Inf detected in velocity!"
        assert np.all(np.isfinite(ang_vel)), "NaN/Inf detected in angular velocity!"

        roll, pitch, _ = quat_to_euler(quat)
        tilt = max(abs(roll), abs(pitch))
        max_tilt = max(max_tilt, tilt)
        zs.append(float(pos[2]))
        xy_drifts.append(float(np.linalg.norm(pos[0:2])))

    z_arr = np.array(zs)
    max_alt_err = float(np.max(np.abs(z_arr - target_alt)))
    max_xy_drift = float(np.max(xy_drifts))

    print(
        f"[HOVER {duration_s:.1f}s] final_z={z_arr[-1]:.4f}m | "
        f"max_alt_err={max_alt_err:.4f}m | max_xy_drift={max_xy_drift:.4f}m | "
        f"max_tilt={np.degrees(max_tilt):.2f} deg"
    )
    assert max_alt_err < 0.05, f"Altitude error too large: {max_alt_err:.4f}m"
    assert max_xy_drift < 0.05, f"XY drift too large: {max_xy_drift:.4f}m"
    assert max_tilt < 0.25, f"Drone tilted too much: {np.degrees(max_tilt):.2f} deg"


def run_step_response_test() -> None:
    """Verify forward/climb/yaw commands respond cleanly without flipping."""
    env = DroneSimEnv(hover_alt=1.5)
    cmd = np.array([1.5, -0.5, 0.4, 0.8], dtype=np.float64)
    max_tilt = 0.0

    for _ in range(int(2.0 / env.dt)):
        env.step(cmd)
        pos, quat, vel, _ = env.get_state()
        assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)), "NaN in step response!"
        roll, pitch, _ = quat_to_euler(quat)
        max_tilt = max(max_tilt, abs(roll), abs(pitch))

    pos, _, vel, ang_vel = env.get_state()
    print(
        f"[STEP  2.0s] pos=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f})m | "
        f"vel=({vel[0]:+.2f}, {vel[1]:+.2f}, {vel[2]:+.2f})m/s | "
        f"wz={ang_vel[2]:+.2f}rad/s | max_tilt={np.degrees(max_tilt):.2f} deg"
    )
    assert pos[2] > 1.8, f"Expected climb > 1.8m, got {pos[2]:.2f}m"
    assert max_tilt < 0.65, f"Step response tilted too much: {np.degrees(max_tilt):.2f} deg"


def run_neural_mode_test(duration_s: float = 5.0) -> None:
    """Verify PyTorch MPS/CPU neural policy runs stably for 5 seconds."""
    env = DroneSimEnv(hover_alt=1.5)
    env.set_mode("NEURAL")
    print(f"[NEURAL] device={env.policy.device} (mps_available={torch.backends.mps.is_available()})")

    max_tilt = 0.0
    min_z = float("inf")
    max_z = -float("inf")

    for _ in range(int(duration_s / env.dt)):
        cmd = env.get_neural_command()
        env.step(cmd)
        pos, quat, vel, _ = env.get_state()
        assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)), "NaN in NEURAL mode!"
        roll, pitch, _ = quat_to_euler(quat)
        max_tilt = max(max_tilt, abs(roll), abs(pitch))
        min_z = min(min_z, float(pos[2]))
        max_z = max(max_z, float(pos[2]))

    pos = env.data.qpos[0:3]
    print(
        f"[NEURAL {duration_s:.1f}s] final_pos=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f})m | "
        f"z_range=[{min_z:.2f}, {max_z:.2f}]m | max_tilt={np.degrees(max_tilt):.2f} deg"
    )
    assert min_z > 0.8 and max_z < 3.0, f"Unexpected altitude range [{min_z:.2f}, {max_z:.2f}]"
    assert max_tilt < 0.6, f"NEURAL mode tilted too much: {np.degrees(max_tilt):.2f} deg"


if __name__ == "__main__":
    run_hover_test(duration_s=5.0, target_alt=1.5)
    run_step_response_test()
    run_neural_mode_test(duration_s=5.0)
    print("ALL HEADLESS STABILITY TESTS PASSED.")
