"""Cascading PID controller for a 4-rotor X-configuration quadrotor.

Translates high-level velocity commands [target_vx, target_vy, target_vz, yaw_rate]
(horizontal velocities in the drone's yaw-aligned body frame by default) into
individual motor thrusts [T_fl, T_fr, T_rl, T_rr] in Newtons.
"""

from __future__ import annotations

import numpy as np


def quat_to_euler(quat: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion [w, x, y, z] to (roll, pitch, yaw) radians."""
    w, x, y, z = quat
    # Roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))

    # Pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    pitch = float(np.arcsin(np.clip(sinp, -1.0, 1.0)))

    # Yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


class CascadingPIDController:
    """Outer velocity/altitude loop + inner attitude/rate loop."""

    def __init__(
        self,
        mass: float = 1.0,
        gravity: float = 9.81,
        arm_xy: float = 0.16,
        yaw_torque_coeff: float = 0.02,
        max_motor_thrust: float = 8.0,
        max_tilt: float = 0.55,
    ) -> None:
        self.mass = float(mass)
        self.g = float(gravity)
        self.arm_xy = float(arm_xy)
        self.c_q = float(yaw_torque_coeff)
        self.max_thrust = float(max_motor_thrust)
        self.max_tilt = float(max_tilt)

        # Control allocation matrix M such that M @ [T_fl, T_fr, T_rl, T_rr] = [F, tau_x, tau_y, tau_z]
        L = self.arm_xy
        q = self.c_q
        self.mixer = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],      # Total thrust (+z)
                [L, -L, L, -L],            # Roll torque (+x: left up)
                [-L, -L, L, L],            # Pitch torque (+y: nose down)
                [q, -q, -q, q],            # Yaw reaction torque (+z)
            ],
            dtype=np.float64,
        )
        self.mixer_inv = np.linalg.inv(self.mixer)

        # Outer loop: horizontal velocity PID (body-yaw frame) - tuned snappy
        self.kp_vxy = 3.6
        self.ki_vxy = 0.20
        self.kd_vxy = 0.10

        # Outer loop: altitude hold (z) + vertical velocity damping (vz)
        self.kp_z = 7.5
        self.kd_z = 4.8
        self.ki_z = 1.0

        # Inner loop: attitude PD (roll, pitch) and yaw rate P
        self.kp_att = 2.40
        self.kd_att = 0.42
        self.kp_yaw_rate = 0.32

        self.reset(target_z=1.5)

    def reset(self, target_z: float = 1.5) -> None:
        """Reset integrators and altitude setpoint."""
        self.target_z = float(target_z)
        self.int_vx = 0.0
        self.int_vy = 0.0
        self.int_z = 0.0
        self.prev_evx = 0.0
        self.prev_evy = 0.0
        self.filt_devx = 0.0
        self.filt_devy = 0.0

    def compute(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        vel_world: np.ndarray,
        ang_vel_body: np.ndarray,
        cmd: np.ndarray,
        dt: float,
        frame: str = "body_yaw",
    ) -> np.ndarray:
        """Compute 4 motor thrusts from state and high-level command.

        Args:
            pos: World position [x, y, z].
            quat: Orientation quaternion [w, x, y, z].
            vel_world: Linear velocity in world frame [vx, vy, vz].
            ang_vel_body: Angular velocity in body frame [wx, wy, wz].
            cmd: [target_vx, target_vy, target_vz, yaw_rate].
            dt: Time step in seconds.
            frame: "body_yaw" (default, W/S/A/D relative to heading) or "world".
        """
        dt = max(float(dt), 1e-5)
        target_vx, target_vy, target_vz, target_yaw_rate = (float(c) for c in cmd)

        roll, pitch, yaw = quat_to_euler(quat)
        cy, sy = np.cos(yaw), np.sin(yaw)

        # Horizontal velocity in body-yaw frame
        vx_body = cy * vel_world[0] + sy * vel_world[1]
        vy_body = -sy * vel_world[0] + cy * vel_world[1]

        if frame == "world":
            tvx_body = cy * target_vx + sy * target_vy
            tvy_body = -sy * target_vx + cy * target_vy
        else:
            tvx_body = target_vx
            tvy_body = target_vy

        # Horizontal velocity errors
        evx = tvx_body - vx_body
        evy = tvy_body - vy_body

        self.int_vx = float(np.clip(self.int_vx + evx * dt, -2.0, 2.0))
        self.int_vy = float(np.clip(self.int_vy + evy * dt, -2.0, 2.0))

        raw_devx = (evx - self.prev_evx) / dt
        raw_devy = (evy - self.prev_evy) / dt
        self.prev_evx = evx
        self.prev_evy = evy
        # Light low-pass filter avoids single-step derivative spikes on keypress
        alpha = 0.2
        self.filt_devx = (1.0 - alpha) * self.filt_devx + alpha * raw_devx
        self.filt_devy = (1.0 - alpha) * self.filt_devy + alpha * raw_devy

        ax_des = self.kp_vxy * evx + self.ki_vxy * self.int_vx + self.kd_vxy * self.filt_devx
        ay_des = self.kp_vxy * evy + self.ki_vxy * self.int_vy + self.kd_vxy * self.filt_devy

        # Altitude setpoint integration from target_vz for drift-free hover
        self.target_z = float(np.clip(self.target_z + target_vz * dt, 0.25, 12.0))
        ez = self.target_z - float(pos[2])
        evz = target_vz - float(vel_world[2])
        self.int_z = float(np.clip(self.int_z + ez * dt, -1.5, 1.5))

        az_des = self.kp_z * ez + self.kd_z * evz + self.ki_z * self.int_z
        total_acc_z = max(self.g + az_des, 1.0)

        # Tilt-compensated thrust magnitude (prevents losing altitude while banking)
        cos_tilt = max(float(np.cos(roll) * np.cos(pitch)), 0.5)
        f_total = self.mass * total_acc_z / cos_tilt

        # Desired roll & pitch from desired horizontal accelerations in body-yaw frame:
        # +pitch (nose down) -> +ax; +roll (right wing down) -> -ay
        pitch_des = float(np.clip(np.arctan2(ax_des, total_acc_z), -self.max_tilt, self.max_tilt))
        roll_des = float(np.clip(-np.arctan2(ay_des, total_acc_z), -self.max_tilt, self.max_tilt))

        # Inner attitude PD loop
        tau_x = self.kp_att * (roll_des - roll) - self.kd_att * float(ang_vel_body[0])
        tau_y = self.kp_att * (pitch_des - pitch) - self.kd_att * float(ang_vel_body[1])
        tau_z = self.kp_yaw_rate * (target_yaw_rate - float(ang_vel_body[2]))

        wrench = np.array([f_total, tau_x, tau_y, tau_z], dtype=np.float64)
        thrusts = self.mixer_inv @ wrench
        return np.clip(thrusts, 0.0, self.max_thrust)
