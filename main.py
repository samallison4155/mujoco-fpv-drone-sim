"""Interactive 3D quadrotor drone simulator using MuJoCo passive viewer.

Controls:
  W / S          : Forward / Backward velocity (body-yaw frame)
  A / D          : Left / Right velocity (body-yaw frame)
  Up / Down      : Climb / Descend velocity
  Left / Right   : Yaw Left / Right rate
  Spacebar       : Toggle MANUAL <-> NEURAL (autonomous) mode
  R              : Reset drone to 1.5m hover
  Esc / Close    : Quit simulator

Usage:
  python main.py
  python main.py --record
  python main.py --weights checkpoints/policy.pt
"""

from __future__ import annotations

import argparse
import threading
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard

from sim_env import DroneSimEnv


class KeyboardController:
    """Thread-safe key-hold tracker outputting [target_vx, target_vy, target_vz, yaw_rate]."""

    def __init__(self, env: DroneSimEnv) -> None:
        self.env = env
        self.lock = threading.Lock()
        self.pressed: set[str] = set()
        self.reset_requested = False

        self.v_xy = 3.0      # m/s (snappy manual response)
        self.v_z = 1.8       # m/s
        self.yaw_rate = 2.0  # rad/s

        self._cmd_buf = np.zeros(4, dtype=np.float64)
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )

    def start(self) -> None:
        self._listener.start()

    def stop(self) -> None:
        self._listener.stop()

    @staticmethod
    def _key_name(key: keyboard.Key | keyboard.KeyCode) -> str | None:
        if isinstance(key, keyboard.KeyCode) and key.char is not None:
            return key.char.lower()
        if key == keyboard.Key.up:
            return "up"
        if key == keyboard.Key.down:
            return "down"
        if key == keyboard.Key.left:
            return "left"
        if key == keyboard.Key.right:
            return "right"
        if key == keyboard.Key.space:
            return "space"
        return None

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        name = self._key_name(key)
        if name is None:
            return
        with self.lock:
            is_fresh = name not in self.pressed
            self.pressed.add(name)
            if is_fresh and name == "space":
                mode = self.env.toggle_mode()
                print(f"\n>>> MODE SWITCHED TO: {mode} <<<", flush=True)
            elif is_fresh and name == "r":
                self.reset_requested = True

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        name = self._key_name(key)
        if name is None:
            return
        with self.lock:
            self.pressed.discard(name)

    def consume_reset(self) -> bool:
        with self.lock:
            if self.reset_requested:
                self.reset_requested = False
                return True
            return False

    def get_command(self) -> np.ndarray:
        with self.lock:
            keys = self.pressed
            # Support both W/A/S/D and conflict-free I/J/K/L
            fwd = 1.0 if ("w" in keys or "i" in keys) else 0.0
            back = 1.0 if ("s" in keys or "k" in keys) else 0.0
            left = 1.0 if ("a" in keys or "j" in keys) else 0.0
            right = 1.0 if ("d" in keys or "l" in keys) else 0.0
            vx = fwd - back
            vy = left - right
            vz = (1.0 if "up" in keys else 0.0) - (1.0 if "down" in keys else 0.0)
            yr = (1.0 if "left" in keys else 0.0) - (1.0 if "right" in keys else 0.0)
        self._cmd_buf[0] = vx * self.v_xy
        self._cmd_buf[1] = vy * self.v_xy
        self._cmd_buf[2] = vz * self.v_z
        self._cmd_buf[3] = yr * self.yaw_rate
        return self._cmd_buf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M4 Mac Neural Drone Simulator")
    parser.add_argument("--record", action="store_true", help="Record (state, action) pairs during MANUAL flight")
    parser.add_argument("--weights", type=str, default=None, help="Path to trained PyTorch MLP weights (.pt)")
    parser.add_argument("--alt", type=float, default=1.5, help="Initial hover altitude in meters")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto", help="PyTorch inference device")
    return parser.parse_args()


def print_banner(env: DroneSimEnv, recording: bool, render_hz: float, policy_hz: float) -> None:
    print("=" * 64)
    print("  M4 Mac Neural Drone Simulator")
    policy_status = (
        f"trained BC ({env.policy.weights_file.name})"
        if env.policy.has_trained_weights and env.policy.weights_file is not None
        else "figure-8 fallback (no drone_policy.pt found)"
    )
    print(f"  PyTorch device : {env.policy.device}")
    print(f"  NEURAL policy  : {policy_status}")
    print(f"  Loop rates     : physics={1.0 / env.dt:.0f} Hz | policy={policy_hz:.0f} Hz | render={render_hz:.0f} Hz")
    print(f"  Starting mode  : {env.mode} (hover @ {env.hover_alt:.2f}m)")
    print(f"  Recording      : {'ON -> saves flight_data.npz on exit' if recording else 'OFF'}")
    print("-" * 64)
    print("  I/K or W/S     : Forward / Backward (I/J/K/L avoid MuJoCo hotkeys)")
    print("  J/L or A/D     : Left / Right")
    print("  Up / Down      : Climb / Descend")
    print("  Left / Right   : Yaw Left / Right")
    print("  Spacebar       : Toggle MANUAL <-> NEURAL")
    print("  R              : Reset to hover")
    print("  Tip: Keep Terminal focused (or use I/J/K/L) so MuJoCo's built-in")
    print("       viewer hotkeys (W=wireframe, S=hide static geoms) don't fire.")
    print("=" * 64, flush=True)


def main() -> None:
    args = parse_args()
    env = DroneSimEnv(hover_alt=args.alt, weights_path=args.weights, device=args.device)
    kb = KeyboardController(env)

    render_hz = 60.0
    render_dt = 1.0 / render_hz
    policy_hz = 50.0
    policy_dt = 1.0 / policy_hz
    max_catchup_s = 0.05  # prevents spiral-of-death if window stalls

    recorded_states: list[np.ndarray] = []
    recorded_actions: list[np.ndarray] = []

    print_banner(env, args.record, render_hz, policy_hz)
    kb.start()

    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            # Smooth tracking camera anchored to drone body (allows mouse orbit/zoom)
            drone_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "drone")
            if drone_id >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = drone_id
                viewer.cam.distance = 3.8
                viewer.cam.elevation = -20.0
                viewer.cam.azimuth = 0.0

            now = time.perf_counter()
            last_wall = now
            last_render = now
            last_policy = now
            last_diag = now
            accumulator = 0.0

            phys_steps_count = 0
            render_frames_count = 0
            cached_cmd = np.zeros(4, dtype=np.float64)
            last_mode = env.mode

            while viewer.is_running():
                now = time.perf_counter()
                frame_elapsed = min(now - last_wall, max_catchup_s)
                last_wall = now
                accumulator += frame_elapsed

                if kb.consume_reset():
                    env.reset(hover_alt=args.alt)
                    cached_cmd.fill(0.0)
                    print("\n>>> RESET TO HOVER <<<", flush=True)

                # Reset policy timer immediately on mode switch for instant takeover
                if env.mode != last_mode:
                    last_mode = env.mode
                    last_policy = now - policy_dt

                # Update high-level command: instant in MANUAL, 50 Hz in NEURAL
                if env.mode == "MANUAL":
                    cmd = kb.get_command()
                else:
                    if now - last_policy >= policy_dt:
                        cached_cmd = env.get_neural_command()
                        last_policy = now
                    cmd = cached_cmd

                # High-frequency physics substeps (500 Hz)
                while accumulator >= env.dt:
                    env.step(cmd)
                    accumulator -= env.dt
                    phys_steps_count += 1
                    if args.record and env.mode == "MANUAL" and (phys_steps_count % 10 == 0):
                        recorded_states.append(env.get_observation())
                        recorded_actions.append(cmd.astype(np.float32))

                # Decoupled render sync (~60 Hz); never reloads assets or rebuilds user_scn.
                # Pin visual flags so accidental viewer hotkeys never hide static scenery.
                now = time.perf_counter()
                if now - last_render >= render_dt:
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = 1
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 1
                    viewer.opt.geomgroup[:] = 1
                    if drone_id >= 0 and viewer.cam.type != mujoco.mjtCamera.mjCAMERA_TRACKING:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                        viewer.cam.trackbodyid = drone_id
                    viewer.sync()
                    last_render = now
                    render_frames_count += 1

                # Lightweight 1 Hz diagnostic line
                if now - last_diag >= 1.0:
                    elapsed_diag = now - last_diag
                    actual_phys_hz = phys_steps_count / elapsed_diag
                    actual_fps = render_frames_count / elapsed_diag
                    pos = env.data.qpos[0:3]
                    print(
                        f"[{env.mode:6s}] phys={actual_phys_hz:5.1f} Hz | fps={actual_fps:4.1f} | "
                        f"pos=({pos[0]:+5.2f}, {pos[1]:+5.2f}, {pos[2]:4.2f})m | "
                        f"cmd=({cmd[0]:+4.1f}, {cmd[1]:+4.1f}, {cmd[2]:+4.1f}, {cmd[3]:+4.1f})",
                        flush=True,
                    )
                    phys_steps_count = 0
                    render_frames_count = 0
                    last_diag = now

                # Sleep just enough to avoid spinning a CPU core at 100%
                next_phys_in = env.dt - accumulator
                next_render_in = render_dt - (time.perf_counter() - last_render)
                sleep_for = min(next_phys_in, next_render_in)
                if sleep_for > 0.0005:
                    time.sleep(sleep_for - 0.0002)
    finally:
        kb.stop()
        print()
        if args.record and recorded_states:
            states_arr = np.stack(recorded_states, axis=0)
            actions_arr = np.stack(recorded_actions, axis=0)
            out_path = Path(__file__).resolve().parent / "flight_data.npz"
            np.savez_compressed(out_path, states=states_arr, actions=actions_arr)
            print(
                f"Saved {len(states_arr)} (state, action) pairs to {out_path} "
                f"(obs_dim={states_arr.shape[1]}, act_dim={actions_arr.shape[1]})"
            )
        elif args.record:
            print("Recording enabled, but no MANUAL frames were captured.")


if __name__ == "__main__":
    main()
