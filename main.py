"""Interactive 3D quadrotor simulator with gate course, visual perturbations,
Behavioral Cloning recording (--record / --append + 64x64 FPV), and CSV trial logging.

Controls:
  I/K or W/S     : Forward / Backward (I/J/K/L avoid MuJoCo viewer hotkeys)
  J/L or A/D     : Left / Right
  Up / Down      : Climb / Descend
  Left / Right   : Yaw Left / Right
  Spacebar       : Toggle MANUAL <-> NEURAL (autonomous) mode
  P              : Toggle visual perturbation when enabled
  R              : Reset drone to start line (and start new timed trial in --trial mode)
"""

from __future__ import annotations

import argparse
import csv
import threading
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard

from perturbations import VisualPerturbationManager
from sim_env import DroneSimEnv

RESULTS_CSV = Path(__file__).resolve().parent / "experiment_results.csv"
CSV_HEADERS = [
    "timestamp",
    "pilot_type",
    "condition",
    "effective_condition",
    "status",
    "gates_cleared",
    "completion_time_s",
    "collision_count",
    "mean_action_jerk",
]


def log_trial_result(
    pilot_type: str,
    condition: str,
    effective_condition: str,
    status: str,
    gates_cleared: int,
    completion_time_s: float,
    collision_count: int,
    mean_action_jerk: float,
    csv_path: Path = RESULTS_CSV,
) -> None:
    """Append one trial outcome row to experiment_results.csv."""
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_HEADERS)
        writer.writerow(
            [
                datetime.now().isoformat(timespec="seconds"),
                pilot_type,
                condition,
                effective_condition,
                status,
                gates_cleared,
                f"{completion_time_s:.3f}",
                collision_count,
                f"{mean_action_jerk:.3f}",
            ]
        )
    print(
        f"\n>>> TRIAL {status} | pilot={pilot_type} | cond={effective_condition} | "
        f"gates={gates_cleared}/6 | time={completion_time_s:.2f}s | "
        f"collisions={collision_count} | jerk={mean_action_jerk:.2f} -> saved to {csv_path.name} <<<",
        flush=True,
    )


class KeyboardController:
    """Thread-safe non-blocking key-hold tracker."""

    def __init__(self, env: DroneSimEnv) -> None:
        self.env = env
        self.lock = threading.Lock()
        self.pressed: set[str] = set()
        self.reset_requested = False
        self.perturb_toggle_requested = False

        self.v_xy = 3.0      # m/s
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
            elif is_fresh and name == "p":
                self.perturb_toggle_requested = True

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

    def consume_perturb_toggle(self) -> bool:
        with self.lock:
            if self.perturb_toggle_requested:
                self.perturb_toggle_requested = False
                return True
            return False

    def get_command(self) -> np.ndarray:
        with self.lock:
            keys = self.pressed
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
    parser.add_argument("--record", action="store_true", help="Record (obs, action, fpv 64x64) during MANUAL flight")
    parser.add_argument("--append", action="store_true", help="Append recorded data to existing flight_data.npz")
    parser.add_argument("--trial", action="store_true", help="Log timed 6-gate trial outcomes to experiment_results.csv")
    parser.add_argument(
        "--condition",
        choices=["clean", "smoke", "color", "random"],
        default="clean",
        help="Visual condition after Gate 2 when perturbations are enabled",
    )
    parser.add_argument(
        "--enable-perturbations", action="store_true",
        help="Enable smoke and color shift for this run, including the P key",
    )
    parser.add_argument("--weights", type=str, default=None, help="Path to trained PyTorch MLP weights (.pt)")
    parser.add_argument("--alt", type=float, default=1.5, help="Initial hover altitude in meters")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto", help="PyTorch inference device")
    return parser.parse_args()


def print_banner(
    env: DroneSimEnv,
    args: argparse.Namespace,
    perturb: VisualPerturbationManager,
    fpv_enabled: bool,
    render_hz: float,
    policy_hz: float,
) -> None:
    if env.policy.uses_vision and env.policy.weights_file is not None:
        policy_status = f"VISION CNN+MLP ({env.policy.weights_file.name}, camera+IMU only)"
    elif env.policy.has_trained_weights and env.policy.weights_file is not None:
        policy_status = f"trained BC state MLP ({env.policy.weights_file.name})"
    else:
        policy_status = "figure-8 fallback (no weights found)"
    rec_text = "OFF"
    if args.record:
        mode_lbl = "APPEND" if args.append else "OVERWRITE"
        fpv_lbl = "+64x64 FPV" if fpv_enabled else "(obs/act only)"
        rec_text = f"ON ({mode_lbl} flight_data.npz {fpv_lbl})"

    print("=" * 68)
    print("  M4 Mac Neural Drone Simulator — Gate Course & Perturbation Arena")
    print(f"  PyTorch device : {env.policy.device}")
    print(f"  NEURAL policy  : {policy_status}")
    effects = perturb.effective_condition if args.enable_perturbations else "clean (effects disabled)"
    print(f"  Condition      : {effects}")
    print(f"  Trial logging  : {'ON -> experiment_results.csv' if args.trial else 'OFF'}")
    print(f"  Loop rates     : physics={1.0 / env.dt:.0f} Hz | policy={policy_hz:.0f} Hz | render={render_hz:.0f} Hz")
    print(f"  Recording      : {rec_text}")
    print("-" * 68)
    print("  I/K or W/S     : Forward / Backward (I/J/K/L avoid MuJoCo hotkeys)")
    print("  J/L or A/D     : Left / Right")
    print("  Up / Down      : Climb / Descend")
    print("  Left / Right   : Yaw Left / Right")
    print("  Spacebar       : Toggle MANUAL <-> NEURAL")
    if args.enable_perturbations:
        print("  P              : Toggle visual perturbation manually")
    print("  R              : Reset to start line & restart timer")
    print("=" * 68, flush=True)


def save_recording(
    out_path: Path,
    states_list: list[np.ndarray],
    actions_list: list[np.ndarray],
    frames_list: list[np.ndarray],
    append: bool,
) -> None:
    new_states = np.stack(states_list, axis=0).astype(np.float32)
    new_actions = np.stack(actions_list, axis=0).astype(np.float32)
    new_frames = np.stack(frames_list, axis=0).astype(np.uint8) if frames_list else None

    if append and out_path.exists():
        prev = np.load(out_path)
        old_states = prev["states"].astype(np.float32)
        old_actions = prev["actions"].astype(np.float32)
        if old_states.shape[1] == new_states.shape[1]:
            states_arr = np.concatenate([old_states, new_states], axis=0)
            actions_arr = np.concatenate([old_actions, new_actions], axis=0)
            if new_frames is not None and "frames" in prev and prev["frames"].shape[1:] == new_frames.shape[1:]:
                frames_arr = np.concatenate([prev["frames"].astype(np.uint8), new_frames], axis=0)
            else:
                frames_arr = new_frames
            print(
                f"Appended {len(new_states)} new samples to {len(old_states)} existing -> "
                f"{len(states_arr)} total in {out_path}"
            )
        else:
            print(
                f"Warning: obs_dim mismatch ({old_states.shape[1]} vs {new_states.shape[1]}); "
                f"overwriting {out_path} with new run."
            )
            states_arr, actions_arr, frames_arr = new_states, new_actions, new_frames
    else:
        states_arr, actions_arr, frames_arr = new_states, new_actions, new_frames
        print(f"Saved {len(states_arr)} (state, action) pairs to {out_path}")

    save_kwargs = {"states": states_arr, "actions": actions_arr}
    if frames_arr is not None:
        save_kwargs["frames"] = frames_arr
        print(f"  Included onboard FPV frames: {frames_arr.shape} (uint8)")
    np.savez_compressed(out_path, **save_kwargs)


def main() -> None:
    args = parse_args()
    if not args.enable_perturbations:
        args.condition = "clean"
    env = DroneSimEnv(hover_alt=args.alt, weights_path=args.weights, device=args.device)
    perturb = VisualPerturbationManager(env.model, condition=args.condition)
    kb = KeyboardController(env)

    # Optional 64x64 onboard FPV offscreen renderer (used at 50 Hz for --record or vision_policy.pt)
    fpv_renderer: mujoco.Renderer | None = None
    if args.record or env.policy.uses_vision:
        try:
            fpv_renderer = mujoco.Renderer(env.model, height=64, width=64)
        except Exception as exc:
            print(f"Note: FPV offscreen renderer unavailable ({exc}).", flush=True)
            fpv_renderer = None

    render_hz = 60.0
    render_dt = 1.0 / render_hz
    policy_hz = 50.0
    steps_per_command = round(1.0 / (policy_hz * env.dt))
    max_catchup_s = 0.05

    recorded_states: list[np.ndarray] = []
    recorded_actions: list[np.ndarray] = []
    recorded_frames: list[np.ndarray] = []

    print_banner(env, args, perturb, fpv_renderer is not None, render_hz, policy_hz)
    kb.start()

    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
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
            last_diag = now
            accumulator = 0.0

            phys_steps_count = 0
            render_frames_count = 0
            cached_cmd = np.zeros(4, dtype=np.float64)
            command_steps_left = 0
            last_mode = env.mode
            trial_logged = False
            trial_used_neural = env.mode == "NEURAL"

            while viewer.is_running():
                now = time.perf_counter()
                frame_elapsed = min(now - last_wall, max_catchup_s)
                last_wall = now
                accumulator += frame_elapsed

                if kb.consume_reset():
                    env.reset(hover_alt=args.alt)
                    perturb.reset(new_trial=True)
                    env.course.update_highlights(active_color_override=perturb.active_gate_override)
                    cached_cmd.fill(0.0)
                    command_steps_left = 0
                    trial_logged = False
                    trial_used_neural = env.mode == "NEURAL"
                    print(
                        f"\n>>> RESET TO START | condition={perturb.effective_condition} | mode={env.mode} <<<",
                        flush=True,
                    )

                if kb.consume_perturb_toggle() and args.enable_perturbations:
                    state_str = perturb.toggle_manual()
                    env.course.update_highlights(active_color_override=perturb.active_gate_override)
                    print(f"\n>>> PERTURBATION TOGGLED: {state_str} <<<", flush=True)

                mode = env.mode
                if mode != last_mode:
                    last_mode = mode
                    command_steps_left = 0
                    if mode == "NEURAL":
                        trial_used_neural = True

                if mode == "MANUAL":
                    cmd = kb.get_command()

                # High-frequency physics substeps (500 Hz)
                while accumulator >= env.dt:
                    if mode == "NEURAL":
                        if command_steps_left == 0:
                            fpv_frame = None
                            if env.policy.uses_vision and fpv_renderer is not None:
                                fpv_renderer.update_scene(env.data, camera="fpv")
                                fpv_frame = fpv_renderer.render()
                            cached_cmd = env.get_neural_command(fpv_image=fpv_frame)
                            command_steps_left = steps_per_command
                        cmd = cached_cmd
                        command_steps_left -= 1
                    env.step(cmd)
                    perturb.update(env.dt)
                    cleared, status = env.course.update(
                        env.data,
                        cmd,
                        env.dt,
                        active_color_override=perturb.active_gate_override,
                    )
                    if cleared:
                        print(f"\n>>> GATE {env.course.gates_cleared}/6 CLEARED ({env.course.elapsed_s:.2f}s) <<<", flush=True)
                        # Trigger configured visual perturbation right after passing Gate 2
                        if env.course.gates_cleared == 2 and not perturb.active:
                            trig = perturb.trigger()
                            if trig is not None:
                                env.course.update_highlights(active_color_override=perturb.active_gate_override)
                                print(f"\n>>> PERTURBATION TRIGGERED: {trig.upper()} <<<", flush=True)

                    if args.trial and not trial_logged and status in ("COMPLETE", "FAILED"):
                        pilot_type = "NEURAL" if trial_used_neural else "HUMAN"
                        log_trial_result(
                            pilot_type=pilot_type,
                            condition=args.condition,
                            effective_condition=perturb.effective_condition,
                            status=status if status == "COMPLETE" else f"FAILED_{env.course.fail_reason}",
                            gates_cleared=env.course.gates_cleared,
                            completion_time_s=env.course.elapsed_s,
                            collision_count=env.course.collision_count,
                            mean_action_jerk=env.course.mean_action_jerk,
                        )
                        trial_logged = True

                    accumulator -= env.dt
                    phys_steps_count += 1

                    # Record at 50 Hz during MANUAL flight
                    if args.record and env.mode == "MANUAL" and (phys_steps_count % 10 == 0):
                        recorded_states.append(env.get_observation())
                        recorded_actions.append(cmd.astype(np.float32))
                        if fpv_renderer is not None:
                            fpv_renderer.update_scene(env.data, camera="fpv")
                            recorded_frames.append(fpv_renderer.render().copy())

                # Decoupled render sync (~60 Hz)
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
                    pert_tag = f" | pert={perturb.effective_condition}" if perturb.active else ""
                    print(
                        f"[{env.mode:6s}] gates={env.course.gates_cleared}/6 | "
                        f"t={env.course.elapsed_s:4.1f}s | col={env.course.collision_count} | "
                        f"phys={actual_phys_hz:5.1f}Hz | fps={actual_fps:4.1f} | "
                        f"pos=({pos[0]:+5.1f},{pos[1]:+5.1f},{pos[2]:4.1f})m{pert_tag}",
                        flush=True,
                    )
                    phys_steps_count = 0
                    render_frames_count = 0
                    last_diag = now

                next_phys_in = env.dt - accumulator
                next_render_in = render_dt - (time.perf_counter() - last_render)
                sleep_for = min(next_phys_in, next_render_in)
                if sleep_for > 0.0005:
                    time.sleep(sleep_for - 0.0002)
    finally:
        kb.stop()
        if fpv_renderer is not None:
            fpv_renderer.close()
        print()
        if args.record and recorded_states:
            out_path = Path(__file__).resolve().parent / "flight_data.npz"
            save_recording(out_path, recorded_states, recorded_actions, recorded_frames, append=args.append)
        elif args.record:
            print("Recording enabled, but no MANUAL frames were captured.")


if __name__ == "__main__":
    main()
