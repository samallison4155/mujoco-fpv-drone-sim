# Project Rules: M4 Mac Neural Drone Simulator

## Hardware & Environment Constraints
- **Platform:** Apple Silicon (M4 Mac), macOS native ARM64.
- **Strict Bans:** Do NOT use CUDA, Isaac Gym, ROS, Docker, or Linux VMs.
- **Libraries:** Use native `mujoco`, `torch` (with `device="mps"` where applicable, e.g. training & CNN vision inference), `numpy`, `pynput`, `stable-baselines3`, and `gymnasium`.
- **Environment Manager:** Use `.venv` (`source .venv/bin/activate`). Always activate and verify imports via CLI.
- **macOS Viewer:** Always launch the interactive 3D viewer with `mjpython main.py` (not `python main.py`) so MuJoCo's Cocoa GUI runs on the main thread.

## Architecture & Control Rules
1. **Decouple Physics from Viewer:** Keep quadrotor dynamics, PID controller, and neural network policy in `sim_env.py` so headless stability tests can run via CLI without opening the GUI.
2. **Control Interface:** Both manual input and neural policies must output high-level commands: `[target_vx, target_vy, target_vz, yaw_rate]`. A fast 500 Hz inner-loop PID controller (`controller.py`) translates these into 4 motor thrusts.
3. **Conflict-Free Manual Controls:** Prefer **`I / J / K / L`** + Arrow keys (over `W / A / S / D`) so MuJoCo's built-in viewer hotkeys (`W` wireframe, `S` hide static geoms) do not fire when the 3D window is focused.
4. **Interactive Mode Toggle:** Pressing `Spacebar` must seamlessly switch between `MANUAL` and `NEURAL` mode in real time.
5. **Vision Architecture:** `VisionDronePolicy` (`policy.py`) must fly strictly from 50 Hz `64x64` onboard `"fpv"` RGB frames (`mujoco.Renderer(model, height=64, width=64)`) + 9-dim proprioceptive IMU state—never ground-truth gate coordinates.
6. **Verification First:** Before asking the user to open the 3D GUI, run headless Python verification (`test_hover.py`) to confirm stable altitude without NaN values or flipping.
