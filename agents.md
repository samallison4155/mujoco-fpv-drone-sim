# Project Rules: M4 Mac Neural Drone Simulator

## Hardware & Environment Constraints
- **Platform:** Apple Silicon (M4 Mac), macOS native ARM64.
- **Strict Bans:** Do NOT use CUDA, Isaac Gym, ROS, Docker, or Linux VMs.
- **Libraries:** Use native `mujoco`, `torch` (with `device="mps"` where applicable), `numpy`, and `pynput` or `pygame`.
- **Environment Manager:** Use `uv` or `python3 -m venv .venv`. Always activate and verify imports via CLI.

## Architecture Rules
1. **Decouple Physics from Viewer:** Keep the quadrotor dynamics, PID controller, and neural network policy in `sim_env.py` so headless stability tests can run via CLI without opening the GUI.
2. **Control Interface:** Both manual input and the neural network must output high-level commands: `[target_vx, target_vy, target_vz, yaw_rate]`. A fast inner-loop PID controller translates these into individual motor thrusts.
3. **Interactive Mode Toggle:** Pressing `Spacebar` must seamlessly switch between `MANUAL` mode and `NEURAL` (autonomous) mode in real time.
4. **Verification First:** Before asking me to open the 3D GUI, run a short headless Python test script (`test_hover.py`) to confirm the drone maintains stable altitude without NaN values or flipping upside down.
