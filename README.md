# MuJoCo FPV Drone Simulator

A native Apple Silicon quadrotor simulator with a six-gate S-curve course and live switching between manual and autonomous flight. The included vision policy uses 64×64 onboard RGB frames and nine IMU features at 50 Hz. A 500 Hz PID controller turns velocity and yaw-rate commands into motor thrusts.

## Setup

Run these commands from the repository root on an Apple Silicon Mac.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mujoco torch numpy pynput stable-baselines3 gymnasium
python -c 'import mujoco, torch, numpy, pynput, stable_baselines3, gymnasium'
python test_hover.py
```

## Fly the Course

Launch the macOS viewer with `mjpython`. The simulator loads the included `vision_policy.pt` by default. Press **Space**, then **R** to start a fresh autonomous trial.

```bash
mjpython main.py --trial
```

Trial mode logs gate count, elapsed time, collisions, and command jerk to `experiment_results.csv`. In clean headless tests, the included vision policy completed all six gates in **10 of 10** trials, and the teacher completed **50 of 50**. Both recorded zero collisions.

### Controls

- **I / K** or **W / S** for forward and backward flight
- **J / L** or **A / D** for lateral movement
- **Up / Down** to climb and descend
- **Left / Right** to turn
- **Space** to switch between `MANUAL` and `NEURAL`
- **R** to reset to the start line at 1.5 m and restart the trial timer

Use **I / J / K / L** when the viewer has focus. MuJoCo uses **W** to toggle wireframe and **S** to hide static geometry.

### Optional Visual Effects

Smoke and color shift are off by default. Enable them with `--enable-perturbations` and choose `smoke`, `color`, or `random` with `--condition`. The selected effect starts after Gate 2. **P** toggles the effect manually when enabled.

```bash
mjpython main.py --trial --enable-perturbations --condition smoke
```

## Retrain the Vision Policy

The following settings produced the included checkpoints. The first command trains the state-based teacher from guided demonstrations. The second trains the vision policy on successful teacher flights and student recovery rollouts, using PyTorch MPS when available.

```bash
python train_teacher_rl.py --demo-episodes 32 --timesteps 0
python distill_vision.py --episodes 24 --epochs 24 --batch-size 128 --recovery-episodes 12
```

## Train a Policy from Manual Flights

Record a manual flight to `flight_data.npz`. Add `--append` to keep previous recordings. Use `--weights` to select the resulting state-based policy for neural mode.

```bash
mjpython main.py --record
python train_bc.py --epochs 80
mjpython main.py --weights drone_policy.pt
```
