# Project Handoff: M4 Mac Neural Drone Simulator

## 1. Architecture Overview
- **`drone.xml`**: 1.0 kg X-configuration quadrotor (`drone` body, 4 rotor actuators) in a 150 m × 150 m daytime arena (`2000×2000` ground plane, `znear=0.002`, `zfar=15.0`, `extent=100`, `offsamples=0`, `shadowsize=0`). Features a tightened **6-gate S-curve course** (~1.56 m wide × ~1.36 m tall openings, solid posts/crossbars + visual-only highlight panels) and a forward-facing onboard `<camera name="fpv" pos="0.12 0 0.02" xyaxes="0 -1 0 0 0 1" fovy="75"/>`.
- **`controller.py`**: `CascadingPIDController` running at 500 Hz (`dt = 0.002`). Converts `[target_vx, target_vy, target_vz, yaw_rate]` (default `body_yaw` frame) into 4 motor thrusts with altitude hold, tilt compensation, low-pass derivative filtering, and exact 4×4 mixer inversion.
- **`course.py`**: `GateCourse` tracks sequential plane crossings through Gates 1–6, updates active/pending/cleared panel colors in `model.geom_rgba`, counts debounced collisions, computes `mean_action_jerk`, and marks trials `COMPLETE` or `FAILED` (`CRASH` / 60 s `TIMEOUT`).
- **`perturbations.py`**: `VisualPerturbationManager` applies live MuJoCo visual perturbations without reloading XML:
  - `SMOKE`: ramps `fogstart`/`fogend` down to `0.025`/`0.085` (~2.5–8.5 m visibility) and shifts haze to light gray.
  - `COLOR_SHIFT`: shifts active gate highlight, pillars/buildings, and floor to low-contrast muted hues.
  - Triggered automatically after clearing Gate 2 (`--condition clean|smoke|color|random`) or manually via `P`.
- **`policy.py`**:
  - `VisionDronePolicy` (`vision_policy.pt`): 3-layer `Conv2d` (`64×64×3` FPV) + 2-layer `IMU` MLP (`9`-dim proprioceptive state only, no gate coords) → `[vx, vy, vz, yaw_rate]`.
  - `DroneMLP` (`drone_policy.pt`): 3-layer ReLU state-based Behavioral Cloning fallback.
  - `NeuralPolicy`: auto-loads `vision_policy.pt` → `drone_policy.pt` → figure-8 fallback, with soft velocity and altitude guardrails (`0.7 m` floor, `12.0 m` ceiling).
- **`sim_env.py`**: Headless `DroneSimEnv` decoupling MuJoCo physics, `CascadingPIDController`, `GateCourse`, and `NeuralPolicy` from the viewer. Extracts 18-dim local/relative observations (first 9 dims = proprioceptive IMU).
- **`main.py`**: Interactive `mujoco.viewer.launch_passive` loop (500 Hz physics, 50 Hz policy + `64×64` FPV render, 60 Hz viewer sync), `pynput` `IJKL`+Arrows controls, `Spacebar` mode toggle, `P` perturbation toggle, `R` reset, `--record` / `--append` (`flight_data.npz`), and `--trial` (`experiment_results.csv`).
- **Training & Verification Scripts**:
  - `test_hover.py`: headless hover, step response, and neural mode verification.
  - `train_bc.py`: trains state-based `DroneMLP` from `flight_data.npz` → `drone_policy.pt`.
  - `train_teacher_rl.py`: trains state-based PPO teacher (`stable-baselines3`) on `GateCourseGymEnv` → `teacher_ppo.zip`.
  - `distill_vision.py`: rolls out `teacher_ppo.zip` in `CLEAN` conditions, collects `(fpv_image, imu_state, teacher_action)` at 50 Hz, trains `VisionDronePolicy` on MPS → `vision_policy.pt`.

## 2. Current Status
### Completed & Verified
- Headless physics, 500 Hz PID, 60 Hz decoupled viewer, and `IJKL` conflict-free controls.
- Tightened 6-gate S-curve course (`drone.xml`, `course.py`) verified headlessly (`COMPLETE`, 6/6 gates, 0 collisions).
- Live `SMOKE` and `COLOR_SHIFT` perturbations (`perturbations.py`) and `experiment_results.csv` trial logger verified.
- `--record --append` with `64×64` FPV frames verified (`flight_data.npz` present locally, 6.2 MB, gitignored).
- `drone_policy.pt` (80 KB) and `teacher_ppo.zip` (163 KB) are generated and present.

### Unfinished / In Progress
- **`vision_policy.pt` has not been generated yet** (`distill_vision.py` still needs to be run or finished).
- **HUMAN vs. NEURAL benchmark trials** (`experiment_results.csv`) have not been collected across `clean`, `smoke`, and `color` conditions yet.

## 3. Exact Commands (M4 Mac)
```bash
cd /Users/samallison/Downloads/DroneSimSciTech
source .venv/bin/activate

# Headless stability check
python test_hover.py

# Step A: Train PPO teacher (already created teacher_ppo.zip; re-run if tuning)
python train_teacher_rl.py --timesteps 120000

# Step B: Distill teacher into camera+IMU VisionDronePolicy on MPS
python distill_vision.py --episodes 150 --epochs 50

# Step C: Run interactive 3D simulator / benchmark trials
mjpython main.py --trial --condition clean
mjpython main.py --trial --condition smoke
mjpython main.py --trial --condition color
mjpython main.py --trial --condition random

# Record extra manual flights (with 64x64 FPV frames)
mjpython main.py --record --append
```

## 4. Next 3 Concrete Tasks for Next Agent
1. **Verify `teacher_ppo.zip` & run `distill_vision.py`:** Evaluate `teacher_ppo.zip` gate completion rate headlessly; if `< 80%`, re-train with `250000` timesteps, then run `python distill_vision.py --episodes 150 --epochs 50` to produce `vision_policy.pt`.
2. **Validate `vision_policy.pt` headlessly in `CLEAN`, `SMOKE`, and `COLOR_SHIFT`:** Run a headless evaluation script testing `VisionDronePolicy` across all 3 conditions and log baseline autonomous metrics to `experiment_results.csv`.
3. **Add an analysis script (`analyze_results.py`):** Summarize `experiment_results.csv` comparing `HUMAN` vs. `NEURAL` on `gates_cleared`, `completion_time_s`, `collision_count`, and `mean_action_jerk` across conditions.
