# M4 Mac Neural Drone Simulator

A native Apple Silicon 3D quadrotor simulator built with **MuJoCo**, **PyTorch (MPS)**, **NumPy**, and **pynput**. Fly manually with your keyboard, record flight demonstrations, train a PyTorch MLP via Behavioral Cloning, and press `Spacebar` to hand control to your neural network in real time.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mujoco torch numpy pynput
```

## Verify Headless Stability

```bash
python test_hover.py
```

## Run the 3D Simulator

On macOS, MuJoCo's passive viewer requires `mjpython`:

```bash
mjpython main.py
```

### Controls
- `I / K` (or `W / S`): Forward / Backward
- `J / L` (or `A / D`): Left / Right
- `Up / Down`: Climb / Descend
- `Left / Right`: Yaw Left / Right
- `Spacebar`: Toggle `MANUAL` ↔ `NEURAL` mode
- `R`: Reset to 1.5 m hover

> **Tip:** Prefer `I / J / K / L` (or keep Terminal focused when using `W / A / S / D`) so MuJoCo's built-in viewer hotkeys (`W` wireframe, `S` hide static geoms) don't fire.

## Imitation Learning (Behavioral Cloning)

```bash
# 1. Record manual demonstrations (saves flight_data.npz on exit)
mjpython main.py --record

# 2. Train the 3-layer ReLU MLP on Apple Silicon MPS
python train_bc.py --epochs 80

# 3. Fly again and press Spacebar to test your trained policy (auto-loads drone_policy.pt)
mjpython main.py
```
