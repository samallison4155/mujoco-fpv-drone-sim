"""Step B: Distill state-based PPO teacher into onboard VisionDronePolicy (camera + IMU).

1. Rolls out `teacher_ppo.zip` in CLEAN conditions (default 150 episodes) while
   rendering 64x64 onboard FPV frames at 50 Hz.
2. Collects `(fpv_image, imu_state, teacher_action)` pairs (NO ground-truth gate coords).
3. Trains `VisionDronePolicy` on Apple Silicon MPS (CPU fallback) and saves `vision_policy.pt`.

Usage:
  python distill_vision.py --episodes 150 --epochs 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from policy import IMU_DIM, VisionDronePolicy
from train_teacher_rl import GateCourseGymEnv


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill PPO teacher into VisionDronePolicy")
    parser.add_argument("--teacher", type=str, default="teacher_ppo.zip", help="Path to trained PPO teacher")
    parser.add_argument("--episodes", type=int, default=150, help="Number of CLEAN teacher rollout episodes")
    parser.add_argument("--max-steps", type=int, default=900, help="Max 50 Hz steps per rollout episode")
    parser.add_argument("--epochs", type=int, default=50, help="Student CNN+MLP training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--out", type=str, default="vision_policy.pt", help="Output checkpoint path")
    return parser.parse_args()


def collect_teacher_dataset(
    teacher: PPO,
    episodes: int,
    max_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    env = GateCourseGymEnv(max_steps=max_steps, substeps=10, randomize_reset=True)
    renderer = mujoco.Renderer(env.sim.model, height=64, width=64)

    images: list[np.ndarray] = []
    imus: list[np.ndarray] = []
    actions: list[np.ndarray] = []

    try:
        for ep in range(1, episodes + 1):
            obs, _ = env.reset()
            done = False
            ep_steps = 0
            while not done:
                action, _ = teacher.predict(obs, deterministic=True)
                renderer.update_scene(env.sim.data, camera="fpv")
                frame = renderer.render().copy()

                images.append(frame)
                imus.append(obs[:IMU_DIM].astype(np.float32))
                actions.append(np.asarray(action, dtype=np.float32))

                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                ep_steps += 1

            if ep == 1 or ep % 25 == 0 or ep == episodes:
                print(
                    f"[Collect] ep {ep:3d}/{episodes} | steps={ep_steps:3d} | "
                    f"gates={info.get('gates_cleared', 0)}/6 | total_samples={len(actions)}",
                    flush=True,
                )
    finally:
        renderer.close()

    return (
        np.stack(images, axis=0).astype(np.uint8),
        np.stack(imus, axis=0).astype(np.float32),
        np.stack(actions, axis=0).astype(np.float32),
    )


def main() -> None:
    args = parse_args()
    teacher_path = Path(args.teacher)
    if not teacher_path.exists():
        raise FileNotFoundError(
            f"Teacher model not found: {teacher_path}. Train it first with:\n"
            "  python train_teacher_rl.py"
        )

    teacher = PPO.load(str(teacher_path), device="cpu")
    print(f"Collecting {args.episodes} CLEAN rollout episodes from {teacher_path}...")
    images, imus, actions = collect_teacher_dataset(teacher, args.episodes, args.max_steps)

    # Train/val split (85% / 15%)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(actions))
    split = max(1, int(0.85 * len(actions)))
    train_idx, val_idx = perm[:split], perm[split:]
    if len(val_idx) == 0:
        val_idx = train_idx

    imu_mean = imus[train_idx].mean(axis=0)
    imu_std = np.maximum(imus[train_idx].std(axis=0), 1e-6)
    imus_norm = (imus - imu_mean) / imu_std

    device = select_device()
    print(f"Training VisionDronePolicy on device={device} ({len(train_idx)} train, {len(val_idx)} val)")

    def make_loader(idxs: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(images[idxs]),
            torch.from_numpy(imus_norm[idxs]),
            torch.from_numpy(actions[idxs]),
        )
        return DataLoader(ds, batch_size=min(args.batch_size, len(idxs)), shuffle=shuffle)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)

    model = VisionDronePolicy(imu_dim=IMU_DIM, act_dim=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    train_loss = 0.0
    val_loss = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for b_img, b_imu, b_act in train_loader:
            b_img = b_img.permute(0, 3, 1, 2).float().to(device) / 255.0
            b_imu = b_imu.to(device)
            b_act = b_act.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(b_img, b_imu)
            loss = criterion(pred, b_act)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(b_act)
        train_loss = running / len(train_idx)

        model.eval()
        val_running = 0.0
        with torch.inference_mode():
            for b_img, b_imu, b_act in val_loader:
                b_img = b_img.permute(0, 3, 1, 2).float().to(device) / 255.0
                b_imu = b_imu.to(device)
                b_act = b_act.to(device)
                val_running += float(criterion(model(b_img, b_imu), b_act).item()) * len(b_act)
        val_loss = val_running / len(val_idx)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | train_mse={train_loss:.5f} | val_mse={val_loss:.5f}", flush=True)

    out_path = Path(args.out)
    torch.save(
        {
            "policy_type": "vision",
            "model_state_dict": model.cpu().state_dict(),
            "imu_dim": IMU_DIM,
            "act_dim": 4,
            "imu_mean": imu_mean,
            "imu_std": imu_std,
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        out_path,
    )
    print(f"Saved distilled vision policy to {out_path}")


if __name__ == "__main__":
    main()
