"""Behavioral Cloning (Imitation Learning) trainer for the drone MLP policy.

Usage:
  python train_bc.py
  python train_bc.py --data flight_data.npz --out drone_policy.pt --epochs 80
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from policy import DroneMLP


def select_training_device() -> torch.device:
    """Use Apple Silicon MPS for training when available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train quadrotor MLP via Behavioral Cloning")
    parser.add_argument("--data", type=str, default="flight_data.npz", help="Input .npz dataset path")
    parser.add_argument("--out", type=str, default="drone_policy.pt", help="Output checkpoint path")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--hidden", type=int, default=128, help="MLP hidden layer width")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Record manual flights first with:\n"
            "  mjpython main.py --record"
        )

    dataset = np.load(data_path)
    states = np.asarray(dataset["states"], dtype=np.float32)
    actions = np.asarray(dataset["actions"], dtype=np.float32)

    if len(states) < 20:
        raise ValueError(f"Too few samples ({len(states)}) in {data_path}. Fly longer while recording.")

    obs_dim = states.shape[1]
    act_dim = actions.shape[1]
    print(f"Loaded {len(states)} samples from {data_path} (obs_dim={obs_dim}, act_dim={act_dim})")

    # Deterministic train/val split (85% / 15%)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(states))
    split = max(1, int(0.85 * len(states)))
    train_idx, val_idx = perm[:split], perm[split:]
    if len(val_idx) == 0:
        val_idx = train_idx

    # Normalize observations using training statistics only
    obs_mean = states[train_idx].mean(axis=0)
    obs_std = np.maximum(states[train_idx].std(axis=0), 1e-6)

    x_train = (states[train_idx] - obs_mean) / obs_std
    y_train = actions[train_idx]
    x_val = (states[val_idx] - obs_mean) / obs_std
    y_val = actions[val_idx]

    device = select_training_device()
    print(f"Training DroneMLP ({obs_dim}->{args.hidden}->{args.hidden}->{act_dim}) on device={device}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=min(args.batch_size, len(x_train)),
        shuffle=True,
    )
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    model = DroneMLP(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    train_loss = 0.0
    val_loss = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        train_loss = running_loss / len(x_train)

        model.eval()
        with torch.inference_mode():
            val_loss = float(criterion(model(x_val_t), y_val_t).item())

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | train_mse={train_loss:.5f} | val_mse={val_loss:.5f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden_dim": args.hidden,
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        out_path,
    )
    print(f"Saved trained policy + normalization stats to {out_path}")


if __name__ == "__main__":
    main()
