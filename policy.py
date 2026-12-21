"""PyTorch MLP policy for autonomous NEURAL flight mode.

Supports Behavioral Cloning weights saved to `drone_policy.pt` by `train_bc.py`
(with automatic input normalization and soft altitude/velocity safety clamps).
Falls back to a smooth figure-eight generator if no trained weights exist yet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "drone_policy.pt"


def get_device(prefer_cpu_for_small_mlp: bool = True, requested: str = "auto") -> torch.device:
    """Select inference device.

    For tiny MLPs, CPU avoids per-step MPS dispatch latency in real-time control
    loops. Use requested='mps' to force Apple Silicon GPU.
    """
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if not prefer_cpu_for_small_mlp and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DroneMLP(nn.Module):
    """3-layer ReLU MLP mapping local state observation -> [vx, vy, vz, yaw_rate]."""

    def __init__(self, obs_dim: int = 18, act_dim: int = 4, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class NeuralPolicy:
    """Wrapper around DroneMLP with checkpoint loading, normalization, and safety clamps."""

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 4,
        hidden_dim: int = 128,
        weights_path: str | Path | None = None,
        mode: str = "figure8",
        device: str = "auto",
    ) -> None:
        self.device = get_device(prefer_cpu_for_small_mlp=True, requested=device)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.model = DroneMLP(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(self.device)
        self.model.eval()
        self.mode = mode  # fallback when untrained: "figure8" or "station_keep"
        self.has_trained_weights = False
        self.weights_file: Path | None = None

        self.obs_mean = np.zeros(obs_dim, dtype=np.float32)
        self.obs_std = np.ones(obs_dim, dtype=np.float32)
        self._obs_buf = torch.empty((1, obs_dim), dtype=torch.float32, device=self.device)

        # Auto-load drone_policy.pt when no explicit path is passed
        candidate = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
        if candidate.exists():
            self.load(candidate)

    def load(self, path: str | Path) -> None:
        """Load trained BC checkpoint (weights + normalization stats)."""
        path = Path(path)
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            obs_dim = int(ckpt.get("obs_dim", self.obs_dim))
            act_dim = int(ckpt.get("act_dim", self.act_dim))
            hidden_dim = int(ckpt.get("hidden_dim", self.hidden_dim))
            if (obs_dim, act_dim, hidden_dim) != (self.obs_dim, self.act_dim, self.hidden_dim):
                self.obs_dim, self.act_dim, self.hidden_dim = obs_dim, act_dim, hidden_dim
                self.model = DroneMLP(obs_dim, act_dim, hidden_dim).to(self.device)
                self._obs_buf = torch.empty((1, obs_dim), dtype=torch.float32, device=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.obs_mean = np.asarray(ckpt["obs_mean"], dtype=np.float32)
            self.obs_std = np.maximum(np.asarray(ckpt["obs_std"], dtype=np.float32), 1e-6)
        else:
            self.model.load_state_dict(ckpt)
            self.obs_mean = np.zeros(self.obs_dim, dtype=np.float32)
            self.obs_std = np.ones(self.obs_dim, dtype=np.float32)

        self.model.eval()
        self.has_trained_weights = True
        self.weights_file = path

    @staticmethod
    def apply_safety_limits(cmd: np.ndarray, altitude_z: float) -> np.ndarray:
        """Softly clamp velocity commands so NEURAL mode cannot crash into ground or sky."""
        out = np.asarray(cmd, dtype=np.float64).copy()
        out[0] = np.clip(out[0], -3.0, 3.0)
        out[1] = np.clip(out[1], -3.0, 3.0)
        out[2] = np.clip(out[2], -1.8, 1.8)
        out[3] = np.clip(out[3], -2.0, 2.0)

        # Soft altitude floor / ceiling guardrails
        if altitude_z < 0.7:
            out[2] = max(out[2], 0.8 * (0.9 - altitude_z))
        elif altitude_z > 12.0:
            out[2] = min(out[2], -0.8 * (altitude_z - 11.5))

        return out

    def predict(self, obs: np.ndarray, t: float) -> np.ndarray:
        """Return safe [target_vx, target_vy, target_vz, yaw_rate] command."""
        altitude_z = float(obs[0])

        if self.has_trained_weights:
            norm_obs = (obs.astype(np.float32) - self.obs_mean) / self.obs_std
            self._obs_buf[0].copy_(torch.from_numpy(norm_obs))
            with torch.inference_mode():
                raw_cmd = self.model(self._obs_buf).squeeze(0).cpu().numpy()
            return self.apply_safety_limits(raw_cmd, altitude_z)

        # Fallback smooth trajectory when no trained checkpoint exists yet
        if self.mode == "figure8":
            omega = 0.55
            cmd = np.array(
                [
                    1.1 * np.cos(omega * t),
                    0.8 * np.cos(2.0 * omega * t),
                    0.15 * np.sin(0.5 * omega * t),
                    0.0,
                ],
                dtype=np.float64,
            )
        else:
            cmd = np.zeros(4, dtype=np.float64)

        return self.apply_safety_limits(cmd, altitude_z)
