"""PyTorch policies for autonomous NEURAL flight mode.

Supports:
  1. VisionDronePolicy (`vision_policy.pt`):
     3-layer Conv2d encoder (64x64x3 onboard FPV image) fused with a 2-layer MLP
     (9-dim proprioceptive IMU state only: altitude, body velocities, roll, pitch,
     angular rates — NO ground-truth gate positions).
  2. DroneMLP (`drone_policy.pt`):
     State-based Behavioral Cloning fallback MLP.
  3. Figure-eight trajectory generator fallback if no trained weights exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "drone_policy.pt"
DEFAULT_VISION_WEIGHTS = Path(__file__).resolve().parent / "vision_policy.pt"

# Proprioceptive IMU slice from DroneSimEnv.get_observation():
# [0]=z, [1:4]=(vx_body, vy_body, vz), [4:6]=(roll, pitch), [6:9]=(wx, wy, wz)
IMU_DIM = 9


def get_device(prefer_cpu_for_small_mlp: bool = True, requested: str = "auto") -> torch.device:
    """Select PyTorch device.

    For tiny state MLPs, CPU avoids per-step MPS dispatch latency in real-time
    loops. Vision models default to MPS when available.
    """
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if not prefer_cpu_for_small_mlp and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def apply_safety_limits(cmd: np.ndarray, altitude_z: float) -> np.ndarray:
    """Softly clamp velocity commands so NEURAL mode cannot crash into ground or sky."""
    out = np.asarray(cmd, dtype=np.float64).copy()
    out[0] = np.clip(out[0], -3.0, 3.0)
    out[1] = np.clip(out[1], -3.0, 3.0)
    out[2] = np.clip(out[2], -1.8, 1.8)
    out[3] = np.clip(out[3], -2.0, 2.0)

    if altitude_z < 0.7:
        out[2] = max(out[2], 0.8 * (0.9 - altitude_z))
    elif altitude_z > 12.0:
        out[2] = min(out[2], -0.8 * (altitude_z - 11.5))

    return out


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


class VisionDronePolicy(nn.Module):
    """Lightweight 3-layer Conv2d + 2-layer IMU MLP vision policy.

    Inputs:
      - image: float32 tensor (B, 3, 64, 64) normalized to [0, 1]
      - imu:   float32 tensor (B, 9) standardized proprioceptive state
               [z, vx_body, vy_body, vz, roll, pitch, wx, wy, wz]
    Output:
      - action: (B, 4) [target_vx, target_vy, target_vz, yaw_rate]
    """

    def __init__(self, imu_dim: int = IMU_DIM, act_dim: int = 4) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),   # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),                           # 8 -> 4
            nn.Flatten(),                                           # 64*4*4 = 1024
        )
        self.imu_mlp = nn.Sequential(
            nn.Linear(imu_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(1024 + 64, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, image: torch.Tensor, imu: torch.Tensor) -> torch.Tensor:
        vis_feat = self.cnn(image)
        imu_feat = self.imu_mlp(imu)
        return self.head(torch.cat([vis_feat, imu_feat], dim=-1))


class NeuralPolicy:
    """Unified runtime wrapper preferring vision_policy.pt -> drone_policy.pt -> fallback."""

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 4,
        hidden_dim: int = 128,
        weights_path: str | Path | None = None,
        mode: str = "figure8",
        device: str = "auto",
    ) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
        self.has_trained_weights = False
        self.uses_vision = False
        self.weights_file: Path | None = None

        self.obs_mean = np.zeros(obs_dim, dtype=np.float32)
        self.obs_std = np.ones(obs_dim, dtype=np.float32)
        self.imu_mean = np.zeros(IMU_DIM, dtype=np.float32)
        self.imu_std = np.ones(IMU_DIM, dtype=np.float32)

        # Pick checkpoint priority: explicit --weights -> vision_policy.pt -> drone_policy.pt
        if weights_path is not None:
            candidate = Path(weights_path)
        elif DEFAULT_VISION_WEIGHTS.exists():
            candidate = DEFAULT_VISION_WEIGHTS
        else:
            candidate = DEFAULT_WEIGHTS

        self.device = get_device(
            prefer_cpu_for_small_mlp=(candidate != DEFAULT_VISION_WEIGHTS and "vision" not in candidate.name),
            requested=device,
        )
        self.model = DroneMLP(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(self.device)
        self.vision_model: VisionDronePolicy | None = None
        self._obs_buf = torch.empty((1, obs_dim), dtype=torch.float32, device=self.device)

        if candidate.exists():
            self.load(candidate)

    def load(self, path: str | Path) -> None:
        """Load either a VisionDronePolicy checkpoint or a state-based DroneMLP checkpoint."""
        path = Path(path)
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        if isinstance(ckpt, dict) and ckpt.get("policy_type") == "vision":
            imu_dim = int(ckpt.get("imu_dim", IMU_DIM))
            act_dim = int(ckpt.get("act_dim", self.act_dim))
            self.vision_model = VisionDronePolicy(imu_dim=imu_dim, act_dim=act_dim).to(self.device)
            self.vision_model.load_state_dict(ckpt["model_state_dict"])
            self.vision_model.eval()
            self.imu_mean = np.asarray(ckpt["imu_mean"], dtype=np.float32)
            self.imu_std = np.maximum(np.asarray(ckpt["imu_std"], dtype=np.float32), 1e-6)
            self.uses_vision = True
            self.has_trained_weights = True
            self.weights_file = path
            return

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
        self.uses_vision = False
        self.has_trained_weights = True
        self.weights_file = path

    @staticmethod
    def apply_safety_limits(cmd: np.ndarray, altitude_z: float) -> np.ndarray:
        return apply_safety_limits(cmd, altitude_z)

    def predict(self, obs: np.ndarray, t: float, fpv_image: np.ndarray | None = None) -> np.ndarray:
        """Return safe [target_vx, target_vy, target_vz, yaw_rate] command."""
        altitude_z = float(obs[0])

        # 1. Vision policy (strictly camera + proprioceptive IMU only)
        if self.uses_vision and self.vision_model is not None and fpv_image is not None:
            img_t = (
                torch.from_numpy(fpv_image.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
            imu_raw = np.asarray(obs[:IMU_DIM], dtype=np.float32)
            imu_norm = (imu_raw - self.imu_mean) / self.imu_std
            imu_t = torch.from_numpy(imu_norm).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                raw_cmd = self.vision_model(img_t, imu_t).squeeze(0).cpu().numpy()
            return apply_safety_limits(raw_cmd, altitude_z)

        # 2. State-based BC fallback
        if self.has_trained_weights and not self.uses_vision:
            norm_obs = (obs.astype(np.float32) - self.obs_mean) / self.obs_std
            self._obs_buf[0].copy_(torch.from_numpy(norm_obs))
            with torch.inference_mode():
                raw_cmd = self.model(self._obs_buf).squeeze(0).cpu().numpy()
            return apply_safety_limits(raw_cmd, altitude_z)

        # 3. Built-in smooth figure-eight fallback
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

        return apply_safety_limits(cmd, altitude_z)
