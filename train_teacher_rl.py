"""Step A: Train a fast headless state-based PPO teacher policy using Stable-Baselines3.

The teacher sees ground-truth relative gate vectors and learns to fly cleanly
through the tightened 6-gate S-curve course. Saves `teacher_ppo.zip`.

Usage:
  python train_teacher_rl.py --timesteps 120000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO

from sim_env import DroneSimEnv


class GateCourseGymEnv(gym.Env):
    """Gymnasium wrapper running DroneSimEnv at 50 Hz (10 physics substeps/action)."""

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 1200, substeps: int = 10, randomize_reset: bool = True) -> None:
        super().__init__()
        self.sim = DroneSimEnv(hover_alt=1.47)
        self.max_steps = max_steps
        self.substeps = substeps
        self.randomize_reset = randomize_reset
        self.steps = 0
        self._prev_dist = 0.0
        self._prev_action = np.zeros(4, dtype=np.float32)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-2.8, -2.5, -1.2, -1.5], dtype=np.float32),
            high=np.array([2.8, 2.5, 1.2, 1.5], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.sim.reset(hover_alt=1.47)
        if self.randomize_reset:
            # Small start-line randomization improves generalization & recovery
            self.sim.data.qpos[0] += float(self.np_random.uniform(-0.8, 0.8))
            self.sim.data.qpos[1] += float(self.np_random.uniform(-0.8, 0.8))
            self.sim.data.qpos[2] += float(self.np_random.uniform(-0.18, 0.18))
            yaw = float(self.np_random.uniform(-0.20, 0.20))
            self.sim.data.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            self.sim.controller.target_z = float(self.sim.data.qpos[2])

        self.steps = 0
        self._prev_action.fill(0.0)
        obs = self.sim.get_observation()
        self._prev_dist = float(np.linalg.norm(self.sim.course.active_waypoint - self.sim.data.qpos[0:3]))
        return obs, {}

    def step(self, action: np.ndarray):
        cmd = np.asarray(action, dtype=np.float64)
        cleared_any = False
        status = "ACTIVE"
        col_before = self.sim.course.collision_count

        for _ in range(self.substeps):
            self.sim.step(cmd)
            cleared, status = self.sim.course.update(self.sim.data, cmd, self.sim.dt)
            if cleared:
                cleared_any = True
            if status != "ACTIVE":
                break

        self.steps += 1
        obs = self.sim.get_observation()
        pos = self.sim.data.qpos[0:3]
        curr_dist = float(np.linalg.norm(self.sim.course.active_waypoint - pos))

        # Dense progress reward + strong gate-clear bonus + smoothness/collision penalties
        progress = self._prev_dist - curr_dist
        reward = 2.0 * progress - 0.02 * float(np.linalg.norm(action - self._prev_action))
        if cleared_any:
            reward += 25.0
            # Re-anchor distance to the newly active gate
            curr_dist = float(np.linalg.norm(self.sim.course.active_waypoint - pos))
        if self.sim.course.collision_count > col_before:
            reward -= 6.0

        terminated = False
        truncated = False
        if status == "COMPLETE":
            reward += 40.0
            terminated = True
        elif status == "FAILED":
            reward -= 15.0
            terminated = True
        elif self.steps >= self.max_steps:
            truncated = True

        self._prev_dist = curr_dist
        self._prev_action = np.asarray(action, dtype=np.float32).copy()
        info = {"gates_cleared": self.sim.course.gates_cleared, "status": status}
        return obs, float(reward), terminated, truncated, info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train state-based PPO teacher on 6-gate course")
    parser.add_argument("--timesteps", type=int, default=120_000, help="Total PPO training timesteps")
    parser.add_argument("--out", type=str, default="teacher_ppo.zip", help="Output SB3 zip path")
    parser.add_argument("--device", type=str, default="cpu", help="SB3 device (cpu is fastest for small MLP PPO)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = GateCourseGymEnv(max_steps=1200, substeps=10, randomize_reset=True)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        device=args.device,
    )
    print(f"Training PPO teacher for {args.timesteps} timesteps on device={args.device}...")
    model.learn(total_timesteps=args.timesteps)
    out_path = Path(args.out)
    model.save(str(out_path))
    print(f"Saved trained teacher policy to {out_path}")


if __name__ == "__main__":
    main()
