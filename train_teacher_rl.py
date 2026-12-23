"""Step A: Train a fast headless state-based PPO teacher policy using Stable-Baselines3.

The teacher sees ground-truth relative gate vectors and learns to fly cleanly
through the tightened 6-gate S-curve course. Saves `teacher_ppo.zip`.

Usage:
  python train_teacher_rl.py --timesteps 120000
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from stable_baselines3 import PPO
import torch

from controller import quat_to_euler
from sim_env import DroneSimEnv


class GateCourseGymEnv(gym.Env):
    """Gymnasium wrapper running DroneSimEnv at 50 Hz (10 physics substeps/action)."""

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int | None = None, substeps: int = 10, randomize_reset: bool = True) -> None:
        super().__init__()
        self.sim = DroneSimEnv(hover_alt=1.5, device="cpu")
        self.max_steps = max_steps if max_steps is not None else math.ceil(
            self.sim.course.MAX_TRIAL_TIME_S / (self.sim.dt * substeps)
        )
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
        self.sim.reset()
        if self.randomize_reset:
            # Small start-line randomization improves generalization & recovery
            self.sim.data.qpos[0] += float(self.np_random.uniform(-0.8, 0.8))
            self.sim.data.qpos[1] += float(self.np_random.uniform(-0.8, 0.8))
            self.sim.data.qpos[2] += float(self.np_random.uniform(-0.18, 0.18))
            yaw = float(self.np_random.uniform(-0.20, 0.20))
            self.sim.data.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            self.sim.controller.target_z = float(self.sim.data.qpos[2])
            mujoco.mj_forward(self.sim.model, self.sim.data)

        self.steps = 0
        self._prev_action.fill(0.0)
        obs = self.sim.get_observation()
        self._prev_dist = float(np.linalg.norm(self.sim.course.active_waypoint - self.sim.data.qpos[0:3]))
        return obs, {}

    def step(self, action: np.ndarray):
        cmd = np.asarray(action, dtype=np.float64)
        status = "ACTIVE"
        target_before = self.sim.course.active_waypoint
        gates_before = self.sim.course.gates_cleared
        col_before = self.sim.course.collision_count

        for _ in range(self.substeps):
            self.sim.step(cmd)
            _, status = self.sim.course.update(self.sim.data, cmd, self.sim.dt)
            if status != "ACTIVE":
                break

        self.steps += 1
        obs = self.sim.get_observation()
        pos = self.sim.data.qpos[0:3]

        # Measure progress against the same gate on both ends of this step.
        progress = self._prev_dist - float(np.linalg.norm(target_before - pos))
        crossed = self.sim.course.gates_cleared - gates_before
        reward = 2.0 * progress + 25.0 * crossed
        reward -= 0.02 * float(np.linalg.norm(action - self._prev_action))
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

        self._prev_dist = float(np.linalg.norm(self.sim.course.active_waypoint - pos))
        self._prev_action = np.asarray(action, dtype=np.float32).copy()
        info = {"gates_cleared": self.sim.course.gates_cleared, "status": status}
        return obs, float(reward), terminated, truncated, info

    def demonstration_action(self, speed: float = 2.4) -> np.ndarray:
        """Fly toward the active gate center using privileged state for training demos."""
        pos, quat, _, _ = self.sim.get_state()
        yaw = quat_to_euler(quat)[2]
        delta = self.sim.course.active_waypoint - pos
        cy, sy = np.cos(yaw), np.sin(yaw)
        forward = cy * delta[0] + sy * delta[1]
        lateral = -sy * delta[0] + cy * delta[1]
        distance = np.hypot(forward, lateral)
        heading_error = np.arctan2(lateral, forward)
        cmd = np.array([
            speed * forward / max(0.55, distance),
            speed * lateral / max(0.55, distance),
            1.6 * delta[2],
            2.0 * heading_error * min(1.0, distance / 1.5),
        ], dtype=np.float32)
        return np.clip(cmd, self.action_space.low, self.action_space.high)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train state-based PPO teacher on 6-gate course")
    parser.add_argument("--timesteps", type=int, default=120_000, help="Total PPO training timesteps")
    parser.add_argument("--out", type=str, default="teacher_ppo.zip", help="Output SB3 zip path")
    parser.add_argument("--device", type=str, default="cpu", help="SB3 device (cpu is fastest for small MLP PPO)")
    parser.add_argument("--demo-episodes", type=int, default=32, help="Demonstration flights for supervised warm-start")
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    return parser.parse_args()


def warm_start(model: PPO, env: GateCourseGymEnv, episodes: int, seed: int) -> None:
    """Teach the actor to center on the gates before PPO starts exploring."""
    rng = np.random.default_rng(seed)
    observations, actions = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        speed = rng.uniform(2.0, 2.7)
        done = False
        while not done:
            target = env.demonstration_action(speed)
            observations.append(obs)
            actions.append(target)
            # Hold a small disturbance long enough to collect recovery examples.
            if env.steps % 30 == 0:
                drift = rng.normal(0.0, [0.12, 0.30, 0.10, 0.18])
            command = np.clip(target + drift, env.action_space.low, env.action_space.high)
            obs, _, terminated, truncated, _ = env.step(command)
            done = terminated or truncated

    obs_tensor = torch.as_tensor(np.stack(observations), device=model.device)
    action_tensor = torch.as_tensor(np.stack(actions), device=model.device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    for epoch in range(1, 41):
        batches = np.array_split(rng.permutation(len(obs_tensor)), math.ceil(len(obs_tensor) / 512))
        for batch in batches:
            obs_batch = obs_tensor[batch]
            features = model.policy.extract_features(obs_batch)
            latent = model.policy.mlp_extractor.forward_actor(features)
            prediction = model.policy.action_net(latent)
            loss = torch.nn.functional.mse_loss(prediction, action_tensor[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0:
            print(f"Demonstration epoch {epoch}/40, batch MSE {loss.item():.5f}", flush=True)


def main() -> None:
    args = parse_args()
    env = GateCourseGymEnv()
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
        seed=args.seed,
        policy_kwargs={"log_std_init": -2.0} if args.demo_episodes else None,
    )
    if args.demo_episodes:
        print(f"Warm-starting from {args.demo_episodes} demonstration flights on device={args.device}...", flush=True)
        warm_start(model, env, args.demo_episodes, args.seed)
    if args.timesteps:
        print(f"Training PPO teacher for {args.timesteps} timesteps on device={args.device}...", flush=True)
        model.learn(total_timesteps=args.timesteps)
    out_path = Path(args.out)
    model.save(str(out_path))
    print(f"Saved trained teacher policy to {out_path}")


if __name__ == "__main__":
    main()
