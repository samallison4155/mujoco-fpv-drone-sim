"""Mid-flight runtime visual perturbations for MuJoCo (no XML reload).

Supports:
  - CLEAN       : baseline daylight arena
  - SMOKE       : rapidly drops fogstart/fogend and shifts haze to thick gray smoke (~6-8m visibility)
  - COLOR_SHIFT : shifts active gate highlight and background pillar/ground colors to low-contrast colors
  - RANDOM      : randomly picks SMOKE or COLOR_SHIFT for each trial
"""

from __future__ import annotations

import random

import mujoco
import numpy as np


class VisualPerturbationManager:
    """Applies and resets live MuJoCo visual perturbations."""

    def __init__(self, model: mujoco.MjModel, condition: str = "clean") -> None:
        self.model = model
        self.condition = condition.lower()
        if self.condition not in ("clean", "smoke", "color", "random"):
            raise ValueError(f"Unknown condition: {condition}")

        # Snapshot baseline visuals for instant clean reset
        self._base_fogstart = float(model.vis.map.fogstart)
        self._base_fogend = float(model.vis.map.fogend)
        self._base_haze = model.vis.rgba.haze.copy()
        self._base_geom_rgba = model.geom_rgba.copy()
        self._base_mat_rgba = model.mat_rgba.copy()

        # Cache scenery geom indices for COLOR_SHIFT
        self._bg_geom_ids: list[int] = []
        self._floor_mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "grid_mat")
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] != 0:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith(("pillar_", "bldg_", "tower_", "fence_")):
                self._bg_geom_ids.append(gid)

        self.effective_condition = self._choose_effective()
        self.active = False
        self.smoke_level = 0.0  # 0.0 = clear, 1.0 = full thick smoke
        self.active_gate_override: np.ndarray | None = None

    def _choose_effective(self) -> str:
        if self.condition == "random":
            return random.choice(["smoke", "color"])
        return self.condition

    def reset(self, new_trial: bool = True) -> None:
        """Restore baseline visuals immediately."""
        if new_trial:
            self.effective_condition = self._choose_effective()
        self.active = False
        self.smoke_level = 0.0
        self.active_gate_override = None

        self.model.vis.map.fogstart = self._base_fogstart
        self.model.vis.map.fogend = self._base_fogend
        self.model.vis.rgba.haze[:] = self._base_haze
        self.model.geom_rgba[:] = self._base_geom_rgba
        self.model.mat_rgba[:] = self._base_mat_rgba

    def trigger(self, kind: str | None = None) -> str | None:
        """Activate perturbation (defaults to this trial's effective_condition)."""
        target = (kind or self.effective_condition).lower()
        if target == "clean":
            return None
        self.effective_condition = target
        self.active = True
        if target == "color":
            self._apply_color_shift()
        return target

    def toggle_manual(self) -> str:
        """Toggle perturbation on/off manually with the P key."""
        if self.active:
            self.reset(new_trial=False)
            return "OFF (clean)"
        if self.effective_condition == "clean":
            self.effective_condition = "smoke"
        self.trigger(self.effective_condition)
        return f"ON ({self.effective_condition})"

    def _apply_color_shift(self) -> None:
        """Shift gate highlight, pillars/buildings, and floor to unexpected low-contrast hues."""
        # Low-contrast dusty mauve/olive palette so landmarks blend unpredictably
        self.active_gate_override = np.array([0.52, 0.48, 0.44, 0.24], dtype=np.float32)
        bg_shifted = np.array([0.46, 0.44, 0.42, 1.0], dtype=np.float32)
        for gid in self._bg_geom_ids:
            self.model.geom_rgba[gid] = bg_shifted
        if self._floor_mat_id >= 0:
            self.model.mat_rgba[self._floor_mat_id] = np.array([0.58, 0.50, 0.46, 1.0], dtype=np.float32)

    def update(self, dt: float) -> None:
        """Smoothly ramp smoke density over ~0.6s once triggered."""
        if not self.active or self.effective_condition != "smoke":
            return
        if self.smoke_level < 1.0:
            self.smoke_level = min(1.0, self.smoke_level + dt * 1.8)
            s = self.smoke_level
            # statistic.extent = 100 -> fogstart=0.025 (2.5m), fogend=0.085 (8.5m)
            target_start = 0.025
            target_end = 0.085
            target_haze = np.array([0.76, 0.78, 0.80, 1.0], dtype=np.float32)
            # Use log-like rapid drop from 600m/1400m down to smoke range
            blend = s * s
            self.model.vis.map.fogstart = (1.0 - blend) * self._base_fogstart + blend * target_start
            self.model.vis.map.fogend = (1.0 - blend) * self._base_fogend + blend * target_end
            self.model.vis.rgba.haze[:] = (1.0 - s) * self._base_haze + s * target_haze
