"""Adaptive PhaseWall controller using live zone-variance concentration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class ControllerConfig:
    probe_interval: int = 5
    probe_per_zone: int = 4
    extra_repeats: int = 3
    warmup_generations: int = 20
    ema_momentum: float = 0.8
    taper_center: float = 0.5
    taper_width: float = 0.1
    strength_max: float = 0.8
    update_gain: float = 0.6
    initial_strength: float = 0.4


class AdaptivePhaseWallController:
    """Adaptive PhaseWall v1 controller."""

    def __init__(self, config: ControllerConfig | None = None, seed: int | None = None) -> None:
        self.config = config or ControllerConfig()
        self._validate_config(self.config)
        self.rng = np.random.RandomState(seed)
        self.generation = 0
        self.current_strength = float(self.config.initial_strength)
        self.s_hat: float | None = None
        self._last_s_t: float | None = None
        self._current: dict[str, Any] | None = None
        self._probe_state = {"v_in": np.nan, "v_out": np.nan}
        self.history: list[dict[str, float]] = []

    @staticmethod
    def _validate_config(cfg: ControllerConfig) -> None:
        if cfg.probe_interval < 1:
            raise ValueError("probe_interval must be >= 1")
        if cfg.probe_per_zone < 1:
            raise ValueError("probe_per_zone must be >= 1")
        if cfg.extra_repeats < 0:
            raise ValueError("extra_repeats must be >= 0")
        if cfg.warmup_generations < 0:
            raise ValueError("warmup_generations must be >= 0")
        if not (0.0 <= cfg.initial_strength <= 1.0):
            raise ValueError("initial_strength must be in [0, 1]")
        if not (0.0 <= cfg.strength_max <= 1.0):
            raise ValueError("strength_max must be in [0, 1]")
        if cfg.taper_width <= 0.0:
            raise ValueError("taper_width must be > 0")
        if not (0.0 <= cfg.ema_momentum < 1.0):
            raise ValueError("ema_momentum must be in [0, 1)")
        if not (0.0 <= cfg.update_gain <= 1.0):
            raise ValueError("update_gain must be in [0, 1]")

    def on_generation_start(self, meta: dict[str, Any]) -> None:
        self.generation = int(meta["generation"])

    def ingest_generation_samples(
        self,
        *,
        outside_mask: np.ndarray,
        x_eval: np.ndarray,
        fitness_values: np.ndarray,
        r0: float | None = None,
    ) -> None:
        outside_mask = np.asarray(outside_mask, dtype=bool)
        x_eval = np.asarray(x_eval, dtype=float)
        fitness_values = np.asarray(fitness_values, dtype=float)
        if outside_mask.ndim != 1:
            raise ValueError("outside_mask must be 1D")
        if x_eval.ndim != 2:
            raise ValueError("x_eval must be 2D")
        if fitness_values.ndim != 1:
            raise ValueError("fitness_values must be 1D")
        n = outside_mask.shape[0]
        if x_eval.shape[0] != n or fitness_values.shape[0] != n:
            raise ValueError("outside_mask, x_eval, and fitness_values must align on population axis")
        self._current = {
            "x_eval": x_eval,
            "fitness_values": fitness_values,
            "outside": outside_mask,
            "p_out": float(np.mean(outside_mask)),
            "r0": r0,
        }

    def _stratified_probe_indices(self) -> tuple[np.ndarray, np.ndarray]:
        if self._current is None:
            raise RuntimeError("ingest_generation_samples must be called before probing")
        outside = self._current["outside"]
        idx_out = np.where(outside)[0]
        idx_in = np.where(~outside)[0]

        n_out = min(self.config.probe_per_zone, idx_out.size)
        n_in = min(self.config.probe_per_zone, idx_in.size)
        choose_out = self.rng.choice(idx_out, size=n_out, replace=False) if n_out else np.array([], dtype=int)
        choose_in = self.rng.choice(idx_in, size=n_in, replace=False) if n_in else np.array([], dtype=int)
        return choose_in, choose_out

    def probe_noise(
        self,
        objective_fn: Callable[[np.ndarray], float],
        sampled_points: dict[str, np.ndarray] | None = None,
        max_extra_evals: int | None = None,
    ) -> int:
        if self._current is None:
            raise RuntimeError("ingest_generation_samples must be called before probing")
        if max_extra_evals is not None and max_extra_evals <= 0:
            return 0

        should_probe = self.generation % self.config.probe_interval == 0
        if not should_probe:
            if self._last_s_t is None:
                self._last_s_t = float(self._current["p_out"])
            self._probe_state = {"v_in": np.nan, "v_out": np.nan}
            return 0

        if sampled_points is None:
            idx_in, idx_out = self._stratified_probe_indices()
        else:
            idx_in = np.asarray(sampled_points.get("inside", []), dtype=int)
            idx_out = np.asarray(sampled_points.get("outside", []), dtype=int)

        base_vals = self._current["fitness_values"]
        x_eval = self._current["x_eval"]
        p_out = float(self._current["p_out"])
        p_in = 1.0 - p_out

        vars_in: list[float] = []
        vars_out: list[float] = []
        evals_used = 0
        budget = None if max_extra_evals is None else int(max_extra_evals)

        def _consume_one(idx: int, collector: list[float]) -> None:
            nonlocal evals_used
            vals = [float(base_vals[idx])]
            repeats = self.config.extra_repeats
            if budget is not None:
                repeats = min(repeats, max(0, budget - evals_used))
            for _ in range(repeats):
                vals.append(float(objective_fn(x_eval[idx])))
                evals_used += 1
            collector.append(float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0)

        for idx in idx_in:
            _consume_one(int(idx), vars_in)
            if budget is not None and evals_used >= budget:
                break
        if budget is None or evals_used < budget:
            for idx in idx_out:
                _consume_one(int(idx), vars_out)
                if budget is not None and evals_used >= budget:
                    break

        v_in = float(np.mean(vars_in)) if vars_in else 0.0
        v_out = float(np.mean(vars_out)) if vars_out else 0.0

        outside_mask = self._current["outside"]
        n_out = int(np.sum(outside_mask))
        n_in = int(outside_mask.size - n_out)
        if n_out == 0:
            s_t = 0.0
        elif n_in == 0:
            s_t = 1.0
        else:
            c_in = p_in * v_in
            c_out = p_out * v_out
            total = c_in + c_out
            s_t = p_out if total <= 1e-12 else c_out / (total + 1e-12)

        self._last_s_t = float(s_t)
        self._probe_state = {"v_in": v_in, "v_out": v_out}
        return evals_used

    def update_strength(self) -> float:
        if self._current is None:
            raise RuntimeError("ingest_generation_samples must be called before update")
        s_t = float(self._last_s_t if self._last_s_t is not None else self._current["p_out"])

        if self.s_hat is None:
            self.s_hat = s_t
        else:
            self.s_hat = self.config.ema_momentum * self.s_hat + (1.0 - self.config.ema_momentum) * s_t

        if self.generation <= self.config.warmup_generations:
            self.current_strength = float(self.config.initial_strength)
        else:
            a_t = float(np.clip((self.s_hat - self.config.taper_center) / self.config.taper_width, 0.0, 1.0))
            u_t = self.config.strength_max * a_t
            self.current_strength = float(
                np.clip(
                    self.current_strength + self.config.update_gain * (u_t - self.current_strength),
                    0.0,
                    self.config.strength_max,
                )
            )

        post = [row["s_t"] for row in self.history if row["gen"] >= self.config.warmup_generations]
        if post:
            center = float(np.median(post))
            q_running = float(np.mean(np.abs(np.asarray(post) - center) <= 0.08))
        else:
            q_running = float("nan")

        self.history.append(
            {
                "gen": float(self.generation),
                "s_t": float(s_t),
                "s_hat_t": float(self.s_hat),
                "strength_t": float(self.current_strength),
                "p_out": float(self._current["p_out"]),
                "v_in": float(self._probe_state["v_in"]),
                "v_out": float(self._probe_state["v_out"]),
                "q_running": float(q_running),
            }
        )
        return self.current_strength

    def plateau_metrics(self) -> dict[str, float | bool]:
        post = [row for row in self.history if row["gen"] >= self.config.warmup_generations]
        if not post:
            return {"plateau": np.nan, "q": 0.0, "passes": False}
        vals = np.asarray([row["s_t"] for row in post], dtype=float)
        plateau = float(np.median(vals))
        q = float(np.mean(np.abs(vals - plateau) <= 0.08))
        return {"plateau": plateau, "q": q, "passes": q >= 0.8}
