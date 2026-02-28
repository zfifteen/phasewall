"""PhaseWall CMA-ES Sampler – fallback wrapper for Optuna.

When the ``cmaes`` package ships ``phasewall_strength`` natively (primary
path), this module handles the tuple return from ``ask()``.  It also
provides a pure-Optuna fallback for older ``cmaes`` versions.
"""
from __future__ import annotations

import math
import pickle
from collections.abc import Sequence
from typing import Any
from typing import TYPE_CHECKING

import numpy as np

import optuna
from optuna._experimental import warn_experimental_argument
from optuna._imports import _LazyImport
from optuna._transform import _SearchSpaceTransform
from optuna.distributions import BaseDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers._cmaes import CmaEsSampler
from optuna.study._study_direction import StudyDirection
from optuna.trial import FrozenTrial
from optuna.trial import TrialState

if TYPE_CHECKING:
    import cmaes as _cmaes_mod
else:
    _cmaes_mod = _LazyImport("cmaes")


def _apply_phase_wall_z_standalone(
    z: np.ndarray, r0: float, strength: float
) -> np.ndarray:
    """Standalone copy of apply_phase_wall_z for the fallback path."""
    strength = float(np.clip(strength, 0.0, 1.0))
    z = z.copy()
    norm = float(np.linalg.norm(z))
    if norm > r0:
        scale = 1.0 - strength * (1.0 - r0 / norm)
        scale = max(0.0, min(1.0, scale))
        z *= scale
    return z


class PhaseWallCmaEsSampler(CmaEsSampler):
    """``CmaEsSampler`` variant with soft radial damping (PhaseWall).

    Inherits all behaviour of :class:`~optuna.samplers.CmaEsSampler`.
    When *phasewall_strength* is not ``None`` the sampler applies
    ``apply_phase_wall_z`` in whitened z-space so that the evaluated
    point is damped while the original sample is stored for the CMA-ES
    ``tell()`` step.

    Args:
        phasewall_strength:
            Damping fraction in ``[0.0, 1.0]``.  ``None`` disables
            damping entirely (default).
        All other arguments are forwarded to ``CmaEsSampler``.
    """

    def __init__(
        self,
        *,
        phasewall_strength: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if phasewall_strength is not None:
            warn_experimental_argument("phasewall_strength")
        self._phasewall_strength = phasewall_strength

    # ------------------------------------------------------------------
    # _init_optimizer – inject phasewall_strength when cmaes supports it
    # ------------------------------------------------------------------
    def _init_optimizer(self, trans: Any, direction: Any) -> Any:
        """Override to inject phasewall_strength into cmaes.CMA."""
        if self._phasewall_strength is not None and self._has_native_phasewall():
            # Build CMA with phasewall_strength natively
            return self._init_optimizer_native(trans, direction)
        return super()._init_optimizer(trans, direction)

    def _has_native_phasewall(self) -> bool:
        import inspect
        return "phasewall_strength" in inspect.signature(
            _cmaes_mod.CMA.__init__
        ).parameters

    def _init_optimizer_native(self, trans: Any, direction: Any) -> Any:
        """Create a CMA optimizer with native phasewall_strength."""
        lower_bounds = trans.bounds[:, 0]
        upper_bounds = trans.bounds[:, 1]
        n_dimension = len(trans.bounds)

        if self._x0 is None:
            mean = lower_bounds + (upper_bounds - lower_bounds) / 2
        else:
            mean = trans.transform(self._x0)

        if self._sigma0 is None:
            sigma0 = np.min((upper_bounds - lower_bounds) / 6)
        else:
            sigma0 = self._sigma0

        sigma0 = max(sigma0, 1e-10)

        return _cmaes_mod.CMA(
            mean=mean,
            sigma=sigma0,
            bounds=trans.bounds,
            seed=self._cma_rng.rng.randint(1, 2**31 - 2),
            n_max_resampling=10 * n_dimension,
            population_size=self._popsize,
            lr_adapt=self._lr_adapt,
            phasewall_strength=self._phasewall_strength,
        )

    # ------------------------------------------------------------------
    # sample_relative – handle both native tuple and fallback paths
    # ------------------------------------------------------------------
    def sample_relative(
        self,
        study: optuna.Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        if self._phasewall_strength is None:
            return super().sample_relative(study, trial, search_space)

        # PhaseWall is active – we must handle ask() returning a tuple
        # or do the damping ourselves (fallback).
        self._raise_error_if_multi_objective(study)

        if len(search_space) == 0:
            return {}

        completed_trials = self._get_trials(study)
        if len(completed_trials) < self._n_startup_trials:
            return {}

        trans = _SearchSpaceTransform(
            search_space, transform_step=not self._with_margin, transform_0_1=True
        )

        optimizer = self._restore_optimizer(completed_trials)
        if optimizer is None:
            optimizer = self._init_optimizer(trans, study.direction)

        if optimizer.dim != len(trans.bounds):
            return {}

        solution_trials = self._get_solution_trials(
            completed_trials, optimizer.generation
        )

        if len(solution_trials) >= optimizer.population_size:
            solutions: list[tuple[np.ndarray, float]] = []
            for t in solution_trials[: optimizer.population_size]:
                assert t.value is not None
                if "x_for_tell" in t.system_attrs:
                    x = np.array(t.system_attrs["x_for_tell"])
                elif isinstance(optimizer, _cmaes_mod.CMAwM):
                    x = np.array(t.system_attrs["x_for_tell"])
                else:
                    x = trans.transform(t.params)
                y = (
                    t.value
                    if study.direction == StudyDirection.MINIMIZE
                    else -t.value
                )
                solutions.append((x, y))

            optimizer.tell(solutions)

            optimizer_str = pickle.dumps(optimizer).hex()
            optimizer_attrs = self._split_optimizer_str(optimizer_str)
            for key in optimizer_attrs:
                study._storage.set_trial_system_attr(
                    trial._trial_id, key, optimizer_attrs[key]
                )

        seed = self._cma_rng.rng.randint(1, 2**16) + trial.number
        optimizer._rng.seed(seed)

        native = self._has_native_phasewall() and hasattr(
            optimizer, "_phasewall_strength"
        )

        if native:
            # ask() returns (x_eval, x_tell)
            result = optimizer.ask()
            if isinstance(result, tuple):
                params_eval, params_tell = result
            else:
                params_eval = params_tell = result
            study._storage.set_trial_system_attr(
                trial._trial_id, "x_for_tell", params_tell.tolist()
            )
        else:
            # Fallback: do damping ourselves
            params = optimizer.ask()
            d = len(params)
            r0 = float(np.sqrt(d - 2.0 / 3.0))

            B, D = optimizer._eigen_decomposition()
            y = (params - optimizer._mean) / optimizer._sigma
            z = np.linalg.solve(np.diag(D), B.T @ y)

            z_damped = _apply_phase_wall_z_standalone(
                z, r0, self._phasewall_strength
            )

            y_damped = (B @ np.diag(D)) @ z_damped
            params_eval = optimizer._mean + optimizer._sigma * y_damped

            study._storage.set_trial_system_attr(
                trial._trial_id, "x_for_tell", params.tolist()
            )

        generation_attr_key = self._attr_key_generation
        study._storage.set_trial_system_attr(
            trial._trial_id, generation_attr_key, optimizer.generation
        )

        external_values = trans.untransform(params_eval)
        return external_values
