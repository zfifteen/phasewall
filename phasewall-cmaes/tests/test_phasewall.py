"""Tests for PhaseWall soft radial damping in CMA-ES."""
from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from unittest import TestCase

from cmaes import CMA
from cmaes._cma import apply_phase_wall_z, _phase_wall_r0


class TestApplyPhaseWallZ(TestCase):
    """Unit tests for the standalone damping function."""

    def test_inside_radius_unchanged(self) -> None:
        """Samples inside r0 must not be modified."""
        rng = np.random.RandomState(0)
        z = rng.randn(20, 10) * 0.1  # very small norms
        r0 = _phase_wall_r0(10)
        z_out = apply_phase_wall_z(z, r0, strength=1.0)
        assert_array_equal(z, z_out)

    def test_returns_copy(self) -> None:
        """Output must be a copy, not a view of the input."""
        z = np.array([[0.0, 0.0, 5.0]])
        r0 = 1.0
        z_out = apply_phase_wall_z(z, r0, strength=0.5)
        self.assertFalse(np.shares_memory(z, z_out))

    def test_direction_preserved(self) -> None:
        """Damped vectors must point in the same direction."""
        rng = np.random.RandomState(1)
        z = rng.randn(50, 5) * 3  # some will be outside
        r0 = _phase_wall_r0(5)
        z_out = apply_phase_wall_z(z, r0, strength=0.6)
        for i in range(len(z)):
            if np.linalg.norm(z[i]) > 1e-8:
                cos_sim = np.dot(z[i], z_out[i]) / (
                    np.linalg.norm(z[i]) * np.linalg.norm(z_out[i]) + 1e-30
                )
                self.assertAlmostEqual(cos_sim, 1.0, places=10)

    def test_norms_reduced_or_equal(self) -> None:
        """Damped norms must be <= original norms."""
        rng = np.random.RandomState(2)
        z = rng.randn(100, 10)
        r0 = _phase_wall_r0(10)
        z_out = apply_phase_wall_z(z, r0, strength=0.4)
        orig_norms = np.linalg.norm(z, axis=1)
        new_norms = np.linalg.norm(z_out, axis=1)
        self.assertTrue(np.all(new_norms <= orig_norms + 1e-12))

    def test_strength_zero_is_identity(self) -> None:
        """strength=0 must be an identity transform."""
        rng = np.random.RandomState(3)
        z = rng.randn(20, 8)
        r0 = _phase_wall_r0(8)
        z_out = apply_phase_wall_z(z, r0, strength=0.0)
        assert_allclose(z, z_out, atol=1e-15)

    def test_strength_one_projects_to_r0(self) -> None:
        """strength=1 should project outside points onto the sphere."""
        rng = np.random.RandomState(4)
        z = rng.randn(50, 5) * 5  # mostly outside
        r0 = _phase_wall_r0(5)
        z_out = apply_phase_wall_z(z, r0, strength=1.0)
        norms = np.linalg.norm(z_out, axis=1)
        orig_norms = np.linalg.norm(z, axis=1)
        for i in range(len(z)):
            if orig_norms[i] > r0:
                self.assertAlmostEqual(norms[i], r0, places=10)
            else:
                self.assertAlmostEqual(norms[i], orig_norms[i], places=10)

    def test_strength_clamped(self) -> None:
        """Strength values outside [0, 1] should be clamped."""
        z = np.array([[0.0, 0.0, 5.0]])
        r0 = 1.0
        z_neg = apply_phase_wall_z(z, r0, strength=-0.5)
        z_zero = apply_phase_wall_z(z, r0, strength=0.0)
        assert_allclose(z_neg, z_zero)

        z_high = apply_phase_wall_z(z, r0, strength=2.0)
        z_one = apply_phase_wall_z(z, r0, strength=1.0)
        assert_allclose(z_high, z_one)

    def test_1d_input(self) -> None:
        """A single 1-D vector should be handled correctly."""
        z = np.array([0.0, 0.0, 5.0])
        r0 = 1.0
        z_out = apply_phase_wall_z(z, r0, strength=0.5)
        self.assertEqual(z_out.ndim, 1)
        self.assertEqual(z_out.shape, (3,))
        self.assertLess(np.linalg.norm(z_out), np.linalg.norm(z))


class TestPhaseWallR0(TestCase):
    """Verify r0 approximation accuracy."""

    def test_known_values(self) -> None:
        """Check against table in spec."""
        self.assertAlmostEqual(_phase_wall_r0(2), 1.1547, places=3)
        self.assertAlmostEqual(_phase_wall_r0(10), 3.0551, places=3)
        self.assertAlmostEqual(_phase_wall_r0(20), 4.3970, places=3)

    def test_monotonically_increasing(self) -> None:
        vals = [_phase_wall_r0(d) for d in range(2, 101)]
        for i in range(1, len(vals)):
            self.assertGreater(vals[i], vals[i - 1])


class TestCMAPhaseWall(TestCase):
    """Integration tests for CMA with phasewall_strength."""

    def test_backward_compatible_ask(self) -> None:
        """Without phasewall, ask() returns a plain ndarray."""
        opt = CMA(mean=np.zeros(5), sigma=1.0, seed=0)
        result = opt.ask()
        self.assertIsInstance(result, np.ndarray)
        assert isinstance(result, np.ndarray)  # narrow type for mypy
        self.assertEqual(result.ndim, 1)

    def test_phasewall_returns_tuple(self) -> None:
        """With phasewall, ask() returns (x_eval, x_tell) tuple."""
        opt = CMA(mean=np.zeros(5), sigma=1.0, seed=0, phasewall_strength=0.4)
        result = opt.ask()
        self.assertIsInstance(result, tuple)
        x_eval, x_tell = result
        self.assertEqual(x_eval.shape, (5,))
        self.assertEqual(x_tell.shape, (5,))

    def test_bitwise_identical_when_disabled(self) -> None:
        """phasewall_strength=None must produce bitwise-identical samples."""
        opt_a = CMA(mean=np.zeros(10), sigma=1.0, seed=42)
        opt_b = CMA(mean=np.zeros(10), sigma=1.0, seed=42, phasewall_strength=None)

        for _ in range(20):
            xa = opt_a.ask()
            xb = opt_b.ask()
            assert_array_equal(xa, xb)

    def test_bitwise_identical_with_strength_zero(self) -> None:
        """strength=0 must yield identical eval and tell vectors."""
        opt_a = CMA(mean=np.zeros(10), sigma=1.0, seed=42)
        opt_b = CMA(mean=np.zeros(10), sigma=1.0, seed=42, phasewall_strength=0.0)

        for _ in range(20):
            xa = opt_a.ask()
            xb_eval, xb_tell = opt_b.ask()
            assert_array_equal(xa, xb_tell)
            assert_allclose(xa, xb_eval, atol=1e-14)

    def test_no_nans_100d(self) -> None:
        """No NaN/crash up to 100 dimensions."""
        def sphere(x: np.ndarray) -> float:
            return float(np.sum(x ** 2))

        opt = CMA(mean=np.zeros(100), sigma=1.0, seed=0, phasewall_strength=0.4)
        for _ in range(10):
            solutions = []
            for _ in range(opt.population_size):
                x_eval, x_tell = opt.ask()
                self.assertFalse(np.any(np.isnan(x_eval)))
                self.assertFalse(np.any(np.isnan(x_tell)))
                solutions.append((x_tell, sphere(x_eval)))
            opt.tell(solutions)

    def test_convergence_sphere(self) -> None:
        """Phasewall CMA should converge on a simple sphere function."""
        def sphere(x: np.ndarray) -> float:
            return float(np.sum(x ** 2))

        opt = CMA(
            mean=np.ones(10) * 3.0,
            sigma=2.0,
            seed=0,
            phasewall_strength=0.4,
        )
        for _ in range(100):
            solutions = []
            for _ in range(opt.population_size):
                x_eval, x_tell = opt.ask()
                solutions.append((x_tell, sphere(x_eval)))
            opt.tell(solutions)
            if opt.should_stop():
                break

        self.assertLess(np.linalg.norm(opt.mean), 1.0)

    def test_tell_with_x_for_tell(self) -> None:
        """Verify that tell() receives the undamped x_for_tell."""
        opt = CMA(mean=np.zeros(5), sigma=1.0, seed=0, phasewall_strength=0.8)
        solutions = []
        for _ in range(opt.population_size):
            x_eval, x_tell = opt.ask()
            # x_tell should be the raw sample
            solutions.append((x_tell, float(np.sum(x_eval ** 2))))
        # Should not raise
        opt.tell(solutions)

    def test_pickle_roundtrip(self) -> None:
        """CMA with phasewall should survive pickle."""
        import pickle

        opt = CMA(mean=np.zeros(5), sigma=1.0, seed=0, phasewall_strength=0.4)
        for _ in range(5):
            x_eval, x_tell = opt.ask()
        data = pickle.dumps(opt)
        opt2 = pickle.loads(data)

        # Should still work after unpickling
        result = opt2.ask()
        self.assertIsInstance(result, tuple)
