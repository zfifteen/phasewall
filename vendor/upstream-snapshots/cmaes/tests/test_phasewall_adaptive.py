from __future__ import annotations

import csv
import os
import pickle
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from cmaes import CMA

ROOT_DIR = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT_DIR / "examples"
BENCHMARK_SCRIPT = EXAMPLES_DIR / "phasewall_benchmark.py"

sys.path.append(str(EXAMPLES_DIR))
from adaptive_phasewall_controller import AdaptivePhaseWallController, ControllerConfig  # noqa: E402


class TestCMAAdaptiveHooks(TestCase):
    def test_runtime_strength_setter_and_generation_telemetry(self) -> None:
        opt = CMA(mean=np.zeros(6), sigma=1.0, seed=0, population_size=8)
        opt.set_phasewall_strength(0.25)
        self.assertAlmostEqual(opt.get_phasewall_strength() or 0.0, 0.25, places=12)
        opt.set_phasewall_strength(2.0)
        self.assertAlmostEqual(opt.get_phasewall_strength() or 0.0, 1.0, places=12)
        opt.set_phasewall_strength(None)
        self.assertIsNone(opt.get_phasewall_strength())

        opt.set_phasewall_strength(0.4)
        for _ in range(opt.population_size):
            result = opt.ask()
            self.assertIsInstance(result, tuple)
        packet = opt.consume_phasewall_generation_telemetry()
        assert packet is not None
        self.assertEqual(packet["generation"], 1)
        self.assertEqual(packet["population_size"], opt.population_size)
        self.assertEqual(packet["dim"], opt.dim)
        self.assertEqual(packet["z_norms"].shape, (opt.population_size,))
        self.assertEqual(packet["outside_mask"].shape, (opt.population_size,))

    def test_telemetry_packet_shape_and_generation_consistency(self) -> None:
        opt = CMA(mean=np.zeros(5), sigma=1.0, seed=10, population_size=6, phasewall_strength=0.4)

        # Before one full population is asked, no packet should be available.
        for _ in range(opt.population_size - 1):
            asked = opt.ask()
            self.assertIsInstance(asked, tuple)
        self.assertIsNone(opt.consume_phasewall_generation_telemetry())

        # The next ask completes the generation packet.
        asked = opt.ask()
        self.assertIsInstance(asked, tuple)
        packet = opt.consume_phasewall_generation_telemetry()
        assert packet is not None
        self.assertEqual(packet["generation"], 1)
        self.assertEqual(packet["z_norms"].shape, (opt.population_size,))
        self.assertEqual(packet["outside_mask"].shape, (opt.population_size,))

        # Consume should clear packet.
        self.assertIsNone(opt.consume_phasewall_generation_telemetry())

    def test_pickle_with_non_picklable_callback_roundtrip(self) -> None:
        opt = CMA(
            mean=np.zeros(4),
            sigma=1.0,
            seed=0,
            population_size=6,
            phasewall_strength=0.4,
            phasewall_telemetry_callback=lambda packet: None,
        )
        payload = pickle.dumps(opt)
        restored = pickle.loads(payload)

        self.assertTrue(hasattr(restored, "_phasewall_telemetry_callback"))
        self.assertIsNone(getattr(restored, "_phasewall_telemetry_callback"))

        # Unpickled optimizer should still run normally.
        for _ in range(restored.population_size):
            asked = restored.ask()
            self.assertIsInstance(asked, tuple)
        packet = restored.consume_phasewall_generation_telemetry()
        assert packet is not None
        self.assertEqual(packet["generation"], 1)

    def test_checkpoint_resume_with_callback_set(self) -> None:
        def sphere(x: np.ndarray) -> float:
            return float(np.sum(x**2))

        opt = CMA(
            mean=np.ones(6),
            sigma=1.0,
            seed=21,
            population_size=8,
            phasewall_strength=0.4,
            phasewall_telemetry_callback=lambda packet: None,
        )

        for _ in range(3):
            sols = []
            for _ in range(opt.population_size):
                asked = opt.ask()
                assert isinstance(asked, tuple)
                x_eval, x_tell = asked
                sols.append((x_tell, sphere(x_eval)))
            opt.tell(sols)

        # Mid-run checkpoint and resume should be runtime-safe.
        payload = pickle.dumps(opt)
        resumed = pickle.loads(payload)
        self.assertIsNone(getattr(resumed, "_phasewall_telemetry_callback"))

        for _ in range(2):
            sols = []
            for _ in range(resumed.population_size):
                asked = resumed.ask()
                assert isinstance(asked, tuple)
                x_eval, x_tell = asked
                sols.append((x_tell, sphere(x_eval)))
            resumed.tell(sols)


class TestAdaptiveController(TestCase):
    def test_zone_variance_share_computation_outside_mask_path(self) -> None:
        cfg = ControllerConfig(
            probe_interval=1,
            probe_per_zone=4,
            extra_repeats=3,
            warmup_generations=0,
        )
        controller = AdaptivePhaseWallController(cfg, seed=0)

        outside_mask = np.array([False, False, True, True])
        x_eval = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [10.0, 0.0],
                [11.0, 0.0],
            ]
        )
        base = np.zeros(4)

        controller.on_generation_start({"generation": 1, "population_size": 4, "dim": 2})
        controller.ingest_generation_samples(
            outside_mask=outside_mask,
            x_eval=x_eval,
            fitness_values=base,
            r0=np.sqrt(2.0 - 2.0 / 3.0),
        )

        # inside variance pattern ~0.6667, outside variance pattern ~6.0
        replay = {
            0.0: [1.0, -1.0, 0.0],
            1.0: [1.0, -1.0, 0.0],
            10.0: [3.0, -3.0, 0.0],
            11.0: [3.0, -3.0, 0.0],
        }

        def objective_fn(point: np.ndarray) -> float:
            key = float(point[0])
            return replay[key].pop(0)

        controller.probe_noise(
            objective_fn=objective_fn,
            sampled_points={"inside": np.array([0, 1]), "outside": np.array([2, 3])},
        )
        controller.update_strength()
        s_t = controller.history[-1]["s_t"]
        # p_out=0.5, v_in=2/3, v_out=6 => share = (0.5*6)/(0.5*6 + 0.5*2/3)=0.9
        self.assertAlmostEqual(s_t, 0.9, places=6)

    def test_near_half_share_tapers_strength_to_zero(self) -> None:
        cfg = ControllerConfig(
            probe_interval=1,
            probe_per_zone=4,
            extra_repeats=3,
            warmup_generations=0,
            initial_strength=0.4,
        )
        controller = AdaptivePhaseWallController(cfg, seed=1)

        outside_mask = np.array([False, False, True, True])
        x_eval = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [10.0, 0.0],
                [11.0, 0.0],
            ]
        )

        for gen in range(1, 12):
            controller.on_generation_start({"generation": gen, "population_size": 4, "dim": 2})
            controller.ingest_generation_samples(
                outside_mask=outside_mask,
                x_eval=x_eval,
                fitness_values=np.zeros(4),
            )

            replay = {
                0.0: [1.0, -1.0, 0.0],
                1.0: [1.0, -1.0, 0.0],
                10.0: [1.0, -1.0, 0.0],
                11.0: [1.0, -1.0, 0.0],
            }

            def objective_fn(point: np.ndarray) -> float:
                key = float(point[0])
                return replay[key].pop(0)

            controller.probe_noise(
                objective_fn=objective_fn,
                sampled_points={"inside": np.array([0, 1]), "outside": np.array([2, 3])},
            )
            controller.update_strength()

        self.assertLess(controller.current_strength, 0.05)

    def test_probe_budget_never_overshoots_eval_budget(self) -> None:
        cfg = ControllerConfig(probe_interval=1, probe_per_zone=4, extra_repeats=3, warmup_generations=0)
        controller = AdaptivePhaseWallController(cfg, seed=7)
        outside_mask = np.array([False, False, False, True, True, True])
        x_eval = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [2.0, 0.0],
                [10.0, 0.0],
                [11.0, 0.0],
                [12.0, 0.0],
            ]
        )
        base = np.zeros(6)

        controller.on_generation_start({"generation": 1, "population_size": 6, "dim": 2})
        controller.ingest_generation_samples(outside_mask=outside_mask, x_eval=x_eval, fitness_values=base)
        used = controller.probe_noise(objective_fn=lambda point: 0.0, max_extra_evals=2)
        self.assertLessEqual(used, 2)

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            AdaptivePhaseWallController(ControllerConfig(probe_interval=0))
        with self.assertRaises(ValueError):
            AdaptivePhaseWallController(ControllerConfig(ema_momentum=1.0))
        with self.assertRaises(ValueError):
            AdaptivePhaseWallController(ControllerConfig(taper_width=0.0))

    def test_deterministic_regression_strength_decays(self) -> None:
        dim = 8
        generations = 30

        def sphere(x: np.ndarray) -> float:
            return float(np.sum(x**2))

        # Vanilla baseline.
        vanilla = CMA(mean=np.ones(dim) * 2.0, sigma=1.0, seed=3)
        vanilla_best = float("inf")
        for _ in range(generations):
            sols = []
            for _ in range(vanilla.population_size):
                x = vanilla.ask()
                assert isinstance(x, np.ndarray)
                val = sphere(x)
                vanilla_best = min(vanilla_best, val)
                sols.append((x, val))
            vanilla.tell(sols)

        # Adaptive variant through public telemetry path.
        adaptive = CMA(mean=np.ones(dim) * 2.0, sigma=1.0, seed=3, phasewall_strength=0.4)
        controller = AdaptivePhaseWallController(
            ControllerConfig(
                probe_interval=1,
                probe_per_zone=4,
                extra_repeats=3,
                warmup_generations=5,
            ),
            seed=4,
        )
        adaptive_best = float("inf")
        for _ in range(generations):
            x_eval = []
            x_tell = []
            vals = []
            gen = adaptive.generation + 1
            for _ in range(adaptive.population_size):
                asked = adaptive.ask()
                assert isinstance(asked, tuple)
                xe, xt = asked
                x_eval.append(xe)
                x_tell.append(xt)
                vals.append(sphere(xe))
                adaptive_best = min(adaptive_best, vals[-1])

            packet = adaptive.consume_phasewall_generation_telemetry()
            assert packet is not None

            x_eval_arr = np.asarray(x_eval)
            vals_arr = np.asarray(vals)
            controller.on_generation_start(
                {"generation": gen, "population_size": adaptive.population_size, "dim": dim}
            )
            controller.ingest_generation_samples(
                outside_mask=np.asarray(packet["outside_mask"], dtype=bool),
                x_eval=x_eval_arr,
                fitness_values=vals_arr,
                r0=float(packet["r0"]),
            )
            controller.probe_noise(lambda point: sphere(point))
            adaptive.set_phasewall_strength(controller.update_strength())
            adaptive.tell(list(zip(x_tell, vals)))

        self.assertLess(controller.current_strength, 0.15)
        self.assertLessEqual(adaptive_best, vanilla_best * 4.0)


class TestBenchmarkRuntime(TestCase):
    def test_benchmark_smoke_public_api_path(self) -> None:
        text = BENCHMARK_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("opt._", text)

        with TemporaryDirectory() as tmpdir:
            cmd = [
                sys.executable,
                str(BENCHMARK_SCRIPT),
                "--seeds",
                "1",
                "--max-evals",
                "120",
                "--output-dir",
                tmpdir,
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            for name in [
                "run_rows.csv",
                "telemetry_rows.csv",
                "summary_rows.csv",
                "plateau_rows.csv",
                "report.md",
            ]:
                self.assertTrue((Path(tmpdir) / name).exists(), msg=f"missing {name}")

    def test_missing_scipy_matplotlib_does_not_crash(self) -> None:
        with TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["PHASEWALL_DISABLE_SCIPY"] = "1"
            env["PHASEWALL_DISABLE_MATPLOTLIB"] = "1"
            cmd = [
                sys.executable,
                str(BENCHMARK_SCRIPT),
                "--seeds",
                "1",
                "--max-evals",
                "120",
                "--output-dir",
                tmpdir,
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT_DIR),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((Path(tmpdir) / "run_rows.csv").exists())
            self.assertTrue((Path(tmpdir) / "report.md").exists())

            # Verify CSV is readable and non-empty.
            with (Path(tmpdir) / "summary_rows.csv").open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertGreater(len(rows), 0)

    def test_bounds_resampling_telemetry_stable(self) -> None:
        bounds = np.array([[-0.2, 0.2]] * 5, dtype=float)
        opt = CMA(
            mean=np.zeros(5),
            sigma=2.0,
            bounds=bounds,
            n_max_resampling=5,
            seed=12,
            population_size=8,
            phasewall_strength=0.4,
        )

        def objective(x: np.ndarray) -> float:
            return float(np.sum(x**2))

        for _ in range(4):
            sols = []
            for _ in range(opt.population_size):
                asked = opt.ask()
                assert isinstance(asked, tuple)
                x_eval, x_tell = asked
                sols.append((x_tell, objective(x_eval)))
            packet = opt.consume_phasewall_generation_telemetry()
            assert packet is not None
            self.assertEqual(packet["outside_mask"].shape, (opt.population_size,))
            self.assertFalse(np.any(np.isnan(packet["z_norms"])))
            opt.tell(sols)
