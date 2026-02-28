#!/usr/bin/env python3
"""Nightly runtime checks for Adaptive PhaseWall.

Includes:
1) Full benchmark matrix execution.
2) Checkpoint/resume safety with callback set.
3) High-dimensional adaptive stability checks.
4) Bounded-search resampling + telemetry stability.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))

from cmaes import CMA
from adaptive_phasewall_controller import AdaptivePhaseWallController, ControllerConfig


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def run_full_matrix(output_dir: Path, seeds: int, max_evals: int) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "phasewall_benchmark.py"),
        "--output-dir",
        str(output_dir / "full_matrix"),
        "--seeds",
        str(seeds),
        "--max-evals",
        str(max_evals),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT_DIR))


def check_checkpoint_resume() -> dict:
    import pickle

    opt = CMA(
        mean=np.ones(8),
        sigma=1.0,
        seed=123,
        population_size=10,
        phasewall_strength=0.4,
        phasewall_telemetry_callback=lambda packet: None,
    )
    for _ in range(5):
        sols = []
        for _ in range(opt.population_size):
            x_eval, x_tell = opt.ask()
            sols.append((x_tell, sphere(x_eval)))
        opt.tell(sols)

    payload = pickle.dumps(opt)
    resumed = pickle.loads(payload)
    for _ in range(5):
        sols = []
        for _ in range(resumed.population_size):
            x_eval, x_tell = resumed.ask()
            sols.append((x_tell, sphere(x_eval)))
        resumed.tell(sols)

    return {
        "callback_after_unpickle_is_none": getattr(resumed, "_phasewall_telemetry_callback") is None,
        "generation_after_resume": int(resumed.generation),
    }


def check_high_dim_stability() -> dict:
    out: dict[str, dict] = {}
    for dim in (50, 100):
        opt = CMA(
            mean=np.ones(dim),
            sigma=1.0,
            seed=44 + dim,
            population_size=4 + int(3 * np.log(dim)),
            phasewall_strength=0.4,
        )
        ctrl = AdaptivePhaseWallController(ControllerConfig(), seed=55 + dim)
        max_strength = 0.0
        min_strength = 1.0
        had_nan = False

        for _ in range(25):
            x_eval_list = []
            x_tell_list = []
            vals = []
            gen = opt.generation + 1
            for _ in range(opt.population_size):
                x_eval, x_tell = opt.ask()
                x_eval_list.append(x_eval)
                x_tell_list.append(x_tell)
                vals.append(sphere(x_eval) + np.random.randn() * 0.8)
            packet = opt.consume_phasewall_generation_telemetry()
            assert packet is not None

            x_eval_arr = np.asarray(x_eval_list)
            vals_arr = np.asarray(vals)
            ctrl.on_generation_start({"generation": gen, "population_size": opt.population_size, "dim": dim})
            ctrl.ingest_generation_samples(
                outside_mask=np.asarray(packet["outside_mask"], dtype=bool),
                x_eval=x_eval_arr,
                fitness_values=vals_arr,
                r0=float(packet["r0"]),
            )
            ctrl.probe_noise(lambda point: sphere(point) + np.random.randn() * 0.8)
            strength = ctrl.update_strength()
            max_strength = max(max_strength, strength)
            min_strength = min(min_strength, strength)
            opt.set_phasewall_strength(strength)
            opt.tell(list(zip(x_tell_list, vals)))
            had_nan = had_nan or bool(np.any(np.isnan(x_eval_arr)))

        out[f"{dim}D"] = {
            "had_nan": had_nan,
            "min_strength": float(min_strength),
            "max_strength": float(max_strength),
            "final_strength": float(ctrl.current_strength),
        }
    return out


def check_bounded_resampling() -> dict:
    bounds = np.array([[-0.2, 0.2]] * 6, dtype=float)
    opt = CMA(
        mean=np.zeros(6),
        sigma=2.0,
        bounds=bounds,
        n_max_resampling=5,
        seed=77,
        population_size=10,
        phasewall_strength=0.4,
    )
    telemetry_ok = True
    for _ in range(10):
        sols = []
        for _ in range(opt.population_size):
            x_eval, x_tell = opt.ask()
            sols.append((x_tell, sphere(x_eval)))
        packet = opt.consume_phasewall_generation_telemetry()
        if packet is None or packet["outside_mask"].shape != (opt.population_size,):
            telemetry_ok = False
            break
        opt.tell(sols)
    return {"telemetry_ok": telemetry_ok, "final_generation": int(opt.generation)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive PhaseWall nightly runtime checks")
    parser.add_argument("--output-dir", default="results/adaptive_phasewall_nightly", help="output directory")
    parser.add_argument("--seeds", type=int, default=20, help="seeds for full matrix benchmark")
    parser.add_argument("--max-evals", type=int, default=1000, help="eval budget for full matrix benchmark")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_full_matrix(output_dir, seeds=args.seeds, max_evals=args.max_evals)
    checkpoint = check_checkpoint_resume()
    high_dim = check_high_dim_stability()
    bounded = check_bounded_resampling()

    summary = {
        "checkpoint_resume": checkpoint,
        "high_dim_stability": high_dim,
        "bounded_resampling": bounded,
    }
    (output_dir / "runtime_checks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. Wrote nightly runtime outputs to: {output_dir}")


if __name__ == "__main__":
    main()
