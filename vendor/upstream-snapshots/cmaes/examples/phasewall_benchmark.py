#!/usr/bin/env python3
"""PhaseWall Benchmark – CMA-ES with Soft Radial Damping.

Benchmarks from the PhaseWall Tech Spec v2.1:
  - 10D/20D noisy Sphere, Rosenbrock, Rastrigin, Ellipsoid (cond=1e6)
  - 20 independent seeds
  - Baselines: vanilla, lr_adapt=True, 4×popsize
  - Metric: median final best value at 1,000 evaluations
  - Reports ratio vs vanilla + Wilcoxon p-value

Usage:
    python examples/phasewall_benchmark.py --output results.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from typing import Callable

import numpy as np
from scipy import stats

from cmaes import CMA


# ── Objective functions (noisy) ──────────────────────────────────────
def noisy_sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2)) + np.random.randn() * 0.1


def noisy_rosenbrock(x: np.ndarray) -> float:
    val = sum(
        100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
        for i in range(len(x) - 1)
    )
    return float(val) + np.random.randn() * 0.1


def noisy_rastrigin(x: np.ndarray) -> float:
    d = len(x)
    val = 10.0 * d + sum(x[i] ** 2 - 10.0 * np.cos(2.0 * np.pi * x[i]) for i in range(d))
    return float(val) + np.random.randn() * 0.1


def noisy_ellipsoid(x: np.ndarray) -> float:
    d = len(x)
    val = sum(
        (1e6 ** (i / max(d - 1, 1))) * x[i] ** 2 for i in range(d)
    )
    return float(val) + np.random.randn() * 0.1


FUNCTIONS: dict[str, Callable[[np.ndarray], float]] = {
    "Sphere": noisy_sphere,
    "Rosenbrock": noisy_rosenbrock,
    "Rastrigin": noisy_rastrigin,
    "Ellipsoid": noisy_ellipsoid,
}


# ── Runner ───────────────────────────────────────────────────────────
def run_single(
    func: Callable[[np.ndarray], float],
    dim: int,
    seed: int,
    max_evals: int,
    method: str,
) -> float:
    """Run one CMA-ES trial and return the best fitness found."""
    np.random.seed(seed * 1000 + dim)  # noise seed

    # Initial mean and sigma
    mean = np.ones(dim) * 3.0
    sigma = 2.0

    kw: dict = {"mean": mean, "sigma": sigma, "seed": seed}

    if method == "vanilla":
        pass
    elif method == "lr_adapt":
        kw["lr_adapt"] = True
    elif method == "4x_popsize":
        default_pop = 4 + int(3 * math.log(dim))
        kw["population_size"] = 4 * default_pop
    elif method == "phasewall_0.4":
        kw["phasewall_strength"] = 0.4
    elif method == "phasewall_0.4_lr":
        kw["phasewall_strength"] = 0.4
        kw["lr_adapt"] = True
    else:
        raise ValueError(f"Unknown method: {method}")

    opt = CMA(**kw)
    best = float("inf")
    evals = 0

    while evals < max_evals:
        solutions = []
        for _ in range(opt.population_size):
            result = opt.ask()
            if isinstance(result, tuple):
                x_eval, x_tell = result
            else:
                x_eval = x_tell = result

            val = func(x_eval)
            best = min(best, val)
            solutions.append((x_tell, val))
            evals += 1
            if evals >= max_evals:
                break

        if len(solutions) == opt.population_size:
            opt.tell(solutions)
            if opt.should_stop():
                break

    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="PhaseWall Benchmark")
    parser.add_argument("--output", default="results.csv", help="Output CSV path")
    parser.add_argument("--seeds", type=int, default=20, help="Number of seeds")
    parser.add_argument("--max-evals", type=int, default=1000, help="Eval budget")
    args = parser.parse_args()

    dims = [10, 20]
    methods = ["vanilla", "lr_adapt", "4x_popsize", "phasewall_0.4", "phasewall_0.4_lr"]
    seeds = list(range(args.seeds))

    rows: list[dict] = []
    all_results: dict[tuple[str, int, str], list[float]] = {}

    total = len(FUNCTIONS) * len(dims) * len(methods) * len(seeds)
    done = 0
    t0 = time.time()

    for func_name, func in FUNCTIONS.items():
        for dim in dims:
            for method in methods:
                key = (func_name, dim, method)
                vals: list[float] = []
                for seed in seeds:
                    val = run_single(func, dim, seed, args.max_evals, method)
                    vals.append(val)
                    done += 1
                    if done % 50 == 0:
                        elapsed = time.time() - t0
                        print(
                            f"  [{done}/{total}] {elapsed:.0f}s elapsed",
                            file=sys.stderr,
                        )
                all_results[key] = vals

    # Build results table with ratios and p-values
    print("\n" + "=" * 90)
    print(f"{'Function':<14} {'Dim':>4} {'Method':<20} {'Median':>12} {'Ratio':>8} {'p-value':>10}")
    print("=" * 90)

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "function", "dim", "method", "median_best",
            "mean_best", "std_best", "ratio_vs_vanilla", "wilcoxon_p",
        ])

        for func_name in FUNCTIONS:
            for dim in dims:
                vanilla_key = (func_name, dim, "vanilla")
                vanilla_vals = all_results[vanilla_key]
                vanilla_median = float(np.median(vanilla_vals))

                for method in methods:
                    key = (func_name, dim, method)
                    vals = all_results[key]
                    med = float(np.median(vals))
                    mean = float(np.mean(vals))
                    std = float(np.std(vals))

                    if vanilla_median != 0:
                        ratio = med / vanilla_median
                    else:
                        ratio = float("nan")

                    if method != "vanilla" and len(vals) > 1:
                        try:
                            _, p = stats.wilcoxon(
                                vanilla_vals, vals, alternative="greater"
                            )
                        except Exception:
                            p = float("nan")
                    else:
                        p = float("nan")

                    writer.writerow([
                        func_name, dim, method,
                        f"{med:.6g}", f"{mean:.6g}", f"{std:.6g}",
                        f"{ratio:.4f}", f"{p:.4g}" if not math.isnan(p) else "—",
                    ])

                    p_str = f"{p:.4f}" if not math.isnan(p) else "—"
                    print(
                        f"{func_name:<14} {dim:>4} {method:<20} {med:>12.4f} "
                        f"{ratio:>8.3f} {p_str:>10}"
                    )

    print("=" * 90)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
