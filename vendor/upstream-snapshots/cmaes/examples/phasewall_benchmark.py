#!/usr/bin/env python3
"""Adaptive PhaseWall benchmark harness.

Runs vanilla, fixed PhaseWall (0.4), and adaptive PhaseWall on noisy
benchmark functions, with per-generation zone-variance telemetry and
plateau falsification metrics.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from contextlib import redirect_stderr
from contextlib import redirect_stdout

import numpy as np

stats = None
if os.environ.get("PHASEWALL_DISABLE_SCIPY") != "1":
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            from scipy import stats as _stats

            stats = _stats
        except Exception:  # pragma: no cover
            stats = None

ROOT_DIR = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.append(str(EXAMPLES_DIR))

from cmaes import CMA

from adaptive_phasewall_controller import AdaptivePhaseWallController, ControllerConfig  # noqa: E402


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rastrigin(x: np.ndarray) -> float:
    d = x.shape[0]
    return float(10.0 * d + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


def ellipsoid(x: np.ndarray, cond: float = 1e6) -> float:
    d = x.shape[0]
    if d <= 1:
        return float(x[0] ** 2)
    exponents = np.linspace(0.0, 1.0, d)
    coeffs = cond**exponents
    return float(np.sum(coeffs * x**2))


FUNCTIONS: dict[str, Callable[[np.ndarray], float]] = {
    "sphere": sphere,
    "rosenbrock": rosenbrock,
    "rastrigin": rastrigin,
    "ellipsoid": ellipsoid,
}


@dataclass
class NoiseConfig:
    stationary_std: float = 1.0
    mixed_low_std: float = 0.3
    mixed_high_std: float = 1.2
    mixed_end_std: float = 0.6
    near50_std: float = 0.8


class NoisyObjective:
    def __init__(
        self,
        func_name: str,
        regime: str,
        max_generations: int,
        seed: int,
        cfg: NoiseConfig | None = None,
    ) -> None:
        if regime not in {"stationary", "mixed", "near50", "deterministic"}:
            raise ValueError(f"unknown regime: {regime}")
        self.base_fn = FUNCTIONS[func_name]
        self.regime = regime
        self.max_generations = max(1, max_generations)
        self.cfg = cfg or NoiseConfig()
        self.base_rng = np.random.RandomState(seed)
        self.probe_rng = np.random.RandomState(seed + 12345)

    def noise_std(self, generation: int) -> float:
        if self.regime == "deterministic":
            return 0.0
        if self.regime == "stationary":
            return self.cfg.stationary_std
        if self.regime == "near50":
            return self.cfg.near50_std
        frac = (generation - 1) / max(1, self.max_generations - 1)
        if frac < 1.0 / 3.0:
            return self.cfg.mixed_low_std
        if frac < 2.0 / 3.0:
            return self.cfg.mixed_high_std
        return self.cfg.mixed_end_std

    def evaluate(self, x: np.ndarray, generation: int, channel: str = "base") -> float:
        base = self.base_fn(x)
        std = self.noise_std(generation)
        if std <= 0.0:
            return base
        if channel == "probe":
            eps = self.probe_rng.randn() * std
        else:
            eps = self.base_rng.randn() * std
        return float(base + eps)


def _safe_wilcoxon(x: list[float], y: list[float]) -> float:
    if stats is None:
        # Fallback to two-sided paired sign test when scipy is unavailable.
        dx = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
        nz = dx[dx != 0.0]
        n = int(nz.size)
        if n == 0:
            return float("nan")
        k = int(np.sum(nz > 0.0))
        upper = max(k, n - k)
        tail = 0.0
        for i in range(upper, n + 1):
            tail += math.comb(n, i) * (0.5**n)
        return float(min(1.0, 2.0 * tail))
    try:
        _, p = stats.wilcoxon(np.asarray(x), np.asarray(y), alternative="two-sided", zero_method="pratt")
        return float(p)
    except Exception:
        return float("nan")


def run_single(
    func_name: str,
    dim: int,
    regime: str,
    arm: str,
    seed: int,
    max_evals: int,
    controller_cfg: ControllerConfig,
) -> tuple[dict, list[dict]]:
    popsize = 4 + int(3 * math.log(dim))
    max_generations = max(1, max_evals // popsize)

    init_rng = np.random.RandomState(seed + 991)
    mean = init_rng.randn(dim) * 2.0
    sigma = 1.0
    strength = None
    if arm == "fixed":
        strength = 0.4
    elif arm == "adaptive":
        strength = controller_cfg.initial_strength

    opt = CMA(
        mean=mean,
        sigma=sigma,
        seed=seed,
        population_size=popsize,
        phasewall_strength=strength,
    )
    objective = NoisyObjective(
        func_name=func_name,
        regime=regime,
        max_generations=max_generations,
        seed=seed + 2000,
    )
    controller = AdaptivePhaseWallController(controller_cfg, seed=seed + 3000) if arm == "adaptive" else None

    evals_used = 0
    best = float("inf")
    gen = 0
    telemetry_rows: list[dict] = []

    while evals_used + popsize <= max_evals:
        x_eval_list: list[np.ndarray] = []
        x_tell_list: list[np.ndarray] = []
        values: list[float] = []

        for _ in range(opt.population_size):
            asked = opt.ask()
            if isinstance(asked, tuple):
                x_eval, x_tell = asked
            else:
                x_eval = asked
                x_tell = asked
            x_eval_list.append(x_eval)
            x_tell_list.append(x_tell)

        telemetry = opt.consume_phasewall_generation_telemetry()
        if telemetry is None:
            raise RuntimeError("missing phasewall telemetry packet for generation")
        outside_mask = np.asarray(telemetry["outside_mask"], dtype=bool)
        r0 = float(telemetry.get("r0", float("nan")))
        if outside_mask.shape != (opt.population_size,):
            raise RuntimeError("invalid telemetry outside_mask shape")

        gen = opt.generation + 1
        for x_eval, x_tell in zip(x_eval_list, x_tell_list):
            val = objective.evaluate(x_eval, generation=gen, channel="base")
            values.append(val)
            best = min(best, val)
        evals_used += opt.population_size

        solutions = list(zip(x_tell_list, values))
        values_arr = np.asarray(values, dtype=float)
        x_eval_arr = np.asarray(x_eval_list, dtype=float)

        if arm == "adaptive":
            assert controller is not None
            controller.on_generation_start(
                {"generation": gen, "population_size": opt.population_size, "dim": dim}
            )
            controller.ingest_generation_samples(
                outside_mask=outside_mask,
                x_eval=x_eval_arr,
                fitness_values=values_arr,
                r0=r0,
            )
            remaining = max_evals - evals_used
            probe_cost = controller.probe_noise(
                objective_fn=lambda point: objective.evaluate(point, generation=gen, channel="probe"),
                max_extra_evals=remaining,
            )
            evals_used += probe_cost
            new_strength = controller.update_strength()
            opt.set_phasewall_strength(new_strength)
            trow = controller.history[-1]
            telemetry_rows.append(
                {
                    "seed": seed,
                    "func": func_name,
                    "dim": dim,
                    "regime": regime,
                    "arm": arm,
                    "gen": gen,
                    "s_t": trow["s_t"],
                    "s_hat_t": trow["s_hat_t"],
                    "strength_t": trow["strength_t"],
                    "p_out": trow["p_out"],
                    "v_in": trow["v_in"],
                    "v_out": trow["v_out"],
                    "q_running": trow["q_running"],
                }
            )
        else:
            p_out = float(np.mean(outside_mask))
            telemetry_rows.append(
                {
                    "seed": seed,
                    "func": func_name,
                    "dim": dim,
                    "regime": regime,
                    "arm": arm,
                    "gen": gen,
                    "s_t": float("nan"),
                    "s_hat_t": float("nan"),
                    "strength_t": 0.4 if arm == "fixed" else 0.0,
                    "p_out": p_out,
                    "v_in": float("nan"),
                    "v_out": float("nan"),
                    "q_running": float("nan"),
                }
            )

        opt.tell(solutions)
        if opt.should_stop():
            break

    plateau = {"plateau": float("nan"), "q": float("nan"), "passes": False}
    final_strength = 0.4 if arm == "fixed" else 0.0
    if controller is not None:
        plateau = controller.plateau_metrics()
        final_strength = float(controller.current_strength)

    run_row = {
        "seed": seed,
        "func": func_name,
        "dim": dim,
        "regime": regime,
        "arm": arm,
        "final_best": float(best),
        "evaluations_used": evals_used,
        "generations_completed": gen,
        "plateau": plateau["plateau"],
        "q": plateau["q"],
        "plateau_pass": bool(plateau["passes"]),
        "final_strength": final_strength,
    }
    return run_row, telemetry_rows


def aggregate_results(run_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    def safe_ratio(numerator: float, denominator: float) -> float:
        if numerator <= 0.0 or denominator <= 0.0:
            return float("nan")
        return numerator / denominator

    summary_rows: list[dict] = []
    plateau_rows: list[dict] = []
    cells = sorted({(r["regime"], r["func"], r["dim"]) for r in run_rows})
    for regime, func, dim in cells:
        subset = [r for r in run_rows if r["regime"] == regime and r["func"] == func and r["dim"] == dim]
        by_arm = {
            "vanilla": sorted([r for r in subset if r["arm"] == "vanilla"], key=lambda r: r["seed"]),
            "fixed": sorted([r for r in subset if r["arm"] == "fixed"], key=lambda r: r["seed"]),
            "adaptive": sorted([r for r in subset if r["arm"] == "adaptive"], key=lambda r: r["seed"]),
        }
        med = {arm: float(np.median([row["final_best"] for row in rows])) for arm, rows in by_arm.items()}

        vanilla_vals = [row["final_best"] for row in by_arm["vanilla"]]
        fixed_vals = [row["final_best"] for row in by_arm["fixed"]]
        adaptive_vals = [row["final_best"] for row in by_arm["adaptive"]]

        n = min(len(vanilla_vals), len(fixed_vals), len(adaptive_vals))
        vanilla_vals = vanilla_vals[:n]
        fixed_vals = fixed_vals[:n]
        adaptive_vals = adaptive_vals[:n]

        summary_rows.append(
            {
                "regime": regime,
                "func": func,
                "dim": dim,
                "median_vanilla": med["vanilla"],
                "median_fixed": med["fixed"],
                "median_adaptive": med["adaptive"],
                "ratio_fixed_vs_vanilla": safe_ratio(med["vanilla"], med["fixed"]),
                "ratio_adaptive_vs_fixed": safe_ratio(med["fixed"], med["adaptive"]),
                "ratio_adaptive_vs_vanilla": safe_ratio(med["vanilla"], med["adaptive"]),
                "win_rate_fixed_vs_vanilla": float(np.mean(np.asarray(fixed_vals) < np.asarray(vanilla_vals))),
                "win_rate_adaptive_vs_fixed": float(np.mean(np.asarray(adaptive_vals) < np.asarray(fixed_vals))),
                "p_wilcoxon_fixed_vs_vanilla": _safe_wilcoxon(vanilla_vals, fixed_vals),
                "p_wilcoxon_adaptive_vs_fixed": _safe_wilcoxon(fixed_vals, adaptive_vals),
            }
        )

        adaptive_subset = [row for row in subset if row["arm"] == "adaptive"]
        pass_rate = float(np.mean([bool(row["plateau_pass"]) for row in adaptive_subset])) if adaptive_subset else 0.0
        q_vals = [row["q"] for row in adaptive_subset if not np.isnan(row["q"])]
        plateau_rows.append(
            {
                "regime": regime,
                "func": func,
                "dim": dim,
                "plateau_pass_rate": pass_rate,
                "q_median": float(np.median(q_vals)) if q_vals else float("nan"),
                "benchmark_supports_plateau": pass_rate >= 0.75,
            }
        )
    return summary_rows, plateau_rows


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(path: str, summary_rows: list[dict], plateau_rows: list[dict], args: argparse.Namespace) -> None:
    lines: list[str] = []
    lines.append("# Adaptive PhaseWall v1 Report")
    lines.append("")
    lines.append("## Run Configuration")
    lines.append(f"- date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- seeds: {args.seeds}")
    lines.append(f"- max evals per run: {args.max_evals}")
    lines.append(f"- dims: {args.dims}")
    lines.append(f"- regimes: {args.regimes}")
    lines.append(f"- functions: {args.functions}")
    lines.append("")
    lines.append("## Performance Summary")
    lines.append("")
    lines.append("| Regime | Function | Dim | Fixed/Vanilla | Adaptive/Fixed | Adaptive/Vanilla | p(A vs F) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        lines.append(
            "| {regime} | {func} | {dim} | {rfv:.3f} | {raf:.3f} | {rav:.3f} | {p:.4g} |".format(
                regime=row["regime"],
                func=row["func"],
                dim=row["dim"],
                rfv=row["ratio_fixed_vs_vanilla"],
                raf=row["ratio_adaptive_vs_fixed"],
                rav=row["ratio_adaptive_vs_vanilla"],
                p=row["p_wilcoxon_adaptive_vs_fixed"],
            )
        )
    lines.append("")
    lines.append("## Plateau Falsification")
    lines.append("")
    lines.append("| Regime | Function | Dim | Pass-rate | q median | Support>=75% |")
    lines.append("|---|---|---:|---:|---:|---|")
    for row in plateau_rows:
        lines.append(
            "| {regime} | {func} | {dim} | {pass_rate:.2%} | {q:.3f} | {support} |".format(
                regime=row["regime"],
                func=row["func"],
                dim=row["dim"],
                pass_rate=row["plateau_pass_rate"],
                q=row["q_median"],
                support="yes" if row["benchmark_supports_plateau"] else "no",
            )
        )
    lines.append("")
    lines.append("## Plateau Rule")
    lines.append("- Plateau p = median(s_t, t>=20)")
    lines.append("- Stability q = fraction(|s_t - p| <= 0.08, t>=20)")
    lines.append("- Seed passes if q >= 0.8")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_plots(output_dir: str, summary_rows: list[dict], run_rows: list[dict]) -> None:
    if os.environ.get("PHASEWALL_DISABLE_MATPLOTLIB") == "1":
        return
    plt = None
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            import matplotlib.pyplot as _plt

            plt = _plt
        except Exception:  # pragma: no cover
            plt = None
    if plt is None:
        return

    labels = [f'{row["regime"]}:{row["func"]}:{row["dim"]}D' for row in summary_rows]
    ratios = [row["ratio_adaptive_vs_fixed"] for row in summary_rows]
    x = np.arange(len(labels))

    plt.figure(figsize=(14, 5))
    plt.bar(x, ratios, color="#3B7EA1")
    plt.axhline(1.0, color="black", linestyle="--", linewidth=1)
    plt.ylabel("Median ratio (fixed / adaptive)")
    plt.title("Adaptive vs Fixed by Benchmark Cell")
    plt.xticks(x, labels, rotation=90, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "adaptive_vs_fixed_ratios.png"), dpi=150)
    plt.close()

    q_vals = [row["q"] for row in run_rows if row["arm"] == "adaptive" and not np.isnan(row["q"])]
    if q_vals:
        plt.figure(figsize=(6, 4))
        plt.hist(q_vals, bins=12, color="#5AA469", edgecolor="black")
        plt.axvline(0.8, color="black", linestyle="--", linewidth=1, label="q=0.8 threshold")
        plt.xlabel("Plateau stability q")
        plt.ylabel("Seed count")
        plt.title("Adaptive Plateau Stability Distribution")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "plateau_q_hist.png"), dpi=150)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive PhaseWall benchmark")
    parser.add_argument("--output-dir", default="results/adaptive_phasewall", help="output directory")
    parser.add_argument("--seeds", type=int, default=20, help="number of seeds")
    parser.add_argument("--max-evals", type=int, default=1000, help="evaluation budget per run")
    parser.add_argument("--dims", nargs="+", type=int, default=[10, 20], help="dimensions")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["stationary", "mixed", "near50"],
        choices=["stationary", "mixed", "near50", "deterministic"],
    )
    parser.add_argument(
        "--functions",
        nargs="+",
        default=["sphere", "rosenbrock", "rastrigin", "ellipsoid"],
        choices=list(FUNCTIONS.keys()),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    controller_cfg = ControllerConfig()

    run_rows: list[dict] = []
    telemetry_rows: list[dict] = []

    arms = ["vanilla", "fixed", "adaptive"]
    total = len(args.functions) * len(args.dims) * len(args.regimes) * args.seeds * len(arms)
    done = 0
    t0 = time.time()

    for regime in args.regimes:
        for func_name in args.functions:
            for dim in args.dims:
                for seed in range(args.seeds):
                    for arm in arms:
                        row, tele = run_single(
                            func_name=func_name,
                            dim=dim,
                            regime=regime,
                            arm=arm,
                            seed=seed,
                            max_evals=args.max_evals,
                            controller_cfg=controller_cfg,
                        )
                        run_rows.append(row)
                        telemetry_rows.extend(tele)
                        done += 1
                        if done % 20 == 0:
                            elapsed = time.time() - t0
                            print(f"[{done}/{total}] {elapsed:.1f}s", file=sys.stderr)

    summary_rows, plateau_rows = aggregate_results(run_rows)

    write_csv(os.path.join(args.output_dir, "run_rows.csv"), run_rows)
    write_csv(os.path.join(args.output_dir, "telemetry_rows.csv"), telemetry_rows)
    write_csv(os.path.join(args.output_dir, "summary_rows.csv"), summary_rows)
    write_csv(os.path.join(args.output_dir, "plateau_rows.csv"), plateau_rows)
    write_report(os.path.join(args.output_dir, "report.md"), summary_rows, plateau_rows, args)
    write_plots(args.output_dir, summary_rows, run_rows)

    print(f"Done. Wrote artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
