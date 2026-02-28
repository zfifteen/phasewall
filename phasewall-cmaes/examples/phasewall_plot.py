#!/usr/bin/env python3
"""Generate benchmark plots from results.csv."""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results.csv"

    data: dict[str, dict[int, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            func = row["function"]
            dim = int(row["dim"])
            method = row["method"]
            median_best = float(row["median_best"])
            data[func][dim][method] = median_best

    functions = list(data.keys())
    dims = sorted({d for f in data.values() for d in f.keys()})

    # -- Bar chart: median best by method, grouped by (function, dim) --
    fig, axes = plt.subplots(len(functions), len(dims), figsize=(14, 3.2 * len(functions)),
                             squeeze=False)

    method_colors = {
        "vanilla": "#8B8B8B",
        "lr_adapt": "#5DADE2",
        "4x_popsize": "#F4D03F",
        "phasewall_0.4": "#2ECC71",
        "phasewall_0.4_lr": "#1ABC9C",
    }
    method_labels = {
        "vanilla": "Vanilla",
        "lr_adapt": "LR-Adapt",
        "4x_popsize": "4× popsize",
        "phasewall_0.4": "PhaseWall 0.4",
        "phasewall_0.4_lr": "PW 0.4 + LR",
    }

    for i, func in enumerate(functions):
        for j, dim in enumerate(dims):
            ax = axes[i][j]
            methods = list(data[func][dim].keys())
            vals = [data[func][dim][m] for m in methods]
            labels = [method_labels.get(m, m) for m in methods]
            colors = [method_colors.get(m, "#999") for m in methods]

            bars = ax.bar(range(len(methods)), vals, color=colors, edgecolor="white", linewidth=0.5)
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            ax.set_title(f"{func} {dim}D", fontsize=10, fontweight="bold")
            ax.set_ylabel("Median best fitness", fontsize=8)
            ax.tick_params(axis="y", labelsize=7)

            # Highlight best
            best_idx = int(np.argmin(vals))
            bars[best_idx].set_edgecolor("#E74C3C")
            bars[best_idx].set_linewidth(2)

    plt.tight_layout()
    plt.savefig("benchmark_bars.png", dpi=150, bbox_inches="tight")
    print("Saved benchmark_bars.png")

    # -- Ratio chart: ratio vs vanilla --
    fig2, axes2 = plt.subplots(1, len(dims), figsize=(12, 5), squeeze=False)
    compare_methods = ["lr_adapt", "4x_popsize", "phasewall_0.4", "phasewall_0.4_lr"]

    for j, dim in enumerate(dims):
        ax = axes2[0][j]
        x = np.arange(len(functions))
        width = 0.18

        for k, method in enumerate(compare_methods):
            ratios = []
            for func in functions:
                vanilla_val = data[func][dim]["vanilla"]
                method_val = data[func][dim].get(method, vanilla_val)
                if vanilla_val != 0:
                    ratios.append(method_val / vanilla_val)
                else:
                    ratios.append(1.0)

            offset = (k - len(compare_methods) / 2 + 0.5) * width
            color = method_colors.get(method, "#999")
            label = method_labels.get(method, method)
            bars = ax.bar(x + offset, ratios, width, color=color, label=label,
                          edgecolor="white", linewidth=0.5)

        ax.axhline(y=1.0, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(functions, fontsize=9)
        ax.set_ylabel("Ratio vs Vanilla (lower = better)", fontsize=9)
        ax.set_title(f"{dim}D — Ratio vs Vanilla", fontsize=11, fontweight="bold")
        ax.set_yscale("log")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(axis="both", labelsize=8)

    plt.tight_layout()
    plt.savefig("benchmark_ratios.png", dpi=150, bbox_inches="tight")
    print("Saved benchmark_ratios.png")


if __name__ == "__main__":
    main()
