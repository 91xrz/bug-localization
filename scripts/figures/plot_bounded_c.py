"""Plot frozen C-bounding results; this script never selects parameters."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


METHODS = ("raw", "clip_selected", "minmax_selected", "clip8", "tanh8")
COLORS = {"raw": "#455160", "clip_selected": "#148163",
          "minmax_selected": "#2868b2", "clip8": "#c77a22", "tanh8": "#8951a1"}
DATASETS = ("GHRB", "SWE", "Bench4BL", "BeetleBox", "SWE500_legacy")


def read(folder, name):
    return json.loads((folder / name).read_text())


def save(fig, folder, name):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=240, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


def validation_figure(summary, statistics, choice, output):
    labels = ["Raw baseline", f"Centered clip (T={choice['clip_T']:g})",
              f"Min-max (eta={choice['minmax_eta']:g})", "Centered clip (T=8)",
              "Centered tanh (T=8)"]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(16.5, 4.8), sharey=True)
    all_limits = [0.]
    for dataset in DATASETS:
        for method in METHODS[1:]:
            all_limits.extend(statistics[dataset][method]["ci95_project_cluster_bootstrap"])
    low, high = min(all_limits), max(all_limits)
    padding = max(.003, (high - low) * .12)
    for column, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        if dataset == "SWE500_legacy":
            ax.set_facecolor("#f2f4f6")
        ax.axvline(0, color="#77818a", linewidth=1, linestyle="--", zorder=1)
        for index, method in enumerate(METHODS):
            delta = summary[dataset][method]["delta_MAP"]
            y = len(METHODS) - index - 1
            if method == "raw":
                ax.scatter([delta], [y], marker="D", color=COLORS[method], s=30, zorder=4)
            else:
                lo, hi = statistics[dataset][method]["ci95_project_cluster_bootstrap"]
                # Draw intervals directly: the point need not be inside a percentile interval.
                ax.hlines(y, lo, hi, colors=COLORS[method], linewidth=2, zorder=2)
                ax.vlines([lo, hi], y - .07, y + .07, colors=COLORS[method], linewidth=1)
                ax.scatter([delta], [y], color=COLORS[method], s=37, zorder=4)
        title = "SWE (AST v2)" if dataset == "SWE" else dataset
        if dataset == "SWE500_legacy":
            title = "SWE500 (legacy)"
        n = summary[dataset]["raw"]["n"]
        ax.set_title(f"{title}\nn={n}", fontsize=11, fontweight="bold", pad=12)
        ax.set_xlim(low - padding, high + padding)
        ax.set_ylim(-.6, len(METHODS) - .4)
        ax.set_xlabel("Change in MAP@10", fontsize=10)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.2f}" if x else "0"))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="x", alpha=.16)
        ax.set_axisbelow(True)
        if column == 0:
            ax.set_yticks(range(len(METHODS) - 1, -1, -1), labels, fontsize=10)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("C-stage score bounding with fixed candidates: changes from the raw baseline",
                 fontsize=14, fontweight="bold", y=.99)
    fig.text(.5, .055,
             "Points: MAP@10 differences. Lines: 95% project-cluster bootstrap intervals (5,000 resamples).",
             ha="center", fontsize=9)
    fig.text(.5, .015,
             "First four panels: frozen holdouts. Shaded panel: historical replay overlapping SWE; not independent validation.",
             ha="center", fontsize=9, color="#49535d")
    fig.tight_layout(rect=(0, .10, 1, .94), w_pad=1.6)
    save(fig, output, "bounded_c_map_differences")


def sensitivity_figure(development, stress, choice, output):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    ax = axes[0]
    ax.axhspan(-.002, .002, facecolor="#a6d4c5", alpha=.30,
               label="Development MAP tolerance (+/-0.002)")
    ax.axhline(0, linewidth=.9, color="#69737e", linestyle="--")
    for dataset, color, marker in (("GHRB", "#2868b2", "o"), ("SWE", "#c77a22", "s")):
        values = development[dataset]
        points = sorted((float(key.split("_", 1)[1]), item["MAP@10"] - values["raw"]["MAP@10"])
                        for key, item in values.items() if key.startswith("clip_"))
        x, y = zip(*points)
        ax.plot(x, y, marker=marker, markersize=4.5, linewidth=1.7, color=color,
                label=f"{dataset} development (n={values['raw']['n']})")
    ax.axvline(choice["clip_T"], linewidth=1.2, color="#148163", linestyle=":",
               label=f"Frozen threshold T={choice['clip_T']:g}")
    ax.set_xscale("log", base=2)
    ticks = [2, 3, 4, 6, 8, 12, 16, 24, 32]
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.set_xlabel("Clipping threshold T (log scale)")
    ax.set_ylabel("Change in MAP@10 vs raw baseline")
    ax.set_title("A  Threshold sensitivity on development data", loc="left", fontweight="bold", pad=11)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=.95)
    ax.grid(alpha=.16)
    ax.set_axisbelow(True)

    ax = axes[1]
    names = {"raw": "Raw logits", "clip_selected": f"Centered clip (T={choice['clip_T']:g})",
             "minmax_selected": f"Min-max (eta={choice['minmax_eta']:g})"}
    for method, marker in (("raw", "o"), ("clip_selected", "s"), ("minmax_selected", "^")):
        rows = stress[method]
        x = [row["logit_scale"] for row in rows]
        y = [row["median_prior_range_share"] for row in rows]
        if any(not np.isfinite(value) or not 0 <= value <= 1 for value in y):
            raise ValueError("Prior contribution share outside [0,1]")
        ax.plot(x, y, marker=marker, markersize=5, linewidth=1.8,
                label=names[method], color=COLORS[method])
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Multiplier applied to z and u (log scale)")
    ax.set_ylabel("Median prior share of component score ranges")
    ax.set_title("B  Artificial logit-scale stress", loc="left", fontweight="bold", pad=11)
    ax.grid(alpha=.16)
    ax.set_axisbelow(True)
    ax.legend(loc="best", fontsize=9)
    fig.text(.5, .045,
             "Prior share = range(prior component) / sum of the three component ranges; median across successful holdout reports.",
             ha="center", fontsize=8.7)
    fig.text(.5, .005,
             "The tolerance band is a selection rule, not a noninferiority confidence bound. Scale stress is a diagnostic, not accuracy evidence.",
             ha="center", fontsize=8.7, color="#49535d")
    fig.tight_layout(rect=(0, .10, 1, 1), w_pad=2.6)
    save(fig, output, "bounded_c_sensitivity_and_scale")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    folder = args.run.resolve()
    output = folder / "figures"
    summary = read(folder, "summary.json")
    statistics = read(folder, "statistics.json")
    development = read(folder, "development_summary.json")
    stress = read(folder, "scale_stress.json")
    choice = read(folder, "frozen_choice.json")
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    validation_figure(summary, statistics, choice, output)
    sensitivity_figure(development, stress, choice, output)
    print(f"Wrote two figures in PNG, PDF, and SVG to {output}", flush=True)


if __name__ == "__main__":
    main()
