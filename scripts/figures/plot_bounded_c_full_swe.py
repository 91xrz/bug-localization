"""Plot the frozen SWE2294 bounded-C comparison without selecting parameters."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


COHORTS = ("all2294", "development500", "remaining1794")
EXPECTED_N = dict(zip(COHORTS, (2294, 500, 1794)))
METHODS = ("raw", "clip12", "minmax_eta05")
COLORS = {"raw": "#455160", "clip12": "#148163", "minmax_eta05": "#2868b2"}
LABELS = {"raw": "Raw baseline", "clip12": "Centered clip (T=12)",
          "minmax_eta05": "Min-max (eta=0.5)"}
TITLES = {"all2294": "All reports\nDescriptive, n=2,294",
          "development500": "Original development\nDescriptive, n=500",
          "remaining1794": "Remaining reports\nPrimary evaluation, n=1,794"}


def read(path):
    return json.loads(path.read_text())


def validate(summary, statistics, changed, diagnostics):
    """Reject inconsistent plotted aggregates instead of silently mixing runs."""
    changes = Counter()
    seen = set()
    for row in changed:
        identity = (row["position"], row["method"])
        if identity in seen:
            raise ValueError("Duplicate changed-case identity")
        seen.add(identity)
        if row["partition"] not in COHORTS[1:] or row["method"] not in METHODS[1:]:
            raise ValueError("Unexpected changed-case cohort or method")
        changes[(row["partition"], row["method"])] += 1
        changes[("all2294", row["method"])] += 1
    for cohort in COHORTS:
        for method in METHODS:
            value = summary[cohort][method]
            if value["n"] != EXPECTED_N[cohort]:
                raise ValueError("Frozen cohort denominator changed")
            if value["successes"] + value["failures"] != value["n"]:
                raise ValueError("Status counts do not match denominator")
            if diagnostics[cohort][method]["successful_reports"] != value["successes"]:
                raise ValueError("Diagnostics and summary use different cohorts")
            delta = value["delta_MAP@10"]
            expected = value["MAP@10"] - summary[cohort]["raw"]["MAP@10"]
            if not math.isfinite(delta) or abs(delta - expected) > 1e-12:
                raise ValueError("MAP difference does not match summary")
            if method == "raw":
                continue
            stats = statistics[cohort][method + "_minus_raw"]
            lo, hi = stats["ci95_project_cluster_bootstrap"]
            if not all(math.isfinite(x) for x in (lo, hi)) or lo > hi:
                raise ValueError("Invalid project confidence interval")
            if "delta" in stats and abs(stats["delta"] - delta) > 1e-12:
                raise ValueError("Statistics and summary MAP differences disagree")
            if changes[(cohort, method)] != value["changed_head_order"]:
                raise ValueError("Changed-case inventory and summary disagree")
        clip = summary[cohort]["clip12"]
        if not 0 <= clip["changed_head_order"] <= clip["clipped_reports"] <= clip["successes"]:
            raise ValueError("Invalid clipping versus changed-ranking counts")
    for key in ("n", "successes", "failures", "clipped_reports", "clipped_entries", "changed_head_order"):
        if summary["all2294"]["clip12"][key] != sum(summary[c]["clip12"][key] for c in COHORTS[1:]):
            raise ValueError("Full/development/remaining cohort counts are inconsistent")


def save(fig, folder, name):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def map_figure(summary, statistics, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.5), sharey=True)
    limits = [0.]
    for cohort in COHORTS:
        for method in METHODS[1:]:
            limits.extend(statistics[cohort][method + "_minus_raw"]["ci95_project_cluster_bootstrap"])
            limits.append(summary[cohort][method]["delta_MAP@10"])
    low, high = min(limits), max(limits)
    pad = max(.0005, (high - low) * .15)
    for ax, cohort in zip(axes, COHORTS):
        ax.set_facecolor("#eaf5f0" if cohort == "remaining1794" else "#f4f5f6")
        ax.axvline(0, color="#79828b", linewidth=1, linestyle="--", zorder=1)
        for index, method in enumerate(METHODS):
            y = len(METHODS) - index - 1
            delta = summary[cohort][method]["delta_MAP@10"]
            if method != "raw":
                lo, hi = statistics[cohort][method + "_minus_raw"]["ci95_project_cluster_bootstrap"]
                ax.hlines(y, lo, hi, color=COLORS[method], linewidth=2, zorder=2)
                ax.vlines((lo, hi), y - .055, y + .055, color=COLORS[method], linewidth=1)
            ax.scatter([delta], [y], color=COLORS[method], s=42,
                       marker="D" if method == "raw" else "o", zorder=4)
            ax.annotate(f"{delta:+.6f}" if delta else "0", (delta, y),
                        xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9,
                        color=COLORS[method])
        ax.set_title(TITLES[cohort], fontweight="bold", fontsize=11, pad=12)
        ax.set_ylim(-.45, 2.55)
        ax.set_xlim(low - pad, high + pad)
        ax.set_xlabel("Change in MAP@10 vs raw", fontsize=10)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.3f}" if x else "0"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.17)
        ax.set_axisbelow(True)
    axes[0].set_yticks([2, 1, 0], [LABELS[m] for m in METHODS], fontsize=10)
    fig.suptitle("Full SWE evaluation: bounded C with frozen candidates and coefficients",
                 fontsize=13, fontweight="bold", y=.99)
    fig.text(.5, .06, "Points: MAP differences. Lines: 95% project-cluster bootstrap intervals (5,000 resamples).",
             ha="center", fontsize=8.8)
    fig.text(.5, .015, "All 2,294 = development 500 + remaining 1,794. These panels are not independent experiments; the primary comparison is clip12 on remaining 1,794.",
             ha="center", fontsize=8.3, color="#49535d")
    fig.tight_layout(rect=(0, .12, 1, .94), w_pad=1.8)
    save(fig, output, "bounded_c_full_swe_map_differences")


def clipping_figure(summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.8), sharey=True)
    high = max(summary[c]["clip12"]["clipped_reports"] for c in COHORTS)
    high = max(1, high)
    for ax, cohort in zip(axes, COHORTS):
        value = summary[cohort]["clip12"]
        counts = [value["clipped_reports"], value["changed_head_order"]]
        ax.set_facecolor("#eaf5f0" if cohort == "remaining1794" else "#f4f5f6")
        bars = ax.bar([0, 1], counts, color=["#94c6b1", "#148163"], width=.58, zorder=3)
        for bar, count in zip(bars, counts):
            ax.annotate(str(count), (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=11,
                        fontweight="bold", color="#244d3d")
        ax.set_xticks([0, 1], ["Clipping\ntriggered", "Top-10 order\nchanged"])
        ax.set_ylim(0, high * 1.18 + 1)
        ax.set_title(TITLES[cohort], fontweight="bold", fontsize=11, pad=12)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
        ax.text(.5, .92, f"{value['clipped_entries']} clipped z/u values",
                transform=ax.transAxes, ha="center", fontsize=9, color="#49535d")
    axes[0].set_ylabel("Number of reports")
    fig.suptitle("A clipped score need not change the final ranking", fontsize=14,
                 fontweight="bold", y=.99)
    fig.text(.5, .065, "Clipping triggered: at least one centered z/u value exceeds +/-12. Ranking changed: clip12 differs from the raw top-10 order.",
             ha="center", fontsize=8.7)
    fig.text(.5, .025, "All 2,294 contains both other cohorts. Only within-head order can change; head membership and the tail stay fixed.",
             ha="center", fontsize=8.7, color="#49535d")
    fig.tight_layout(rect=(0, .14, 1, .94), w_pad=1.7)
    save(fig, output, "bounded_c_full_swe_clipping_vs_order_changes")


def plot(run):
    run = Path(run).resolve()
    summary, statistics, changed, diagnostics = [read(run / name) for name in
        ("summary.json", "statistics.json", "changed_cases.json", "diagnostics.json")]
    validate(summary, statistics, changed, diagnostics)
    output = run / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    map_figure(summary, statistics, output)
    clipping_figure(summary, output)
    print(f"Wrote two figures in PNG, PDF, and SVG to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    plot(parser.parse_args().run)
