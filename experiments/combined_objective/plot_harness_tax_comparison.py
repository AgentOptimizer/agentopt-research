"""Paper-style performance curves and actual frontiers for HarnessTax."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.combined_objective.run_harness_tax_comparison import (
    METHODS, OUTPUT, SEEDS, latest_point,
)

STYLES = {
    "radial_gittins": ("CC-Gittins", "tab:orange"),
    "ege_sh": ("EGE-SH", "tab:blue"),
    "ape_k": ("APE-k", "tab:green"),
    "qnehvi": ("qNEHVI", "tab:pink"),
    "random_configurations": ("Random configurations", "tab:brown"),
    "random_questions": ("Random questions", "tab:cyan"),
}
TITLES = {
    "hv_regret": "HV Regret ↓", "generational_distance": "GD ↓",
    "inverted_generational_distance": "IGD ↓", "precision": "Precision ↑", "recall": "Recall ↑",
}


def save(fig, directory, stem):
    fig.savefig(directory / (stem + ".png"), dpi=220, facecolor="white")
    fig.savefig(directory / (stem + ".svg"), facecolor="white")
    plt.close(fig)


def curves(rows, metrics, output, stem):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.55 * len(metrics), 4.9), squeeze=False)
    for ax, metric in zip(axes.flat, metrics):
        for method, (label, color) in STYLES.items():
            series = [r for r in rows if r["method"] == method and r["metric"] == metric and r["mean"] != ""]
            x = np.asarray([float(r["cost_fraction"]) for r in series])
            y = np.asarray([float(r["mean"]) for r in series])
            error = np.asarray([float(r["two_se"]) for r in series])
            ax.plot(x, y, color=color, label=label, linewidth=2.9 if method == "radial_gittins" else 2.)
            ax.fill_between(x, y - error, y + error, color=color, alpha=.12, linewidth=0)
        ax.set_title(TITLES[metric], fontsize=23, pad=10)
        ax.set_box_aspect(.63)
        ax.set_xlim(0, .30)
        ax.set_xticks([0, .1, .2, .3])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100*x:g}%"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=18)
        ax.grid(color="#d8dce3", alpha=.5, linewidth=.7)
        ax.set_axisbelow(True)
        if metric in ("precision", "recall"):
            ax.set_ylim(0, 1.03)
        else:
            ax.set_ylim(bottom=0)
    handles = [Line2D([], [], color=color, lw=3 if method == "radial_gittins" else 2, label=label)
               for method, (label, color) in STYLES.items()]
    handles.append(Patch(facecolor="#999999", alpha=.2, label="±2 SE"))
    ncol = 4 if len(metrics) >= 3 else 3
    fig.legend(handles=handles, ncol=ncol, loc="lower center", bbox_to_anchor=(.5, .005),
               frameon=False, fontsize=15 if len(metrics) >= 3 else 13.5, columnspacing=1.25)
    fig.supxlabel("Percentage of Exhaustive Evaluation Cost", fontsize=20, y=.205)
    fig.subplots_adjust(left=.075, right=.96, bottom=.31, top=.87, wspace=.35)
    save(fig, output, stem)


def frontiers(runs, output):
    sample = runs[METHODS[0]][0]
    truth = np.asarray(sample["raw_truth_vectors"])
    true_front = np.asarray(sample["true_frontier"])
    true_front = true_front[np.argsort(truth[true_front, 1])]
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    cmap, norm = plt.get_cmap("Oranges"), Normalize(1, 20)
    for ax, method in zip(axes.flat, METHODS):
        counts = Counter(arm for run in runs[method]
                         for arm in latest_point(run["points"], .30)["selected_arm_indices"])
        ax.scatter(truth[:, 1], truth[:, 0], color="#c4cad2", s=45, alpha=.75, edgecolors="none", zorder=1)
        ax.plot(truth[true_front, 1], truth[true_front, 0], "o-", color="#30343a", lw=1.7,
                markersize=5, markerfacecolor="white", markeredgewidth=1., zorder=3)
        selected = np.asarray(sorted(counts), dtype=int)
        ax.scatter(truth[selected, 1], truth[selected, 0], c=[counts[i] for i in selected],
                   cmap=cmap, norm=norm, s=110, edgecolors="#725b46", linewidths=.8, zorder=5)
        ax.set_title(STYLES[method][0], fontsize=22, pad=10)
        ax.set_box_aspect(.63)
        ax.set_xscale("log")
        ax.set_ylim(max(0, truth[:, 0].min() - .05), 1.01)
        ax.set_xlim(truth[:, 1].min() * .75, truth[:, 1].max() * 1.25)
        ax.tick_params(labelsize=17)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(color="#d8dce3", alpha=.5, linewidth=.7)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=.075, right=.87, bottom=.20, top=.94, hspace=.18, wspace=.3)
    cax = fig.add_axes([.91, .24, .017, .62])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.set_ticks([1, 5, 10, 15, 20]); bar.ax.tick_params(labelsize=17)
    bar.set_label("Recommendation frequency (out of 20 seeds)", fontsize=18, labelpad=12)
    fig.supxlabel("Mean deployment cost (USD per run, log scale)", fontsize=21, y=.12)
    fig.supylabel("Mean success rate", fontsize=21, x=.018)
    handles = [Line2D([], [], marker="o", ls="none", color="#c4cad2", label="All configurations"),
               Line2D([], [], marker="o", color="#30343a", markerfacecolor="white", label="True Pareto frontier"),
               Line2D([], [], marker="o", ls="none", color=cmap(norm(12)), label="Recommendations")]
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(.47, .035), frameon=False, fontsize=17)
    save(fig, output, "harness_tax_actual_frontiers_30pct_20seed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = json.loads((args.results / "aggregate_manifest.json").read_text(encoding="utf-8"))
    if manifest["methods"] != list(METHODS) or manifest["seeds"] != list(SEEDS) or manifest["run_count"] != 120:
        raise ValueError("Require all six methods and exactly seeds 42--61 before plotting")
    runs = {m: [json.loads((args.results / "runs" / m / f"seed_{s}.json").read_text(encoding="utf-8"))
                for s in SEEDS] for m in METHODS}
    for m in METHODS:
        for run in runs[m]:
            if run["protocol"] != manifest["protocol"]:
                raise ValueError("Plot inputs mix incompatible protocols")
    with (args.results / "curve_summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "svg.fonttype": "none"})
    output = args.results / "figures"
    output.mkdir(exist_ok=True)
    curves(rows, ("hv_regret", "generational_distance", "inverted_generational_distance"), output,
           "harness_tax_hv_gd_igd_20seed")
    curves(rows, ("precision", "recall"), output, "harness_tax_precision_recall_20seed")
    frontiers(runs, output)
    with (args.results / "checkpoint_30pct_by_seed.csv").open(newline="", encoding="utf-8") as f:
        checkpoints = list(csv.DictReader(f))
    summary = []
    for m in METHODS:
        points = [p for p in checkpoints if p["method"] == m]
        row = {"method": m, "seeds": len(points)}
        for key in ("hv_regret", "generational_distance", "inverted_generational_distance", "precision", "recall"):
            values = [float(p[key]) for p in points if p[key] != ""]
            if len(values) != 20:
                raise ValueError(f"Incomplete 30%-cost metric: {m}/{key}")
            row[key] = float(np.mean(values))
            row[key + "_two_se"] = 2 * float(np.std(values, ddof=1)) / np.sqrt(20)
        summary.append(row)
    with (args.results / "summary_30pct.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    (output / "figure_manifest.json").write_text(json.dumps({
        "dataset": "HarnessTax SWE-bench Lite v14, 21 x 30 three-run means",
        "methods": list(METHODS), "seeds": list(SEEDS), "protocol": manifest["protocol"],
        "frontier_coordinates": "actual full-benchmark mean success and single-run deployment cost",
        "frontier_checkpoint": "latest completed snapshot at or below 30% actual exhaustive acquisition cost",
        "error_bands": "mean +/- 2 standard errors across search seeds on the same frozen matrix",
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(output.iterdir()) if p.suffix in (".png", ".svg")},
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(output)


if __name__ == "__main__":
    main()
