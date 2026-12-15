"""Compare the methods on one graph over the full MNIST test set (10,000 images, 50 million edges).

Needs the results of scale_eval.py for every seed of every run:
    python src/scale_eval.py --checkpoint <run>/seed_<s>/best.pt --sizes 10000 --out-dir <run>/scale_full/seed_<s>
Run CRF evaluations one at a time, each needs about 7 GB of GPU memory at this size.

Usage (from repo root):
    python src/compare_full_graph.py                                      # -> runs/comparison
    python src/compare_full_graph.py --perturbed runs/perturbed_10seeds   # -> runs/comparison_perturbed
    python src/compare_full_graph.py --perturbed runs/perturbed_10seeds --blackbox runs/blackbox_10seeds
                                                                          # -> runs/comparison_all

Differences are paired by seed, with 95% confidence intervals over the seeds. All seeds see the same
graph, so the intervals cover the variation between trained models, not between test sets.
Writes full_graph_per_seed_summary.csv, full_graph_paired_summary.csv and full_graph.png.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from compare import COLORS, HAIRLINE, INK, INK_2, MARKERS, PAIRS, SURFACE, default_out_dir, mean_ci

METRICS = ["ari", "rand_index", "vi", "num_clusters_pred", "cluster_count_error", "num_singletons",
           "frac_misplaced", "edge_acc_scores"]


def load(run_dir, method):
    files = sorted(run_dir.glob("scale_full/seed_*/scale_results.csv"))
    if not files:
        raise SystemExit(f"No results in {run_dir}/scale_full")
    return pd.concat([pd.read_csv(f).assign(method=method, seed=int(f.parent.name.split("_")[1])) for f in files])


def plot(df, out):
    """ARI with both solvers, and the number of clusters, per method: mean and 95% CI over seeds."""
    methods = [m for m in COLORS if m in set(df["method"])]
    fig, (ax_ari, ax_k) = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    x = np.arange(len(methods))
    for solver, offset, filled in (("gaec", -0.12, False), ("gaec_klj", 0.12, True)):
        for i, m in enumerate(methods):
            mean, ci = mean_ci(df[(df["method"] == m) & (df["solver"] == solver)]["ari"])
            ax_ari.errorbar(i + offset, mean, yerr=ci, color=COLORS[m], marker=MARKERS[m], markersize=8,
                            linewidth=2, markerfacecolor=COLORS[m] if filled else SURFACE, markeredgewidth=2)
    # Legend for the solver encoding only, methods are named on the x axis.
    ax_ari.plot([], [], marker="o", color=INK_2, markerfacecolor=SURFACE, markeredgewidth=2, linestyle="none",
                label="GAEC")
    ax_ari.plot([], [], marker="o", color=INK_2, linestyle="none", label="GAEC + KLj")
    ax_ari.legend(frameon=False, loc="lower left", labelcolor=INK)
    ax_ari.set_title("ARI (higher is better)", loc="left", fontsize=10.5, color=INK)

    for i, m in enumerate(methods):
        mean, ci = mean_ci(df[(df["method"] == m) & (df["solver"] == "gaec_klj")]["num_clusters_pred"])
        ax_k.errorbar(i, mean, yerr=ci, color=COLORS[m], marker=MARKERS[m], markersize=8, linewidth=2)
    true_k = df["num_classes_true"].iloc[0]
    ax_k.axhline(true_k, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax_k.text(len(methods) - 0.6, true_k, f"true: {true_k}", va="bottom", ha="right", fontsize=9, color=INK_2)
    ax_k.set_ylim(bottom=0)
    ax_k.set_title("Clusters found, GAEC + KLj", loc="left", fontsize=10.5, color=INK)

    for ax in (ax_ari, ax_k):
        ax.set_facecolor(SURFACE)
        ax.set_xticks(x, methods)
        ax.set_xlim(-0.5, len(methods) - 0.5)
        ax.grid(axis="y", color=HAIRLINE, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    num_seeds = df["seed"].nunique()
    fig.suptitle(f"Full MNIST test set as one graph (10,000 nodes), mean and 95% CI over {num_seeds} seeds",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor=SURFACE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=Path("runs/bce_10seeds"))
    parser.add_argument("--crf", type=Path, default=Path("runs/crf_10seeds"))
    parser.add_argument("--perturbed", type=Path, help="run trained with the perturbed multicut loss")
    parser.add_argument("--blackbox", type=Path, help="run trained with the blackbox solver gradient")
    parser.add_argument("--out-dir", type=Path, help="default: see usage above")
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = default_out_dir(args)
    frames = {"BCE": load(args.baseline, "BCE"), "CRF": load(args.crf, "CRF")}
    if args.perturbed:
        frames["Perturbed"] = load(args.perturbed, "Perturbed")
    if args.blackbox:
        frames["Blackbox"] = load(args.blackbox, "Blackbox")
    df = pd.concat(frames.values(), ignore_index=True)
    if (df["status"] != "ok").any():
        raise SystemExit(f"Some solves did not finish:\n{df[df['status'] != 'ok'][['method', 'seed', 'solver', 'status']]}")
    df["cluster_count_error"] = (df["num_clusters_pred"] - df["num_classes_true"]).abs()

    rows = []
    for solver, g in df.groupby("solver"):
        for method, ref in PAIRS:
            if method not in frames or ref not in frames:
                continue
            a, b = (g[g["method"] == m].set_index("seed").sort_index() for m in (method, ref))
            if list(a.index) != list(b.index):
                raise SystemExit(f"Seeds differ: {method} {list(a.index)}, {ref} {list(b.index)}")
            for metric in METRICS:
                diff = a[metric] - b[metric]
                mean, ci = mean_ci(diff)
                rows.append({"solver": solver, "metric": metric, "method": method, "reference": ref,
                             "value": a[metric].mean(), "reference_value": b[metric].mean(),
                             "diff": mean, "ci95": ci, "p_value": stats.ttest_1samp(diff, 0).pvalue,
                             "num_seeds": len(diff)})
    paired = pd.DataFrame(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_seed = df[["solver", "method", "seed", "num_nodes", *METRICS]].sort_values(["solver", "method", "seed"])
    per_seed.to_csv(args.out_dir / "full_graph_per_seed_summary.csv", index=False)
    paired.to_csv(args.out_dir / "full_graph_paired_summary.csv", index=False)
    plot(df, args.out_dir / "full_graph.png")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print(per_seed.to_string(index=False), "\n")
        print(paired.to_string(index=False))
    print(f"saved results to {args.out_dir}")


if __name__ == "__main__":
    main()
