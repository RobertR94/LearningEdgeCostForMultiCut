"""Compare evaluated runs on the same test instances: BCE baseline, CRF, perturbed multicut, blackbox solver.

Usage (from repo root), after train.py and evaluate.py for every run:
    python src/compare.py                                      # BCE and CRF -> runs/comparison
    python src/compare.py --perturbed runs/perturbed_10seeds   # three       -> runs/comparison_perturbed
    python src/compare.py --perturbed runs/perturbed_10seeds --blackbox runs/blackbox_10seeds
                                                               # all four    -> runs/comparison_all

Differences are paired: all methods are trained with the same seeds and tested on identical graphs.
For each seed, the difference is averaged over all test graphs, and the 95% confidence interval is
taken over the seeds (t-distribution). The p-values are not corrected for the number of comparisons.

Writes quality_summary.csv, paired_summary.csv, time_summary.csv and comparison.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from utils import load_config

# Same palette as visualize.py. A method keeps its color in all panels.
SURFACE, INK, INK_2, HAIRLINE = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
COLORS = {"BCE": "#2a78d6", "CRF (unary)": "#1baf7a", "CRF": "#eb6834", "Perturbed": "#6250d6",
          "Blackbox": "#e87ba4"}
MARKERS = {"BCE": "o", "CRF (unary)": "^", "CRF": "s", "Perturbed": "D", "Blackbox": "v"}
# (method, reference) pairs for which differences are reported, if both are available.
PAIRS = [("CRF", "BCE"), ("CRF (unary)", "BCE"), ("Perturbed", "BCE"), ("Perturbed", "CRF"),
         ("Blackbox", "BCE"), ("Blackbox", "Perturbed")]
METRICS = ["ari", "rand_index", "vi", "cluster_count_error", "edge_acc_scores", "edge_acc_partition", "invalid_cycles"]


def check_comparable(cfg_a, cfg_b):
    """Both runs must share data, network, training budget and solvers. Only the objective may differ."""
    def shared(cfg):
        return {
            "data": cfg["data"], "eval": cfg["eval"],
            "model": {k: v for k, v in cfg["model"].items() if k != "crf"},
            "train": {k: v for k, v in cfg["train"].items() if not k.startswith("crf_")},
        }
    a, b = shared(cfg_a), shared(cfg_b)
    different = [k for k in a if a[k] != b[k]]
    if different:
        raise SystemExit(f"Runs are not comparable, these config sections differ: {different}")


def load_results(run_dirs):
    """run_dirs: method name -> run directory. A CRF run also yields "CRF (unary)", see evaluate.py."""
    frames = []
    for method, run_dir in run_dirs.items():
        df = pd.read_csv(run_dir / "test_per_instance.csv")
        df["method"] = df["costs"].map({"crf": "CRF", "unary": "CRF (unary)"}) if method == "CRF" else method
        frames.append(df)
        if set(df["seed"]) != set(frames[0]["seed"]):
            raise SystemExit(f"Seeds differ: {sorted(set(frames[0]['seed']))} and {sorted(set(df['seed']))}")
    df = pd.concat(frames, ignore_index=True)
    df["cluster_count_error"] = (df["num_clusters_pred"] - df["num_classes_true"]).abs()
    return df


def mean_ci(x):
    """Mean and half width of the 95% confidence interval."""
    x = np.asarray(x, dtype=float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def paired_differences(df):
    """Method minus reference, per metric and solver, over all sizes ("all") and per size."""
    rows = []
    available = set(df["method"])
    pairs = [(m, ref) for m, ref in PAIRS if m in available and ref in available]
    sizes = ["all"] + sorted(df["num_nodes"].unique())
    for solver, by_solver in df.groupby("solver"):
        for size in sizes:
            part = by_solver if size == "all" else by_solver[by_solver["num_nodes"] == size]
            per_seed = part.groupby(["method", "seed"])[METRICS].mean()
            for method, ref in pairs:
                for metric in METRICS:
                    diff = per_seed.loc[method, metric] - per_seed.loc[ref, metric]
                    mean, ci = mean_ci(diff)
                    rows.append({
                        "solver": solver, "num_nodes": size, "metric": metric, "method": method, "reference": ref,
                        "value": per_seed.loc[method, metric].mean(),
                        "reference_value": per_seed.loc[ref, metric].mean(),
                        "diff": mean, "ci95": ci, "p_value": stats.ttest_1samp(diff, 0).pvalue,
                        "num_seeds": len(diff),
                    })
    return pd.DataFrame(rows)


def time_summary(df, run_dirs, solver):
    rows = []
    for method, run_dir in run_dirs.items():
        s = [json.load(open(p)) for p in sorted(run_dir.glob("seed_*/train_summary.json"))]
        # Epochs with CRF are slower than warm-up epochs, so take the mean, but without the first
        # epoch, which includes one-time GPU initialization.
        logs = [pd.read_csv(p)["epoch_time_s"] for p in sorted(run_dir.glob("seed_*/train_log.csv"))]
        row = {"method": method, "train_time_s": np.mean([x["train_time_s"] for x in s]),
               "epoch_time_s": np.mean([log[1:].mean() for log in logs])}
        part = df[(df["method"] == method) & (df["solver"] == solver)]
        # Median over instances: robust to single slow measurements.
        for size, g in part.groupby("num_nodes"):
            row[f"net_ms_n{size}"] = 1000 * g["net_time_s"].median()
            row[f"solve_ms_n{size}"] = 1000 * g["solve_time_s"].median()
        rows.append(row)
    return pd.DataFrame(rows)


def plot(df, solver, out):
    part = df[df["solver"] == solver]
    sizes = sorted(part["num_nodes"].unique())
    methods = [m for m in COLORS if m in set(part["method"])]
    panels = [("ari", "ARI (higher is better)"), ("vi", "Variation of information, bits (lower is better)"),
              ("invalid_cycles", "Invalid triangles before solving, % (lower is better)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), facecolor=SURFACE)
    for ax, (metric, title) in zip(axes, panels):
        scale = 100 if metric == "invalid_cycles" else 1
        for k, method in enumerate(methods):
            stat = [mean_ci(part[(part["method"] == method) & (part["num_nodes"] == n)]
                            .groupby("seed")[metric].mean() * scale) for n in sizes]
            x = np.arange(len(sizes)) + 0.16 * (k - (len(methods) - 1) / 2)
            ax.errorbar(x, [m for m, _ in stat], yerr=[c for _, c in stat], color=COLORS[method],
                        marker=MARKERS[method], markersize=7, linestyle="none", linewidth=2, label=method)
        ax.set_facecolor(SURFACE)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_xlabel("nodes per graph", color=INK_2)
        ax.grid(axis="y", color=HAIRLINE, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(methods), frameon=False, labelcolor=INK)
    num_seeds = part["seed"].nunique()
    fig.suptitle(f"Held-out MNIST graphs ({solver}, mean and 95% CI over {num_seeds} seeds)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor=SURFACE)


def default_out_dir(args):
    if args.blackbox:
        return Path("runs/comparison_all")
    return Path("runs/comparison_perturbed" if args.perturbed else "runs/comparison")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=Path("runs/bce_10seeds"))
    parser.add_argument("--crf", type=Path, default=Path("runs/crf_10seeds"))
    parser.add_argument("--perturbed", type=Path, help="run trained with the perturbed multicut loss")
    parser.add_argument("--blackbox", type=Path, help="run trained with the blackbox solver gradient")
    parser.add_argument("--out-dir", type=Path, help="default: see usage above")
    parser.add_argument("--plot-solver", default="gaec_klj")
    args = parser.parse_args()

    run_dirs = {"BCE": args.baseline, "CRF": args.crf}
    if args.perturbed:
        run_dirs["Perturbed"] = args.perturbed
    if args.blackbox:
        run_dirs["Blackbox"] = args.blackbox
    if args.out_dir is None:
        args.out_dir = default_out_dir(args)
    for run_dir in run_dirs.values():
        check_comparable(load_config(args.baseline / "config.yaml"), load_config(run_dir / "config.yaml"))
    df = load_results(run_dirs)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    quality = df.groupby(["solver", "num_nodes", "method"])[METRICS].mean()
    quality.to_csv(args.out_dir / "quality_summary.csv")
    paired = paired_differences(df)
    paired.to_csv(args.out_dir / "paired_summary.csv", index=False)
    times = time_summary(df, run_dirs, args.plot_solver)
    times.to_csv(args.out_dir / "time_summary.csv", index=False)
    plot(df, args.plot_solver, args.out_dir / "comparison.png")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 4):
        print(quality, "\n")
        print("Paired differences (method - reference) over all sizes:")
        print(paired[paired["num_nodes"] == "all"].drop(columns="num_nodes").to_string(index=False), "\n")
        print(times.to_string(index=False))
    print(f"saved results to {args.out_dir}")


if __name__ == "__main__":
    main()
