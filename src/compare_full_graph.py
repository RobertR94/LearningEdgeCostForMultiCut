"""Compare the methods on one graph over the full MNIST test set (10,000 images, 50 million edges).

Needs the results of scale_eval.py for every seed of every run:
    python src/scale_eval.py --checkpoint <run>/seed_<s>/best.pt --sizes 10000 --out-dir <run>/scale_full/seed_<s>
Run CRF evaluations one at a time, each needs about 7 GB of GPU memory at this size.

Usage (from repo root):
    python src/compare_full_graph.py                                      # -> runs/comparison
    python src/compare_full_graph.py --perturbed runs/perturbed_10seeds   # -> runs/comparison_perturbed

Differences are paired by seed, with 95% confidence intervals over the seeds. All seeds see the same
graph, so the intervals cover the variation between trained models, not between test sets.
Writes full_graph_per_seed_summary.csv and full_graph_paired_summary.csv.
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from compare import PAIRS, mean_ci

METRICS = ["ari", "rand_index", "vi", "num_clusters_pred", "cluster_count_error", "num_singletons",
           "frac_misplaced", "edge_acc_scores"]


def load(run_dir, method):
    files = sorted(run_dir.glob("scale_full/seed_*/scale_results.csv"))
    if not files:
        raise SystemExit(f"No results in {run_dir}/scale_full")
    return pd.concat([pd.read_csv(f).assign(method=method, seed=int(f.parent.name.split("_")[1])) for f in files])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=Path("runs/bce_10seeds"))
    parser.add_argument("--crf", type=Path, default=Path("runs/crf_10seeds"))
    parser.add_argument("--perturbed", type=Path, help="run trained with the perturbed multicut loss")
    parser.add_argument("--out-dir", type=Path, help="default: see usage above")
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = Path("runs/comparison_perturbed" if args.perturbed else "runs/comparison")
    frames = {"BCE": load(args.baseline, "BCE"), "CRF": load(args.crf, "CRF")}
    if args.perturbed:
        frames["Perturbed"] = load(args.perturbed, "Perturbed")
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
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print(per_seed.to_string(index=False), "\n")
        print(paired.to_string(index=False))
    print(f"saved results to {args.out_dir}")


if __name__ == "__main__":
    main()
