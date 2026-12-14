"""Evaluate all trained seeds of a run on the fixed test instances.

Usage (from repo root): python src/evaluate.py --run-dir runs/bce [--checkpoint best.pt]

For a CRF run, every instance is solved twice, see column "costs":
  crf    the log-odds after mean-field inference (the method as proposed)
  unary  the scores of the jointly trained network without CRF inference, which shows
         whether training with the CRF improved the network itself
A run without CRF only has "unary".

Writes per seed:  <run-dir>/seed_<s>/test_per_instance.csv
Writes combined:  <run-dir>/test_per_instance.csv and <run-dir>/test_summary.csv
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from data import collate, fixed_instances, load_splits
from model import EdgeScorer
from solve import invalid_cycle_ratio, partition_metrics, solve
from utils import get_device, synchronize

METRICS = ["ari", "rand_index", "vi", "num_clusters_pred", "num_classes_true",
           "edge_acc_partition", "edge_acc_scores", "invalid_cycles", "energy", "net_time_s", "solve_time_s"]


def evaluate_checkpoint(ckpt_path, pool_cache):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    device = get_device(cfg["device"])
    model = EdgeScorer(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if "test" not in pool_cache:
        pool_cache["test"] = load_splits(cfg)["test"]
    pool = pool_cache["test"]
    tcfg = cfg["data"]["test"]

    # Warm-up pass so the first timed instance does not include GPU initialization.
    warm = fixed_instances(pool, 1, [20, 20], cfg["data"]["num_classes"], 0)
    images, edges, _, _ = collate(warm, pool)
    sources = ["unary"] if model.crf is None else ["crf", "unary"]
    with torch.no_grad():
        for source in sources:
            model(images.to(device), edges.to(device), use_crf=source == "crf")
    synchronize(device)

    rows = []
    for size in tcfg["num_nodes"]:
        # Same seed per size for every method, so all methods see identical instances.
        instances = fixed_instances(
            pool, tcfg["graphs_per_size"], [size, size], cfg["data"]["num_classes"], tcfg["seed"] + size
        )
        for idx, inst in enumerate(instances):
            images, edges, targets, _ = collate([inst], pool)
            edges_np, targets_np = edges.numpy(), targets.numpy()
            for source in sources:
                synchronize(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    scores = model(images.to(device), edges.to(device), use_crf=source == "crf")
                synchronize(device)
                net_time = time.perf_counter() - t0

                costs = scores.cpu().numpy()
                invalid = invalid_cycle_ratio(edges_np, costs, size)
                for solver in cfg["eval"]["solvers"]:
                    pred, energy, solve_time = solve(edges_np, costs, size, solver)
                    rows.append({
                        "seed": ckpt["seed"], "num_nodes": size, "instance": idx, "costs": source, "solver": solver,
                        **partition_metrics(inst.labels.numpy(), pred, edges_np, targets_np, costs),
                        "invalid_cycles": invalid, "energy": energy, "net_time_s": net_time,
                        "solve_time_s": solve_time,
                    })
    return pd.DataFrame(rows)


def summarize(df):
    """Mean over all instances and seeds, plus spread over instances and over seeds."""
    keys = ["costs", "num_nodes", "solver"]
    per_seed = df.groupby(keys + ["seed"])[METRICS].mean()
    out = df.groupby(keys)[METRICS].mean()
    out["ari_std_instances"] = df.groupby(keys)["ari"].std()
    out["ari_std_seeds"] = per_seed.groupby(keys)["ari"].std()
    out["vi_std_seeds"] = per_seed.groupby(keys)["vi"].std()
    out["num_seeds"] = per_seed.groupby(keys).size()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/bce")
    parser.add_argument("--checkpoint", default="best.pt", help="file name inside each seed directory")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    seed_dirs = sorted(d for d in run_dir.glob("seed_*") if (d / args.checkpoint).exists())
    if not seed_dirs:
        raise SystemExit(f"No {args.checkpoint} found in {run_dir}/seed_*")

    frames, pool_cache = [], {}
    for d in seed_dirs:
        df = evaluate_checkpoint(d / args.checkpoint, pool_cache)
        df.to_csv(d / "test_per_instance.csv", index=False)
        frames.append(df)
        print(f"evaluated {d}")

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(run_dir / "test_per_instance.csv", index=False)
    summary = summarize(df)
    summary.to_csv(run_dir / "test_summary.csv")

    train_times = [json.load(open(d / "train_summary.json"))["train_time_s"]
                   for d in seed_dirs if (d / "train_summary.json").exists()]
    cols = ["ari", "ari_std_seeds", "ari_std_instances", "vi", "num_clusters_pred", "num_classes_true",
            "invalid_cycles", "net_time_s", "solve_time_s"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print(summary[cols])
    if train_times:
        print(f"training time per seed: {pd.Series(train_times).mean():.1f}s "
              f"± {pd.Series(train_times).std():.1f}s over {len(train_times)} seeds")
    print(f"saved results to {run_dir}")


if __name__ == "__main__":
    main()
