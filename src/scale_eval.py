"""Scaling experiment: one complete graph over n MNIST test images, up to the full test set.

Usage (from repo root):
    python src/scale_eval.py --checkpoint runs/bce/seed_0/best.pt

For each size, the edge costs are computed once, then each solver runs in its own process
with a time limit, and its peak memory is measured. A size is skipped when its memory,
extrapolated from the previous size (edges grow ~n^2), would exceed --max-mem-gb.
Results are written to <run>/scale/scale_results.csv (or --out-dir) after every solve.
"""
import argparse
import multiprocessing as mp
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import load_splits
from model import EdgeScorer
from solve import match_clusters, partition_metrics, solve
from utils import get_device, synchronize


@torch.no_grad()
def compute_costs(model, images, device, image_batch=1000, edge_chunk=1_000_000):
    """Encode every image once, then score all n(n-1)/2 pairs in chunks.

    Returns edges as two uint32 arrays (u < v) and float32 costs.
    """
    h = torch.cat([model.encoder(images[i : i + image_batch].to(device))
                   for i in range(0, len(images), image_batch)])
    n = len(images)
    iu = torch.triu_indices(n, n, offset=1)
    costs = torch.empty(iu.shape[1], dtype=torch.float32)
    for s in range(0, iu.shape[1], edge_chunk):
        u = iu[0, s : s + edge_chunk].to(device)
        v = iu[1, s : s + edge_chunk].to(device)
        costs[s : s + edge_chunk] = model.edge_head(model.pair_features(h[u], h[v])).squeeze(1).float().cpu()
    if model.crf is not None:
        costs = model.crf(costs.to(device), iu.to(device)).cpu()
    synchronize(device)
    return iu[0].numpy().astype(np.uint32), iu[1].numpy().astype(np.uint32), costs.numpy()


def _solve_worker(in_path, out_path, num_nodes, solver):
    """Runs in a child process so it can be timed out and its peak memory measured."""
    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    base_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale  # after imports, before data
    d = np.load(in_path)
    edges = np.stack([d["u"], d["v"]])
    labels, energy, solve_time = solve(edges, d["costs"], num_nodes, solver)
    peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    np.savez(out_path, labels=labels, energy=energy, solve_time=solve_time,
             peak_bytes=peak_bytes, base_bytes=base_bytes)


def run_solver(in_path, out_path, num_nodes, solver, timeout):
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_solve_worker, args=(str(in_path), str(out_path), num_nodes, solver))
    t0 = time.perf_counter()
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {"status": "timeout", "wall_time_s": time.perf_counter() - t0}
    if proc.exitcode != 0:
        return {"status": f"failed (exit {proc.exitcode})", "wall_time_s": time.perf_counter() - t0}
    r = np.load(out_path)
    return {"status": "ok", "labels": r["labels"], "energy": float(r["energy"]),
            "solve_time_s": float(r["solve_time"]), "peak_mem_gb": float(r["peak_bytes"]) / 1e9,
            "base_mem_gb": float(r["base_bytes"]) / 1e9,
            "wall_time_s": time.perf_counter() - t0}


def extra_metrics(gt, pred):
    """Over-segmentation details: singleton clusters and nodes outside their class's main cluster."""
    _, counts = np.unique(pred, return_counts=True)
    mapping = match_clusters(gt, pred)
    misplaced = np.array([mapping[p] != c for p, c in zip(pred, gt)])
    return {"num_singletons": int((counts == 1).sum()),
            "frac_misplaced": float(misplaced.mean()),
            "largest_cluster": int(counts.max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/bce/seed_0/best.pt")
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 5000, 10000])
    parser.add_argument("--solvers", nargs="+", default=["gaec", "gaec_klj"])
    parser.add_argument("--repeats-small", type=int, default=3, help="instances per size for n <= 2000")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per solve")
    parser.add_argument("--max-mem-gb", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0, help="seed for sampling the test images")
    parser.add_argument("--out-dir", type=Path, help="default: <run>/scale (existing results are replaced)")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    device = get_device(cfg["device"])
    model = EdgeScorer(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    pool = load_splits(cfg)["test"]

    out_dir = args.out_dir or Path(args.checkpoint).parent.parent / "scale"
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "scale_results.csv"
    rows = []
    last_peak = {}  # solver -> (n, peak GB, base GB) of the largest successful solve, for extrapolation

    for n in sorted(args.sizes):
        n = min(n, len(pool.labels))
        repeats = args.repeats_small if n <= 2000 else 1
        for rep in range(repeats):
            g = torch.Generator().manual_seed(args.seed + 1000 * rep + n)
            idx = torch.randperm(len(pool.labels), generator=g)[:n]
            gt = pool.labels[idx].numpy()

            synchronize(device)
            t0 = time.perf_counter()
            u, v, costs = compute_costs(model, pool.images[idx], device)
            net_time = time.perf_counter() - t0
            edges = np.stack([u, v])
            targets = gt[u] == gt[v]
            in_path = tmp_dir / f"costs_n{n}_r{rep}.npz"
            np.savez(in_path, u=u, v=v, costs=costs)
            print(f"n={n} rep={rep}: {len(costs):,} edges, network {net_time:.1f}s, "
                  f"edge acc {((costs > 0) == targets).mean():.4f}", flush=True)

            for solver in args.solvers:
                base = {"num_nodes": n, "repeat": rep, "solver": solver, "num_edges": len(costs),
                        "net_time_s": net_time}
                if solver in last_peak:
                    # Only the graph-dependent part (peak minus import overhead) grows with ~n^2.
                    n_prev, peak_prev, base_mem = last_peak[solver]
                    projected = base_mem + (peak_prev - base_mem) * (n / n_prev) ** 2
                    if projected > args.max_mem_gb:
                        print(f"  {solver}: skipped, projected memory {projected:.1f} GB", flush=True)
                        rows.append({**base, "status": f"skipped (projected {projected:.1f} GB)"})
                        pd.DataFrame(rows).to_csv(csv_path, index=False)
                        continue
                res = run_solver(in_path, tmp_dir / f"labels_{solver}.npz", n, solver, args.timeout)
                row = {**base, "status": res["status"], "wall_time_s": res["wall_time_s"]}
                if res["status"] == "ok":
                    pred = res["labels"]
                    row.update(partition_metrics(gt, pred, edges, targets, costs))
                    row.update(extra_metrics(gt, pred))
                    row.update({"energy": res["energy"], "solve_time_s": res["solve_time_s"],
                                "peak_mem_gb": res["peak_mem_gb"]})
                    last_peak[solver] = (n, res["peak_mem_gb"], res["base_mem_gb"])
                    print(f"  {solver}: ARI {row['ari']:.4f}  VI {row['vi']:.3f}  clusters {row['num_clusters_pred']}"
                          f"  singletons {row['num_singletons']}  misplaced {row['frac_misplaced']:.2%}"
                          f"  solve {row['solve_time_s']:.1f}s  mem {row['peak_mem_gb']:.2f} GB", flush=True)
                else:
                    print(f"  {solver}: {res['status']} after {res['wall_time_s']:.0f}s", flush=True)
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv_path, index=False)
            in_path.unlink()
            del u, v, costs, edges, targets

    for f in tmp_dir.glob("*"):
        f.unlink()
    tmp_dir.rmdir()

    df = pd.DataFrame(rows)
    ok = df[df.status == "ok"]
    cols = ["ari", "vi", "num_clusters_pred", "num_singletons", "frac_misplaced", "net_time_s",
            "solve_time_s", "peak_mem_gb"]
    if len(ok):
        summary = ok.groupby(["num_nodes", "solver"])[cols].mean()
        summary.to_csv(out_dir / "scale_summary.csv")
        with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
            print(summary)
    not_ok = df[df.status != "ok"]
    if len(not_ok):
        print(not_ok[["num_nodes", "repeat", "solver", "status"]].to_string(index=False))
    print(f"saved results to {out_dir}")


if __name__ == "__main__":
    main()
