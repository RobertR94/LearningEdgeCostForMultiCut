"""Train the edge scorer, once per seed in the config.

Usage (from repo root): python src/train.py --config config.yaml [--seed 0 | --seeds 0 1 2] [--out-dir runs/x]
Each seed is saved to <out_dir>/seed_<seed>/.
"""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from data import collate, fixed_instances, load_splits, sample_instances
from losses import get_loss
from model import EdgeScorer
from solve import partition_metrics, solve
from utils import get_device, load_config, set_seed, synchronize


def train_epoch(model, instances, pool, loss_fn, device, batch_size, optimizer, use_crf):
    model.train()
    total_loss, correct, num_edges = 0.0, 0, 0
    for i in range(0, len(instances), batch_size):
        batch = instances[i : i + batch_size]
        images, edges, targets, edge_graph = (t.to(device) for t in collate(batch, pool))
        scores = model(images, edges, edge_graph, use_crf)
        loss = loss_fn(scores, targets, edges, edge_graph, len(batch))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
        correct += ((scores > 0).float() == targets).sum().item()
        num_edges += len(targets)
    return total_loss / len(instances), correct / num_edges


@torch.no_grad()
def validate(model, instances, pool, loss_fn, device, batch_size, solver, use_crf):
    """Loss and edge accuracy, plus mean ARI after solving each val graph with `solver`."""
    model.eval()
    total_loss, correct, num_edges, aris = 0.0, 0, 0, []
    for i in range(0, len(instances), batch_size):
        batch = instances[i : i + batch_size]
        images, edges, targets, edge_graph = collate(batch, pool)
        scores = model(images.to(device), edges.to(device), edge_graph.to(device), use_crf)
        loss = loss_fn(scores, targets.to(device), edges.to(device), edge_graph.to(device), len(batch))
        total_loss += loss.item() * len(batch)
        scores = scores.cpu()
        correct += ((scores > 0).float() == targets).sum().item()
        num_edges += len(targets)

        scores_np, edges_np, graph_np = scores.numpy(), edges.numpy(), edge_graph.numpy()
        offset = 0
        for gid, inst in enumerate(batch):
            mask = graph_np == gid
            local_edges = edges_np[:, mask] - offset
            n = len(inst.labels)
            pred, _, _ = solve(local_edges, scores_np[mask], n, solver)
            m = partition_metrics(inst.labels.numpy(), pred, local_edges, targets.numpy()[mask], scores_np[mask])
            aris.append(m["ari"])
            offset += n
    return total_loss / len(instances), correct / num_edges, float(np.mean(aris))


def train_one(cfg, seed, pools, out_dir):
    set_seed(seed)
    device = get_device(cfg["device"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dcfg, tcfg = cfg["data"], cfg["train"]

    val_instances = fixed_instances(
        pools["val"], dcfg["val"]["num_graphs"], dcfg["val"]["num_nodes"],
        dcfg["num_classes"], dcfg["val"]["seed"],
    )
    train_gen = torch.Generator().manual_seed(seed)

    model = EdgeScorer(cfg["model"]).to(device)
    param_groups = [{"params": [p for name, p in model.named_parameters() if not name.startswith("crf.")]}]
    warmup = 0
    if model.crf is not None:
        # The first epochs train the network alone (paper Sec. 4.3), then network and CRF jointly.
        warmup = tcfg["crf_warmup_epochs"]
        if warmup >= tcfg["epochs"]:
            raise ValueError("crf_warmup_epochs must be smaller than epochs")
        param_groups.append({"params": list(model.crf.parameters()), "lr": tcfg["crf_lr"], "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = None
    if tcfg["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])
    elif tcfg["scheduler"] != "none":
        raise ValueError(f"Unknown scheduler: {tcfg['scheduler']}")
    loss_fn = get_loss(cfg["loss"])
    print(f"[seed {seed}] device={device}  params={sum(p.numel() for p in model.parameters()):,}")

    # Higher ARI is better, lower loss is better. Track as "score" where higher is better.
    select_by = tcfg["select_by"]
    if select_by not in ("val_ari", "val_loss"):
        raise ValueError(f"Unknown select_by: {select_by}")
    history, best_score, best_epoch, train_time = [], -float("inf"), 0, 0.0
    for epoch in range(1, tcfg["epochs"] + 1):
        train_instances = sample_instances(
            pools["train"], dcfg["train"]["graphs_per_epoch"], dcfg["train"]["num_nodes"],
            dcfg["num_classes"], train_gen,
        )
        lr = optimizer.param_groups[0]["lr"]
        use_crf = model.crf is not None and epoch > warmup
        synchronize(device)
        t0 = time.perf_counter()
        train_loss, train_acc = train_epoch(
            model, train_instances, pools["train"], loss_fn, device, tcfg["batch_size"], optimizer, use_crf
        )
        synchronize(device)
        epoch_time = time.perf_counter() - t0
        train_time += epoch_time
        if scheduler is not None:
            scheduler.step()

        val_loss, val_acc, val_ari = validate(
            model, val_instances, pools["val"], loss_fn, device, tcfg["batch_size"], tcfg["val_solver"], use_crf
        )
        score = val_ari if select_by == "val_ari" else -val_loss
        is_best = epoch > warmup and score > best_score  # during warm-up the CRF is still untrained
        if is_best:
            best_score, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "config": cfg, "seed": seed, "epoch": epoch}, out_dir / "best.pt")

        history.append({
            "epoch": epoch, "lr": lr, "train_loss": train_loss, "train_edge_acc": train_acc,
            "val_loss": val_loss, "val_edge_acc": val_acc, "val_ari": val_ari, "epoch_time_s": epoch_time,
            **(model.crf.gammas() if model.crf is not None else {}),
        })
        print(
            f"[seed {seed}] epoch {epoch:3d}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} ari {val_ari:.4f}  {epoch_time:.1f}s"
            f"{'  *' if is_best else ''}",
            flush=True,
        )

    torch.save({"model": model.state_dict(), "config": cfg, "seed": seed, "epoch": tcfg["epochs"]}, out_dir / "last.pt")
    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    # The first epoch includes one-time GPU initialization, the median epoch time does not.
    summary = {"seed": seed, "train_time_s": train_time,
               "median_epoch_time_s": float(np.median([h["epoch_time_s"] for h in history])),
               "best_epoch": best_epoch, "select_by": select_by,
               "best_val_ari": history[best_epoch - 1]["val_ari"], "best_val_loss": history[best_epoch - 1]["val_loss"]}
    if model.crf is not None:
        summary["best_crf"] = {k: history[best_epoch - 1][k] for k in model.crf.gammas()}
    with open(out_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[seed {seed}] training time {train_time:.1f}s, best epoch {best_epoch} "
          f"(val ari {summary['best_val_ari']:.4f}), saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, help="train only this seed instead of all seeds in the config")
    parser.add_argument("--seeds", type=int, nargs="+", help="replaces the seeds in the config")
    parser.add_argument("--out-dir", help="replaces paths.out_dir in the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.out_dir:
        cfg["paths"]["out_dir"] = args.out_dir
    out_dir = Path(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.seeds or args.out_dir:
        with open(out_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    else:
        shutil.copy(args.config, out_dir / "config.yaml")

    pools = load_splits(cfg)
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    for seed in seeds:
        train_one(cfg, seed, pools, out_dir / f"seed_{seed}")


if __name__ == "__main__":
    main()
