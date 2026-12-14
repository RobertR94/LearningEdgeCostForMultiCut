"""Visualize one test instance: ground truth, predicted edge costs, and the solved multicut.

Usage (from repo root):
    python src/visualize.py --checkpoint runs/bce/seed_0/best.pt --nodes 20 --index 0 [--show]

Nodes are drawn as their digit. All graph panels share one layout where nodes are
grouped by their true digit, so a correct clustering shows one color per group.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from data import collate, fixed_instances, load_splits
from model import EdgeScorer
from solve import match_clusters, partition_metrics, solve

# Colors (reference palette). A digit always keeps its color; the digit text carries identity too.
SURFACE, INK, INK_2, MUTED, HAIRLINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
DIGIT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                "#008300", "#6250d6", "#e34948", "#8a5a2b", "#5b6b7a"]
DARK_TEXT_ON = {"#eda100"}  # yellow needs dark text
EXTRA_CLUSTER = "#d9d8d2"   # predicted clusters not matched to any true digit
JOIN, CUT, MID = "#2a78d6", "#e34948", "#e1e0d9"
COST_CMAP = LinearSegmentedColormap.from_list("cut_join", [CUT, MID, JOIN])
MAX_THUMBS = 12  # max number of misplaced-node images shown
LETTERS = "abcdefghijkl"


def describe_misplaced(i, gt, pred, mapping, cost_mat):
    """Short text: where node i ended up, and its mean cost to its own digit vs. its cluster."""
    own = (gt == gt[i]) & (np.arange(len(gt)) != i)
    mates = (pred == pred[i]) & (np.arange(len(gt)) != i)
    own_txt = f"c̄ own {gt[i]}s: {np.nanmean(cost_mat[i, own]):+.1f}" if own.any() else "only one of its digit"
    if mapping[pred[i]] is not None:
        where = f"put with {mapping[pred[i]]}s"
    elif not mates.any():
        where = "left alone"
    else:
        where = f"extra cluster ({mates.sum() + 1})"
    mates_txt = f"\nc̄ cluster: {np.nanmean(cost_mat[i, mates]):+.1f}" if mates.any() else ""
    return f"{where}\n{own_txt}{mates_txt}"


def group_layout(labels):
    """Place nodes in one ring per true digit, rings arranged on a big circle."""
    classes = np.unique(labels)
    pos = np.zeros((len(labels), 2))
    big_r = 1.0 if len(classes) > 1 else 0.0
    for gi, c in enumerate(classes):
        idx = np.flatnonzero(labels == c)
        angle = 2 * np.pi * gi / len(classes) + np.pi / 2
        center = big_r * np.array([np.cos(angle), np.sin(angle)])
        small_r = 0.08 * np.sqrt(len(idx)) if len(idx) > 1 else 0.0
        for k, i in enumerate(idx):
            a = 2 * np.pi * k / len(idx)
            pos[i] = center + small_r * np.array([np.cos(a), np.sin(a)])
    return pos


def draw_nodes(ax, pos, digits, fill_colors, edge_colors=None, size=1.0):
    n = len(digits)
    radius = 380 * size
    font = 9 * np.sqrt(size)
    ax.scatter(pos[:, 0], pos[:, 1], s=radius, c=fill_colors, zorder=3,
               edgecolors=edge_colors if edge_colors is not None else SURFACE, linewidths=1.5)
    for i in range(n):
        txt = INK if fill_colors[i] in DARK_TEXT_ON or fill_colors[i] == EXTRA_CLUSTER else "#ffffff"
        ax.text(pos[i, 0], pos[i, 1], str(digits[i]), ha="center", va="center",
                fontsize=font, fontweight="bold", color=txt, zorder=4)


def style_graph_axes(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.08)


def segments(pos, edges, mask):
    return np.stack([pos[edges[0, mask]], pos[edges[1, mask]]], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/bce/seed_0/best.pt")
    parser.add_argument("--nodes", type=int, default=20, help="must be one of the test sizes in the config")
    parser.add_argument("--index", type=int, default=0, help="which test instance of that size")
    parser.add_argument("--solver", default="gaec", choices=["gaec", "gaec_klj"])
    parser.add_argument("--out", help="output image path (default: <run>/vis/...)")
    parser.add_argument("--show", action="store_true", help="also open a window")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    model = EdgeScorer(cfg["model"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Same instances as evaluate.py.
    tcfg = cfg["data"]["test"]
    pool = load_splits(cfg)["test"]
    instances = fixed_instances(pool, tcfg["graphs_per_size"], [args.nodes, args.nodes],
                                cfg["data"]["num_classes"], tcfg["seed"] + args.nodes)
    inst = instances[args.index]
    images, edges, targets, _ = collate([inst], pool)
    with torch.no_grad():
        costs = model(images, edges).numpy()
    edges, targets = edges.numpy(), targets.numpy().astype(bool)
    gt = inst.labels.numpy()
    pred, energy, _ = solve(edges, costs, args.nodes, args.solver)
    m = partition_metrics(gt, pred, edges, targets, costs)

    pos = group_layout(gt)
    size = float(np.clip(20 / args.nodes, 0.25, 1.0)) ** 0.6
    lw = 1.2 * size
    true_fill = [DIGIT_COLORS[d] for d in gt]

    # Full symmetric cost matrix (diagonal = nan), used by panel C and the image strip.
    cost_mat = np.full((args.nodes, args.nodes), np.nan)
    cost_mat[edges[0], edges[1]] = costs
    cost_mat[edges[1], edges[0]] = costs

    mapping = match_clusters(gt, pred)
    misplaced = np.array([mapping[p] != d for p, d in zip(pred, gt)])
    shown = np.flatnonzero(misplaced)[:MAX_THUMBS]

    # 2x2 graph panels, plus a strip with the images of misplaced nodes if there are any.
    fig = plt.figure(figsize=(14, 13 + (3.2 if len(shown) else 0)), facecolor=SURFACE)
    gs = fig.add_gridspec(3 if len(shown) else 2, 2, height_ratios=[1, 1, 0.3] if len(shown) else [1, 1])
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)])
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)

    # A: ground truth. Join edges (t_e = 1) connect images of the same digit.
    ax = axes[0, 0]
    # Join edges take the color of their digit.
    ax.add_collection(LineCollection(
        segments(pos, edges, targets), colors=[DIGIT_COLORS[gt[u]] for u in edges[0, targets]],
        linewidths=lw, alpha=0.45, zorder=1))
    draw_nodes(ax, pos, gt, true_fill, size=size)
    style_graph_axes(ax, f"A  Ground truth: {len(np.unique(gt))} digits, join edges drawn")

    # B: predicted edge costs on all edges. Blue = join (c > 0), red = cut (c < 0).
    ax = axes[0, 1]
    lim = float(np.percentile(np.abs(costs), 95)) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    wrong = (costs > 0) != targets
    order = np.argsort(np.abs(costs))  # strongest edges on top
    correct = order[~wrong[order]]
    ax.add_collection(LineCollection(
        segments(pos, edges, correct), colors=COST_CMAP(norm(costs[correct])),
        linewidths=np.where(costs[correct] > 0, lw, 0.5 * lw), alpha=0.55, zorder=1))
    if wrong.any():
        # Wrong-sign edges usually have costs near 0 (pale), so draw them in dark ink.
        ax.add_collection(LineCollection(
            segments(pos, edges, wrong), colors=INK, linewidths=1.6 * lw,
            linestyles=(0, (3, 2)), zorder=2))
    draw_nodes(ax, pos, gt, ["#ffffff"] * len(gt), edge_colors=INK_2, size=size)
    for t in ax.texts:
        t.set_color(INK)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=COST_CMAP)
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.01)
    cb.set_label("edge cost c_e = s_e   (cut  <  0  <  join)", color=INK_2)
    cb.outline.set_visible(False)
    style_graph_axes(ax, f"B  Predicted edge costs: {wrong.sum()} of {len(costs)} edges wrong sign (dashed)")

    # C: cost matrix, nodes sorted by true digit. Diagonal blocks should be blue.
    ax = axes[1, 0]
    order_nodes = np.argsort(gt, kind="stable")
    mat = cost_mat[np.ix_(order_nodes, order_nodes)]
    ax.imshow(mat, cmap=COST_CMAP, norm=norm, interpolation="nearest")
    bounds = np.flatnonzero(np.diff(gt[order_nodes])) + 0.5
    for b in bounds:
        ax.axhline(b, color=INK_2, linewidth=0.8)
        ax.axvline(b, color=INK_2, linewidth=0.8)
    ticks = [(np.searchsorted(gt[order_nodes], d) + np.searchsorted(gt[order_nodes], d, side="right") - 1) / 2
             for d in np.unique(gt)]
    ax.set_xticks(ticks, [str(d) for d in np.unique(gt)])
    ax.set_yticks(ticks, [str(d) for d in np.unique(gt)])
    ax.tick_params(colors=INK_2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("C  Cost matrix, nodes sorted by true digit (blocks = true clusters)",
                 loc="left", fontsize=11, color=INK)

    # D: solved multicut. Predicted clusters take the color of their matched digit;
    # extra clusters (over-segmentation) are gray. Red ring = node not in its digit's cluster.
    ax = axes[1, 1]
    pred_fill = [DIGIT_COLORS[mapping[p]] if mapping[p] is not None else EXTRA_CLUSTER for p in pred]
    joined = pred[edges[0]] == pred[edges[1]]
    # Edges inside a predicted cluster take that cluster's color.
    ax.add_collection(LineCollection(
        segments(pos, edges, joined), colors=[pred_fill[u] for u in edges[0, joined]],
        linewidths=lw, alpha=0.45, zorder=1))
    ring = [CUT if bad else SURFACE for bad in misplaced]
    draw_nodes(ax, pos, gt, pred_fill, edge_colors=ring, size=size)
    if misplaced.any():
        ax.scatter(pos[misplaced, 0], pos[misplaced, 1], s=380 * size * 1.9, facecolors="none",
                   edgecolors=CUT, linewidths=2.0, zorder=2)
    # Letter next to each ringed node, matching the image strip below.
    # Place it outward from the center of the node's ring, where there is free space.
    offset = 0.13 * np.sqrt(size)
    for k, i in enumerate(shown):
        away = pos[i] - pos[gt == gt[i]].mean(axis=0)
        norm_away = np.linalg.norm(away)
        away = away / norm_away if norm_away > 1e-9 else np.array([0.7071, 0.7071])
        ax.text(*(pos[i] + offset * away), LETTERS[k], fontsize=11, fontweight="bold",
                color=CUT, ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none", alpha=0.9))
    n_extra = sum(v is None for v in mapping.values())
    style_graph_axes(
        ax, f"D  Multicut ({args.solver}): {m['num_clusters_pred']} clusters ({n_extra} extra, gray), "
            f"{misplaced.sum()} nodes misplaced (red ring)")

    # E: the actual images of misplaced nodes, with where they ended up and why.
    if len(shown):
        title_ax = fig.add_subplot(gs[2, :])
        title_ax.axis("off")
        title_ax.set_title("E  Images of misplaced nodes (c̄ = mean edge cost to those nodes)",
                           loc="left", fontsize=11, color=INK, pad=22)
        strip = gs[2, :].subgridspec(1, max(len(shown), 8), wspace=0.5)
        for k, i in enumerate(shown):
            ax = fig.add_subplot(strip[0, k])
            ax.imshow(pool.images[inst.image_idx[i], 0].numpy(), cmap="gray_r", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(CUT)
                s.set_linewidth(1.5)
            ax.set_title(f"{LETTERS[k]}   true {gt[i]}", fontsize=10, color=INK, fontweight="bold")
            ax.set_xlabel(describe_misplaced(i, gt, pred, mapping, cost_mat), fontsize=8, color=INK_2)

    fig.suptitle(
        f"Test instance: {args.nodes} nodes, #{args.index}    ARI {m['ari']:.3f}   VI {m['vi']:.3f}   "
        f"edge acc (costs) {m['edge_acc_scores']:.3f}   edge acc (partition) {m['edge_acc_partition']:.3f}",
        x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out = Path(args.out) if args.out else (
        Path(args.checkpoint).parent.parent / "vis" / f"nodes{args.nodes}_idx{args.index}_{args.solver}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
