"""Multicut solving with nifty and partition quality metrics (shared by training and evaluation)."""
import time
from concurrent.futures import ThreadPoolExecutor

import nifty
import nifty.graph.opt.multicut as nmc
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, rand_score

# nifty releases the GIL while solving, more threads than this did not help in a benchmark.
_POOL = ThreadPoolExecutor(max_workers=4)


def solve(edges, costs, num_nodes, solver):
    """Multicut with nifty. Positive cost favours a join, negative a cut (as in the task PDF).

    edges: (2, E) int array, costs: (E,) array. Returns node labels, energy, solve time.
    """
    graph = nifty.graph.undirectedGraph(num_nodes)
    graph.insertEdges(edges.T.astype("uint64"))
    objective = nmc.multicutObjective(graph, costs.astype("float64"))
    if solver == "gaec":
        factory = objective.greedyAdditiveFactory()
    elif solver == "gaec_klj":
        factory = objective.kernighanLinFactory(warmStartGreedy=True)
    else:
        raise ValueError(f"Unknown solver: {solver}")
    t0 = time.perf_counter()
    node_labels = factory.create(objective).optimize()
    solve_time = time.perf_counter() - t0
    return node_labels, objective.evalNodeLabels(node_labels), solve_time


def solve_batch(costs, edges, edge_graph, solver):
    """Solve all graphs of a batch, for one or several cost vectors. Used inside training losses.

    costs: (K, E), edges: (2, E), edge_graph: (E,) graph id per edge, all numpy arrays.
    Edges must be ordered by graph and node ids of one graph contiguous, as produced by data.collate.
    Returns a (K, E) float32 array with 1 for joined and 0 for cut edges.
    """
    ends = np.cumsum(np.bincount(edge_graph))
    joined = np.empty(costs.shape, dtype=np.float32)

    def run(job):
        k, start, end = job
        local = edges[:, start:end] - edges[:, start:end].min()
        labels, _, _ = solve(local, costs[k, start:end], int(local.max()) + 1, solver)
        joined[k, start:end] = labels[local[0]] == labels[local[1]]

    list(_POOL.map(run, [(k, s, e) for k in range(len(costs)) for s, e in zip([0, *ends[:-1]], ends)]))
    return joined


def variation_of_information(a, b):
    """VI = H(A|B) + H(B|A) in bits. 0 means identical partitions."""
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1), joint.sum(0)
    nz = joint > 0
    h_ab = -(joint[nz] * np.log2(joint[nz])).sum()
    h_a = -(pa[pa > 0] * np.log2(pa[pa > 0])).sum()
    h_b = -(pb[pb > 0] * np.log2(pb[pb > 0])).sum()
    return 2 * h_ab - h_a - h_b


def partition_metrics(gt, pred, edges, targets, costs):
    """Compare predicted node labels with ground truth. targets: t_e = 1 for join edges."""
    targets = targets.astype(bool)
    pred_join = pred[edges[0]] == pred[edges[1]]
    return {
        "num_classes_true": len(np.unique(gt)),
        "num_clusters_pred": len(np.unique(pred)),
        "rand_index": rand_score(gt, pred),
        "ari": adjusted_rand_score(gt, pred),
        "vi": variation_of_information(gt, pred),
        "edge_acc_partition": (pred_join == targets).mean(),
        "edge_acc_scores": ((costs > 0) == targets).mean(),
    }


def invalid_cycle_ratio(edges, costs, num_nodes):
    """Share of triangles with exactly one cut edge if each edge is decided by the sign of its cost.

    These violate the cycle inequalities (paper Table 2). 0 means the signs already form a multicut.
    """
    cut = np.zeros((num_nodes, num_nodes))
    cut[edges[0], edges[1]] = costs <= 0
    cut += cut.T
    join = np.zeros((num_nodes, num_nodes))
    join[edges[0], edges[1]] = costs > 0
    join += join.T
    num_invalid = (cut * (join @ join)).sum() / 2  # each cut edge with both other edges joined
    adj = cut + join
    num_triangles = (adj * (adj @ adj)).sum() / 6
    return num_invalid / max(num_triangles, 1)


def match_clusters(gt, pred):
    """Map each predicted cluster to a true class (Hungarian matching on overlap).

    Unmatched predicted clusters (extra clusters from over-segmentation) map to None.
    """
    clusters, pred_idx = np.unique(pred, return_inverse=True)
    classes, gt_idx = np.unique(gt, return_inverse=True)
    overlap = np.zeros((len(clusters), len(classes)), dtype=np.int64)
    np.add.at(overlap, (pred_idx, gt_idx), 1)
    rows, cols = linear_sum_assignment(-overlap)
    mapping = {p: None for p in clusters}
    for r, c in zip(rows, cols):
        if overlap[r, c] > 0:
            mapping[clusters[r]] = classes[c]
    return mapping
