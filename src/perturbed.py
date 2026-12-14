"""Perturbed multicut (Berthet et al., "Learning with Differentiable Perturbed Optimizers", NeurIPS 2020).

The multicut problem is a linear program over partitions, the form the paper needs (Eq. 1):

    y*(s) = argmax_y <y, s>,   y_e = 1 if e is joined, 0 if it is cut,   s_e = multicut cost of e

(maximizing the cost of joined edges is the same as minimizing the cost of cut edges). y* is piecewise
constant in s, so its gradient is useless. The perturbed maximizer y*_eps(s) = E[y*(s + eps * Z)] is smooth.
It is estimated by solving the multicut for a few noise samples, with any solver as a black box.

Solvers here are heuristics (GAEC), so y* is only approximately the maximizer.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from solve import solve

# nifty releases the GIL while solving, more threads than this did not help in a benchmark.
_POOL = ThreadPoolExecutor(max_workers=4)


def sample_noise(kind, shape, device):
    if kind == "gaussian":
        return torch.randn(shape, device=device)
    if kind == "logistic":
        # With logistic noise, eps = 1 and no cycle constraints, E[y*_e] = sigmoid(s_e).
        u = torch.rand(shape, device=device).clamp(1e-7, 1 - 1e-7)
        return torch.logit(u)
    raise ValueError(f"Unknown noise: {kind}")


@torch.no_grad()
def solve_perturbed(scores, edges, edge_graph, epsilon, num_samples, noise, solver):
    """Solve every graph of the batch for `num_samples` perturbations of the scores.

    Edges must be ordered by graph and node ids of one graph contiguous, as produced by data.collate.
    Returns two (num_samples, E) tensors: the perturbed scores and the solutions y (1 = joined).
    """
    z = sample_noise(noise, (num_samples, len(scores)), scores.device)
    perturbed = scores + epsilon * z
    costs, edges_np = perturbed.double().cpu().numpy(), edges.cpu().numpy()
    ends = np.cumsum(torch.bincount(edge_graph).cpu().numpy())
    joined = np.empty(costs.shape, dtype=np.float32)

    def run(job):
        sample, start, end = job
        local = edges_np[:, start:end] - edges_np[:, start:end].min()
        labels, _, _ = solve(local, costs[sample, start:end], int(local.max()) + 1, solver)
        joined[sample, start:end] = labels[local[0]] == labels[local[1]]

    jobs = [(m, s, e) for m in range(num_samples) for s, e in zip([0, *ends[:-1]], ends)]
    list(_POOL.map(run, jobs))
    return perturbed, torch.from_numpy(joined).to(scores.device)
