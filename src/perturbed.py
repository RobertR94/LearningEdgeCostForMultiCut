"""Perturbed multicut (Berthet et al., "Learning with Differentiable Perturbed Optimizers", NeurIPS 2020).

The multicut problem is a linear program over partitions, the form the paper needs (Eq. 1):

    y*(s) = argmax_y <y, s>,   y_e = 1 if e is joined, 0 if it is cut,   s_e = multicut cost of e

(maximizing the cost of joined edges is the same as minimizing the cost of cut edges). y* is piecewise
constant in s, so its gradient is useless. The perturbed maximizer y*_eps(s) = E[y*(s + eps * Z)] is smooth.
It is estimated by solving the multicut for a few noise samples, with any solver as a black box.

Solvers here are heuristics (GAEC), so y* is only approximately the maximizer.
"""
import torch

from solve import solve_batch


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

    Returns two (num_samples, E) tensors: the perturbed scores and the solutions y (1 = joined).
    """
    z = sample_noise(noise, (num_samples, len(scores)), scores.device)
    perturbed = scores + epsilon * z
    joined = solve_batch(perturbed.double().cpu().numpy(), edges.cpu().numpy(), edge_graph.cpu().numpy(), solver)
    return perturbed, torch.from_numpy(joined).to(scores.device)
