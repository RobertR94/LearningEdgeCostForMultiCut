"""Training objectives for edge costs. Alternative losses can be added to LOSSES.

Every loss is called with (scores, targets, edges, edge_graph, num_graphs) plus its config options.
"""
import torch
import torch.nn.functional as F

from perturbed import solve_perturbed


def reduce_per_graph(per_edge, edge_graph, num_graphs, reduction):
    """Per graph, edge losses are summed ("sum", as in the task PDF) or averaged ("mean",
    so large graphs do not dominate). The result is averaged over the graphs in the batch.
    """
    per_graph = torch.zeros(num_graphs, device=per_edge.device).index_add_(0, edge_graph, per_edge)
    if reduction == "mean":
        counts = torch.bincount(edge_graph, minlength=num_graphs).clamp(min=1)
        per_graph = per_graph / counts
    elif reduction != "sum":
        raise ValueError(f"Unknown reduction: {reduction}")
    return per_graph.mean()


def bce_loss(scores, targets, edges, edge_graph, num_graphs, reduction="mean", pos_weight=None):
    """Edgewise binary cross-entropy on join probabilities p_e = sigmoid(s_e)."""
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=scores.device)
    per_edge = F.binary_cross_entropy_with_logits(scores, targets, pos_weight=pw, reduction="none")
    return reduce_per_graph(per_edge, edge_graph, num_graphs, reduction)


def fenchel_young_loss(scores, targets, edges, edge_graph, num_graphs, reduction="mean",
                       epsilon=1.0, num_samples=1, noise="gaussian", solver="gaec"):
    """Fenchel-Young loss of the perturbed multicut (Berthet et al. 2020, Def. 4.1 and Eq. 6).

    The gradient with respect to the scores is (mean perturbed solution) - (true partition),
    so it is nonzero only on edges where some perturbed multicut disagrees with the truth.
    BCE has the same gradient with sigmoid(s_e) instead of the perturbed solution.

    The value is <y_m, s + eps Z_m> - <y_true, s + eps Z_m>, averaged over the samples m: how much better
    the perturbed solution is than the true partition. Its expectation is the Fenchel-Young loss up to
    a constant that does not depend on the scores. A heuristic solver can make it slightly negative.
    """
    perturbed, joined = solve_perturbed(scores.detach(), edges, edge_graph, epsilon, num_samples, noise, solver)
    grad = joined.mean(dim=0) - targets
    value = ((joined - targets) * perturbed).mean(dim=0)
    per_edge = value + grad * (scores - scores.detach())  # forward: value, backward: grad
    return reduce_per_graph(per_edge, edge_graph, num_graphs, reduction)


LOSSES = {"bce": bce_loss, "fenchel_young": fenchel_young_loss}


def get_loss(loss_cfg):
    cfg = dict(loss_cfg)
    fn = LOSSES[cfg.pop("name")]
    return lambda scores, targets, edges, edge_graph, num_graphs: fn(
        scores, targets, edges, edge_graph, num_graphs, **cfg
    )
