"""Training objectives for edge costs. Alternative losses can be added to LOSSES."""
import torch
import torch.nn.functional as F


def bce_loss(scores, targets, edge_graph, num_graphs, reduction="mean", pos_weight=None):
    """Edgewise binary cross-entropy on join probabilities p_e = sigmoid(s_e).

    Per graph, edge losses are summed ("sum", as in the task PDF) or averaged ("mean",
    so large graphs do not dominate). The result is averaged over the graphs in the batch.
    """
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=scores.device)
    per_edge = F.binary_cross_entropy_with_logits(scores, targets, pos_weight=pw, reduction="none")
    per_graph = torch.zeros(num_graphs, device=scores.device).index_add_(0, edge_graph, per_edge)
    if reduction == "mean":
        counts = torch.bincount(edge_graph, minlength=num_graphs).clamp(min=1)
        per_graph = per_graph / counts
    elif reduction != "sum":
        raise ValueError(f"Unknown reduction: {reduction}")
    return per_graph.mean()


LOSSES = {"bce": bce_loss}


def get_loss(loss_cfg):
    cfg = dict(loss_cfg)
    fn = LOSSES[cfg.pop("name")]
    return lambda scores, targets, edge_graph, num_graphs: fn(
        scores, targets, edge_graph, num_graphs, **cfg
    )
