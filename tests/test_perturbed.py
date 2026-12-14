"""Checks of the perturbed multicut loss. Usage (from repo root): python tests/test_perturbed.py"""
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from losses import bce_loss, fenchel_young_loss  # noqa: E402
from perturbed import solve_perturbed  # noqa: E402


def batch_of_graphs(sizes):
    edges, graph, offset = [], [], 0
    for gid, n in enumerate(sizes):
        e = torch.triu_indices(n, n, offset=1)
        edges.append(e + offset)
        graph.append(torch.full((e.shape[1],), gid))
        offset += n
    return torch.cat(edges, dim=1), torch.cat(graph)


def all_partitions(n):
    """Every partition of n nodes as a vector of joined edges."""
    u, v = torch.triu_indices(n, n, offset=1)
    labels = torch.tensor(list(itertools.product(range(n), repeat=n)))
    return torch.unique((labels[:, u] == labels[:, v]).float(), dim=0)


def test_solution_matches_enumeration():
    """Without noise, the batched solver returns the best partition of each graph (easy instances)."""
    torch.manual_seed(0)
    sizes = [4, 2, 5, 3]
    edges, graph = batch_of_graphs(sizes)
    truth = torch.cat([all_partitions(n)[-2 if n > 2 else -1] for n in sizes])
    scores = 6 * (truth - 0.5) + 0.5 * torch.randn(len(truth))
    _, y = solve_perturbed(scores, edges, graph, 0.0, 1, "gaussian", "gaec_klj")
    for gid, n in enumerate(sizes):
        candidates = all_partitions(n)
        best = candidates[(candidates @ scores[graph == gid]).argmax()]
        assert torch.equal(y[0, graph == gid], best)


def test_solutions_are_partitions():
    """Every perturbed solution satisfies all cycle inequalities, even for pure noise."""
    torch.manual_seed(1)
    n = 8
    edges, graph = batch_of_graphs([n])
    _, y = solve_perturbed(torch.zeros(edges.shape[1]), edges, graph, 1.0, 50, "gaussian", "gaec")
    for sample in y:
        join = torch.eye(n)
        join[edges[0], edges[1]] = join[edges[1], edges[0]] = sample
        assert torch.equal((join @ join > 0).float(), join)  # "joined" is transitive
    assert 0 < y.mean() < 1


def test_equals_bce_gradient_without_constraints():
    """Two-node graphs have no cycles. With logistic noise, the gradient must then be the BCE gradient."""
    torch.manual_seed(2)
    edges, graph = batch_of_graphs([2] * 5)
    targets = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0])
    grads = []
    for loss in (bce_loss, fenchel_young_loss):
        scores = torch.tensor([-2.0, -0.5, 0.0, 1.0, 3.0], requires_grad=True)
        options = {} if loss is bce_loss else {"num_samples": 20000, "noise": "logistic", "epsilon": 1.0}
        loss(scores, targets, edges, graph, 5, reduction="sum", **options).backward()
        grads.append(scores.grad * 5)
    torch.testing.assert_close(grads[0], grads[1], atol=0.015, rtol=0)


def test_gradient_matches_loss_value():
    """The gradient is the derivative of the expected loss value (finite differences, same noise)."""
    edges, graph = batch_of_graphs([4])
    targets = all_partitions(4)[5]
    base = torch.tensor([0.5, -0.3, 0.8, 0.1, -0.6, 0.4])

    def loss(scores):
        torch.manual_seed(3)
        return fenchel_young_loss(scores, targets, edges, graph, 1, reduction="sum", num_samples=20000,
                                  solver="gaec_klj")

    scores = base.clone().requires_grad_()
    loss(scores).backward()
    h = 0.05
    numeric = torch.stack([(loss(base + h * d) - loss(base - h * d)) / (2 * h) for d in torch.eye(6)])
    torch.testing.assert_close(scores.grad, numeric, atol=0.03, rtol=0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
