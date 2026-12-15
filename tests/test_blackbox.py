"""Checks of the blackbox multicut layer. Usage (from repo root): python tests/test_blackbox.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import blackbox  # noqa: E402
from losses import blackbox_loss  # noqa: E402
from test_perturbed import all_partitions, batch_of_graphs  # noqa: E402


def exact_solve_batch(costs, edges, edge_graph, solver):
    """Optimal solution of one 4-node graph by enumeration. GAEC and KLj miss it in 1-2% of random cases."""
    candidates = all_partitions(4).double()
    return candidates[(torch.from_numpy(costs) @ candidates.T).argmax(dim=1)].numpy()


def interpolation(s, truth, lam, candidates):
    """f_lambda of Eq. 4 for the summed Hamming loss, by enumerating all partitions. w = -s."""
    cost = -(candidates @ s)
    loss = (candidates != truth).double().sum(dim=1)
    y, y_lam = cost.argmin(), (cost + lam * loss).argmin()  # Eq. 1 and Eq. 3
    return loss[y_lam] - (cost[y] - cost[y_lam]) / lam, loss[y]


def test_matches_definition():
    """Loss value and gradient equal f(y(w)) and the numerical gradient of f_lambda (Eq. 4).

    The theory assumes an exact solver, so the heuristic is replaced here.
    """
    heuristic, blackbox.solve_batch = blackbox.solve_batch, exact_solve_batch
    try:
        check_definition()
    finally:
        blackbox.solve_batch = heuristic


def check_definition():
    gen = torch.Generator().manual_seed(0)
    edges, graph = batch_of_graphs([4])
    candidates = all_partitions(4).double()
    nonzero = 0
    for trial in range(60):
        truth = candidates[torch.randint(len(candidates), (1,), generator=gen)][0]
        s = torch.randn(6, generator=gen, dtype=torch.double)
        lam = [0.3, 1.0, 5.0][trial % 3]
        scores = s.clone().requires_grad_()
        loss = blackbox_loss(scores, truth, edges, graph, 1, reduction="sum", lam=lam)
        loss.backward()
        h = 1e-6
        numeric = torch.stack([(interpolation(s + h * d, truth, lam, candidates)[0]
                                - interpolation(s - h * d, truth, lam, candidates)[0]) / (2 * h)
                               for d in torch.eye(6, dtype=torch.double)])
        assert loss.item() == interpolation(s, truth, lam, candidates)[1].item()
        torch.testing.assert_close(scores.grad, numeric, atol=1e-6, rtol=1e-6)
        nonzero += bool(scores.grad.any())
    assert 10 < nonzero < 60  # both cases occur


def test_reduction_only_rescales():
    """With "mean", each graph of a batch gets the gradient of "sum" divided by its number of edges."""
    torch.manual_seed(1)
    edges, graph = batch_of_graphs([6, 9, 4])
    targets = torch.zeros(edges.shape[1])  # truth: every node is its own cluster
    grads = {}
    for reduction in ("sum", "mean"):
        torch.manual_seed(2)
        scores = torch.randn(edges.shape[1], requires_grad=True)
        blackbox_loss(scores, targets, edges, graph, 3, reduction=reduction, lam=2.0).backward()
        grads[reduction] = scores.grad
    assert grads["sum"].any()
    torch.testing.assert_close(grads["mean"], grads["sum"] / torch.bincount(graph)[graph])


def test_large_lambda_is_solution_minus_truth():
    """For lambda -> infinity the shifted problem returns the truth: the perturbed loss without noise."""
    torch.manual_seed(3)
    edges, graph = batch_of_graphs([7])
    labels = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    truth = (labels[edges[0]] == labels[edges[1]]).float()
    scores = torch.randn(21, requires_grad=True)
    lam = 1e4
    loss = blackbox_loss(scores, truth, edges, graph, 1, reduction="sum", lam=lam)
    loss.backward()
    diff = scores.grad * lam
    assert loss > 0
    assert diff.abs().sum().round() == loss.round()  # nonzero exactly on the wrong edges
    assert ((diff > 0.5) <= (truth == 0)).all() and ((diff < -0.5) <= (truth == 1)).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
