"""Multicut solver as a network layer with the blackbox gradient of Vlastelica et al.,
"Differentiation of Blackbox Combinatorial Solvers", ICLR 2020 (Algorithm 1).

Forward: solve the multicut. Backward: solve it once more with costs shifted against the incoming gradient,
and return the scaled difference of the two solutions. This is the exact gradient of a continuous piecewise
affine interpolation f_lambda of the (piecewise constant) loss, if the solver is exact and the loss is linear
in the solution. Larger lambda: informative gradient for more inputs, but less faithful interpolation.

The paper minimizes <w, y>. Here y_e = 1 for joined edges and the solver maximizes <s, y>, so w = -s.
"""
import torch

from solve import solve_batch


def _solve(scores, edges, edge_graph, solver):
    joined = solve_batch(scores.double().cpu().numpy()[None], edges.cpu().numpy(), edge_graph.cpu().numpy(), solver)
    return torch.from_numpy(joined[0]).to(scores)


class BlackboxMulticut(torch.autograd.Function):
    """BlackboxMulticut.apply(scores, edges, edge_graph, lam, solver) -> (E,) with 1 = joined, 0 = cut.

    Works with any loss on the output. lam: (E,) tensor, constant within each graph.
    """

    @staticmethod
    def forward(ctx, scores, edges, edge_graph, lam, solver):
        joined = _solve(scores, edges, edge_graph, solver)
        ctx.save_for_backward(scores, joined, edges, edge_graph, lam)
        ctx.solver = solver
        return joined

    @staticmethod
    def backward(ctx, grad_joined):
        scores, joined, edges, edge_graph, lam = ctx.saved_tensors
        # In terms of w = -s: w' = w + lam * dL/dy, and the returned gradient is dL/dw = -(y - y_lam) / lam.
        joined_lam = _solve(scores - lam * grad_joined, edges, edge_graph, ctx.solver)
        return (joined - joined_lam) / lam, None, None, None, None
