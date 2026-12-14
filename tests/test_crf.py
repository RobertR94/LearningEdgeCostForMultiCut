"""Checks of the mean-field CRF. Usage (from repo root): python tests/test_crf.py"""
import itertools
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from crf import PATTERNS, MeanFieldCRF  # noqa: E402

GAMMA_BY_NUM_CUT = ["gamma_000", "gamma_max", "gamma_110", "gamma_111"]


def make_crf(gammas, **kwargs):
    crf = MeanFieldCRF(**kwargs).double()
    with torch.no_grad():
        for name, value in zip(PATTERNS, gammas):
            getattr(crf, name).fill_(value)
    return crf


def reference_mean_field(scores, edges, crf):
    """Eq. 8 written out with loops over triangles and labelings. Label 1 = cut."""
    gamma = crf.gammas()
    index = {tuple(e): i for i, e in enumerate(edges.T.tolist())}
    nodes = sorted({v for e in index for v in e})
    triangles = [
        [index[e] for e in itertools.combinations(t, 2)]
        for t in itertools.combinations(nodes, 3)
        if all(e in index for e in itertools.combinations(t, 2))
    ]
    s = scores.tolist()
    q_cut = [1 / (1 + math.exp(x)) for x in s]
    for _ in range(crf.iterations):
        new = []
        for i in range(len(s)):
            energy = [0.0, s[i]]  # unary energy of x_i = 0 (join) and x_i = 1 (cut)
            own = [t for t in triangles if i in t]
            weight = 1 / max(len(own), 1) if crf.normalize else 1.0
            for t in own:
                j, k = (e for e in t if e != i)
                for xi, xj, xk in itertools.product((0, 1), repeat=3):
                    prob = (q_cut[j] if xj else 1 - q_cut[j]) * (q_cut[k] if xk else 1 - q_cut[k])
                    energy[xi] += weight * prob * gamma[GAMMA_BY_NUM_CUT[xi + xj + xk]]
            new.append(math.exp(-energy[1]) / (math.exp(-energy[0]) + math.exp(-energy[1])))
        q_cut = new
    return torch.tensor([math.log((1 - q) / q) for q in q_cut], dtype=torch.double)


def random_graph(n, keep, gen):
    edges = torch.triu_indices(n, n, offset=1)
    mask = torch.rand(edges.shape[1], generator=gen) < keep
    mask[: n - 1] = True  # node 0 is connected to all others, so no node is isolated
    edges = edges[:, mask]
    return edges, 2 * torch.randn(edges.shape[1], generator=gen, dtype=torch.double)


def test_matches_reference():
    """Batched result equals the literal Eq. 8, for graphs of different size and with missing edges."""
    gen = torch.Generator().manual_seed(0)
    for normalize in (False, True):
        crf = make_crf([0.1, -0.2, 0.3, 0.9], iterations=3, normalize=normalize)
        graphs = [random_graph(n, keep, gen) for n, keep in [(7, 1.0), (3, 1.0), (6, 0.6), (2, 1.0)]]
        edges, scores, edge_graph, expected, offset = [], [], [], [], 0
        for gid, (e, s) in enumerate(graphs):
            edges.append(e + offset)
            scores.append(s)
            edge_graph.append(torch.full((e.shape[1],), gid))
            expected.append(reference_mean_field(s, e, crf))
            offset += int(e.max()) + 1
        out = crf(torch.cat(scores), torch.cat(edges, dim=1), torch.cat(edge_graph))
        torch.testing.assert_close(out, torch.cat(expected), check_dtype=False)
        single = crf(graphs[0][1], graphs[0][0])  # edge_graph=None: a single graph
        torch.testing.assert_close(single, expected[0])


def test_gradients():
    """Gradients reach the scores and all four gammas, and agree with finite differences."""
    edges, scores = random_graph(5, 1.0, torch.Generator().manual_seed(1))
    crf = make_crf([0.1, -0.2, 0.3, 0.9])

    def fn(s, *gammas):
        params = dict(zip(PATTERNS, gammas))
        return torch.func.functional_call(crf, params, (s, edges))

    inputs = [scores] + [getattr(crf, p).detach().clone() for p in PATTERNS]
    assert torch.autograd.gradcheck(fn, [x.requires_grad_() for x in inputs])


def test_invariances():
    edges, scores = random_graph(6, 1.0, torch.Generator().manual_seed(2))
    torch.testing.assert_close(make_crf([0, 0, 0, 0])(scores, edges), scores)
    a = make_crf([0.1, -0.2, 0.3, 0.9])(scores, edges)
    b = make_crf([5.1, 4.8, 5.3, 5.9])(scores, edges)  # common offset
    torch.testing.assert_close(a, b)


def test_repairs_inconsistent_triangle():
    """Paper Fig. 2(a): join probabilities 0.94, 0.85, 0.47. The weak edge should be pulled towards a join."""
    edges = torch.triu_indices(3, 3, offset=1)
    scores = torch.logit(torch.tensor([0.94, 0.85, 0.47], dtype=torch.double))
    out = make_crf([0, 0, 0, 1.0])(scores, edges)
    assert scores[2] < 0 < out[2]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
