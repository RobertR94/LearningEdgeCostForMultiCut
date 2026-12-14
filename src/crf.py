"""Multicut as a Conditional Random Field with mean-field inference (Song et al., ICCV 2019, Sec. 3.3).

Each edge e has a binary variable x_e, with x_e = 1 if e is cut and 0 if it is joined (as in the paper).
The energy (Eq. 5) is a unary term per edge plus one pattern-based potential (Eq. 6) per triangle:

    E(x) = sum_e s_e * x_e + sum_triangles psi(x_uv, x_uw, x_vw)

    psi = gamma_000  all three edges joined           (valid)
          gamma_110  exactly two edges cut            (valid)
          gamma_111  all three edges cut              (valid)
          gamma_max  exactly one edge cut             (invalid: violates the cycle inequality)

The unary cost s_e is the edge score of the network, i.e. the multicut cost (positive favours a join).
Adding a constant to all four gammas does not change the distribution, only differences matter.
"""
import torch
from torch import nn

PATTERNS = ("gamma_000", "gamma_110", "gamma_111", "gamma_max")


class MeanFieldCRF(nn.Module):
    """Unrolled mean-field iterations (Eq. 8), differentiable in the scores and the four gammas.

    iterations: number of mean-field updates (3 in the paper).
    init_gamma_max: initial cost of an invalid triangle, the valid patterns start at 0.
    normalize: False sums the messages over all triangles containing an edge (Eq. 8). True averages
        them, so that the strength of the CRF does not depend on the number of nodes.
    """

    def __init__(self, iterations=3, init_gamma_max=0.01, normalize=False):
        super().__init__()
        self.iterations = iterations
        self.normalize = normalize
        self.gamma_000 = nn.Parameter(torch.tensor(0.0))
        self.gamma_110 = nn.Parameter(torch.tensor(0.0))
        self.gamma_111 = nn.Parameter(torch.tensor(0.0))
        self.gamma_max = nn.Parameter(torch.tensor(float(init_gamma_max)))

    def forward(self, scores, edges, edge_graph=None):
        """Refine edge scores. Returns the log-odds log(Q_e(join) / Q_e(cut)) after the last update.

        edges: (2, E) node ids, edge_graph: (E,) graph id of each edge (None = a single graph).
        Node ids of one graph must be contiguous, as produced by data.collate.
        """
        gid, u, v, num_graphs, n = self._local_index(edges, edge_graph)

        def to_dense(values):
            """Symmetric (G, n, n) matrix of one value per edge."""
            m = values.new_zeros(num_graphs, n, n).index_put((gid, u, v), values)
            return m + m.transpose(1, 2)

        # Entries of missing edges (and padding) stay 0 in both matrices,
        # so only triangles whose three edges all exist contribute to the products.
        num_triangles = None
        if self.normalize:
            adj = to_dense(torch.ones_like(scores))
            num_triangles = torch.bmm(adj, adj)[gid, u, v].clamp(min=1)

        logits = scores  # initialization: Q = softmax of the negative unary energy
        for _ in range(self.iterations):
            join, cut = to_dense(torch.sigmoid(logits)), to_dense(torch.sigmoid(-logits))
            # For edge uv, sum over all w of the probability that the edges uw and vw are ...
            both_join = torch.bmm(join, join)[gid, u, v]
            both_cut = torch.bmm(cut, cut)[gid, u, v]
            mixed = torch.bmm(join, cut)
            one_cut = mixed[gid, u, v] + mixed[gid, v, u]
            # Expected triangle cost if uv is joined / cut. The pattern depends on the number of cut edges.
            cost_join = self.gamma_000 * both_join + self.gamma_max * one_cut + self.gamma_110 * both_cut
            cost_cut = self.gamma_max * both_join + self.gamma_110 * one_cut + self.gamma_111 * both_cut
            message = cost_cut - cost_join
            if num_triangles is not None:
                message = message / num_triangles
            logits = scores + message
        return logits

    @staticmethod
    def _local_index(edges, edge_graph):
        """Per edge: graph id and node ids starting at 0 within its graph. Also the batch dimensions."""
        if edge_graph is None:
            edge_graph = torch.zeros(edges.shape[1], dtype=torch.long, device=edges.device)
        num_graphs = int(edge_graph.max()) + 1
        first = torch.full((num_graphs,), int(edges.max()) + 1, dtype=torch.long, device=edges.device)
        first = first.scatter_reduce(0, edge_graph, edges.min(dim=0).values, reduce="amin")
        u, v = edges - first[edge_graph]
        return edge_graph, u, v, num_graphs, int(torch.maximum(u, v).max()) + 1

    def gammas(self):
        return {name: float(getattr(self, name).detach()) for name in PATTERNS}

