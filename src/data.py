"""MNIST graph instances: complete graphs over sampled images, partitioned by digit class."""
from dataclasses import dataclass

import torch
from torchvision import datasets

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


@dataclass
class Instance:
    image_idx: torch.Tensor  # (n,) indices into the split's image tensor
    labels: torch.Tensor     # (n,) digit class per node = ground-truth partition


class MnistPool:
    """All images of one split, kept in memory as normalized tensors."""

    def __init__(self, images, labels):
        self.images = images  # (N, 1, 28, 28) float
        self.labels = labels  # (N,) long
        self.by_class = [torch.nonzero(labels == c).flatten() for c in range(10)]


def load_splits(cfg):
    """Returns train/val/test pools. Val is a fixed subset of the MNIST train set."""
    root = cfg["paths"]["data_dir"]
    train_set = datasets.MNIST(root, train=True, download=True)
    test_set = datasets.MNIST(root, train=False, download=True)

    def to_tensor(ds):
        x = ds.data.float().div(255).sub(MNIST_MEAN).div(MNIST_STD).unsqueeze(1)
        return x, ds.targets.long()

    x, y = to_tensor(train_set)
    g = torch.Generator().manual_seed(cfg["data"]["split_seed"])
    perm = torch.randperm(len(y), generator=g)
    n_val = cfg["data"]["val_size"]
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    x_test, y_test = to_tensor(test_set)
    return {
        "train": MnistPool(x[train_idx], y[train_idx]),
        "val": MnistPool(x[val_idx], y[val_idx]),
        "test": MnistPool(x_test, y_test),
    }


def sample_instance(pool, num_nodes, num_classes, generator):
    """Sample one graph: `num_nodes` images from `num_classes` random digits, each digit at least once."""
    k = min(num_classes, num_nodes)
    classes = torch.randperm(10, generator=generator)[:k]
    # One node per class guarantees exactly k clusters, the rest are assigned at random.
    extra = classes[torch.randint(k, (num_nodes - k,), generator=generator)]
    node_classes = torch.cat([classes, extra])

    image_idx = torch.empty(num_nodes, dtype=torch.long)
    for c in classes.tolist():
        slots = torch.nonzero(node_classes == c).flatten()
        candidates = pool.by_class[c]
        pick = torch.randperm(len(candidates), generator=generator)[: len(slots)]
        image_idx[slots] = candidates[pick]

    order = torch.randperm(num_nodes, generator=generator)  # avoid nodes sorted by class
    image_idx = image_idx[order]
    return Instance(image_idx=image_idx, labels=pool.labels[image_idx])


def sample_instances(pool, num_graphs, node_range, class_range, generator):
    out = []
    for _ in range(num_graphs):
        n = int(torch.randint(node_range[0], node_range[1] + 1, (1,), generator=generator))
        k = int(torch.randint(class_range[0], class_range[1] + 1, (1,), generator=generator))
        out.append(sample_instance(pool, n, k, generator))
    return out


def fixed_instances(pool, num_graphs, node_range, class_range, seed):
    """Deterministic instances, identical for every method given the same seed and config."""
    g = torch.Generator().manual_seed(seed)
    return sample_instances(pool, num_graphs, node_range, class_range, g)


def edge_index(num_nodes):
    """All edges (u, v) with u < v of the complete graph, shape (2, n(n-1)/2)."""
    return torch.triu_indices(num_nodes, num_nodes, offset=1)


def collate(instances, pool):
    """Batch several graphs into one tensor of images plus edges with node offsets.

    Returns images (sum n, 1, 28, 28), edges (2, E), targets (E,) with t_e = 1 for join,
    and edge_graph (E,) giving the graph id of each edge.
    """
    images, edges, targets, edge_graph = [], [], [], []
    offset = 0
    for gid, inst in enumerate(instances):
        n = len(inst.labels)
        e = edge_index(n)
        images.append(pool.images[inst.image_idx])
        edges.append(e + offset)
        targets.append((inst.labels[e[0]] == inst.labels[e[1]]).float())
        edge_graph.append(torch.full((e.shape[1],), gid, dtype=torch.long))
        offset += n
    return (
        torch.cat(images),
        torch.cat(edges, dim=1),
        torch.cat(targets),
        torch.cat(edge_graph),
    )
