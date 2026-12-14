"""Edge scoring network built from the layer lists in config.yaml."""
import torch
from torch import nn

from crf import MeanFieldCRF


def build_layers(specs, input_shape):
    """Build nn.Sequential from config specs, inferring each layer's input size.

    input_shape excludes the batch dimension. Returns (module, output_shape).
    """
    layers = []
    x = torch.zeros(2, *input_shape)  # dummy batch to track shapes (2 for batchnorm)
    for spec in specs:
        spec = dict(spec)
        kind = spec.pop("type")
        if kind == "conv":
            layer = nn.Conv2d(x.shape[1], **spec)
        elif kind == "linear":
            layer = nn.Linear(x.shape[1], **spec)
        elif kind == "batchnorm":
            layer = nn.BatchNorm2d(x.shape[1]) if x.dim() == 4 else nn.BatchNorm1d(x.shape[1])
        elif kind == "maxpool":
            layer = nn.MaxPool2d(**spec)
        elif kind == "relu":
            layer = nn.ReLU()
        elif kind == "dropout":
            layer = nn.Dropout(**spec)
        elif kind == "flatten":
            layer = nn.Flatten()
        else:
            raise ValueError(f"Unknown layer type: {kind}")
        layers.append(layer)
        with torch.no_grad():
            layer.eval()
            x = layer(x)
    return nn.Sequential(*layers), tuple(x.shape[1:])


class EdgeScorer(nn.Module):
    """Encodes each image, then scores each edge from symmetric pair features.

    The score s_e is the logit of the join probability, used directly as multicut cost.
    With a "crf" section in the model config, the scores are the unary potentials of a CRF
    and forward() returns the log-odds after mean-field inference instead (see crf.py).
    """

    def __init__(self, model_cfg):
        super().__init__()
        self.encoder, emb_shape = build_layers(model_cfg["encoder"], (1, 28, 28))
        if len(emb_shape) != 1:
            raise ValueError(f"Encoder must end with a flat embedding, got shape {emb_shape}")
        self.edge_features = model_cfg["edge_features"]
        head_in = emb_shape[0] * len(self.edge_features)
        self.edge_head, out_shape = build_layers(model_cfg["edge_head"], (head_in,))
        if out_shape != (1,):
            raise ValueError(f"Edge head must output 1 value, got shape {out_shape}")
        # Created last and without random init, so the network starts from the same weights with or without CRF.
        self.crf = MeanFieldCRF(**model_cfg["crf"]) if model_cfg.get("crf") else None

    def pair_features(self, hu, hv):
        feats = []
        for name in self.edge_features:
            if name == "absdiff":
                feats.append((hu - hv).abs())
            elif name == "product":
                feats.append(hu * hv)
            else:
                raise ValueError(f"Unknown edge feature: {name}")
        return torch.cat(feats, dim=1)

    def unary(self, images, edges):
        """Edge scores of the network alone, without CRF."""
        h = self.encoder(images)
        return self.edge_head(self.pair_features(h[edges[0]], h[edges[1]])).squeeze(1)

    def forward(self, images, edges, edge_graph=None, use_crf=True):
        """Edge costs. edge_graph (E,) gives the graph id of each edge, None means a single graph."""
        scores = self.unary(images, edges)
        if self.crf is None or not use_crf:
            return scores
        return self.crf(scores, edges, edge_graph)
