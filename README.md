# LearningEdgeCostForMultiCut

Learning edge costs for multicut problems on MNIST: cluster images by digit, without knowing the number of digits.
Three learning approaches are compared. They use the same network, data, number of epochs and evaluation solvers.

| | BCE (baseline) | CRF | Perturbed multicut |
|---|---|---|---|
| paper | [Song et al. 2019](https://arxiv.org/abs/1812.09737) | [Song et al. 2019](https://arxiv.org/abs/1812.09737) | [Berthet et al. 2020](https://arxiv.org/abs/2002.08676) |
| config | `config.yaml` | `config_crf.yaml` | `config_perturbed.yaml` |
| code | `src/losses.py` | `src/crf.py` | `src/perturbed.py`, `src/losses.py` |
| training | each edge independently | same loss, but on the edge marginals after 3 mean-field steps of a CRF | Fenchel-Young loss: solve the multicut with noisy costs, gradient = average solution − true partition |
| cycle constraints in training | none | soft, as learned costs of edge patterns on triangles | hard, enforced by the solver (GAEC) |
| multicut costs at test time | edge scores | log-odds after mean-field inference | edge scores |

With logistic noise and without cycle constraints, the gradient of the perturbed approach equals the BCE gradient.

## Usage

```bash
mamba env create -f environment-cuda.yaml   # or environment.yaml without an NVIDIA GPU
mamba activate multicut

python src/train.py --config config.yaml           --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir runs/bce_10seeds
python src/train.py --config config_crf.yaml       --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir runs/crf_10seeds
python src/train.py --config config_perturbed.yaml --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir runs/perturbed_10seeds
python src/evaluate.py --run-dir runs/bce_10seeds  # same for the other two runs

python src/compare.py                                      # BCE and CRF, writes runs/comparison
python src/compare.py --perturbed runs/perturbed_10seeds   # all three, writes runs/comparison_perturbed

python tests/test_crf.py         # checks the CRF against a literal implementation of Eq. 8
python tests/test_perturbed.py   # checks solutions and gradients of the perturbed multicut
```

Results are stored by folder name. Use a new `--out-dir` for new experiments, existing files are replaced.

## Results

Mean over 10 seeds per method, on an RTX 5060 Ti. Differences are paired by seed, ± is the 95% confidence
interval over the seeds. Bold differences exclude zero. The intervals are not corrected for the number of comparisons.
For the CRF and the perturbed multicut, settings were chosen by validation ARI among 6 variants each, on separate
seeds. The baseline was not tuned.

### Small graphs

400 held-out test graphs with 20 to 150 nodes (training: 20 to 100 nodes), solved with GAEC + KLj.

| | BCE | CRF | Perturbed | CRF − BCE | Perturbed − BCE |
|---|---|---|---|---|---|
| ARI | 0.9839 | 0.9842 | 0.9830 | +0.0003 ± 0.0016 | −0.0009 ± 0.0017 |
| variation of information (bits) | 0.0623 | 0.0598 | 0.0626 | −0.0024 ± 0.0054 | +0.0003 ± 0.0058 |
| error in the number of clusters | 0.44 | 0.27 | 0.22 | **−0.17 ± 0.09** | **−0.22 ± 0.07** |
| edge accuracy before solving | 99.47% | 99.55% | 99.05% | **+0.09 ± 0.03 points** | **−0.42 ± 0.09 points** |
| invalid triangles before solving | 0.15% | 0.04% | 0.57% | **−0.10 ± 0.03 points** | **+0.43 ± 0.06 points** |

ARI by graph size:

| nodes | BCE | CRF | Perturbed |
|---|---|---|---|
| 20 | 0.9830 | 0.9818 | 0.9777 |
| 60 | 0.9863 | 0.9869 | 0.9868 |
| 100 | 0.9820 | 0.9823 | 0.9817 |
| 150 | 0.9842 | 0.9859 | 0.9858 |

The network of the CRF run without mean-field inference reaches ARI 0.9823, not better than BCE.

### Full test set as one graph

All 10,000 test images in one graph (50 million edges). All seeds see the same graph, so the intervals cover
the variation between trained models, not between test sets.

| solver | | BCE | CRF | Perturbed | CRF − BCE | Perturbed − BCE |
|---|---|---|---|---|---|---|
| GAEC | ARI | 0.9800 | 0.9800 | 0.9734 | 0.0000 ± 0.0016 | **−0.0067 ± 0.0039** |
| GAEC + KLj | ARI | 0.9823 | 0.9803 | 0.9816 | **−0.0020 ± 0.0016** | −0.0007 ± 0.0019 |
| GAEC + KLj | variation of information (bits) | 0.167 | 0.176 | 0.170 | +0.009 ± 0.012 | +0.003 ± 0.015 |
| GAEC + KLj | clusters found (10 is correct) | 21.2 | 10.7 | 12.7 | **−10.5 ± 2.3** | **−8.5 ± 2.9** |
| GAEC + KLj | images outside their digit's cluster | 0.99% | 0.92% | 0.89% | −0.07 ± 0.08 points | −0.10 ± 0.10 points |

```bash
python src/scale_eval.py --checkpoint runs/crf_10seeds/seed_0/best.pt --sizes 10000 --out-dir runs/crf_10seeds/scale_full/seed_0
# after all seeds of all runs (CRF one at a time, mean-field inference needs about 7 GB of GPU memory):
python src/compare_full_graph.py --perturbed runs/perturbed_10seeds
```

### Training and inference time

| | BCE | CRF | Perturbed |
|---|---|---|---|
| training per seed (20 epochs, without validation) | 36.6 s | 40.6 s | 100.4 s |
| training per epoch | 1.8 s | 2.0 s | 5.0 s |
| network (+ CRF), 20 / 60 / 100 / 150 nodes | 0.30 / 0.31 / 0.36 / 0.50 ms | 0.82 / 0.85 / 0.89 / 1.04 ms | 0.30 / 0.31 / 0.36 / 0.51 ms |
| GAEC + KLj, 20 / 60 / 100 / 150 nodes | 0.04 / 0.25 / 0.66 / 1.42 ms | 0.04 / 0.24 / 0.65 / 1.38 ms | 0.04 / 0.24 / 0.66 / 1.42 ms |
| network (+ CRF), 10,000 nodes | 1.2 s | 2.7 s | 1.2 s |
| GAEC + KLj, 10,000 nodes | 155 s | 147 s | 151 s |

Small graphs: median over all test graphs and seeds. 10,000 nodes: seed 0 only, without other load.
Solver time is the optimization itself, without building the graph in nifty.
