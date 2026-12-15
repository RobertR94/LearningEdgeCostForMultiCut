# LearningEdgeCostForMultiCut

Learning edge costs for multicut problems on MNIST: cluster images by digit, without knowing the number of digits.
Four learning approaches are compared. They use the same network, data, number of epochs and evaluation solvers.

| | BCE (baseline) | CRF | Perturbed multicut | Blackbox solver |
|---|---|---|---|---|
| paper | [Song et al. 2019](https://arxiv.org/abs/1812.09737) | [Song et al. 2019](https://arxiv.org/abs/1812.09737) | [Berthet et al. 2020](https://arxiv.org/abs/2002.08676) | [Vlastelica et al. 2020](https://arxiv.org/abs/1912.02175) |
| config | `config.yaml` | `config_crf.yaml` | `config_perturbed.yaml` | `config_blackbox.yaml` |
| code | `src/losses.py` | `src/crf.py` | `src/perturbed.py`, `src/losses.py` | `src/blackbox.py`, `src/losses.py` |
| training | each edge independently | same loss, but on the edge marginals after 3 mean-field steps of a CRF | Fenchel-Young loss: solve the multicut with noisy costs, gradient = average solution − true partition | Hamming distance of the solved multicut, gradient from a second solve with costs shifted by λ towards the truth |
| solves per graph and step | 0 | 0 | 10 | 2 |
| cycle constraints in training | none | soft, as learned costs of edge patterns on triangles | hard, enforced by the solver (GAEC) | hard, enforced by the solver (GAEC) |
| multicut costs at test time | edge scores | log-odds after mean-field inference | edge scores | edge scores |

With logistic noise and without cycle constraints, the gradient of the perturbed approach equals the BCE gradient.
For λ → ∞ the blackbox gradient becomes solution − truth, the perturbed gradient without noise.
Both solver-based approaches use GAEC as a black box. Their theory assumes an exact solver, which GAEC is not:
on random 4-node graphs it misses the optimum in 2.3% of cases (GAEC + KLj: 0.7%).

## Usage

```bash
mamba env create -f environment-cuda.yaml   # or environment.yaml without an NVIDIA GPU
mamba activate multicut

python src/train.py --config config.yaml           --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir runs/bce_10seeds
python src/train.py --config config_crf.yaml       --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir runs/crf_10seeds
python src/train.py --config config_perturbed.yaml --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir runs/perturbed_10seeds
python src/train.py --config config_blackbox.yaml  --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir runs/blackbox_10seeds
python src/evaluate.py --run-dir runs/bce_10seeds  # same for the other three runs

python src/compare.py                                      # BCE and CRF, writes runs/comparison
python src/compare.py --perturbed runs/perturbed_10seeds   # three, writes runs/comparison_perturbed
python src/compare.py --perturbed runs/perturbed_10seeds --blackbox runs/blackbox_10seeds   # all four, runs/comparison_all

python tests/test_crf.py         # checks the CRF against a literal implementation of Eq. 8
python tests/test_perturbed.py   # checks solutions and gradients of the perturbed multicut
python tests/test_blackbox.py    # checks the blackbox gradient against Eq. 4 with an exact solver
```

Results are stored by folder name. Use a new `--out-dir` for new experiments, existing files are replaced.

## Results

Mean over 10 seeds per method, on an RTX 5060 Ti. Differences are paired by seed, ± is the 95% confidence
interval over the seeds. Bold differences exclude zero. The intervals are not corrected for the number of comparisons.
For the CRF, perturbed multicut and blackbox solver, settings were chosen by validation ARI among 6 variants each,
on separate seeds. The baseline was not tuned. For the blackbox solver, λ ≤ 0.3 made training collapse on every
pilot seed (all edges joined or all cut, after which the gradient is exactly zero), and λ = 1 on one of three.
λ = 20, the value of the paper, worked on all seeds.

### Small graphs

400 held-out test graphs with 20 to 150 nodes (training: 20 to 100 nodes), solved with GAEC + KLj.

| | BCE | CRF | Perturbed | Blackbox | CRF − BCE | Perturbed − BCE | Blackbox − BCE |
|---|---|---|---|---|---|---|---|
| ARI | 0.9839 | 0.9842 | 0.9830 | 0.9506 | +0.0003 ± 0.0016 | −0.0009 ± 0.0017 | **−0.0333 ± 0.0094** |
| variation of information (bits) | 0.0623 | 0.0598 | 0.0626 | 0.1787 | −0.0024 ± 0.0054 | +0.0003 ± 0.0058 | **+0.116 ± 0.035** |
| error in the number of clusters | 0.44 | 0.27 | 0.22 | 0.46 | **−0.17 ± 0.09** | **−0.22 ± 0.07** | +0.02 ± 0.12 |
| edge accuracy before solving | 99.47% | 99.55% | 99.05% | 96.36% | **+0.09 ± 0.03 points** | **−0.42 ± 0.09 points** | **−3.1 ± 0.4 points** |
| invalid triangles before solving | 0.15% | 0.04% | 0.57% | 2.45% | **−0.10 ± 0.03 points** | **+0.43 ± 0.06 points** | **+2.3 ± 0.3 points** |

ARI by graph size:

| nodes | BCE | CRF | Perturbed | Blackbox |
|---|---|---|---|---|
| 20 | 0.9830 | 0.9818 | 0.9777 | 0.9322 |
| 60 | 0.9863 | 0.9869 | 0.9868 | 0.9561 |
| 100 | 0.9820 | 0.9823 | 0.9817 | 0.9529 |
| 150 | 0.9842 | 0.9859 | 0.9858 | 0.9612 |

The blackbox solver learns very small costs (median |c_e| ≈ 0.02, BCE ≈ 16): once a training graph is solved
correctly its gradient is zero, so nothing builds a margin.

The network of the CRF run without mean-field inference reaches ARI 0.9823, not better than BCE.

### Full test set as one graph

All 10,000 test images in one graph (50 million edges). All seeds see the same graph, so the intervals cover
the variation between trained models, not between test sets.

| solver | | BCE | CRF | Perturbed | Blackbox | CRF − BCE | Perturbed − BCE | Blackbox − BCE |
|---|---|---|---|---|---|---|---|---|
| GAEC | ARI | 0.9800 | 0.9800 | 0.9734 | 0.8985 | 0.0000 ± 0.0016 | **−0.0067 ± 0.0039** | **−0.082 ± 0.039** |
| GAEC + KLj | ARI | 0.9823 | 0.9803 | 0.9816 | 0.9514 | **−0.0020 ± 0.0016** | −0.0007 ± 0.0019 | **−0.031 ± 0.010** |
| GAEC + KLj | variation of information (bits) | 0.167 | 0.176 | 0.170 | 0.408 | +0.009 ± 0.012 | +0.003 ± 0.015 | **+0.241 ± 0.067** |
| GAEC + KLj | clusters found (10 is correct) | 21.2 | 10.7 | 12.7 | 17.4 | **−10.5 ± 2.3** | **−8.5 ± 2.9** | **−3.8 ± 2.7** |
| GAEC + KLj | images outside their digit's cluster | 0.99% | 0.92% | 0.89% | 2.33% | −0.07 ± 0.08 points | −0.10 ± 0.10 points | **+1.34 ± 0.48 points** |

```bash
python src/scale_eval.py --checkpoint runs/crf_10seeds/seed_0/best.pt --sizes 10000 --out-dir runs/crf_10seeds/scale_full/seed_0
# after all seeds of all runs (CRF one at a time, mean-field inference needs about 7 GB of GPU memory):
python src/compare_full_graph.py --perturbed runs/perturbed_10seeds --blackbox runs/blackbox_10seeds
```

### Training and inference time

| | BCE | CRF | Perturbed | Blackbox |
|---|---|---|---|---|
| training per seed (20 epochs, without validation) | 36.6 s | 40.6 s | 100.4 s | 52.1 s |
| training per epoch | 1.8 s | 2.0 s | 5.0 s | 2.6 s |
| network (+ CRF), 20 / 60 / 100 / 150 nodes | 0.30 / 0.31 / 0.36 / 0.50 ms | 0.82 / 0.85 / 0.89 / 1.04 ms | 0.30 / 0.31 / 0.36 / 0.51 ms | 0.30 / 0.32 / 0.36 / 0.51 ms |
| GAEC + KLj, 20 / 60 / 100 / 150 nodes | 0.04 / 0.25 / 0.66 / 1.42 ms | 0.04 / 0.24 / 0.65 / 1.38 ms | 0.04 / 0.24 / 0.66 / 1.42 ms | 0.04 / 0.27 / 0.76 / 1.72 ms |
| network (+ CRF), 10,000 nodes | 1.2 s | 2.7 s | 1.2 s | 1.3 s |
| GAEC + KLj, 10,000 nodes | 155 s | 147 s | 151 s | 157 s |

Small graphs: median over all test graphs and seeds. 10,000 nodes: seed 0 only, without other load.
Solver time is the optimization itself, without building the graph in nifty.
