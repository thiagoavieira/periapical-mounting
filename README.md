# Periapical mounting experiments

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Results license: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-green)](results/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35199832-blue)](https://doi.org/10.6084/m9.figshare.35199832)

Code and released results for classifying periapical radiographs into the 14 slots of a full-mouth
chart and for mounting a whole series by assigning distinct slots to its images.

## Summary

A ConvNeXt-T classifier (ImageNet-22k pretrained) labels each periapical radiograph with one of 14
slots. The study:

- selects the backbone by five-fold cross-validation grouped by patient, with Friedman and Nemenyi
  tests and paired comparisons;
- evaluates on a held-out set of whole patient groups, over three seeds, with group-bootstrap
  intervals, and repeats the final run with the internal validation set drawn by group;
- runs a blind pilot with 11 radiologists who placed images on the chart without seeing the model;
- decodes each series jointly with the Hungarian algorithm so that no two images share a slot, and
  measures the gain against per-image prediction on the pilot and on held-out pseudo-series;
- checks that the exported ONNX model answers like the PyTorch checkpoint and times it on CPU.

Every table and figure is recomputed from `results/` on a CPU, without images or weights.

| Result | Value |
|---|---|
| Held-out macro-F1, seed 0 (624 radiographs) | 0.8775 |
| Held-out macro-F1, three seeds | 0.882 +- 0.007 |
| Held-out macro-F1, grouped-validation retrain | 0.8847 |
| Pilot agreement with the first placement, per image | 82.9% (213/257), kappa 0.816 |
| Pilot agreement with the first placement, joint assignment | 88.3% (227/257), kappa 0.874 |
| Gain of joint assignment, paired bootstrap over readers | +5.4 points (95% CI 1.8 to 8.9) |
| Held-out pseudo-series accuracy, per image to joint | 0.885 to 0.940 |

## Install

```bash
pip install -e ".[dev]"             # tables, figures, statistics and tests (CPU, no data)
pip install -e ".[train,serving]"   # training, probabilities, Grad-CAM, ONNX checks
```

`constraints.txt` pins the versions used for the published numbers; add `-c constraints.txt` to
install exactly that environment. Paths come from environment variables listed in
[`docs/DATA.md`](docs/DATA.md).

## Reproducing the tables from results/

No images needed. Each command prints its report; `results/reports/` holds the output released with
the paper.

| Paper content | Command |
|---|---|
| Backbone selection: per-fold F1, Friedman, Nemenyi, paired tests, peak-picking optimism, training time | `python -m periapical_mounting cv-selection` |
| Held-out macro-F1 per seed, group bootstrap, error structure, quality-task accuracy | `python -m periapical_mounting heldout` |
| Pilot agreement, kappa, score bins, per-slot agreement, confusions, per-reader table | `python -m periapical_mounting pilot-agreement` |
| Joint assignment on the pilot and on held-out pseudo-series, per-slot gains | `python -m periapical_mounting joint-assignment` |
| Same with the grouped-validation model | `python -m periapical_mounting joint-assignment --variant val_grouped` |
| Repeated-radiograph, complete/partial series and collision sensitivity | `python -m periapical_mounting sensitivity` |
| Figures and analysis plots | `python -m periapical_mounting figures` |
| Tests that recompute the headline numbers | `pytest` |

## Rerunning training

This needs your own radiographs and a GPU; see [`docs/DATA.md`](docs/DATA.md) for the layout.

```bash
export DATA_ROOT=... MANIFEST_CSV=... EXPERIMENTS_DIR=experiments
python -m periapical_mounting split                                  # grouped split, held-out set
python -m periapical_mounting run-matrix --augs noaug,aug --only cv  # cross-validation grid
python -m periapical_mounting run-matrix --archs convnext_tiny --augs aug --seeds 0,1,2 --only test
python -m periapical_mounting run-matrix --archs convnext_tiny --augs aug --only test \
    --val-grouped --test-subdir test_grouped                         # grouped-validation retrain
python -m periapical_mounting aggregate                              # writes results/cv
python -m periapical_mounting export-results --variant region=test --variant region_cv=runs
```

Hyperparameters live in `configs/region.yaml` (slot classifier) and `configs/quality.yaml`
(adequate/inadequate screen). In held-out runs the internal validation set used for early stopping is
drawn image by image by default; `--val-grouped` (or `val_grouped: true`, as in
`configs/region_val_grouped.yaml`) draws it by group so that no patient or near-duplicate falls on both
sides. The headline 0.8775 uses the default; the 0.8847 retrain uses the grouped draw. Training is not
bit-reproducible across hardware, so a rerun gives numbers close to, not equal to, the released ones.

Other commands: `train` (one run), `probabilities` (softmax outputs of a checkpoint),
`gradcam`, `onnx-parity` and `latency` (need images, weights and an ONNX file), `check-env`.

## Tests

```bash
pytest                 # unit tests and regression against the published numbers
pytest -m "not slow"   # skips the pseudo-series simulation
ruff check .
```

## Repository layout

```
src/periapical_mounting/  data, splits, model, train, matrix, aggregate, heldout, pilot, mounting, joint,
                          sensitivity, selection, stats, serving, figures, gradcam, cli
configs/                  hyperparameters
results/                  released results, described in docs/DATA.md
tests/                    unit and regression tests
docs/DATA.md              data layout, environment variables, released files
```

## Citation

Companion code of *Mounting Full-Mouth Periapical Series with Deep Learning: Blind Agreement with Radiologists* (ACM SAC 2027). The joint assignment was defined after the pilot, so its gain is exploratory. GitHub's "Cite this repository" reads `CITATION.cff`; archived release: [doi:10.6084/m9.figshare.35199832](https://doi.org/10.6084/m9.figshare.35199832).

## License

- Code: MIT ([`LICENSE`](LICENSE)).
- Results (`results/`): CC BY 4.0 ([`results/LICENSE`](results/LICENSE)).
- No radiograph is distributed.
