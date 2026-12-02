# Data

This repository contains no radiograph and no trained model. Every table and figure of the paper is
recomputed from `results/` alone. Only training, probability extraction, Grad-CAM and the ONNX checks
need images, which you must provide.

## Laying out your own data

One folder per slot, one file per radiograph, all under `DATA_ROOT`:

```
$DATA_ROOT/CID/<file>.jpg
$DATA_ROOT/CIE/<file>.jpg
...
$DATA_ROOT/PMSE/<file>.jpg
```

The slots are the 14 positions of a full-mouth periapical chart: `MSD`, `PMSD`, `ILCSD`, `ICS`,
`ILCSE`, `PMSE`, `MSE` (maxilla, patient's right to left) and `MID`, `PMID`, `CID`, `II`, `CIE`,
`PMIE`, `MIE` (mandible). The folder name is the label; the file name is ignored.

A manifest CSV (`MANIFEST_CSV`) lists every image with these columns:

| column | meaning |
|---|---|
| `path` | path relative to `DATA_ROOT`, for example `CID/img_0001.jpg` |
| `area` | slot label, one of the 14 above |
| `adequacy` | `adequate` or `inadequate` (only the quality task uses it) |
| `patient` | identifier of the patient; images of one patient never cross a split |

Optionally, `NEARDUP_CSV` lists near-duplicate patient pairs from perceptual hashing with columns
`pat_i`, `pat_j`, `dist`; pairs with `dist` up to the configured Hamming threshold are merged into one
group.

Then:

```bash
export DATA_ROOT=/path/to/images MANIFEST_CSV=/path/to/manifest.csv EXPERIMENTS_DIR=experiments
python -m periapical_mounting split
python -m periapical_mounting run-matrix --augs noaug,aug --only all
python -m periapical_mounting aggregate
```

## Environment variables

| variable | used for |
|---|---|
| `DATA_ROOT` | root of the image folders |
| `MANIFEST_CSV` | manifest described above |
| `NEARDUP_CSV` | optional near-duplicate pairs |
| `EXPERIMENTS_DIR` | training outputs (default `experiments/`) |
| `SPLITS_DIR` | split files (default `$EXPERIMENTS_DIR/splits`) |
| `RESULTS_DIR` | released results read by the analyses (default `results/`) |
| `FIGURES_DIR` | figure output (default `results/figures`) |
| `CHECKPOINT` | weights of a held-out run, for `probabilities` and `onnx-parity` |
| `ONNX_MODEL` | exported ONNX file, for `onnx-parity` and `latency` |
| `PILOT_IMAGES_DIR` | folder with `<image_id>.jpg` per pilot image, for `latency` |

## What `results/` holds

All identifiers are neutral: images, groups and patients are numbered by position
(`i00001`, `g0001`, `p0001`), readers and series are numbered integers, and no file name, path,
host or account appears in any file.

```
results/cv/                    per-run and per-class metrics, summary and validation curves of the cross-validation
results/heldout/               run table, per-class metrics, confusion matrices, per-image predictions
                               (region = headline runs, region_val_grouped = grouped-validation retrain,
                               quality = adequate/inadequate screen) and seed-0 softmax probabilities
results/runs/<variant>/<run>/  one folder per run: metrics.json, run_config.json, training_log.csv,
                               confusion matrices and per-image predictions
results/splits/                neutral listing of every image (partition, fold, group, patient, adequacy)
results/pilot/                 blind-pilot rows and cached probabilities
results/figures/               figures of the paper and analysis plots
results/reports/               text output of each analysis command
```

### Pilot rows

`results/pilot/pilot_rows.csv` has one row per analysed image: `image_id`, `reader_id` (1 to 11),
`series_id`, `predicted_slot`, `predicted_score` (top-1 softmax probability of the served model),
`first_placed_slot` (where the reader first put the image), `final_slot` (slot when the session
ended) and `pixel_id`, a neutral number that is equal for two images with identical decoded pixels.
`probabilities_seed0.csv` and `probabilities_val_grouped.csv` hold the 14 softmax probabilities of the
two models for the same rows.

The held-out probabilities (`results/heldout/probabilities_*_seed0.csv`) let `joint-assignment`
recompute the pseudo-series analysis without images. Regenerate any of these files with
`python -m periapical_mounting probabilities --rows rows.csv --root DIR --checkpoint model.pt --out out.csv`
where `rows.csv` has the columns `image_id` and `path`.

## Models

Trained weights are not released. ImageNet weights are downloaded by `timm` on the first training run.
