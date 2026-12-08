# GaussMVI: NRRD to nested-CV classification

This archive contains the complete GaussMVI evaluation pipeline used for the reported experiment. It joins four-phase CT Gaussian generation with the single-branch Serialized Patch Transformer (SPT), model-hotspot analysis, and prototype-memory classification.

The Gaussian reconstruction components in `x2_gaussian/` are a bundled third-party snapshot derived from X2-Gaussian [1]. The archive contains the Python and CUDA sources needed by this pipeline, so no external code repository is required. Names and copyright notices within `x2_gaussian/` identify the upstream third-party components, not the authors of this anonymous submission.

## Method and leakage controls

For each of five outer folds, four inner folds select the training epoch, SPT/memory fusion weight, and decision threshold. The outer test fold remains sealed until those choices are fixed. Hotspot marker selection uses training folds only, and memory margins are normalized using outer-training values only.

Fixed settings used by the target run:

| Component | Setting |
|---|---|
| Gaussian initialization / optimization | 5,000 points / 2,000 coarse iterations |
| Region | tumor + external 5 mm ring |
| Classifier | single-branch SPT with serialization, patch, transformer, and position encoding |
| Outer / inner CV | 5 / 4, stratified, seed 0 |
| Maximum epochs | 80; selected per outer fold by inner CV |
| Batch / optimizer | 4; AdamW, learning rate 0.001, weight decay 0.01 |
| Point cap | 2,500 tumor + 2,500 ring |
| Loss | class-weighted binary cross-entropy |
| Model hotspot | top fraction 0.16, at most 6 clusters, minimum 8 top points |
| Prototype markers | at most 20, training-fold marker AUC >= 0.58 |

## Archive layout

- `train.py`: GaussMVI four-phase Gaussian training entry point.
- `x2_gaussian/`: bundled third-party X2-Gaussian reconstruction components and CUDA extensions.
- `mvi_pipeline/`: projection generation, RADS initialization, HU binding, tumor/ring extraction, and manifest construction.
- `classification/train_mvi_serial_transformer_select2_loss_exp.py`: single-branch SPT classifier.
- `classification/run_spt_hotspot_markerbank.py`: model-hotspot and prototype-memory implementation.
- `run_nested_noleak.py`: nested selection and evaluation protocol.
- `run_pipeline.sh`: end-to-end data preparation and evaluation launcher.
- `manifest.example.csv`: de-identified classification manifest example.
- `THIRD_PARTY_NOTICES.md`: third-party attribution and license map.

## Input layout

Each de-identified case directory under `GAUSSMVI_DATA_ROOT` must contain:

```text
case_id/
  AP.nrrd
  UN.nrrd
  VP.nrrd
  DP.nrrd
  VP_liver.nrrd
  Segmentation*.seg.nrrd
```

The data root must also contain `mvi_labels.csv`:

```csv
patient_id,label
case_001,0
case_002,1
```

Labels are binary. Keep the label file private for a private cohort. For classification-only use, provide a manifest matching `manifest.example.csv`. Each point-cloud pickle must contain `xyz`, `hu_ap`, `hu_un`, `hu_vp`, `hu_dp`, and `region_flag`, where `1` denotes tumor and `2` denotes the external 5 mm ring.

## Installation

The tested workflow uses Linux, Python 3.9-3.11, CUDA, and a CUDA-compatible PyTorch build. Install PyTorch first. Projection generation additionally requires the Python package from CERN TIGRE 2.3.

From the archive root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ./x2_gaussian/submodules/simple-knn --no-build-isolation
python -m pip install -e ./x2_gaussian/submodules/xray-gaussian-rasterization-voxelization --no-build-isolation
export GAUSSMVI_X2_ROOT="$PWD"
```

The two editable installations compile CUDA extensions. The installed PyTorch build, CUDA toolkit, compiler, and target GPU architecture must be mutually compatible.

## Run from raw NRRD

A compatible NAF reference projection pickle is required to establish the X-ray geometry:

```bash
export GAUSSMVI_DATA_ROOT=/path/to/deidentified_cases
export GAUSSMVI_REF_PROJ_PKL=/path/to/reference_projection.pickle
export GAUSSMVI_OUTPUT_ROOT=/path/to/output/nested_run
export GAUSSMVI_PYTHON=python
export GAUSSMVI_DEVICE=cuda
export GAUSSMVI_X2_ROOT="$PWD"
bash run_pipeline.sh all
```

Stages can be run separately:

```bash
bash run_pipeline.sh prepare
bash run_pipeline.sh nested
```

`prepare` converts NRRD volumes to projections, Gaussians, HU-bound point clouds, and tumor/ring subsets. `nested` runs the 5x4 nested SPT and hotspot evaluation.

## Run from a prepared manifest

```bash
export GAUSSMVI_DATA_ROOT=/path/to/data_root
export GAUSSMVI_MANIFEST=/path/to/mvi_manifest_spt_tumor_ring5mm.csv
export GAUSSMVI_OUTPUT_ROOT=/path/to/output/nested_run
export GAUSSMVI_X2_ROOT="$PWD"
bash run_pipeline.sh nested
```

The main outputs are `nested_oof_predictions.csv` and `nested_summary.json`, together with fold-local selections and checkpoints. Prediction tables, manifests, pickles, and run metadata may contain patient identifiers or local absolute paths and should be treated as sensitive.

## Licenses

GaussMVI-specific code is released under the MIT License in `LICENSE`. Third-party code in `x2_gaussian/` is excluded from that grant and remains subject to its upstream and file-level licenses. See `THIRD_PARTY_NOTICES.md` and the license files retained within `x2_gaussian/`.

## Reference

[1] Weihao Yu, Yuanhao Cai, Ruyi Zha, Zhiwen Fan, Chenxin Li, and Yixuan Yuan. “X2-Gaussian: 4D Radiative Gaussian Splatting for Continuous-time Tomographic Reconstruction.” ICCV, 2025.
