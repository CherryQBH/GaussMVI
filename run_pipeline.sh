#!/usr/bin/env bash
set -euo pipefail

# Run data preparation and nested evaluation from environment-configured paths.

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${GAUSSMVI_DATA_ROOT:?set GAUSSMVI_DATA_ROOT to the directory containing case folders}"
data_root="$(cd "$GAUSSMVI_DATA_ROOT" && pwd)"
python_exe="${GAUSSMVI_PYTHON:-python}"
x2_root="${GAUSSMVI_X2_ROOT:-${repo_dir}/external/X2-Gaussian}"
output_root="${GAUSSMVI_OUTPUT_ROOT:-${data_root}/gaussmvi_nested_run}"
manifest="${GAUSSMVI_MANIFEST:-${data_root}/mvi_manifest_spt_tumor_ring5mm.csv}"
stage="${1:-all}"

prepare() {
  : "${GAUSSMVI_REF_PROJ_PKL:?set GAUSSMVI_REF_PROJ_PKL for NRRD projection generation}"
  [[ -d "$x2_root/x2_gaussian" ]] || {
    echo "X2-Gaussian not found at $x2_root; set GAUSSMVI_X2_ROOT after following README.md" >&2
    return 2
  }
  export PYTHONPATH="$x2_root${PYTHONPATH:+:$PYTHONPATH}"
  "$python_exe" "$repo_dir/mvi_pipeline/batch_mvi_init_train_bind.py" \
    --root "$data_root" --model_name result_pipeline_batch \
    --coarse_iter 2000 --n_points 5000 --gen_proj \
    --ref_proj_pkl "$GAUSSMVI_REF_PROJ_PKL" --no_conda --python "$python_exe"
  "$python_exe" "$repo_dir/mvi_pipeline/build_manifest.py" \
    --data-root "$data_root" --output "$data_root/mvi_manifest_spt.csv" \
    --model-name result_pipeline_batch --iteration 2000
  "$python_exe" "$repo_dir/mvi_pipeline/batch_make_tumor_ring5mm_pickles.py" \
    --in_manifest "$data_root/mvi_manifest_spt.csv" \
    --out_manifest "$manifest" --radius_mm 5
}

nested() {
  "$python_exe" "$repo_dir/run_nested_noleak.py" \
    --manifest "$manifest" --out_dir "$output_root" \
    --outer_folds 5 --inner_folds 4 --max_epochs 80 \
    --batch_size 4 --lr 0.001 --weight_decay 0.01 \
    --model_dim 128 --max_tumor 2500 --max_ring 2500 \
    --max_alpha 0.5 --alpha_steps 101 --seed 0 --device "${GAUSSMVI_DEVICE:-cuda}"
}

case "$stage" in
  prepare) prepare ;;
  nested) nested ;;
  all) prepare; nested ;;
  *) echo "usage: $0 [prepare|nested|all]" >&2; exit 2 ;;
esac
