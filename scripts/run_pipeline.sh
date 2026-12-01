#!/usr/bin/env bash
# End-to-end pipeline.
#
#   bash scripts/run_pipeline.sh smoke   # few-shot subset (12/3/6 images per class), ~25 min on one RTX 4090
#   bash scripts/run_pipeline.sh full    # full datasets (perception is cached; heads train in seconds)
#
# Dataset roots (override as needed):
#   export STANFORD40_ROOT=/path/to/Stanford40          # JPEGImages/ XMLAnnotations/ ImageSplits/
#   export VOC2012_ROOT=/path/to/VOCdevkit/VOC2012       # JPEGImages/ Annotations/ ImageSets/Action/
# Optional: DATASETS="stanford40" to run a single dataset; PYTHON=/path/to/python.
#           PHASE=datasets  -> only the per-dataset stages
#           PHASE=joint     -> only the cross-dataset / statistics / cost / tables / figures stages
#           (default PHASE=all runs both; e.g. run each dataset on its own GPU with PHASE=datasets
#            and CUDA_VISIBLE_DEVICES, then PHASE=joint once both have finished)
set -euo pipefail
MODE="${1:-smoke}"
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
DATASETS="${DATASETS:-stanford40 voc2012}"
PHASE="${PHASE:-all}"

if [[ "$MODE" == "smoke" ]]; then
  export RELCBM_FEATURES=runs/smoke/features RELCBM_RESULTS=runs/smoke/results
  export RELCBM_DEBUG=runs/smoke/debug RELCBM_PAPER=runs/smoke/paper
  SUBSET="--per-class 12 3 6"
  FAITH_N=240
else
  SUBSET=""
  FAITH_N=1000000      # every test instance
fi
echo "mode=$MODE  outputs -> ${RELCBM_RESULTS:-results}"

if [[ "$PHASE" != "joint" ]]; then
$PY -m pytest -q tests

for DS in $DATASETS; do
  echo "================ $DS ================"
  $PY scripts/00_build_index.py   --dataset "$DS" $SUBSET
  $PY scripts/10_pose.py          --dataset "$DS"
  $PY scripts/20_objects.py       --dataset "$DS"
  $PY scripts/30_views_clip.py    --dataset "$DS"
  $PY scripts/40_factors.py       --dataset "$DS"
  $PY scripts/inspect_assets.py   --dataset "$DS"
  $PY scripts/50_train.py         --dataset "$DS" --overfit 500
  $PY scripts/50_train.py         --dataset "$DS" --variants all
  $PY scripts/51_probes.py        --dataset "$DS"
  $PY scripts/60_assets.py        --dataset "$DS"
  $PY scripts/61_relshift_generate.py --dataset "$DS"
  $PY scripts/62_relshift_eval.py --dataset "$DS"
  $PY scripts/70_compositional.py --dataset "$DS"
  $PY scripts/71_faithfulness.py  --dataset "$DS" --max-instances "$FAITH_N"
  $PY scripts/72_dimensionality.py --dataset "$DS"
  $PY scripts/73_error_analysis.py --dataset "$DS"
done
fi
[[ "$PHASE" == "datasets" ]] && { echo "per-dataset stages done"; exit 0; }

if [[ "$DATASETS" == *stanford40* && "$DATASETS" == *voc2012* ]]; then
  $PY scripts/74_cross_dataset.py
fi
$PY scripts/75_stats.py --datasets $DATASETS
$PY scripts/90_system_cost.py --dataset "$(echo $DATASETS | awk '{print $1}')" --n-images 30
if [[ "$MODE" == "smoke" ]]; then
  $PY scripts/95_hico_det.py --selftest          # code-path check only (HICO-DET not required)
elif [[ -n "${HICO_ROOT:-}" ]]; then
  $PY scripts/95_hico_det.py --hico-root "$HICO_ROOT"
fi
$PY scripts/80_make_tables.py
$PY scripts/81_make_figures.py
echo "done. tables/macros/figures -> ${RELCBM_PAPER:-paper}/"
