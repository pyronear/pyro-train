#!/usr/bin/env bash
# Sequential evaluation of a trained RF-DETR-nano 1024x576, with the parent
# project's tools, so the results feed scripts/report_training_metrics.py like
# a YOLO training's.
#
#   ./evaluate_1024x576.sh <sequential_val_dir> <sequential_test_dir> [model_dir]
#
# The dirs are pyro-dataset's data/processed/sequential_train_val/val and
# data/processed/sequential_test/test ({wildfire,fp}/<sequence>/{images,labels}).
# The image-level test metrics (eval/eval_results.json) come from training.
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")
VAL=$(realpath "$1") TEST=$(realpath "$2")
MODEL=$(realpath -m "${3:-$HERE/../data/02_models/rfdetr/best}")
SEQ=$(realpath -m "$HERE/../data/03_reporting/rfdetr/sequential")

cd "$HERE"
for split in val test; do
  dir=$VAL; [ "$split" = test ] && dir=$TEST
  uv run python scripts/predict_sequential.py \
    --checkpoint "$MODEL/checkpoint_best_total.pth" --short-side 576 \
    --data-dir "$dir" --labels-dir "$SEQ/predictions_labels_$split"
done

# Engine parameters searched on val, then applied once on test.
cd ..
uv run python optimize_sequential.py \
  --labels-dir "$SEQ/predictions_labels_val" \
  --output "$SEQ/grid_search_val.tsv" --output-top "$SEQ/grid_search_val_top20.tsv" \
  --top-n 20
read -r NB_FRAMES CONF_THRESH < <(awk -F'\t' 'NR == 2 {print $1, $2}' "$SEQ/grid_search_val.tsv")
echo "Using nb_consecutive_frames=$NB_FRAMES conf_thresh=$CONF_THRESH"
uv run python copy_failures.py \
  --labels-dir "$SEQ/predictions_labels_test" --data-dir "$TEST" \
  --output-dir "$SEQ/failures_test" \
  --nb-consecutive-frames "$NB_FRAMES" --conf-thresh "$CONF_THRESH" \
  --output-json "$SEQ/eval/eval_sequential_results.json" \
  --output-predictions "$SEQ/eval/predictions.json"
