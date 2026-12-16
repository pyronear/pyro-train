#!/usr/bin/env bash
# Train RF-DETR-nano at 1024x576 (16:9) with the exact recipe of the
# recommended vision-rd model (rfdetr-nano-r1024x576), then export to ONNX.
#
#   ./train_1024x576.sh <yolo_train_val_dir> <yolo_test_dir> [out_dir]
#
# The two dirs are pyro-dataset's data/processed/yolo_train_val and
# data/processed/yolo_test: {images,labels}/{train,val} and {images,labels}/test,
# images/*.jpg and labels/*.txt (single class: smoke).
# The reference model used pyro-dataset v4.0.0-corrected train/val.
set -euo pipefail
# Paths are resolved before moving into this folder, where uv finds the project.
HERE=$(dirname "$(realpath "$0")")
TRAIN_VAL=$(realpath "$1") TEST=$(realpath "$2")
OUT=$(realpath -m "${3:-$HERE/../data/02_models/rfdetr/best}")
EXPORT=$(dirname "$OUT")-export/$(basename "$OUT")/onnx
DATA=$(realpath -m "$HERE/../data/01_model_input/rfdetr")
REPORT=$(realpath -m "$HERE/../data/03_reporting/rfdetr")
cd "$HERE"

# rfdetr reads YOLO natively but wants {train,valid,test}/{images,labels} and a
# data.yaml at the root: link pyro-dataset's split folders into that layout.
link() { mkdir -p "$DATA/$3"; for d in images labels; do ln -sfn "$(realpath "$1/$d/$2")" "$DATA/$3/$d"; done; }
link "$TRAIN_VAL" train train
link "$TRAIN_VAL" val valid
link "$TEST" test test
cp "$TRAIN_VAL/data.yaml" "$DATA/data.yaml"

# short side 576 on 1280x720 frames -> 1024x576; effective batch 2 x 8 = 16.
# num-workers 2: 8 saturated RAM, 4 hit a native SIGSEGV on torch 2.12 + CUDA 13;
# worker count does not change the trained weights. max-restarts resumes from
# last.ckpt after such a crash.
uv run python scripts/train.py \
  --dataset-dir "$DATA" --output-dir "$OUT" --short-side 576 \
  --epochs 100 --batch-size 2 --grad-accum-steps 8 \
  --learning-rate 1e-4 --lr-encoder 1.5e-4 --weight-decay 1e-4 \
  --lr-vit-layer-decay 0.8 --lr-component-decay 0.7 --clip-max-norm 0.1 \
  --ema-decay 0.993 --ema-tau 100 --early-stop-patience 20 \
  --num-workers 2 --max-restarts 5 --seed 42 \
  --eval-results "$REPORT/eval/eval_results.json"

uv run python scripts/export_onnx.py \
  --checkpoint "$OUT/checkpoint_best_total.pth" \
  --short-side 576 --frame-width 1280 --frame-height 720 --output-dir "$EXPORT"
