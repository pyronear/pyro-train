# RF-DETR-nano 1024×576 training

Self-contained training code for the smoke detector recommended in
[vision-rd PR #88](https://github.com/pyronear/vision-rd/pull/88): RF-DETR-nano trained at the
cameras' 16:9 aspect (1024×576). This is a copy of the training part of
`vision-rd/experiments/detectors/rfdetr-nano-resolution`; the inference, evaluation and reporting
code are left out.

It is a separate uv project (Python 3.11, `rfdetr[train]==1.7.1`, `torch==2.12.0`), because
`rfdetr` pins its own dependency set, which doesn't mix with the YOLO stack in the parent project.

## Usage

```bash
cd rfdetr-train
uv sync
./train_1024x576.sh <yolo_train_val_dir> <yolo_test_dir> [out_dir]
```

`out_dir` defaults to `data/02_models/rfdetr/best` at the repository root, next to the YOLO
models; the ONNX export goes to `data/02_models/rfdetr-export/best/onnx` and the linked dataset to
`data/01_model_input/rfdetr`.

The script runs three steps:
1. links the splits of pyro-dataset's `data/processed/yolo_train_val` (`{images,labels}/{train,val}`)
   and `data/processed/yolo_test` (`{images,labels}/test`) into the `{train,valid,test}/{images,labels}`
   layout of rfdetr's built-in YOLO loader, which reads the labels directly.
2. `scripts/train.py` fine-tunes from the COCO-pretrained RF-DETR-nano. Training takes several
   hours on an RTX 4090. The checkpoint with the best val mAP is `checkpoint_best_total.pth`; it is
   then scored on the test split, written to `data/03_reporting/rfdetr/eval/eval_results.json`.
3. `scripts/export_onnx.py` exports ONNX FP32 and dynamic INT8 at input `[1, 3, 576, 1024]`.

## DVC and CI

`dvc.yaml` here holds the training as a DVC stage, separate from the root pipeline so a bare
`dvc repro` at the root never trains RF-DETR. It keeps only `checkpoint_best_total.pth` and the
small files of the run, and tracks the ONNX export and the test metrics:

```bash
uv run dvc get https://github.com/pyronear/pyro-dataset data/processed/yolo_test \
  --rev v4.7.0 --out ./data/test/yolo_test     # from the repository root
DATASET_SOURCE=dvc uv run dvc repro rfdetr-train/dvc.yaml:train_rfdetr
```

In CI, pushing a `train_rfdetr_<name>` branch runs this stage, then `evaluate_1024x576.sh`, and
opens the result pull request (see the root README).

## Evaluation and report

```bash
./evaluate_1024x576.sh <sequential_val_dir> <sequential_test_dir> [model_dir]
```

The dirs are pyro-dataset's `data/processed/sequential_train_val/val` and
`data/processed/sequential_test/test`. `scripts/predict_sequential.py` writes per-frame predictions as
YOLO label files, the format of the parent project's `predict_sequential.py`; the parent project's
`optimize_sequential.py` then searches the engine parameters on val and `copy_failures.py` scores test.
Everything lands in `data/03_reporting/rfdetr/`, in the files `scripts/report_training_metrics.py`
reads, so the report compares RF-DETR with main's model like a YOLO training:

```bash
uv run python scripts/report_training_metrics.py \
  --results data/03_reporting/rfdetr/eval/eval_results.json \
  --seq-results data/03_reporting/rfdetr/sequential/eval/eval_sequential_results.json \
  --predictions data/03_reporting/rfdetr/sequential/eval/predictions.json \
  --grid data/03_reporting/rfdetr/sequential/grid_search_val.tsv \
  --baseline-results <main>/eval_results.json \
  --baseline-seq-results <main>/eval_sequential_results.json \
  --baseline-predictions <main>/predictions.json
```

The sequential metrics are computed by the same code for both models. The image-level ones are not:
RF-DETR's come from rfdetr's evaluator (torchmetrics mAP, precision and recall at the best-F1
confidence), YOLO's from ultralytics `val`, so compare them with care.

## Recipe

These are rfdetr's own training defaults (the same as the square 1024² leaderboard run); only the
input shape changes:
- learning rate 1e-4 for the head and 1.5e-4 for the encoder, with per-layer decay 0.8 and
  per-component decay 0.7;
- weight decay 1e-4, gradient clipping at 0.1;
- EMA 0.993 (tau 100);
- effective batch 16 (2 × 8 gradient accumulation);
- 100 epochs, early stopping after 20 epochs without improvement, seed 42;
- multi-scale jitter of the short side, applied per image, so frames stay 16:9.

## Code

- `src/rfdetr_nano_resolution/rfdetr_patches.py` patches rfdetr 1.7.1 so rectangular inputs work:
  - rfdetr's rectangular resize otherwise forces every frame to a 1333 px long side, ignoring
    `resolution` and multi-scale (patched in both rfdetr's COCO and YOLO loaders);
  - positional embeddings are baked in for a fixed ONNX shape.
- `supervise.py` restarts training from `last.ckpt` after a native crash.
- Metrics are logged to MLflow in the repository's `runs/mlflow` (experiment `rfdetr`), next to the
  YOLO runs: `make mlflow_start` from the repository root. They are also in `metrics.csv` in the
  output folder.
- `carbon.py` is a link to the parent project's `pyro_train/carbon.py`: CodeCarbon measures every
  training and writes `emissions.json` next to the weights, uploaded to `EMISSIONS_S3_URI` when set.
- `shapes.py` computes the input shape from the frame size and short side.
- Tests: `uv run pytest`.

## ONNX model I/O

- Input `input` [1,3,576,1024]: RGB, scaled to [0,1], resized to 576×1024, ImageNet mean/std.
- `dets` [1,300,4]: boxes as normalised cx, cy, w, h.
- `labels` [1,300,2]: logits. Apply a sigmoid; smoke is column 0.
- No NMS is needed.
