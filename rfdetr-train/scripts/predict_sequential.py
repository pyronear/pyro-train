"""Per-frame RF-DETR predictions on a sequential dataset, as YOLO label files.

Same input and output layout as the parent project's ``predict_sequential.py``,
so its ``optimize_sequential.py`` and ``copy_failures.py`` score RF-DETR
unchanged:

    <data-dir>/{wildfire,fp}/<sequence>/images/*.jpg
    -> <labels-dir>/{wildfire,fp}/<sequence>/labels/<frame>.txt

one ``0 cx cy w h conf`` line per detection (normalized), empty if none.
Frames are resized to the deployment shape, as in the ONNX export.

    uv run python scripts/predict_sequential.py \
        --checkpoint data/02_models/rfdetr/best/checkpoint_best_total.pth \
        --short-side 576 --data-dir data/sequential_test/test \
        --labels-dir data/03_reporting/rfdetr/sequential/predictions_labels_test
"""

import argparse
import shutil
from pathlib import Path

from PIL import Image
from rfdetr import RFDETRNano

from rfdetr_nano_resolution.shapes import rect_shape


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--short-side", type=int, required=True)
    p.add_argument("--frame-width", type=int, default=1280)
    p.add_argument("--frame-height", type=int, default=720)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--labels-dir", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=15)
    # Same floor as the YOLO predictions; the engine grid search sets the real one.
    p.add_argument("--conf", type=float, default=0.05)
    args = p.parse_args()

    shape = rect_shape(args.frame_width, args.frame_height, args.short_side)
    model = RFDETRNano.from_checkpoint(
        str(args.checkpoint), resolution=args.short_side, num_classes=1
    )
    shutil.rmtree(args.labels_dir, ignore_errors=True)
    for category in ("wildfire", "fp"):
        for seq in sorted(
            d for d in (args.data_dir / category).iterdir() if d.is_dir()
        ):
            images = seq / "images"
            frames = sorted(images.glob("*.jpg")) + sorted(images.glob("*.png"))
            frames = frames[: args.max_frames]
            if not frames:
                continue
            pil = [Image.open(f).convert("RGB") for f in frames]
            dets = model.predict(pil, threshold=args.conf, shape=shape)
            out = args.labels_dir / category / seq.name / "labels"
            out.mkdir(parents=True, exist_ok=True)
            for frame, img, d in zip(frames, pil, dets, strict=True):
                w, h = img.size
                lines = [
                    f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                    f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f} {c:.6f}\n"
                    for (x1, y1, x2, y2), c in sorted(
                        zip(d.xyxy, d.confidence, strict=True), key=lambda t: -t[1]
                    )
                ]
                (out / f"{frame.stem}.txt").write_text("".join(lines))


if __name__ == "__main__":
    main()
