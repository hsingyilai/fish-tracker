"""Score a train_2.py model on videos it was not trained on.

    python evaluate_2.py 20261126

Each frame is cropped exactly as in training. The model's box is then moved back
onto the full frame and judged by the same rule as evaluate.py, so the two
scores can be compared.
"""

import argparse
import json
import os
from pathlib import Path

import cv2

from evaluate import OUTCOMES, judge, read_boxes, report, trained_videos
from train import RUNS_DIR, label_for, labeled_images
from train_2 import CROP_INFO, RUN_NAME, crop_image, crop_window


def newest_model():
    models = sorted(
        RUNS_DIR.glob(f"{RUN_NAME}*/weights/best.pt"), key=lambda p: p.stat().st_mtime
    )
    if not models:
        raise SystemExit("No cropped model yet. Run train_2.py first.")
    return models[-1]


def to_full_frame(box, window, size):
    """A (left, top, right, bottom) box on the small crop, in full-frame pixels."""
    left, top, side = window
    scale = side / size
    x1, y1, x2, y2 = box
    return (left + x1 * scale, top + y1 * scale, left + x2 * scale, top + y2 * scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", help="video names, or how they start")
    parser.add_argument("--model", type=Path, help="default: the newest cropped model")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence cutoff")
    args = parser.parse_args()

    model_path = args.model or newest_model()
    info_path = model_path.resolve().parent.parent / CROP_INFO
    if not info_path.exists():
        raise SystemExit(f"{model_path} was not made by train_2.py. Use evaluate.py.")
    info = json.loads(info_path.read_text())
    videos = labeled_images(args.videos)
    used = sorted(set(videos) & trained_videos(model_path))
    if used:
        raise SystemExit(
            f"This model was trained on: {', '.join(used)}. Name only other videos."
        )

    # Never let Ultralytics install packages on its own.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    print(f"Model: {model_path} (input {info['size']} pixels)")
    model = YOLO(str(model_path))
    total = dict.fromkeys(OUTCOMES, 0)

    for name, images in videos.items():
        counts = dict.fromkeys(OUTCOMES, 0)
        for path in images:
            image = cv2.imread(str(path))
            height, width = image.shape[:2]
            window = crop_window(path, width, height, info["margin"])
            small = crop_image(image, window, info["size"])
            boxes = model.predict(
                small, imgsz=info["size"], conf=args.conf, max_det=1, verbose=False
            )[0].boxes.xyxy.tolist()
            guesses = [to_full_frame(box, window, info["size"]) for box in boxes]
            counts[judge(read_boxes(label_for(path), width, height), guesses)] += 1
        report(name, counts)
        for key in OUTCOMES:
            total[key] += counts[key]

    if len(videos) > 1:
        report("All", total)


if __name__ == "__main__":
    main()
