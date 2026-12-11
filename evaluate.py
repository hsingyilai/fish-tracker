"""Score a trained model on videos it was not trained on.

    python evaluate.py 20261206          # every video whose name starts like that
    python evaluate.py 20261126_105333   # one video
    python evaluate.py 20261126 --model data/runs/fish/weights/best.pt

Each frame is cropped around the tank and labeled by load_fish in imag_tools.py,
as in training. The model's box on that crop is scored with overlap() from the
same file, the rule the heatmap network is scored with: the fish counts as found
if the box overlaps your label by half or more (IoU). Models trained on another
crop, such as those from before train.py used crop_by_tank, are refused. Add
--save-mistakes to keep pictures of what the model got wrong (the crop it saw),
with your label in green and its box in red.
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import cv2

from imag_tools import LabelOnGrid, load_fish, overlap
from train import (
    CROP_MARGIN,
    RUNS_DIR,
    TRAINED_ON,
    crop_settings,
    labeled_images,
    newest_model,
)

GRID = 40  # imag_tools writes a box as a cell plus offsets; any grid gives the same score

OUTCOMES = ("found", "missed", "off_target", "quiet", "false_box")
MISTAKES = ("missed", "off_target", "false_box")


def trained_videos(model_path):
    """The videos the model learned from, as listed by train.py."""
    listing = model_path.resolve().parent.parent / TRAINED_ON
    if not listing.exists():
        raise SystemExit(
            f"Cannot tell which videos {model_path} was trained on "
            f"({TRAINED_ON} is missing). Train a model with train.py."
        )
    return set(listing.read_text().splitlines())


def box_to_label(box, size, grid):
    """A (left, top, right, bottom) box on the crop, as the LabelOnGrid that overlap() compares."""
    left, top, right, bottom = (value * grid / size for value in box)  # in cells
    x, y = (left + right) / 2, (top + bottom) / 2
    column = min(max(int(x), 0), grid - 1)
    row = min(max(int(y), 0), grid - 1)
    return LabelOnGrid(grid * row + column, x - column, y - row, right - left, bottom - top)


def label_to_box(label, size, grid):
    """A LabelOnGrid as a (left, top, right, bottom) box in the pixels of the crop."""
    cell = size / grid
    row, column = divmod(label.N, grid)
    center_x, center_y = (column + label.dx) * cell, (row + label.dy) * cell
    half_width, half_height = label.width * cell / 2, label.height * cell / 2
    return (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )


def judge(truth, guesses, size, grid):
    """What happened on one image: a box counts if it overlaps the label by half or more."""
    if truth.N == -1:
        return "false_box" if guesses else "quiet"
    if any(overlap(guess, truth, size, grid) for guess in guesses):
        return "found"
    return "off_target" if guesses else "missed"


def report(name, counts):
    fish = counts["found"] + counts["missed"] + counts["off_target"]
    empty = counts["quiet"] + counts["false_box"]
    print(
        f"{name}: fish found in {counts['found']} of {fish} "
        f"({counts['missed']} missed, {counts['off_target']} off target); "
        f"false box in {counts['false_box']} of {empty} without fish"
    )


def save_mistake(path, image, truths, guesses):
    for boxes, colour in ((truths, (0, 255, 0)), (guesses, (0, 0, 255))):
        for left, top, right, bottom in boxes:
            cv2.rectangle(
                image,
                (round(left), round(top)),
                (round(right), round(bottom)),
                colour,
                2,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", help="video names, or how they start")
    parser.add_argument("--model", type=Path, help="default: the newest best.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence cutoff")
    parser.add_argument("--save-mistakes", action="store_true")
    args = parser.parse_args()

    model_path = args.model or newest_model()
    if not model_path.exists():
        raise SystemExit(f"No model at {model_path}")
    crop = crop_settings(model_path)
    if crop["margin"] != CROP_MARGIN:
        raise SystemExit(
            f"{model_path} was trained on a {crop['margin']} crop, but crop_by_tank "
            f"cuts {CROP_MARGIN}. Train a new model with train.py."
        )
    size = crop["size"]
    videos = labeled_images(args.videos)
    used = sorted(set(videos) & trained_videos(model_path))
    if used:
        raise SystemExit(
            f"This model was trained on: {', '.join(used)}. Name only other videos."
        )

    # Never let Ultralytics install packages on its own.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    print(f"Model: {model_path}")
    model = YOLO(str(model_path))
    run = model_path.resolve().parent.parent.name
    mistake_dir = RUNS_DIR / "eval" / f"{run}_{datetime.now():%Y%m%d_%H%M%S}"
    total = dict.fromkeys(OUTCOMES, 0)

    for name, images in videos.items():
        counts = dict.fromkeys(OUTCOMES, 0)
        pictures = load_fish([name], size, GRID)  # crops and labels, in the order of images
        if len(pictures) != len(images):
            raise SystemExit(
                f"{name}: {len(images)} labeled images, but load_fish gave {len(pictures)}."
            )
        for path, (picture, truth) in zip(images, pictures):
            found = model.predict(
                picture,
                imgsz=size,
                conf=args.conf,
                max_det=1,
                verbose=False,
            )[0].boxes.xyxy.tolist()
            guesses = [box_to_label(box, size, GRID) for box in found]
            outcome = judge(truth, guesses, size, GRID)
            counts[outcome] += 1
            if args.save_mistakes and outcome in MISTAKES:
                truths = [label_to_box(truth, size, GRID)] if truth.N != -1 else []
                save_mistake(
                    mistake_dir / f"{outcome}_{path.name}", picture.copy(), truths, found
                )
        report(name, counts)
        for key in OUTCOMES:
            total[key] += counts[key]

    if len(videos) > 1:
        report("All", total)
    if mistake_dir.exists():
        print(f"Mistakes saved in {mistake_dir}")


if __name__ == "__main__":
    main()
