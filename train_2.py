"""Train the fish detector on tank crops, to test "crop first".

    python train_2.py 20261127_09 20261127_1   # video names, or how they start

For every labeled frame of those videos:
  1. load the frame,
  2. look up where the tank is in that video (its checked tank label),
  3. cut a square around the tank, shrink it to --size pixels, and move the fish
     label to match;
then train on those pictures. Score the result with evaluate_2.py, which crops
the same way.
"""

import argparse
import json
import os
import shutil

import cv2

from label_tank import read_corners, tank_label_for
from train import (DATA_DIR, MODEL_DIR, RUNS_DIR, TRAINED_ON, label_for,
                   labeled_images)

DATASET_DIR = DATA_DIR / "dataset_crop"  # rebuilt on every run
CROP_INFO = "crop.json"  # the crop settings, kept in each run folder
RUN_NAME = "crop"  # not "fish": live.py and evaluate.py must not pick these up
SIZE = 320  # width and height of the picture the network sees
MARGIN = 1.15  # side of the square, as a multiple of the tank's longer side


def crop_window(frame, width, height, margin=MARGIN):
    """(left, top, side) of the square around the tank in this frame's video."""
    label = tank_label_for(frame)
    if not label.exists():
        raise SystemExit(
            f"No checked tank label {label.name}. Run auto_tank.py, then check_tank.py."
        )
    xs, ys = zip(*read_corners(label, width, height))
    longer = max(max(xs) - min(xs), max(ys) - min(ys))
    side = min(round(longer * margin), width, height)
    left = round((min(xs) + max(xs) - side) / 2)
    top = round((min(ys) + max(ys) - side) / 2)
    return min(max(left, 0), width - side), min(max(top, 0), height - side), side


def crop_image(image, window, size):
    left, top, side = window
    square = image[top:top + side, left:left + side]
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


def crop_label(text, window, width, height, name):
    """Fish label lines rewritten as fractions of the cropped square."""
    left, top, side = window
    lines = []
    for line in text.splitlines():
        _, cx, cy, w, h = map(float, line.split())
        x1 = max(((cx - w / 2) * width - left) / side, 0)
        x2 = min(((cx + w / 2) * width - left) / side, 1)
        y1 = max(((cy - h / 2) * height - top) / side, 0)
        y2 = min(((cy + h / 2) * height - top) / side, 1)
        if x2 <= x1 or y2 <= y1:
            raise SystemExit(f"{name}: the fish is outside the crop. Check its tank label.")
        lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
                     f"{x2 - x1:.6f} {y2 - y1:.6f}\n")
    return "".join(lines)


def prepare_dataset(videos, size):
    """Write the cropped pictures and labels in the layout Ultralytics expects."""
    shutil.rmtree(DATASET_DIR, ignore_errors=True)
    image_dir = DATASET_DIR / "images" / "train"
    label_dir = DATASET_DIR / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    total = with_fish = 0
    for video, images in videos.items():
        fish = 0
        for path in images:
            image = cv2.imread(str(path))  # 1. load the frame
            height, width = image.shape[:2]
            window = crop_window(path, width, height)  # 2. where is the tank
            small = crop_image(image, window, size)  # 3. crop and shrink
            text = crop_label(label_for(path).read_text(), window, width, height,
                              path.name)
            cv2.imwrite(str(image_dir / f"{path.stem}.png"), small)
            (label_dir / f"{path.stem}.txt").write_text(text)
            fish += bool(text)
        print(f"{video}: {len(images)} images, {fish} with a fish, "
              f"{window[2]}-pixel square shrunk to {size}")
        total += len(images)
        with_fish += fish
    print(f"Training on {len(videos)} videos: {total} images, {with_fish} with a fish")
    if not with_fish:
        raise SystemExit("There is no fish in these images. Name other videos.")

    # As in train.py: "val" is required but unused, because val=False.
    config = DATASET_DIR / "data.yaml"
    config.write_text(
        f"path: {json.dumps(DATASET_DIR.as_posix())}\n"
        "train: images/train\nval: images/train\nnames:\n  0: fish\n"
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", help="video names, or how they start")
    parser.add_argument("--size", type=int, default=SIZE, help="a multiple of 32")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.size % 32:
        raise SystemExit("--size must be a multiple of 32, such as 224, 320 or 416.")

    videos = labeled_images(args.videos)
    config = prepare_dataset(videos, args.size)  # 4. all the training frames

    # Never let Ultralytics install packages on its own.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see the GPU. Check that the CUDA build is installed.")
    settings.update({"sync": False})  # turn off Ultralytics usage analytics

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL_DIR)

    model = YOLO("yolo26n.pt")
    model.train(  # 5. train
        data=str(config), epochs=args.epochs, imgsz=args.size, batch=args.batch,
        device=0, workers=2, seed=0, project=str(RUNS_DIR), name=RUN_NAME,
        val=False,
    )
    run = model.trainer.save_dir
    (run / TRAINED_ON).write_text("".join(f"{video}\n" for video in videos))
    (run / CROP_INFO).write_text(json.dumps({"size": args.size, "margin": MARGIN}))
    print(f"\nModel: {model.trainer.best}")
    print("Any scores printed above come from the training images: ignore them.")
    print("Score the model on other videos with: python evaluate_2.py <video names>")


if __name__ == "__main__":
    main()
