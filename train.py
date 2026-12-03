"""Train the fish detector on the videos you name.

    python train.py 20261127_09 20261127_1   # video names, or how they start

For every labeled frame of those videos: cut a square around the tank and shrink
it to --size pixels (crop_by_tank in imag_tools.py, from the video's checked
corners), and move the fish label to match. Then train on those pictures. Nothing is held out; to find out how good
the model is, run evaluate.py on other videos.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2

from imag_tools import EXTRA_MARGIN_RATIO, crop_by_tank
from tank import DATA_DIR, MARGIN, crop_window, read_corners, tank_label_for

CROP_MARGIN = 1 + 2 * EXTRA_MARGIN_RATIO  # the square crop_by_tank cuts, per tank
DATASET_DIR = DATA_DIR / "dataset"  # rebuilt on every run
MODEL_DIR = DATA_DIR / "models"
RUNS_DIR = DATA_DIR / "runs"
TRAINED_ON = "trained_on.txt"  # the list of videos, kept in each run folder
CROP_INFO = "crop.json"  # the crop settings, kept in each run folder
SIZE = 320  # width and height of the picture the model sees


def label_for(image):
    return DATA_DIR / "labels" / f"{image.stem}.txt"


def labeled_images(wanted):
    """The labeled images of the named videos, as {video name: [images]}.

    Each name may be a whole video name or just its beginning. Every video must
    have its tank corners checked.
    """
    videos = {}
    for image in sorted((DATA_DIR / "frames").glob("*.jpg")):
        videos.setdefault(image.stem.rsplit("_", 1)[0], []).append(image)

    chosen = set()
    for name in wanted:
        matches = [v for v in videos if v.startswith(Path(name).stem)]
        if not matches:
            raise SystemExit(f"No images from a video starting with {name}")
        chosen.update(matches)

    result = {}
    for video in sorted(chosen):
        labeled = [p for p in videos[video] if label_for(p).exists()]
        if len(labeled) < len(videos[video]):
            print(f"{video}: skipping {len(videos[video]) - len(labeled)} unlabeled images")
        if labeled:
            result[video] = labeled
    if not result:
        raise SystemExit("None of those images are labeled. Run label.py first.")
    unchecked = [v for v, images in result.items() if not tank_label_for(images[0]).exists()]
    if unchecked:
        raise SystemExit(
            f"Check the tank first (python check_tank.py): {', '.join(unchecked)}"
        )
    return result


def newest_model():
    models = sorted(
        (p for p in RUNS_DIR.glob("fish*/weights/best.pt")
         if (p.parent.parent / CROP_INFO).exists()),
        key=lambda p: p.stat().st_mtime,
    )
    if not models:
        raise SystemExit("No trained model found. Run train.py first.")
    return models[-1]


def crop_settings(model_path):
    """The crop a model was trained with, so it can be given the same."""
    info = model_path.resolve().parent.parent / CROP_INFO
    if not info.exists():
        raise SystemExit(f"{model_path} was not made by train.py ({CROP_INFO} is missing).")
    return json.loads(info.read_text())


def window_for(image_path, width, height, margin=MARGIN):
    """The crop square for a frame, from its video's checked corners."""
    corners = read_corners(tank_label_for(image_path), width, height)
    return crop_window(corners, width, height, margin)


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
            raise SystemExit(f"{name}: the fish is outside the crop. Check its tank corners.")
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
            height, width = cv2.imread(str(path)).shape[:2]  # for moving the label
            picture, (top, _, left, right) = crop_by_tank(path.stem, size)
            window = (left, top, right - left)
            text = crop_label(label_for(path).read_text(), window, width, height,
                              path.name)
            cv2.imwrite(str(image_dir / f"{path.stem}.png"), picture)
            (label_dir / f"{path.stem}.txt").write_text(text)
            fish += bool(text)
        print(f"{video}: {len(images)} images, {fish} with a fish")
        total += len(images)
        with_fish += fish
    print(f"Training on {len(videos)} videos: {total} images, {with_fish} with a fish")
    if not with_fish:
        raise SystemExit("There is no fish in these images. Name other videos.")

    # Ultralytics insists on a "val" entry. It points at the training images,
    # and training runs with val=False, so nothing is chosen by validation.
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
    config = prepare_dataset(videos, args.size)

    # Never let Ultralytics install packages on its own.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see the GPU. Check that the CUDA build is installed.")
    settings.update({"sync": False})  # turn off Ultralytics usage analytics

    # Downloaded weights land in the working directory, so keep them under data/.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL_DIR)

    model = YOLO("yolo26n.pt")
    model.train(
        data=str(config), epochs=args.epochs, imgsz=args.size, batch=args.batch,
        device=0, workers=2, seed=0, project=str(RUNS_DIR), name="fish",
        val=False,
    )
    run = Path(model.trainer.save_dir)
    (run / TRAINED_ON).write_text("".join(f"{video}\n" for video in videos))
    (run / CROP_INFO).write_text(json.dumps({"size": args.size, "margin": CROP_MARGIN}))
    print(f"\nModel: {model.trainer.best}")
    print("Any scores printed above come from the training images: ignore them.")
    print("Score the model on other videos with: python evaluate.py <video names>")


if __name__ == "__main__":
    main()
