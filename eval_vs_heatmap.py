"""Score the YOLO model the way my_model/test_heatmap.py scores the heatmap model.

    python eval_vs_heatmap.py                  # the newest YOLO model
    python eval_vs_heatmap.py --model data/runs/fish-2/weights/best.pt

Same pictures (those from 11-29 with a fish) and same measures. YOLO looks at its
own tank crop; the center of its box is then moved into the heatmap model's crop
(crop_by_tank in imag_tools.py), so both are measured in the same 320-pixel
picture. Its surest box is taken however low the confidence, because the heatmap
model has to give an answer for every picture.
"""

import argparse
import os
from pathlib import Path

import cv2
import torch

from evaluate import trained_videos
from imag_tools import crop_by_tank
from my_model.dataset import GRID, SIZE, load_fish
from tank import crop_image, to_full_frame
from train import crop_settings, newest_model, window_for

TRAIN_DAYS = ["20261126", "20261127", "20261128"]
TEST_DAY = "20261129"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: the newest YOLO model")
    args = parser.parse_args()

    model_path = args.model or newest_model()
    crop = crop_settings(model_path)
    days = sorted({video[:8] for video in trained_videos(model_path)})
    if TEST_DAY in days:
        raise SystemExit(f"{model_path} was trained on {TEST_DAY}, the test day.")
    print(f"Model: {model_path}")
    print(f"trained on {', '.join(days)}")
    if days != TRAIN_DAYS:
        print(f"Note: the heatmap model trains on {', '.join(TRAIN_DAYS)}.")

    _, new_targets, new_wanted, new_paths = load_fish(TEST_DAY)
    print(f"{len(new_paths)} pictures for testing.")

    # Never let Ultralytics install packages on its own.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    # YOLO's guesses in pixels of the heatmap model's 320 picture; far outside if
    # it gives no box.
    guess = torch.full((len(new_paths), 2), -10000.0)
    answered = torch.zeros(len(new_paths), dtype=torch.bool)
    for i, path in enumerate(new_paths):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        window = window_for(path, width, height, crop["margin"])
        picture = crop_image(image, window, crop["size"])
        boxes = model.predict(
            picture, imgsz=crop["size"], conf=0.001, max_det=1, verbose=False
        )[0].boxes
        if len(boxes):
            # YOLO's box in the full frame, then its center in the heatmap's crop
            x1, y1, x2, y2 = to_full_frame(boxes.xyxy[0].tolist(), window, crop["size"])
            _, (crop_top, _, crop_left, crop_right) = crop_by_tank(path.stem, SIZE)
            center = torch.tensor([(x1 + x2) / 2 - crop_left, (y1 + y2) / 2 - crop_top])
            guess[i] = center * SIZE / (crop_right - crop_left)
            answered[i] = True

    # From here on, the same measures as test_heatmap.py.
    column, row = (guess / SIZE * GRID).long().clamp(0, GRID - 1).unbind(dim=1)
    best = row * GRID + column
    distance = (guess - new_targets * SIZE).norm(dim=1)  # how far from your label

    if not answered.all():
        print("pictures with no box at all:", (~answered).sum().item())
    print("exact cell:", ((best == new_wanted) & answered).sum().item())
    print(
        "within 20 pixels:",
        (distance < 20).sum().item(),
        " median:",
        distance.median().item(),
    )

    # for comparison: always guess the average position of the training pictures
    _, targets, _, _ = load_fish(TRAIN_DAYS)
    baseline = (targets.mean(0) * SIZE - new_targets * SIZE).norm(dim=1)
    print(
        "baseline within 20:",
        (baseline < 20).sum().item(),
        " median:",
        baseline.median().item(),
    )


if __name__ == "__main__":
    main()
