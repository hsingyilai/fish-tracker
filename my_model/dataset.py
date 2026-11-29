"""Load pictures with a fish, ready for training.

    from dataset import load_fish

    inputs, targets, wanted, paths = load_fish(["20261126", "20261127"], count=10)

Put your script in this folder and run it from here:
    ../.venv/Scripts/python practice.py
"""

import sys
from pathlib import Path

import cv2
import torch

# tank.py and train.py live one folder up, so tell Python to look there too.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tank import crop_image
from train import SIZE, crop_label, label_for, labeled_images, window_for

GRID = 40  # 40 x 40 cells, each 8 x 8 pixels


def load_one(path):
    """One picture file -> (input tensor, fish center)."""
    image = cv2.imread(str(path))
    height, width = image.shape[:2]
    window = window_for(path, width, height)  # where the tank is
    picture = crop_image(image, window, SIZE)  # cut out and shrink to 320 x 320
    label = crop_label(label_for(path).read_text(), window, width, height, path.name)
    _, x, y, w, h = map(float, label.split())  # fish center as fractions, 0 to 1
    tensor = torch.from_numpy(picture).permute(2, 0, 1).float() / 255
    return tensor, torch.tensor([x, y])


def load_fish(dates, count=None):
    """Pictures that have a fish, from the videos of the given dates.

    dates: one date or a list of them, such as ["20261126", "20261127"]
    count: how many pictures, spread evenly over all of them; None means all

    Returns four things. N is the number of pictures, and all four list the
    pictures in the same order:
        inputs   N x 3 x 320 x 320, values 0 to 1 (colors in blue, green, red order)
        targets  N x 2, fish center (x, y) as fractions of the picture
        wanted   N values, one per picture: the index of the grid cell holding the
                 center. A picture has GRID x GRID = 1600 cells, so an index is
                 0 to 1599.
        paths    list of the N picture files
    """
    if isinstance(dates, str):
        dates = [dates]
    with_fish = [
        path
        for images in labeled_images(dates).values()
        for path in images
        if label_for(path).read_text().strip()  # an empty label file means no fish
    ]
    if count is None:
        paths = with_fish
    elif 0 < count <= len(with_fish):
        paths = [with_fish[i * len(with_fish) // count] for i in range(count)]
    else:
        raise ValueError(f"count must be 1 to {len(with_fish)}, or None for all")

    examples = [load_one(path) for path in paths]
    inputs = torch.stack([picture for picture, target in examples])
    targets = torch.stack([target for picture, target in examples])

    cells = (targets * GRID).long().clamp(0, GRID - 1)  # column and row
    wanted = cells[:, 1] * GRID + cells[:, 0]  # counted row by row
    return inputs, targets, wanted, paths
