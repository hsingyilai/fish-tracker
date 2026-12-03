"""Load labeled pictures, ready for training and testing.

    from dataset import load_empty, load_fish

    inputs, targets, wanted, paths = load_fish(["20261126", "20261127"], count=10)
    empty_inputs, empty_paths = load_empty("20261128")  # pictures without a fish

The pictures are cut out and shrunk by crop_by_tank, and the answers come from
get_fish_target, both in imag_tools.py. Put your script in this folder and run it
from here:
    ../.venv/Scripts/python practice.py
"""

import sys
from pathlib import Path

import torch

# imag_tools.py lives one folder up, so tell Python to look there too.
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from imag_tools import EXTRA_MARGIN_RATIO, crop_by_tank, get_fish_target

GRID = 40  # 40 x 40 cells, each 8 x 8 pixels
SIZE = 320  # the pictures are SIZE x SIZE pixels
# crop_by_tank's square around the tank, for cropping camera frames the same way
MARGIN = 1 + 2 * EXTRA_MARGIN_RATIO
FRAME_DIR = PROJECT / "data" / "frames"
LABEL_DIR = PROJECT / "data" / "labels"


def to_input(picture):
    """A cropped picture (SIZE x SIZE x 3, values 0 to 255) -> 3 x SIZE x SIZE, 0 to 1."""
    return torch.from_numpy(picture).permute(2, 0, 1).float() / 255


def labeled_paths(dates, has_fish, count):
    """The labeled picture files of those dates that do, or do not, have a fish."""
    if isinstance(dates, str):
        dates = [dates]
    paths = [
        FRAME_DIR / f"{label.stem}.jpg"
        for label in sorted(LABEL_DIR.glob("*.txt"))
        if label.stem.startswith(tuple(dates))
        # an empty label file means no fish
        and bool(label.read_text().strip()) == has_fish
    ]
    if not paths:
        raise ValueError("there are no such pictures on those dates")
    if count is None:
        return paths
    if 0 < count <= len(paths):  # spread evenly over all of them
        return [paths[i * len(paths) // count] for i in range(count)]
    raise ValueError(f"count must be 1 to {len(paths)}, or None for all")


def load_empty(dates, count=None):
    """Pictures without a fish, to check whether a model can say "no fish".

    dates and count work as in load_fish. Returns two things, in the same order:
        inputs: N x 3 x 320 x 320, prepared exactly like those of load_fish
        paths: list of the N picture files
    """
    paths = labeled_paths(dates, has_fish=False, count=count)
    pictures = [to_input(crop_by_tank(path.stem, SIZE)[0]) for path in paths]
    return torch.stack(pictures), paths


def load_fish(dates, count=None):
    """Pictures that have a fish, from the videos of the given dates.

    dates: one date or a list of them, such as ["20261126", "20261127"]
    count: how many pictures, spread evenly over all of them; None means all

    Returns four things. N is the number of pictures, and all four list the pictures in the same order:
        inputs: N x 3 x 320 x 320, values 0 to 1 (colors in blue, green, red order)
        targets: N x 2, fish center (x, y) as fractions of the picture
        wanted: N values, one per picture: the index of the grid cell holding the center. A picture has GRID x GRID = 1600 cells, so an index is 0 to 1599.
        paths: list of the N picture files
    """
    paths = labeled_paths(dates, has_fish=True, count=count)
    pictures, answers = [], []
    for path in paths:
        picture, crop_range = crop_by_tank(path.stem, SIZE)
        pictures.append(to_input(picture))
        answers.append(get_fish_target(path.stem, crop_range, GRID))

    answers = torch.tensor(answers)  # N x 5: cell, dx, dy, width, height
    wanted = answers[:, 0].long()
    row, column = wanted // GRID, wanted % GRID
    # the center counted in cells, then as a fraction of the picture
    targets = torch.stack([column + answers[:, 1], row + answers[:, 2]], dim=1) / GRID
    return torch.stack(pictures), targets, wanted, paths
