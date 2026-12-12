"""
A model that use a heatmap to learn the fish's location, and also
dx, dy, height, width of the label. The output is grid x grid x 5 channels,
channel 0 was used to decide the fish's location with heatmap, the correct
grid will have its channel 1,2,3 and 4 match the dx, dy, width and height, respectively,
while the last 4 channels of other grids does not mean anything.
"""

import torch
from torch import nn
from pathlib import Path
import sys
import numpy as np
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from imag_tools import LabelOnGrid, ImageTarget

MODEL_FILE = Path(__file__).resolve().parent / "my_model_data" / "heatmap.pt"
TEST_MODEL_FILE = Path(__file__).resolve().parent / "my_model_data" / "heatmap1.pt"
CONTROL_MODEL_FILE = Path(__file__).resolve().parent / "my_model_data" / "heatmap0.pt"

SIZE = 320  # crop and shrink the image to size x size
GRID = 40  # the final output is grid x grid
CUTOFF = 0.4  # probability need to be higher than this to report fish


def block(channels_in, channels_out, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            channels_in,
            channels_out,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        ),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def make_model():
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1, stride=2),
        nn.ReLU(),
        block(8, 16, 2),
        block(16, 32, 2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 5, kernel_size=1),
    )


def make_test_model():
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1, stride=2),
        nn.ReLU(),
        block(8, 16, 2),
        block(16, 32, 2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 5, kernel_size=1),
    )


def make_control_model():
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1, stride=2),
        nn.ReLU(),
        block(8, 16, 2),
        block(16, 32, 2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 5, kernel_size=1),
    )


def network_to_labels(output: torch.Tensor) -> list[LabelOnGrid]:
    """Turn the output of the network (N_batch x 5 x GRID x GRID) into the box position it predicts
    Args:
        output: Index within the batch, 5 channels, each with size GRID by GRID output from the network.

    Returns:
        The list of N, dx, dy, width and height of the prediction.
    """
    out_grids = output[:, 0, :, :]
    # the index of brightest cell per picture
    N_list = out_grids.flatten(1).argmax(dim=1).tolist()
    img_index = torch.arange(len(N_list))
    dx_list = output[:, 1, :, :].flatten(1)[img_index, N_list].tolist()
    dy_list = output[:, 2, :, :].flatten(1)[img_index, N_list].tolist()
    width_list = output[:, 3, :, :].flatten(1)[img_index, N_list].tolist()
    height_list = output[:, 4, :, :].flatten(1)[img_index, N_list].tolist()

    return [
        LabelOnGrid(*values)
        for values in zip(N_list, dx_list, dy_list, width_list, height_list)
    ]


class LabelOnGridP(NamedTuple):
    """Holds the label in a format for processed frame with grid, using probability distribution for position"""

    prob: (
        np.ndarray
    )  # Probability of fish in a grid cell, ordered from left to right then go down.
    dx: float  # Fish's fractional position from left to right inside the grid, 0 if no fish.
    dy: float  # Fish's fractional position from top to bottom inside the grid, 0 if no fish.
    width: float  # Width of the labeled box in unit of grid, 0 if no fish.
    height: float  # Height of the labeled box in unit of grid, 0 if no fish.


def prob_target(img_tar: ImageTarget) -> LabelOnGridP:
    """Turns the position part to a probability distribution
    Args:
        img_tar: holding the scaled image and target labels, but we only need the labels.

    Returns:
        Probability distribution of position, 1/ GRID^2 for no fish, 1, and zeros for having fish.
    """
    target = img_tar.label_on_grid
    if target.N == -1:
        prob = np.full(GRID**2, 1 / GRID**2, dtype=np.float32)
    else:
        prob = np.zeros(GRID**2, dtype=np.float32)
        prob[target.N] = 1.0

    return LabelOnGridP(prob, target.dx, target.dy, target.width, target.height)
