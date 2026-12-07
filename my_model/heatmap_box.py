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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from imag_tools import LabelOnGrid

MODEL_FILE = Path(__file__).resolve().parent / "my_model_data" / "heatmap_box.pt"

SIZE = 320  # crop and shrink the image to size x size
GRID = 40  # the final output is grid x grid
CUTOFF = 0.4  # minimum probability to report a fish


def block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(
            channels_in, channels_out, kernel_size=3, padding=1
        ),  # image size unchanged
        nn.ReLU(),
        nn.MaxPool2d(2),  # a quarter of pixels left
    )


def make_model():
    return nn.Sequential(
        block(3, 16),  # 320x320 -> 160x160
        block(16, 32),  # 160x160 -> 80x80
        block(32, 64),  # 80x80 -> 40x40, need to match the size of the grid
        nn.Conv2d(64, 5, kernel_size=1),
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
