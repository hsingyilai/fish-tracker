"""
A model that use a heatmap to learn the fish's location, and also
dx, dy, height, width of the label. The output is grid x grid x 5 channels,
channel 0 was used to decide the fish's location with heatmap, the correct
grid will have its channel 1,2,3 and 4 match the dx, dy, width and height, respectively,
while the last 4 channels of other grids does not mean anything.
"""

from torch import nn
from pathlib import Path

MODEL_FILE = Path(__file__).resolve().parent / "my_model_data" / "heatmap_box.pt"

SIZE = 320  # crop and shrink the image to size x size
GRID = 40  # the final output is grid x grid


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
