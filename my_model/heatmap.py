"""The heatmap network: a 320 x 320 picture in, a 40 x 40 grid of scores out.

Used by train_heatmap.py and test_heatmap.py, so both build the same network.
"""

from pathlib import Path

from torch import nn

# Where the trained weights are saved (git ignores this folder).
MODEL_FILE = Path(__file__).resolve().parent / "my_model_data" / "heatmap.pt"


def block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def make_model():
    """A new network with random weights."""
    return nn.Sequential(
        block(3, 16),  # 320 -> 160
        block(16, 32),  # 160 -> 80
        block(32, 64),  # 80 -> 40, the size of the grid
        nn.Conv2d(64, 1, kernel_size=1),  # 64 numbers per cell -> 1 score
    )
