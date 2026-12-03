"""
A model that use a heatmap to learn the fish's location, and also
dx, dy, height, width of the label. The output is grid x grid x 5 channels,
channel 0 was used to decide the fish's location with heatmap, the correct
grid will have its other channels match the dx, dy, width and height, while
the last 4 channels of other grids does not contribute to the loss function.
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imag_tools import load_fish_only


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


MODEL_FILE = Path(__file__).resolve().parent / "my_model_data" / "heatmap_box.pt"

if __name__ == "__main__":
    # control the initial random parameters, GPU rounding can still give different results
    torch.manual_seed(0)

    model = make_model()

    img_target_list = load_fish_only(["20261126", "20261127", "20261128"], 320, 40)
    print(f"{len(img_target_list)} pictures for training.")

    img_list = [img_target.scal_img for img_target in img_target_list]
    target_list = [img_target.label_on_grid for img_target in img_target_list]

    # stack the list into an array with one more dimension, then reorder to batch, channels, height, width
    images = torch.from_numpy(np.stack(img_list)).permute(0, 3, 1, 2).float() / 255

    # from_numpy is faster, but labels are not numpy
    targets = torch.tensor(target_list)  # N, dx, dy, width, height

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    loader = DataLoader(TensorDataset(images, targets), batch_size=16, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)

    for epoch in range(1, 301):
        if epoch == 71:
            optimizer.param_groups[0]["lr"] = 0.003  # smaller steps to settle

        # keep track of average loss
        total_grid = 0.0
        total_dxdy = 0.0
        total_wh = 0.0
        for b_image, b_target in loader:  # 16 pictures at a time, b stands for batch
            b_image = b_image.to(device)  # move only this batch to the GPU
            b_target = b_target.to(device)

            b_target_grid = b_target[:, 0].long()
            b_target_dx = b_target[:, 1]
            b_target_dy = b_target[:, 2]
            b_target_width = b_target[:, 3]
            b_target_height = b_target[:, 4]

            b_out = model(b_image)  # [batches, channels, grid, grid]
            b_out_grid = b_out[:, 0, :, :].flatten(1)

            rows = torch.arange(len(b_image), device=device)  # 0, 1, ..., 15

            b_out_dx = b_out[:, 1, :, :].flatten(1)[rows, b_target_grid]
            b_out_dy = b_out[:, 2, :, :].flatten(1)[rows, b_target_grid]
            b_out_width = b_out[:, 3, :, :].flatten(1)[rows, b_target_grid]
            b_out_height = b_out[:, 4, :, :].flatten(1)[rows, b_target_grid]

            loss_grid = nn.functional.cross_entropy(b_out_grid, b_target_grid)
            loss_dxdy = (
                (b_out_dx - b_target_dx) ** 2 + (b_out_dy - b_target_dy) ** 2
            ).mean()
            loss_wh = (
                (b_out_width - b_target_width) ** 2
                + (b_out_height - b_target_height) ** 2
            ).mean()

            loss = loss_grid + loss_dxdy + loss_wh

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_grid += loss_grid.item() * len(b_image)
            total_dxdy += loss_dxdy.item() * len(b_image)
            total_wh += loss_wh.item() * len(b_image)

        if epoch % 10 == 0:
            print(
                f"epoch: {epoch}",
                f"average loss_grid {total_grid / len(img_list):.3f}",
                f"average loss_dxdy {total_dxdy / len(img_list):.3f}",
                f"average loss_wh {total_wh / len(img_list):.3f}",
            )

    MODEL_FILE.parent.mkdir(exist_ok=True)  # make the folder if it is not there yet
    torch.save(model.state_dict(), MODEL_FILE)  # the weights only, not the code
    print(f"saved {MODEL_FILE}")
