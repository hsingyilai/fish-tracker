"""Test the trained heatmap_box model."""

from pathlib import Path
import numpy as np

import torch

from heatmap_box import MODEL_FILE, make_model, SIZE, GRID

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from imag_tools import load_fish_only

model = make_model()  # the same network, with random weights
# replace them with the trained ones
model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
model.eval()  # testing mode; makes no difference yet, but will with some layers

test_dates = ["20261129"]  # dates of videos used for testing.

img_target_list = load_fish_only(test_dates, SIZE, GRID)
print(f"{len(img_target_list)} pictures for testing.")

img_list = [img_target.scal_img for img_target in img_target_list]
target_list = [img_target.label_on_grid for img_target in img_target_list]

# stack the list into an array with one more dimension, then reorder to images, channels, height, width
images = torch.from_numpy(np.stack(img_list)).permute(0, 3, 1, 2).float() / 255

# from_numpy is faster, but labels are not numpy
targets = torch.tensor(target_list)  # N, dx, dy, width, height

# move the network and images to GPU, target can stay on CPU, where we do the scoring.
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
images = images.to(device)

with torch.no_grad():  # only asking, so no recording
    out = model(images).cpu()  # run images through the network and move results to cpu

out_grids = out[:, 0, :, :]
# the index of brightest cell per picture
best_grids = out_grids.flatten(1).argmax(dim=1)
img_index = torch.arange(len(best_grids))
out_dx = out[:, 1, :, :].flatten(1)[img_index, best_grids]
out_dy = out[:, 2, :, :].flatten(1)[img_index, best_grids]

row, column = best_grids // GRID, best_grids % GRID
x_pixel, y_pixel = (column + out_dx) * SIZE / GRID, (row + out_dy) * SIZE / GRID

tar_grids = targets[:, 0].long()
tar_rows, tar_col = tar_grids // GRID, tar_grids % GRID
tar_x, tar_y = (
    (tar_col + targets[:, 1]) * SIZE / GRID,
    (tar_rows + targets[:, 2]) * SIZE / GRID,
)

d_pixel = torch.stack([x_pixel - tar_x, y_pixel - tar_y], dim=1).norm(dim=1)

print("exact cell:", (best_grids == tar_grids).sum().item())
print(
    f"distance < 20 pixels: {(d_pixel < 20).sum().item()}, median distance: {d_pixel.median().item():.1f} pixels"
)
