"""Train the model in heatmap_box.py"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from heatmap_box import make_model, MODEL_FILE, SIZE, GRID, prob_target
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from imag_tools import load_fish


# control the initial random parameters, GPU rounding can still give different results
torch.manual_seed(0)

model = make_model()


train_videos = [
    "202611",
    "20261201",
    "20261202",
    "20261203",
    "20261204",
    "20261205",
]  # name of videos for training or how they start

img_target_list = load_fish(train_videos, SIZE, GRID)

# Remove those without fish
# img_target_list = [
#     img_tar for img_tar in img_target_list if img_tar.label_on_grid.N > -1
# ]

print(f"{len(img_target_list)} pictures for training.")

img_list = [img_target.scal_img for img_target in img_target_list]
target_list = [prob_target(img_target) for img_target in img_target_list]

# stack the list into an array with one more dimension, then reorder to images, channels, height, width
images = torch.from_numpy(np.stack(img_list)).permute(0, 3, 1, 2).float() / 255
probs = torch.from_numpy(np.stack([t.prob for t in target_list]))
boxes = torch.tensor([[t.dx, t.dy, t.width, t.height] for t in target_list])

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

loader = DataLoader(TensorDataset(images, probs, boxes), batch_size=16, shuffle=True)
optimizer = torch.optim.SGD(model.parameters(), lr=0.03)

for epoch in range(1, 301):
    if epoch == 71:
        optimizer.param_groups[0]["lr"] = 0.003  # smaller steps to settle

    # keep track of average loss
    total_grid = 0.0
    total_dxdy = 0.0
    total_wh = 0.0
    total_n_fish = 0
    for b_image, b_prob, b_box in loader:  # 16 pictures at a time, b stands for batch
        b_image = b_image.to(device)  # move only this batch to the GPU
        b_prob = b_prob.to(device)
        b_box = b_box.to(device)

        b_has_fish = b_prob.max(dim=1).values == 1
        b_tar_grid = b_prob.argmax(dim=1)

        b_tar_dx = b_box[:, 0]
        b_tar_dy = b_box[:, 1]
        b_tar_width = b_box[:, 2]
        b_tar_height = b_box[:, 3]

        b_out = model(b_image)  # [batches, channels, grid, grid]
        b_out_grid = b_out[:, 0, :, :].flatten(1)

        rows = torch.arange(len(b_image), device=device)  # 0, 1, ..., 15

        b_out_dx = b_out[:, 1, :, :].flatten(1)[rows, b_tar_grid]
        b_out_dy = b_out[:, 2, :, :].flatten(1)[rows, b_tar_grid]
        b_out_width = b_out[:, 3, :, :].flatten(1)[rows, b_tar_grid]
        b_out_height = b_out[:, 4, :, :].flatten(1)[rows, b_tar_grid]

        # The loss are average loss

        loss_grid = nn.functional.cross_entropy(b_out_grid, b_prob)

        b_n_fish = b_has_fish.sum().clamp(min=1)

        loss_dxdy = (
            ((b_out_dx - b_tar_dx) ** 2 + (b_out_dy - b_tar_dy) ** 2) * b_has_fish
        ).sum() / b_n_fish
        loss_wh = (
            ((b_out_width - b_tar_width) ** 2 + (b_out_height - b_tar_height) ** 2)
            * b_has_fish
        ).sum() / b_n_fish

        loss = loss_grid + loss_dxdy + loss_wh

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_grid += loss_grid.item() * len(b_image)
        total_dxdy += loss_dxdy.item() * b_n_fish.item()
        total_wh += loss_wh.item() * b_n_fish.item()
        total_n_fish += b_has_fish.sum().item()

    if epoch % 10 == 0:
        print(
            f"epoch: {epoch}",
            f"average loss_grid {total_grid / len(img_list):.3f}",
            f"average loss_dxdy {total_dxdy / total_n_fish:.3f}",
            f"average loss_wh {total_wh / total_n_fish:.3f}",
        )


MODEL_FILE.parent.mkdir(exist_ok=True)  # make the folder if it is not there yet
torch.save(model.state_dict(), MODEL_FILE)  # the weights only, not the code
print(f"saved {MODEL_FILE}")
