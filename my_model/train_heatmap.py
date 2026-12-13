"""Train the model in heatmap.py"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from heatmap import (
    make_control_model,
    MODEL_FILE,
    SIZE,
    GRID,
    prob_target,
    CUTOFF,
    network_to_labels,
)
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from imag_tools import load_fish, overlap


# control the initial random parameters, GPU rounding can still give different results
torch.manual_seed(0)

model = make_control_model()

# name of videos for training or how they start
train_videos = [
    "20261126",
    "20261127",
    "20261128",
    "20261129",
    "20261130",
    "20261201",
    "20261202",
    "20261203",
    "20261204",
    "20261205",
    "20261206",
    "20261207",
]

# names of videos used for testing, or how they start.
test_videos = [
    "20261208",
    "20261209",
]


img_target_list = load_fish(train_videos, SIZE, GRID)
print(f"{len(img_target_list)} pictures for training.")

img_list = [img_target.scal_img for img_target in img_target_list]
target_list = [prob_target(img_target) for img_target in img_target_list]

test_list = load_fish(test_videos, SIZE, GRID)
print(f"{len(test_list)} pictures for testing.")

test_img_list = [img_target.scal_img for img_target in test_list]
test_tar_list = [img_target.label_on_grid for img_target in test_list]

N_has_fish = sum(
    t.N != -1 for t in test_tar_list
)  # count how many test pictures has fish

# stack the list into an array with one more dimension, then reorder to images, channels, height, width
images = torch.from_numpy(np.stack(img_list)).permute(0, 3, 1, 2).float() / 255
probs = torch.from_numpy(np.stack([t.prob for t in target_list]))
boxes = torch.tensor([[t.dx, t.dy, t.width, t.height] for t in target_list])


test_img = torch.from_numpy(np.stack(test_img_list)).permute(0, 3, 1, 2).float() / 255


device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
test_img = test_img.to(device)


loader = DataLoader(TensorDataset(images, probs, boxes), batch_size=16, shuffle=True)
optimizer = torch.optim.SGD(model.parameters(), lr=0.03)


# for plotting
N_match_list = []
N_miss_list = []
N_off_list = []
N_false_list = []
loss_grid_list = []
loss_dxdy_list = []
loss_wh_list = []
epochs = []

for epoch in range(1, 201):
    if epoch <= 10:
        optimizer.param_groups[0]["lr"] = 0.03 * epoch / 10  # warm up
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

        loss_grid_list.append(total_grid / len(img_list))
        loss_dxdy_list.append(total_dxdy / total_n_fish)
        loss_wh_list.append(total_wh / total_n_fish)

        # testing
        with torch.no_grad():  # only asking, so no recording
            out = model(
                test_img
            ).cpu()  # run images through the network and move results to cpu

        out_labels = network_to_labels(out)
        max_probs = out[:, 0, :, :].flatten(1).softmax(dim=1).max(dim=1).values

        N_match = 0  # number with IoU >=0.5
        N_off = 0  # number with IoU < 0.5
        N_miss = 0  # number that think there's no fish
        N_false = 0  # number of false boxes in frames without fish

        no_fish = (max_probs < CUTOFF).tolist()  # list of true/false

        for out_label, tar_label, said_no_fish in zip(
            out_labels, test_tar_list, no_fish
        ):
            if tar_label.N == -1:  # no fish in frame
                if not said_no_fish:
                    N_false += 1
            else:
                if said_no_fish:
                    N_miss += 1
                elif overlap(out_label, tar_label, SIZE, GRID):
                    N_match += 1
                else:
                    N_off += 1

        print(
            f"Fish found in {N_match} of {N_has_fish} ({N_miss} missed, {N_off} off target)",
            f"; false box in {N_false} of {len(no_fish) - N_has_fish} without fish.",
        )

        epochs.append(epoch)
        N_match_list.append(N_match)
        N_miss_list.append(N_miss)
        N_off_list.append(N_off)
        N_false_list.append(N_false)


MODEL_FILE.parent.mkdir(exist_ok=True)  # make the folder if it is not there yet
torch.save(model.state_dict(), MODEL_FILE)  # the weights only, not the code
print(f"saved {MODEL_FILE}")

_, axis = plt.subplots(5, 1)
axis[0].plot(epochs, N_match_list, label="match")
axis[0].plot(epochs, N_miss_list, label="missed")
axis[0].plot(epochs, N_off_list, label="off target")
axis[0].set_ylabel("Number of pictures")
axis[0].legend()

axis[1].plot(epochs, N_false_list)
axis[1].set_ylabel("False box")

axis[2].plot(epochs, loss_grid_list)
axis[2].set_ylabel("grid loss")

axis[3].plot(epochs, loss_dxdy_list)
axis[3].set_ylabel("dxdy loss")

axis[4].plot(epochs, loss_wh_list)
axis[4].set_ylabel("wh loss")

axis[4].set_xlabel("epoch")

plt.show()
