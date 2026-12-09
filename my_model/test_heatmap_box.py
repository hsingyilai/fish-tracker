"""Test the trained heatmap_box model."""

from pathlib import Path
import numpy as np

import torch

from heatmap_box import MODEL_FILE, make_model, SIZE, GRID, network_to_labels, CUTOFF

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from imag_tools import load_fish, overlap

model = make_model()  # the same network, with random weights
# replace them with the trained ones
model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
model.eval()  # testing mode; makes no difference yet, but will with some layers

test_videos = ["20261206"]  # names of videos used for testing, or how they start.

img_target_list = load_fish(test_videos, SIZE, GRID)
img_target_list = [
    img_tar for img_tar in img_target_list if img_tar.label_on_grid.N != -1
]  # remove those without fish


print(f"{len(img_target_list)} pictures for testing.")

img_list = [img_target.scal_img for img_target in img_target_list]
target_list = [img_target.label_on_grid for img_target in img_target_list]

# stack the list into an array with one more dimension, then reorder to images, channels, height, width
images = torch.from_numpy(np.stack(img_list)).permute(0, 3, 1, 2).float() / 255

# move the network and images to GPU, target can stay on CPU, where we do the scoring.
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
images = images.to(device)

with torch.no_grad():  # only asking, so no recording
    out = model(images).cpu()  # run images through the network and move results to cpu

out_labels = network_to_labels(out)
max_probs = out[:, 0, :, :].flatten(1).softmax(dim=1).max(dim=1).values
no_fish = (max_probs < CUTOFF).tolist()

N_match = 0  # number with IoU >=0.5
N_off = 0  # number with IoU < 0.5
N_miss = 0  # number that think there's no fish
for out_label, tar_label, said_no_fish in zip(out_labels, target_list, no_fish):
    if said_no_fish:
        N_miss += 1
    elif overlap(out_label, tar_label, SIZE, GRID):
        N_match += 1
    else:
        N_off += 1

print(
    f"Fish found in {N_match} of {len(out_labels)} ({N_miss} missed, {N_off} off target)"
)
