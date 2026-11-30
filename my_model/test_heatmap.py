"""Load the saved heatmap network and test it on a day it never saw.

Run from this folder, after train_heatmap.py: python test_heatmap.py
"""

import torch

from dataset import GRID, load_fish
from heatmap import MODEL_FILE, make_model

model = make_model()  # the same network, with random weights
model.load_state_dict(torch.load(MODEL_FILE))  # replace them with the trained ones
model = model.cuda()
model.eval()  # testing mode; makes no difference yet, but will with some layers

new_inputs, new_targets, new_wanted, new_paths = load_fish("20261129")
print(f"{len(new_inputs)} pictures for testing.")

with torch.no_grad():  # only asking, so no recording
    new_scores = model(new_inputs.cuda()).flatten(1)
best = new_scores.argmax(dim=1).cpu()  # the brightest cell per picture

row, column = best // GRID, best % GRID
guess = torch.stack([column, row], dim=1) * 8 + 4  # middle of that cell, in pixels
distance = (guess - new_targets * 320).norm(dim=1)  # how far from your label

print("exact cell:", (best == new_wanted).sum().item())
print(
    "within 20 pixels:",
    (distance < 20).sum().item(),
    " median:",
    distance.median().item(),
)

# for comparison: always guess the average position of the training pictures
_, targets, _, _ = load_fish(["20261126", "20261127", "20261128"])
baseline = (targets.mean(0) * 320 - new_targets * 320).norm(dim=1)
print(
    "baseline within 20:",
    (baseline < 20).sum().item(),
    " median:",
    baseline.median().item(),
)
