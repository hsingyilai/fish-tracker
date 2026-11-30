"""Check the saved heatmap network on the validation day, while adjusting it.

Run from this folder, after train_heatmap.py: python validate_heatmap.py

While you adjust, train_heatmap.py must train on 11-26 and 11-27 only. A model
that has trained on 11-28 will look far better here than it is. The test day,
11-29, is not touched by this script.
"""

import torch

from dataset import GRID, load_fish
from heatmap import MODEL_FILE, make_model

model = make_model()  # the same network, with random weights
model.load_state_dict(torch.load(MODEL_FILE))  # replace them with the trained ones
model = model.cuda()
model.eval()  # testing mode; makes no difference yet, but will with some layers

new_inputs, new_targets, new_wanted, new_paths = load_fish("20261128")
print(f"{len(new_inputs)} validation pictures.")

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
_, targets, _, _ = load_fish(["20261126", "20261127"])
baseline = (targets.mean(0) * 320 - new_targets * 320).norm(dim=1)
print(
    "baseline within 20:",
    (baseline < 20).sum().item(),
    " median:",
    baseline.median().item(),
)
