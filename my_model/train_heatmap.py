"""Train the heatmap network and save it.

Run from this folder: python train_heatmap.py
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import load_fish
from heatmap import MODEL_FILE, make_model

inputs, targets, wanted, paths = load_fish(["20261126", "20261127", "20261128"])
print(f"{len(inputs)} pictures for training.")

torch.manual_seed(0)
model = make_model().cuda()  # the data stays in ordinary memory

loader = DataLoader(TensorDataset(inputs, wanted), batch_size=16, shuffle=True)
optimizer = torch.optim.SGD(model.parameters(), lr=0.03)

for epoch in range(1, 101):
    if epoch == 71:
        optimizer.param_groups[0]["lr"] = 0.003  # smaller steps to settle
    total = 0.0
    for batch_inputs, batch_wanted in loader:  # 16 pictures at a time
        batch_inputs = batch_inputs.cuda()  # move only this batch to the GPU
        batch_wanted = batch_wanted.cuda()
        scores = model(batch_inputs).flatten(1)  # left to right, then go down
        loss = nn.functional.cross_entropy(scores, batch_wanted)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch_inputs)
    if epoch % 10 == 0:
        print(f"epoch: {epoch}", f"average loss {total / len(inputs):.3f}")

MODEL_FILE.parent.mkdir(exist_ok=True)  # make the folder if it is not there yet
torch.save(model.state_dict(), MODEL_FILE)  # the weights only, not the code
print(f"saved {MODEL_FILE}")
