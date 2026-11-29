from dataset import GRID, load_fish
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


inputs, targets, wanted, paths = load_fish(
    ["20261126", "20261127"]
)  # 314 pictures with fish
print(f"{len(inputs)} pictures for training.")

# check the loaded data
# for i in range(len(inputs)):
#     plt.imshow(inputs[i].permute(1, 2, 0).flip(-1))  # to height, width, RGB

#     x, y = (targets[i] * 320).tolist()  # fractions -> pixels
#     plt.plot(x, y, "r.")

#     row, column = divmod(wanted[i].item(), GRID)  # cell index -> row, column
#     plt.gca().add_patch(
#         plt.Rectangle((column * 8, row * 8), 8, 8, fill=False, color="yellow")
#     )

#     plt.title(f"{paths[i].name}   cell {wanted[i].item()}")
#     plt.show()  # close the window for the next


def block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


torch.manual_seed(0)
model = nn.Sequential(
    block(3, 16),  # 320 -> 160
    block(16, 32),  # 160 -> 80
    block(32, 64),  # 80 -> 40, the size of your grid
    nn.Conv2d(64, 1, kernel_size=1),  # 64 numbers per cell -> 1 score
)


# input is Nx3x320x320
model = model.cuda()  # the data stays in ordinary memory

loader = DataLoader(TensorDataset(inputs, wanted), batch_size=16, shuffle=True)
optimizer = torch.optim.SGD(model.parameters(), lr=0.03)

for epoch in range(1, 101):
    if epoch == 71:
        optimizer.param_groups[0]["lr"] = 0.003  # smaller steps to settle
    total = 0.0
    for batch_inputs, batch_wanted in loader:  # 16 pictures at a time
        batch_inputs = batch_inputs.cuda()  # move only this batch to the GPU
        batch_wanted = batch_wanted.cuda()
        scores = model(batch_inputs).flatten(1)
        loss = nn.functional.cross_entropy(scores, batch_wanted)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch_inputs)
    if epoch % 10 == 0:
        print(f"epoch: {epoch}", f"average loss {total / len(inputs):.3f}")


# test on a day the network never saw
new_inputs, new_targets, new_wanted, new_paths = load_fish("20261128")
print(f"{len(new_inputs)} pictures for testing.")

with torch.no_grad():  # only asking, so no recording
    new_scores = model(new_inputs.cuda()).flatten(1)
best = new_scores.argmax(dim=1).cpu()  # the brightest cell per picture

row, column = best // GRID, best % GRID
guess = torch.stack([column, row], dim=1) * 8 + 4  # middle of that cell, in pixels
distance = (guess - new_targets * 320).norm(dim=1)  # how far from your label

print(len(best), "new pictures")
print("exact cell:", (best == new_wanted).sum().item())
print(
    "within 20 pixels:",
    (distance < 20).sum().item(),
    " median:",
    distance.median().item(),
)

# for comparison: always guess the average position of the training pictures
baseline = (targets.mean(0) * 320 - new_targets * 320).norm(dim=1)
print(
    "baseline within 20:",
    (baseline < 20).sum().item(),
    " median:",
    baseline.median().item(),
)
