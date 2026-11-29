from dataset import GRID, load_fish
import matplotlib.pyplot as plt
import torch
from torch import nn


inputs, targets, wanted, paths = load_fish(["20261126", "20261127"], count=10)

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


# input is 10x3x320x320
# move the model and the data to the GPU
model = model.cuda()
inputs = inputs.cuda()
wanted = wanted.cuda()

optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(501):
    scores = model(inputs).flatten(1)  # 10 x 1600
    loss = nn.functional.cross_entropy(scores, wanted)  # softmax and -log inside
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        right = (scores.argmax(dim=1) == wanted).sum().item()
        print(step, f"loss {loss.item():.4f}", f"right {right}/10")
