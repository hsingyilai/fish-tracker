import torch
from torch import nn

inputs = torch.rand(10, 3, 32, 32)  # 10 made-up pictures: 3 colors, 32 x 32
targets = torch.rand(10, 2)  # a made-up (x, y) for each

model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for step in range(201):
    prediction = model(inputs)  # guess
    loss = ((prediction - targets) ** 2).mean()  # how wrong
    optimizer.zero_grad()  # forget the last step's gradients
    loss.backward()  # work out the new ones
    optimizer.step()  # adjust the weights
    if step % 50 == 0:
        print(step, loss.item())
