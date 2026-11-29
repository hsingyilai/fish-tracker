import torch
from torch import nn

torch.manual_seed(0)
x = torch.rand(100, 2)  # 100 examples, 2 numbers each
y = (2 * x[:, 0] - 3 * x[:, 1] + 1).reshape(100, 1)

model = nn.Linear(2, 1)  # 2 numbers in, 1 number out
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
print(model.weight, model.bias)  # random starting values

for i in range(501):
    prediction = model(x)
    loss = ((prediction - y) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if i % 100 == 0:
        w1, w2 = model.weight[0].tolist()  # [0] picks the first row
        print(
            f"{i}: loss {loss.item():.5f}, w1 {w1:.3f}, w2 {w2:.3f}, b {model.bias.item():.3f}"
        )
