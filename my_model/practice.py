from dataset import GRID, load_fish
import matplotlib.pyplot as plt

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


# your network and training loop go here
