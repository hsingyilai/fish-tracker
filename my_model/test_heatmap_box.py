"""Test the trained heatmap_box model."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch import nn

from heatmap_box import (
    TEST_MODEL_FILE,
    CONTROL_MODEL_FILE,
    make_test_model,
    SIZE,
    GRID,
    network_to_labels,
    make_control_model,
)
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from imag_tools import load_fish, overlap
from typing import NamedTuple


class N_RESULTS(NamedTuple):
    N_frame: int  # number of frame used for testing
    N_match: np.ndarray  # number with IoU >=0.5
    N_off: np.ndarray  # number with IoU < 0.5
    N_miss: np.ndarray  # number that think there's no fish
    N_false: np.ndarray  # number of false boxes in frames without fish


def test_model(model: nn.Sequential, videos: list[str]) -> N_RESULTS:
    """test the model with frames from videos"""
    img_target_list = load_fish(test_videos, SIZE, GRID)

    N_frame = len(img_target_list)
    print(f"{N_frame} pictures for testing.")

    img_list = [img_target.scal_img for img_target in img_target_list]
    target_list = [img_target.label_on_grid for img_target in img_target_list]
    N_has_fish = sum(t.N != -1 for t in target_list)

    # stack the list into an array with one more dimension, then reorder to images, channels, height, width
    images = torch.from_numpy(np.stack(img_list)).permute(0, 3, 1, 2).float() / 255

    # move the network and images to GPU, target can stay on CPU, where we do the scoring.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    images = images.to(device)

    with torch.no_grad():  # only asking, so no recording
        out = model(
            images
        ).cpu()  # run images through the network and move results to cpu

    out_labels = network_to_labels(out)
    max_probs = out[:, 0, :, :].flatten(1).softmax(dim=1).max(dim=1).values

    N_match = np.zeros(N_CUTOFF)  # number with IoU >=0.5
    N_off = np.zeros(N_CUTOFF)  # number with IoU < 0.5
    N_miss = np.zeros(N_CUTOFF)  # number that think there's no fish
    N_false = np.zeros(N_CUTOFF)  # number of false boxes in frames without fish
    for i, cutoff in enumerate(CUTOFFS):
        no_fish = (max_probs < cutoff).tolist()

        for out_label, tar_label, said_no_fish in zip(out_labels, target_list, no_fish):
            if tar_label.N == -1:  # no fish in frame
                if not said_no_fish:
                    N_false[i] += 1
            else:
                if said_no_fish:
                    N_miss[i] += 1
                elif overlap(out_label, tar_label, SIZE, GRID):
                    N_match[i] += 1
                else:
                    N_off[i] += 1

        print(
            f"Cutoff = {cutoff:.2f}",
            f"Fish found in {N_match[i]} of {N_has_fish} ({N_miss[i]} missed, {N_off[i]} off target)",
            f"; false box in {N_false[i]} of {len(no_fish) - N_has_fish} without fish.",
        )

    n_results = N_RESULTS(N_frame, N_match, N_off, N_miss, N_false)

    return n_results


model = make_test_model()  # the same network, with random weights
# replace them with the trained ones
model.load_state_dict(torch.load(TEST_MODEL_FILE, map_location="cpu"))
model.eval()  # testing mode; makes no difference yet, but will with some layers

test_videos = [
    "20261210",
    "20261211",
]  # names of videos used for testing, or how they start.

N_CUTOFF = 99  # number of cutoffs to scan
CUTOFFS = np.linspace(0.01, 0.99, N_CUTOFF)  # minimum probability to report a fish

N_frame, N_match, N_off, N_miss, N_false = test_model(model, test_videos)


model = make_control_model()  # the same network, with random weights
# replace them with the trained ones
model.load_state_dict(torch.load(CONTROL_MODEL_FILE, map_location="cpu"))

N_frame_c, N_match_c, N_off_c, N_miss_c, N_false_c = test_model(model, test_videos)

_, axis = plt.subplots(1, 3)

axis[0].plot(CUTOFFS, N_miss, "-r", label="missed")
axis[0].plot(CUTOFFS, N_miss + N_off, "-b", label="off target")
axis[0].plot(CUTOFFS, N_miss + N_off + N_false, "-k", label="false box")
axis[0].plot(CUTOFFS, N_miss_c, "--r", label="control")
axis[0].plot(CUTOFFS, N_miss_c + N_off_c, "--b")
axis[0].plot(CUTOFFS, N_miss_c + N_off_c + N_false_c, "--k")
axis[0].legend()
axis[0].set_ylabel("accumulative")
axis[0].set_xlabel("cutoff")
axis[0].set_title(f"tested with {N_frame} frames")

axis[1].plot(N_false, N_miss, "-r", label="missed")
axis[1].plot(N_false, N_off, "-b", label="off target")
axis[1].plot(N_false_c, N_miss_c, "--r")
axis[1].plot(N_false_c, N_off_c, "--b")
axis[1].set_ylabel("number of wrong box")
axis[1].set_xlabel("false box on empty picture")
axis[1].legend()

axis[2].plot(N_false + N_off, N_match, "-g")
axis[2].plot(N_false_c + N_off_c, N_match_c, "--g")
axis[2].set_ylabel("number of correct box")
axis[2].set_xlabel("number of wrong box")

plt.show()
