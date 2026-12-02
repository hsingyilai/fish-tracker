"""Show the camera live, with a box where the heatmap box network sees the fish.

    python my_live_box.py                # press q to quit
    python my_live_box.py --cutoff 0.6   # be stricter

Works like live.py, but with the network from my_model/heatmap_box.py. The fish is
shown only when the softmax probability of the network's best cell reaches CUTOFF
(change it below, or pass --cutoff). The box comes from the other four channels,
read at that cell. The tank is found at the start; press t to find it again if the
camera is bumped. Nothing is saved.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

import record
from live import GRAY, GREEN, YELLOW, find_tank, write
from my_model.heatmap import block
from tank import crop_image, crop_window, references

# The lowest softmax probability of the best cell that counts as a fish.
# Change this number to be stricter (higher) or looser (lower).
CUTOFF = 0.4

MODEL_FILE = (
    Path(__file__).resolve().parent / "my_model" / "my_model_data" / "heatmap_box.pt"
)
SIZE = 320  # the network sees the tank square shrunk to SIZE x SIZE pixels
MARGIN = 1.10  # side of that square as a multiple of the tank, as in imag_tools.py
WINDOW = "Live heatmap box network (q quits, t finds the tank again)"


def make_model():
    """The network of my_model/heatmap_box.py, with random weights."""
    return nn.Sequential(
        block(3, 16),  # 320 -> 160
        block(16, 32),  # 160 -> 80
        block(32, 64),  # 80 -> 40, the size of the grid
        nn.Conv2d(64, 5, kernel_size=1),  # score, dx, dy, width, height
    )


def locate(model, frame, window, device):
    """(probability, box) of the best cell; box is (x1, y1, x2, y2) in frame pixels."""
    picture = crop_image(frame, window, SIZE)  # prepared exactly as in training
    inputs = torch.from_numpy(picture).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        output = model(inputs.unsqueeze(0).to(device))[0]  # 5 x grid x grid
    grid = output.shape[-1]
    probability, best = output[0].flatten().softmax(dim=0).max(dim=0)
    row, column = divmod(best.item(), grid)
    dx, dy, width, height = output[1:, row, column].tolist()  # read at the best cell

    left, top, side = window
    cell = side / grid  # frame pixels per cell; dx, dy, width, height count in cells
    center_x = left + (column + dx) * cell
    center_y = top + (row + dy) * cell
    half_width, half_height = width * cell / 2, height * cell / 2
    box = (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )
    return probability.item(), box


def watch(camera, model, device, cutoff, known):
    """Detect and display until q is pressed or the window is closed."""
    for _ in range(15):  # let the camera settle its brightness
        record.read_frame(camera)
    corners = find_tank(record.read_frame(camera), known)
    if corners is None:
        raise SystemExit("Could not find the tank. Is the camera aimed at it and lit?")

    previous, rate = time.monotonic(), 0.0
    while True:
        frame = record.read_frame(camera)
        height, width = frame.shape[:2]
        window = crop_window(corners, width, height, MARGIN)
        probability, box = locate(model, frame, window, device)

        view = frame.copy()
        left, top, side = window
        cv2.rectangle(view, (left, top), (left + side, top + side), GRAY, 1)
        cv2.polylines(view, [np.round(corners).astype(np.int32)], True, GRAY, 1)
        if probability >= cutoff:
            status = f"fish {probability:.2f}"
            x1, y1, x2, y2 = (round(v) for v in box)
            cv2.rectangle(view, (x1, y1), (x2, y2), GREEN, 2)
            write(view, status, (x1, max(20, y1 - 8)), GREEN)
        else:
            status = f"no fish (best {probability:.2f})"

        now = time.monotonic()
        current = 1 / max(now - previous, 1e-6)
        rate = current if rate == 0 else 0.9 * rate + 0.1 * current
        previous = now
        write(view, f"{status}   {rate:.0f} frames/s", (10, 30), YELLOW)

        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("t"):
            again = find_tank(frame, known)
            if again is None:
                print("Could not find the tank; keeping the old position.")
            else:
                corners = again
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # closed with the X button


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=MODEL_FILE, help="saved weights")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument(
        "--cutoff",
        type=float,
        default=CUTOFF,
        help="lowest probability that counts as a fish",
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(
            f"No model at {args.model}. Run my_model/heatmap_box.py first."
        )
    known = references()
    if not known:
        raise SystemExit("No checked tank corners yet. Run check_tank.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model()
    try:
        model.load_state_dict(torch.load(args.model, map_location=device))
    except RuntimeError:
        raise SystemExit(
            f"{args.model} does not fit this network, which has 5 output channels. "
            "Files from my_model/train_heatmap.py have 1: use my_live.py for those."
        )
    model = model.to(device).eval()
    print(f"Using {args.model} on {device}, cutoff {args.cutoff}")

    camera = None
    try:
        camera = record.open_camera(args.camera)
        watch(camera, model, device, args.cutoff, known)
    except record.CameraError as error:
        raise SystemExit(str(error))
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
