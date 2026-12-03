"""Show the camera live, marking where the heatmap network sees the fish.

    python my_live.py                # press q to quit
    python my_live.py --cutoff 0.6   # be stricter

Works like live.py, but with the network in my_model/. The fish is shown only when
the probability of the network's best cell reaches the cutoff. The network gives a
position and no size, so a circle marks the spot. The tank is found at the start;
press t to find it again if the camera is bumped. Nothing is saved.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import record
from live import GRAY, GREEN, YELLOW, find_tank, write
from my_model.dataset import GRID, MARGIN
from my_model.heatmap import MODEL_FILE, make_model
from tank import crop_image, crop_window, references
from train import SIZE

WINDOW = "Live heatmap network (q quits, t finds the tank again)"
CUTOFF = 0.4


def locate(model, frame, window, device):
    """(probability, x, y) of the network's best cell, x and y in frame pixels."""
    picture = crop_image(frame, window, SIZE)  # prepared exactly as in training
    inputs = torch.from_numpy(picture).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        scores = model(inputs.unsqueeze(0).to(device)).flatten(1)
    probability, best = scores.softmax(dim=1).max(dim=1)
    row, column = divmod(best.item(), GRID)
    left, top, side = window
    cell = side / GRID
    return probability.item(), left + (column + 0.5) * cell, top + (row + 0.5) * cell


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
        window = crop_window(corners, width, height, MARGIN)  # as in training
        probability, x, y = locate(model, frame, window, device)

        view = frame.copy()
        left, top, side = window
        cv2.rectangle(view, (left, top), (left + side, top + side), GRAY, 1)
        cv2.polylines(view, [np.round(corners).astype(np.int32)], True, GRAY, 1)
        if probability >= cutoff:
            status = f"fish {probability:.2f}"
            spot = (round(x), round(y))
            cv2.circle(view, spot, 25, GREEN, 2)
            cv2.circle(view, spot, 2, GREEN, -1)
            write(view, status, (spot[0] - 40, max(20, spot[1] - 32)), GREEN)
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
    parser.add_argument("--cutoff", type=float, default=CUTOFF,
                        help="lowest probability that counts as a fish")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"No model at {args.model}. Run my_model/train_heatmap.py first.")
    known = references()
    if not known:
        raise SystemExit("No checked tank corners yet. Run check_tank.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model()
    model.load_state_dict(torch.load(args.model, map_location=device))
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
