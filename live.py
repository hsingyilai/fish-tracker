"""Show the camera live, with a box where the model finds the fish.

    python live.py               # newest model; press q to quit
    python live.py --conf 0.1    # also show weaker guesses

At the start the tank is found by matching against the videos you have checked,
and the model is given only a square around it, as in training. The tank outline
and that square are drawn so you can see them. If the camera is bumped, press t to
find the tank again. Nothing is saved.
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

import record
from tank import (crop_image, crop_window, find_corners, references,
                  to_full_frame, weak)
from train import crop_settings, newest_model

WINDOW = "Live fish detector (q quits, t finds the tank again)"
GREEN, YELLOW, GRAY = (0, 255, 0), (0, 255, 255), (160, 160, 160)


def write(frame, text, position, colour):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)


def find_tank(frame, known):
    """The tank's corners in this frame, or None."""
    found = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), known)
    if found is None:
        return None
    corners, score, spread = found
    note = ": a weak match, so check the outline" if weak(score, spread) else ""
    print(f"Found the tank (match {score:.2f}){note}")
    return corners


def watch(camera, model, crop, conf, known):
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
        window = crop_window(corners, width, height, crop["margin"])
        boxes = model.predict(
            crop_image(frame, window, crop["size"]), imgsz=crop["size"],
            conf=conf, max_det=1, verbose=False,
        )[0].boxes

        view = frame.copy()
        left, top, side = window
        cv2.rectangle(view, (left, top), (left + side, top + side), GRAY, 1)
        cv2.polylines(view, [np.round(corners).astype(np.int32)], True, GRAY, 1)
        status = "no fish found"
        for box, score in zip(boxes.xyxy.tolist(), boxes.conf.tolist()):
            x1, y1, x2, y2 = (round(v) for v in to_full_frame(box, window, crop["size"]))
            status = f"fish {score:.2f}"
            cv2.rectangle(view, (x1, y1), (x2, y2), GREEN, 2)
            write(view, status, (x1, max(20, y1 - 8)), GREEN)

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
    parser.add_argument("--model", type=Path, help="default: the newest best.pt")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence cutoff")
    args = parser.parse_args()

    path = args.model or newest_model()
    if not path.exists():
        raise SystemExit(f"No model at {path}")
    crop = crop_settings(path)
    known = references()
    if not known:
        raise SystemExit("No checked tank corners yet. Run check_tank.py first.")

    # Never let Ultralytics install packages on its own.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    print(f"Using {path}")
    model = YOLO(str(path))
    camera = None
    try:
        camera = record.open_camera(args.camera)
        watch(camera, model, crop, args.conf, known)
    except record.CameraError as error:
        raise SystemExit(str(error))
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
