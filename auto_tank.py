"""Place the tank's six corners on unlabeled videos, using the ones you labeled.

    python auto_tank.py

This is image matching, not a trained network. Each of your labeled pictures is
lined up with the new one, its corners are carried across, and the median of the
five best matches is kept.

The guesses go to data/tank_labels/<video>.auto.txt, meaning "not checked yet".
Run check_tank.py to correct and confirm them; only then do they become
<video>.txt. Videos that already have a <video>.txt are left alone, and running
this again uses everything you have confirmed so far.
"""

import argparse

import cv2
import numpy as np

from label_tank import (auto_label_for, first_frames, read_corners,
                        tank_label_for, to_text)

BEST = 5  # how many of the closest matches to combine


def region(points, width, height, margin=20):
    """The part of a labeled picture around its tank."""
    left, top = np.floor(points.min(0) - margin).astype(int)
    right, bottom = np.ceil(points.max(0) + margin).astype(int)
    return max(left, 0), max(top, 0), min(right, width), min(bottom, height)


def match(image, points, target):
    """Carry `points` from a labeled gray image to the target one, with a score."""
    left, top, right, bottom = region(points, image.shape[1], image.shape[0])
    tank = image[top:bottom, left:right]
    # First find roughly how far the view has shifted...
    result = cv2.matchTemplate(target, tank, cv2.TM_CCOEFF_NORMED)
    x, y = cv2.minMaxLoc(result)[3]
    # ...then refine, allowing a slight turn and stretch as well.
    warp = np.array([[1, 0, x], [0, 1, y]], np.float32)
    stop = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-6)
    score, warp = cv2.findTransformECC(tank, target, warp, cv2.MOTION_AFFINE,
                                       stop, None, 5)
    return (points - (left, top)) @ warp[:, :2].T + warp[:, 2], score


def predict(target, references):
    """(corners, best match score, how far the combined matches disagree)."""
    guesses = []
    for image, points in references:
        try:
            guesses.append(match(image, points, target))
        except cv2.error:  # these two pictures would not line up
            continue
    if not guesses:
        return None
    guesses.sort(key=lambda guess: -guess[1])
    close = np.array([corners for corners, _ in guesses[:BEST]])
    corners = np.median(close, axis=0)
    spread = np.linalg.norm(close - corners, axis=2).max()
    return corners, guesses[0][1], spread


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()

    gray, labeled, unlabeled = {}, [], []
    for frame in first_frames():
        image = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise SystemExit(f"Could not read {frame}")
        height, width = image.shape
        gray[frame] = image
        label = tank_label_for(frame)
        if label.exists():
            labeled.append((frame, np.array(read_corners(label, width, height))))
        else:
            unlabeled.append(frame)
    if not labeled:
        raise SystemExit("Label the tank in a few videos first: python label_tank.py")
    if not unlabeled:
        print("Every video already has a checked tank label.")
        return

    if len(labeled) > 1:
        errors = []
        for frame, truth in labeled:
            others = [(gray[f], p) for f, p in labeled if f != frame]
            guess = predict(gray[frame], others)
            if guess:
                errors.append(np.linalg.norm(guess[0] - truth, axis=1))
        errors = np.array(errors)
        print(f"Check on your {len(errors)} labeled videos, each guessed from the "
              f"others: corners off by {np.median(errors):.1f} pixels typically, "
              f"{errors.max():.1f} at worst.\n")

    references = [(gray[frame], points) for frame, points in labeled]
    written = 0
    for frame in unlabeled:
        video = tank_label_for(frame).stem
        guess = predict(gray[frame], references)
        if guess is None:
            auto_label_for(frame).unlink(missing_ok=True)
            print(f"{video}: could not match it; label it with label_tank.py")
            continue
        corners, score, spread = guess
        height, width = gray[frame].shape
        auto_label_for(frame).write_text(to_text(corners, width, height))
        written += 1
        note = "  <- look closely" if score < 0.9 or spread > 10 else ""
        print(f"{video}: match {score:.2f}, matches agree within {spread:.0f} px{note}")
    print(f"\nPlaced corners for {written} videos. Check them: python check_tank.py")


if __name__ == "__main__":
    main()
