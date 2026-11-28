"""Step 1 for new videos: check where the tank is.

    python check_tank.py          # videos not checked yet
    python check_tank.py --all    # also the ones already checked

Run extract_frames.py first. The six corners are placed automatically, by
matching each new picture against videos you have already checked. Drag any that
are off, then press:
    space  confirm and go to the next video
    r      put the corners back where they were
    b      go back one video
    s      skip, leaving it unchecked
    q      quit (run again to continue)
    h      show the cheat sheet again

Guesses are kept in data/tank_labels/<video>.auto.txt. Confirming writes
<video>.txt, and only those checked corners are used for training.
"""

import argparse

import cv2
import numpy as np

from label import show_cheat_sheet
from tank import (auto_label_for, find_corners, first_frames, in_order,
                  read_corners, references, tank_label_for, weak, write_corners)

WINDOW = "Check the tank"
GRAB = 25  # a click this close to a corner picks it up, in pixels
HELP_KEYS = [
    ("Drag", "move a corner"),
    ("Space", "confirm, next video"),
    ("r", "put corners back"),
    ("b", "go back"),
    ("s", "skip"),
    ("q", "quit"),
    ("h", "show this sheet"),
]
HELP_RULES = [
    "1-3: top, left to right.",
    "4-6: bottom, right to left.",
    "Middle: where front and side glass meet.",
    "Put each on the outer edge of the frame.",
    "Hidden corner: where it would be.",
]
# Where the corners start if there is nothing to match, as fractions of the image.
START = [(0.38, 0.18), (0.57, 0.18), (0.65, 0.23),
         (0.64, 0.79), (0.56, 0.83), (0.38, 0.82)]


def place_guesses():
    """Write a guess for every video without checked corners.

    Returns the videos whose match deserves a closer look.
    """
    unchecked = [f for f in first_frames() if not tank_label_for(f).exists()]
    known = references() if unchecked else []
    doubtful = set()
    for frame in unchecked:
        video = tank_label_for(frame).stem
        gray = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        found = find_corners(gray, known)
        if found is None:
            auto_label_for(frame).unlink(missing_ok=True)
            print(f"{video}: nothing to match; drag all six corners into place")
            continue
        corners, score, spread = found
        height, width = gray.shape
        write_corners(auto_label_for(frame), corners, width, height)
        if weak(score, spread):
            doubtful.add(video)
        print(f"{video}: placed (match {score:.2f})"
              + ("  <- look closely" if video in doubtful else ""))
    return doubtful


class Drag:
    """The corners on screen, and which one the mouse is holding."""

    def __init__(self):
        self.points = []
        self.held = None
        self.offset = (0, 0)  # from the mouse to the corner, so it does not jump

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.points:
            distance = [np.hypot(px - x, py - y) for px, py in self.points]
            nearest = int(np.argmin(distance))
            if distance[nearest] <= GRAB:
                self.held = nearest
                px, py = self.points[nearest]
                self.offset = (px - x, py - y)
        elif event == cv2.EVENT_MOUSEMOVE and self.held is not None:
            self.points[self.held] = (x + self.offset[0], y + self.offset[1])
        elif event == cv2.EVENT_LBUTTONUP:
            self.held = None


def draw(view, points, status):
    corners = [(round(x), round(y)) for x, y in points]
    cv2.polylines(view, [np.array(corners)], True, (0, 255, 0), 1, cv2.LINE_AA)
    for number, (x, y) in enumerate(corners, start=1):
        cv2.circle(view, (x, y), 4, (0, 255, 255), -1)
        cv2.putText(view, str(number), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
    cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)


def add_zoom(view, image, point):
    """Show the picture around the held corner, four times larger, top right."""
    x, y = (round(v) for v in point)
    padded = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_CONSTANT)
    height, width = image.shape[:2]
    x, y = min(max(x, 0), width - 1), min(max(y, 0), height - 1)
    zoom = cv2.resize(padded[y + 10:y + 70, x + 10:x + 70], (240, 240),
                      interpolation=cv2.INTER_NEAREST)
    cv2.drawMarker(zoom, (122, 122), (0, 255, 255), cv2.MARKER_CROSS, 40, 1)
    cv2.rectangle(zoom, (0, 0), (239, 239), (255, 255, 255), 1)
    view[10:250, width - 250:width - 10] = zoom


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="include checked videos")
    args = parser.parse_args()

    if not first_frames():
        raise SystemExit("No images yet. Run extract_frames.py first.")
    doubtful = place_guesses()
    frames = [f for f in first_frames() if args.all or not tank_label_for(f).exists()]
    if not frames:
        print("Every video is checked. Add --all to look again.")
        return

    drag = Drag()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WINDOW, 0, 0)
    cv2.setMouseCallback(WINDOW, drag.mouse)
    show_cheat_sheet(HELP_KEYS, HELP_RULES)

    index = confirmed = 0
    while index < len(frames):
        frame = frames[index]
        image = cv2.imread(str(frame))
        if image is None:
            raise SystemExit(f"Could not read {frame}")
        height, width = image.shape[:2]
        checked, guess = tank_label_for(frame), auto_label_for(frame)
        source = checked if checked.exists() else guess
        unplaced = not source.exists()
        if unplaced:
            saved = [(x * width, y * height) for x, y in START]
        else:
            saved = read_corners(source, width, height)
        drag.points, drag.held = list(saved), None

        while True:
            if checked.exists():
                state = "checked"
            elif unplaced:
                state = "NOT MATCHED: drag all six"
            elif checked.stem in doubtful:
                state = "NOT CHECKED, weak match: look closely"
            else:
                state = "NOT CHECKED"
            status = f"{index + 1}/{len(frames)}  {checked.stem}  {state}"
            if not in_order(drag.points):
                status += "  corners crossed: fix or press r"
            view = image.copy()
            draw(view, drag.points, status)
            if drag.held is not None:
                add_zoom(view, image, drag.points[drag.held])
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF

            # An unmatched video is only accepted once every corner has been moved.
            ready = drag.held is None and in_order(drag.points) and (
                checked.exists() or not unplaced
                or all(point != start for point, start in zip(drag.points, saved))
            )
            if key == ord(" ") and ready:
                write_corners(checked, drag.points, width, height)
                guess.unlink(missing_ok=True)
                confirmed += 1
                index += 1
                break
            elif key == ord("r"):
                drag.points, drag.held = list(saved), None
            elif key == ord("s"):
                index += 1
                break
            elif key == ord("b"):
                index = max(0, index - 1)
                break
            elif key == ord("q"):
                index = len(frames)
                break
            elif key == ord("h"):
                show_cheat_sheet(HELP_KEYS, HELP_RULES)

    cv2.destroyAllWindows()
    waiting = sum(not tank_label_for(f).exists() for f in first_frames())
    print(f"Confirmed {confirmed} times. Videos still unchecked: {waiting}")
    if confirmed and not waiting:
        print("Next, label the fish: python label.py")


if __name__ == "__main__":
    main()
