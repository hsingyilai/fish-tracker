"""Check the automatically placed tank corners and drag any that are off.

    python check_tank.py          # videos not checked yet
    python check_tank.py --all    # also the ones already checked

Drag a corner with the left mouse button, then press:
    space  confirm: save as checked and go to the next video
    r      put the corners back where they were
    b      go back one video
    s      skip, leaving it as it was
    q      quit (run again to continue)
    h      show the cheat sheet again

Confirming writes data/tank_labels/<video>.txt and removes <video>.auto.txt.
"""

import argparse

import cv2
import numpy as np

from label import show_cheat_sheet
from label_tank import (auto_label_for, draw, first_frames, in_order,
                        read_corners, tank_label_for, to_text)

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
    "Put each on the outer edge of the frame.",
    "Hidden corner: where it would be.",
]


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

    frames = [
        frame for frame in first_frames()
        if (args.all and tank_label_for(frame).exists())
        or (auto_label_for(frame).exists() and not tank_label_for(frame).exists())
    ]
    if not frames:
        print("Nothing to check. Run auto_tank.py first, or add --all.")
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
        saved = read_corners(checked if checked.exists() else guess, width, height)
        drag.points, drag.held = list(saved), None

        while True:
            status = f"{index + 1}/{len(frames)}  {checked.stem}  "
            status += "checked" if checked.exists() else "NOT CHECKED (auto)"
            if not in_order(drag.points):
                status += "  corners crossed: fix or press r"
            view = image.copy()
            draw(view, drag.points, status)
            if drag.held is not None:
                add_zoom(view, image, drag.points[drag.held])
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF

            if key == ord(" ") and drag.held is None and in_order(drag.points):
                checked.write_text(to_text(drag.points, width, height))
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
    waiting = sum(
        auto_label_for(f).exists() and not tank_label_for(f).exists()
        for f in first_frames()
    )
    print(f"Confirmed {confirmed} times. Videos still waiting to be checked: {waiting}")


if __name__ == "__main__":
    main()
