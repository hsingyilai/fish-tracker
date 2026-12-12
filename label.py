"""Step 2 for new videos: draw a box around the fish in each image (YOLO format).

    python label.py              # shows the square around the tank, enlarged
    python label.py --size 800   # a smaller window

Check the tank first (python check_tank.py). Boxes are still saved as fractions
of the full frame, not of the square shown.

Drag with the left mouse button to draw a box, then press:
    space  save the box and go to the next image
    n      save "no fish in this image"
    b      go back one image
    s      skip without saving
    q      quit (run again to continue where you left off)
    h      show the cheat sheet again
A cheat sheet with these keys opens in a second window.
"""

import argparse

import cv2
import numpy as np

from tank import DATA_DIR, crop_window, read_corners, tank_label_for, to_full_frame

VIEW_SIZE = 960  # width and height of the enlarged tank square on screen
WINDOW = "Label the fish"
HELP_WINDOW = "Cheat sheet"
HELP_KEYS = [
    ("Drag", "draw a box"),
    ("Space", "save box, next"),
    ("n", "no fish, next"),
    ("b", "go back"),
    ("s", "skip"),
    ("q", "quit"),
    ("h", "show this sheet"),
]
HELP_RULES = [
    "Box the whole fish, with tail and fins.",
    "Partly hidden: box only what you see.",
    "Seen twice (more than half in side panel):",
    "    box the front-glass view.",
    "Only in the side panel: box that view.",
    "Split at the corner: one box for both.",
]


def cheat_sheet(keys=HELP_KEYS, rules=HELP_RULES):
    """An image listing the keys and the labeling rules."""
    sheet = np.full((36 * (len(keys) + len(rules)) + 48, 520, 3), 255, np.uint8)

    def write(text, x, y):
        cv2.putText(sheet, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 1, cv2.LINE_AA)

    y = 36
    for key, action in keys:
        write(key, 20, y)
        write(action, 140, y)
        y += 36
    cv2.line(sheet, (20, y - 18), (500, y - 18), (160, 160, 160), 1)
    y += 18
    for rule in rules:
        write(rule, 20, y)
        y += 36
    return sheet


def show_cheat_sheet(keys=HELP_KEYS, rules=HELP_RULES, left=1300):
    cv2.imshow(HELP_WINDOW, cheat_sheet(keys, rules))
    cv2.moveWindow(HELP_WINDOW, left, 0)  # beside the picture


def to_yolo(corners, width, height):
    """Turn two drag corners into a YOLO line, or None if the box is tiny."""
    (x1, y1), (x2, y2) = corners
    left, right = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
    top, bottom = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
    if right - left < 3 or bottom - top < 3:
        return None
    return (
        f"0 {(left + right) / 2 / width:.6f} {(top + bottom) / 2 / height:.6f} "
        f"{(right - left) / width:.6f} {(bottom - top) / height:.6f}\n"
    )


def from_yolo(line, width, height):
    """Corners of a saved box, for showing it again."""
    _, cx, cy, w, h = (float(value) for value in line.split())
    return [
        ((cx - w / 2) * width, (cy - h / 2) * height),
        ((cx + w / 2) * width, (cy + h / 2) * height),
    ]


def to_view(corners, window, size):
    """Corners in full-frame pixels -> where they are on the enlarged square."""
    left, top, side = window
    return [
        (round((x - left) * size / side), round((y - top) * size / side))
        for x, y in corners
    ]


def to_frame(corners, window, size):
    """Corners dragged on the enlarged square -> full-frame pixels."""
    (x1, y1), (x2, y2) = [
        (min(max(x, 0), size), min(max(y, 0), size)) for x, y in corners
    ]
    x1, y1, x2, y2 = to_full_frame((x1, y1, x2, y2), window, size)
    return [(x1, y1), (x2, y2)]


class Box:
    def __init__(self):
        self.corners = None  # in pixels of the picture on screen
        self.dragging = False
        self.redrawn = False  # whether you have dragged on this picture

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.corners, self.dragging = [(x, y), (x, y)], True
            self.redrawn = True
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.corners[1] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.corners[1], self.dragging = (x, y), False


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=VIEW_SIZE,
                        help="width and height of the picture on screen")
    args = parser.parse_args()
    size = args.size

    frame_dir = DATA_DIR / "frames"
    label_dir = DATA_DIR / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(frame_dir.glob("*.jpg"))
    if not images:
        raise SystemExit(f"No images found in {frame_dir}")
    unchecked = sorted(
        {tank_label_for(p).stem for p in images if not tank_label_for(p).exists()}
    )
    if unchecked:
        raise SystemExit(
            f"Check the tank first (python check_tank.py): {', '.join(unchecked)}"
        )

    def label_path(image):
        return label_dir / f"{image.stem}.txt"

    index = next(
        (i for i, p in enumerate(images) if not label_path(p).exists()), 0
    )
    box = Box()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WINDOW, 0, 0)
    cv2.setMouseCallback(WINDOW, box.mouse)
    show_cheat_sheet(left=size + 20)

    while index < len(images):
        image = cv2.imread(str(images[index]))
        if image is None:
            raise SystemExit(f"Could not read {images[index]}")
        height, width = image.shape[:2]
        corners = read_corners(tank_label_for(images[index]), width, height)
        window = crop_window(corners, width, height)
        left, top, side = window
        square = cv2.resize(image[top:top + side, left:left + side], (size, size),
                            interpolation=cv2.INTER_CUBIC)
        target = label_path(images[index])
        saved = target.read_text().strip() if target.exists() else None
        box.corners = (
            to_view(from_yolo(saved, width, height), window, size) if saved else None
        )
        box.dragging = box.redrawn = False

        while True:
            view = square.copy()
            if box.corners:
                cv2.rectangle(view, box.corners[0], box.corners[1], (0, 255, 0), 2)
            status = f"{index + 1}/{len(images)}"
            if saved == "":
                status += "  saved: no fish"
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF

            if key == ord(" ") and box.corners:
                if saved and not box.redrawn:  # unchanged: leave the file alone
                    index += 1
                    break
                line = to_yolo(to_frame(box.corners, window, size), width, height)
                if line:
                    target.write_text(line)
                    index += 1
                    break
            elif key == ord("n"):
                target.write_text("")
                index += 1
                break
            elif key == ord("s"):
                index += 1
                break
            elif key == ord("b"):
                index = max(0, index - 1)
                break
            elif key == ord("q"):
                index = len(images)
                break
            elif key == ord("h"):
                show_cheat_sheet(left=size + 20)

    cv2.destroyAllWindows()
    done = sum(label_path(p).exists() for p in images)
    print(f"Labeled {done} of {len(images)} images. Labels are in {label_dir}")


if __name__ == "__main__":
    main()
