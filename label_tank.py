"""Click the six outer corners of the tank, once for each video.

Click the corners in the order the window asks for, then press:
    space  save and go to the next video
    z      undo the last click (Backspace works too)
    c      clear all six
    b      go back one video
    s      skip without saving
    q      quit (run again to continue where you left off)
    h      show the cheat sheet again

The camera is still during a video, so one picture (its first extracted image)
stands for all of them. Each video gets data/tank_labels/<video>.txt: six lines
of "x y", in the order asked, as fractions of the image width and height.
A <video>.txt file means you have placed or confirmed those corners yourself;
auto_tank.py writes its unchecked guesses to <video>.auto.txt instead.
"""

import argparse
from pathlib import Path

import cv2

from label import show_cheat_sheet

DATA_DIR = Path(__file__).parent / "data"
TANK_DIR = DATA_DIR / "tank_labels"
WINDOW = "Label the tank"
CORNERS = ["top left", "top middle", "top right",
           "bottom right", "bottom middle", "bottom left"]
HELP_KEYS = [
    ("Click", "mark a corner"),
    ("Space", "save, next video"),
    ("z", "undo last click"),
    ("c", "clear all"),
    ("b", "go back"),
    ("s", "skip"),
    ("q", "quit"),
    ("h", "show this sheet"),
]
HELP_RULES = [
    "Order: top left, middle, right, then",
    "bottom right, middle, left (clockwise).",
    "Middle: where front and side glass meet.",
    "Click the outer edge of the black frame.",
    "Hidden corner: click where it would be.",
]


def tank_label_for(frame):
    """The checked tank label that goes with an extracted frame or its fish label.

    20261127_093209_000060.jpg (or .txt) -> data/tank_labels/20261127_093209.txt
    """
    video = Path(frame).stem.rsplit("_", 1)[0]
    return TANK_DIR / f"{video}.txt"


def auto_label_for(frame):
    """Where the unchecked, automatically placed corners for a frame's video go."""
    return tank_label_for(frame).with_suffix(".auto.txt")


def read_corners(path, width, height):
    """The six corners of a tank label, in pixels."""
    return [
        (float(x) * width, float(y) * height)
        for x, y in (line.split() for line in path.read_text().splitlines())
    ]


def to_text(points, width, height):
    return "".join(f"{x / width:.6f} {y / height:.6f}\n" for x, y in points)


def in_order(points):
    """Whether six points are arranged the way CORNERS names them."""
    top_left, top_middle, top_right, bottom_right, bottom_middle, bottom_left = points
    return (
        top_left[0] < top_middle[0] < top_right[0]
        and bottom_left[0] < bottom_middle[0] < bottom_right[0]
        and top_left[1] < bottom_left[1]
        and top_middle[1] < bottom_middle[1]
        and top_right[1] < bottom_right[1]
    )


def first_frames():
    """The first extracted image of every video."""
    frames = {}
    for image in sorted((DATA_DIR / "frames").glob("*.jpg")):
        frames.setdefault(image.stem.rsplit("_", 1)[0], image)
    return list(frames.values())


def draw(view, points, status):
    corners = [(round(x), round(y)) for x, y in points]
    outline = corners + corners[:1] if len(corners) == len(CORNERS) else corners
    for start, end in zip(outline, outline[1:]):
        cv2.line(view, start, end, (0, 255, 0), 1, cv2.LINE_AA)
    for number, (x, y) in enumerate(corners, start=1):
        cv2.circle(view, (x, y), 4, (0, 255, 255), -1)
        cv2.putText(view, str(number), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
    cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()

    images = first_frames()
    if not images:
        raise SystemExit(f"No images found in {DATA_DIR / 'frames'}")
    TANK_DIR.mkdir(parents=True, exist_ok=True)

    index = next(
        (i for i, p in enumerate(images) if not tank_label_for(p).exists()), 0
    )
    points = []

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(CORNERS):
            points.append((x, y))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WINDOW, 0, 0)
    cv2.setMouseCallback(WINDOW, mouse)
    show_cheat_sheet(HELP_KEYS, HELP_RULES)

    while index < len(images):
        image = cv2.imread(str(images[index]))
        if image is None:
            raise SystemExit(f"Could not read {images[index]}")
        height, width = image.shape[:2]
        target = tank_label_for(images[index])
        points[:] = read_corners(target, width, height) if target.exists() else []

        while True:
            status = f"{index + 1}/{len(images)}  {target.stem}  "
            if len(points) < len(CORNERS):
                status += f"click {len(points) + 1}: {CORNERS[len(points)]}"
            elif in_order(points):
                status += "space = save, z = undo"
            else:
                status += "wrong order: press c and redo"
            view = image.copy()
            draw(view, points, status)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF

            if key == ord(" ") and len(points) == len(CORNERS) and in_order(points):
                target.write_text(to_text(points, width, height))
                auto_label_for(images[index]).unlink(missing_ok=True)
                index += 1
                break
            elif key in (ord("z"), 8) and points:
                points.pop()
            elif key == ord("c"):
                points.clear()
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
                show_cheat_sheet(HELP_KEYS, HELP_RULES)

    cv2.destroyAllWindows()
    done = sum(tank_label_for(p).exists() for p in images)
    print(f"Labeled the tank in {done} of {len(images)} videos. Labels are in {TANK_DIR}")


if __name__ == "__main__":
    main()
