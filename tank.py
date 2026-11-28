"""Where the tank is, and the square cut around it. Used by the other scripts.

check_tank.py saves six corners for each video: <video>.txt once you have checked
them, <video>.auto.txt while they are only a guess. Each file has six lines of
"x y", as fractions of the image: top left, top middle, top right, bottom right,
bottom middle, bottom left.
"""

from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
TANK_DIR = DATA_DIR / "tank_labels"
MARGIN = 1.15  # side of the crop square, as a multiple of the tank's longer side
REFERENCES = 30  # match against at most this many of the latest checked videos
BEST = 5  # how many of the closest matches to combine


# Corner files


def first_frames():
    """The first extracted image of every video, oldest first."""
    frames = {}
    for image in sorted((DATA_DIR / "frames").glob("*.jpg")):
        frames.setdefault(image.stem.rsplit("_", 1)[0], image)
    return list(frames.values())


def tank_label_for(frame):
    """The checked corners that go with an extracted frame or its fish label.

    20261127_093209_000060.jpg (or .txt) -> data/tank_labels/20261127_093209.txt
    """
    video = Path(frame).stem.rsplit("_", 1)[0]
    return TANK_DIR / f"{video}.txt"


def auto_label_for(frame):
    """Where the unchecked guess for a frame's video goes."""
    return tank_label_for(frame).with_suffix(".auto.txt")


def read_corners(path, width, height):
    """The six corners in a file, in pixels."""
    return [
        (float(x) * width, float(y) * height)
        for x, y in (line.split() for line in path.read_text().splitlines())
    ]


def write_corners(path, points, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{x / width:.6f} {y / height:.6f}\n" for x, y in points))


def in_order(points):
    """Whether six points are arranged in the order the files use."""
    top_left, top_middle, top_right, bottom_right, bottom_middle, bottom_left = points
    return (
        top_left[0] < top_middle[0] < top_right[0]
        and bottom_left[0] < bottom_middle[0] < bottom_right[0]
        and top_left[1] < bottom_left[1]
        and top_middle[1] < bottom_middle[1]
        and top_right[1] < bottom_right[1]
    )


# Finding the tank by matching pictures whose corners you have checked


def references():
    """(gray first frame, corners) of the latest videos you have checked."""
    checked = [f for f in first_frames() if tank_label_for(f).exists()]
    result = []
    for frame in checked[-REFERENCES:]:
        gray = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        height, width = gray.shape
        corners = read_corners(tank_label_for(frame), width, height)
        result.append((gray, np.array(corners)))
    return result


def _match(image, points, target):
    """Carry `points` from a checked gray picture to the target one, with a score."""
    left, top = np.maximum(np.floor(points.min(0) - 20), 0).astype(int)
    right, bottom = np.ceil(points.max(0) + 20).astype(int)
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


def find_corners(gray, known):
    """(corners, best match score, how far the combined matches typically
    disagree), or None.

    `known` is what references() returns. This is image matching, not a trained
    model: the median of the five best matches is kept.
    """
    guesses = []
    for image, points in known:
        try:
            guesses.append(_match(image, points, gray))
        except cv2.error:  # these two pictures would not line up
            continue
    if not guesses:
        return None
    guesses.sort(key=lambda guess: -guess[1])
    close = np.array([corners for corners, _ in guesses[:BEST]])
    corners = np.median(close, axis=0)
    # The middle value over the six corners, so that one corner which is hard to
    # place (the curved top right) does not make a good match look bad.
    spread = np.median(np.linalg.norm(close - corners, axis=2).max(axis=0))
    return corners, guesses[0][1], spread


def weak(score, spread):
    """Whether a match deserves a closer look."""
    return score < 0.9 or spread > 10


# The crop around the tank


def crop_window(corners, width, height, margin=MARGIN):
    """(left, top, side) of the square around the tank."""
    xs, ys = zip(*corners)
    longer = max(max(xs) - min(xs), max(ys) - min(ys))
    side = min(round(longer * margin), width, height)
    left = round((min(xs) + max(xs) - side) / 2)
    top = round((min(ys) + max(ys) - side) / 2)
    return min(max(left, 0), width - side), min(max(top, 0), height - side), side


def crop_image(image, window, size):
    """The square, shrunk to the size the model sees."""
    left, top, side = window
    square = image[top:top + side, left:left + side]
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


def to_full_frame(box, window, size):
    """A (left, top, right, bottom) box on the small crop, in full-frame pixels."""
    left, top, side = window
    scale = side / size
    x1, y1, x2, y2 = box
    return (left + x1 * scale, top + y1 * scale, left + x2 * scale, top + y2 * scale)
