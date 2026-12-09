"""Tools for processing images for training, testing and tracking."""

from pathlib import Path
import cv2
import argparse
import numpy as np
from typing import NamedTuple


class LabelOnGrid(NamedTuple):
    """Holds the label in a format for processed frame with grid."""

    N: int  # Which grid is the fish, start with 0, counted from left to right then go down, -1 if no fish.
    dx: float  # Fish's fractional position from left to right inside the grid, 0 if no fish.
    dy: float  # Fish's fractional position from top to bottom inside the grid, 0 if no fish.
    width: float  # Width of the labeled box in unit of grid, 0 if no fish.
    height: float  # Height of the labeled box in unit of grid, 0 if no fish.


class ImageTarget(NamedTuple):
    """Tuple of processed image and label"""

    scal_img: np.ndarray  # Cropped and scaled image.
    label_on_grid: LabelOnGrid  # Label in grid format


EXTRA_MARGIN_RATIO = 0.05


def crop_by_tank(img_str: str, size: int) -> tuple[np.ndarray, list[int]]:
    """Crop the image to a square based on the tank's location with EXTRA_MARGIN_RATIO of its longer dimension as extra margin, then resize it.
    Args:
        img_str: name of the image file without .jpg.
        size: the output image will have dimension size x size

    Return:
       scal_img: Cropped image with dimension size x size x 3.
       crop_range: List of y's and x's denoting the image was cropped to [y_start:y_end, x_start:x_end].
    """
    tank_name = img_str.rsplit("_", 1)[0] + ".txt"
    tank_path = Path(__file__).parent / "data" / "tank_labels" / tank_name

    img_name = img_str + ".jpg"
    img_path = Path(__file__).parent / "data" / "frames" / img_name

    image = cv2.imread(img_path)  # y, x, BGR
    if image is None:
        raise FileNotFoundError(f"Cannot read {img_path}.")

    height, width, _ = image.shape
    tank_corners = np.array(
        [
            (float(x) * width, float(y) * height)
            for x, y in (line.split() for line in tank_path.read_text().splitlines())
        ]
    )

    x_corners = tank_corners[:, 0]
    y_corners = tank_corners[:, 1]

    tank_left = min(x_corners)
    tank_right = max(x_corners)
    tank_top = min(y_corners)
    tank_bottom = max(y_corners)

    longer = max(tank_right - tank_left, tank_bottom - tank_top)
    img_side = round(longer * (1 + 2 * EXTRA_MARGIN_RATIO))
    img_left = round((tank_left + tank_right - img_side) / 2)
    img_top = round((tank_top + tank_bottom - img_side) / 2)

    y_start = img_top
    y_end = img_top + img_side
    x_start = img_left
    x_end = img_left + img_side

    crop_range = [y_start, y_end, x_start, x_end]

    crop_img = image[y_start:y_end, x_start:x_end, :]

    if crop_img.shape[:2] != (img_side, img_side):
        raise ValueError("the square goes past the edge of the picture")

    scal_img = cv2.resize(crop_img, (size, size), interpolation=cv2.INTER_AREA)

    return scal_img, crop_range


def get_fish_target(img_str: str, crop_range: list[int], grid: int) -> LabelOnGrid:
    """Split the image into grid x grid regions and gives the training target.
    Args:
        img_str: name of the image file without .jpg. The image must contain the fish.
        crop_range: [y_start, y_end, x_start, x_end], the image was cropped to [y_start: y_end, x_start: x_end]
        grid: The position of fish will be mapped to a grid x grid heatmap.

    Return:
        LabelOnGrid containing the label in a format for processed frame with grid.
    """
    img_path = Path(__file__).parent / "data" / "frames" / (img_str + ".jpg")

    [full_height, full_width, _] = cv2.imread(
        img_path
    ).shape  # full height/width in pixels of the original image

    label_path = Path(__file__).parent / "data" / "labels" / (img_str + ".txt")

    label_cooridnates = label_path.read_text().split()
    if not label_cooridnates:  # empty label file means no fish
        raise ValueError(f"No fish in {img_str}.jpg, must use images with fish.")

    [_, x_str, y_str, box_width_str, box_height_str] = label_cooridnates
    x = float(x_str)
    y = float(y_str)
    box_width = float(box_width_str)
    box_height = float(box_height_str)

    y_start = crop_range[0]
    x_start = crop_range[2]
    x_end = crop_range[3]

    grid_width = (x_end - x_start) / grid

    # which column in the grid is the label's center
    column = int((x * full_width - x_start) / grid_width)
    # which row in the grid is the label's center
    row = int((y * full_height - y_start) / grid_width)

    dx = (x * full_width - x_start - column * grid_width) / grid_width
    dy = (y * full_height - y_start - row * grid_width) / grid_width

    width = box_width * full_width / grid_width
    height = box_height * full_height / grid_width

    N = grid * row + column

    return LabelOnGrid(N, dx, dy, width, height)


def load_fish(dates: list[str], size: int, grid: int) -> list[ImageTarget]:
    """Process and return all images from the input dates, also return the training target.
    Args:
        dates: Names of video, or how they start ex: ["20261126_105333","20261127","202612"].
        size: The output image will have dimension size x size.
        grid: The position of fish will be mapped to a grid x grid heatmap.

    Return:
       img_target_list: List of input image and expected target for training.
    """
    labels_dir = Path(__file__).parent / "data" / "labels"

    img_target_list = []

    for label_path in sorted(labels_dir.glob("*.txt")):
        img_str = label_path.stem
        # skip to next label_path if the date doesn't match
        if not img_str.startswith(tuple(dates)):
            continue

        scal_img, crop_range = crop_by_tank(img_str, size)

        if label_path.read_text():  # label is not empty
            label_on_grid = get_fish_target(img_str, crop_range, grid)
        else:  # label is empty, no fish
            label_on_grid = LabelOnGrid(-1, 0.0, 0.0, 0.0, 0.0)

        img_target = ImageTarget(scal_img, label_on_grid)
        img_target_list.append(img_target)

    return img_target_list


def overlap(
    out_label: LabelOnGrid, tar_label: LabelOnGrid, size: int, grid: int
) -> bool:
    """Determine if the output box and target box has IoU >= 0.5, IoU is intercepting area over union area
    Args:
        out_label: Label output from the model network.
        tar_label: Target label.
        size: The images were scaled to size x size.
        grid: The network finds location on grid x grid.

    Return:
        True if the IoU >= 0.5, False otherwise.
    """
    if tar_label.N == -1:
        raise ("The target has no fish, should not compute overlap.")

    out_row, out_col = out_label.N // grid, out_label.N % grid
    # x, y position in units of pixel, in the range of size x size
    x_pixel, y_pixel = (
        (out_col + out_label.dx) * size / grid,
        (out_row + out_label.dy) * size / grid,
    )
    # width, height in units of pixel, in the range of size x size
    w_pixel, h_pixel = out_label.width * size / grid, out_label.height * size / grid

    tar_row, tar_col = tar_label.N // grid, tar_label.N % grid
    tar_x, tar_y = (
        (tar_col + tar_label.dx) * size / grid,
        (tar_row + tar_label.dy) * size / grid,
    )
    tar_w, tar_h = tar_label.width * size / grid, tar_label.height * size / grid

    # the shared rectangle: from the larger left edge to the smaller right edge
    across = max(
        0,
        min(x_pixel + w_pixel / 2, tar_x + tar_w / 2)
        - max(x_pixel - w_pixel / 2, tar_x - tar_w / 2),
    )
    down = max(
        0,
        min(y_pixel + h_pixel / 2, tar_y + tar_h / 2)
        - max(y_pixel - h_pixel / 2, tar_y - tar_h / 2),
    )
    intersection = across * down
    union = w_pixel * h_pixel + tar_w * tar_h - intersection
    return intersection / union >= 0.5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load frames from dates.")
    parser.add_argument(
        "dates", nargs="+", help="dates such as 20261126, separated by spaces"
    )
    args = parser.parse_args()

    print(load_fish(args.dates, 320, 40)[2])

    # crop_img, crop_range = crop_by_tank(img_str, 320)

    # grid = 10

    # label_on_grid = get_fish_target(img_str, crop_range, grid)
    # print(label_on_grid)

    # view = cv2.resize(crop_img, (960, 960), interpolation=cv2.INTER_NEAREST)
    # step = 960 // grid
    # for i in range(1, grid):
    #     p = i * step
    #     cv2.line(view, (p, 0), (p, 959), (128, 128, 128), 1)  # vertical line
    #     cv2.line(view, (0, p), (959, p), (128, 128, 128), 1)  # horizontal line

    # cv2.imshow("grid", view)
    # cv2.waitKey(0)

    # cv2.imshow("cropped", crop_img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
