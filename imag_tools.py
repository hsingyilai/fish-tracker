"""Tools for processing images for training, testing and tracking."""

from pathlib import Path
import cv2
import argparse
import numpy as np


def crop_by_tank(img_str: str, grid: int) -> np.ndarray:
    """Crop the image based on the tank's location and resize it.
    Args:
        img_str: name of the image file withouth .jpg.
        grid: the size of the output image will be grid x grid

    Return:
       Cropped image with size grid x grid x 3.
    """
    tank_name = img_str.rsplit("_", 1)[0] + ".txt"

    tank_path = Path(__file__).parent / "data" / "tank_labels" / tank_name
    return tank_path
    # square = image[top : top + side, left : left + side]
    # return cv2.resize(crop_img, (grid, grid), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load a corresponding tank label from image name"
    )
    parser.add_argument("img_str", type=str, help="name of the image without .jpg.")

    img_str = parser.parse_args().img_str

    tank_path = crop_by_tank(img_str, 10)

    print(
        [
            (float(x), float(y))
            for x, y in (line.split() for line in tank_path.read_text().splitlines())
        ]
    )
