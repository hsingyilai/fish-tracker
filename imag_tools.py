"""Tools for processing images for training, testing and tracking."""

from pathlib import Path
import cv2
import argparse
import numpy as np


def crop_by_tank(img_str: str, size: int) -> np.ndarray:
    """Crop the image to a square based on the tank's location with 0.05 of its longer dimension as extra margin, then resize it.
    Args:
        img_str: name of the image file without .jpg.
        size: the output image will have dimension size x size

    Return:
       Cropped image with dimension size x size x 3.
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
    img_side = round(longer * 1.1)
    img_left = round((tank_left + tank_right - img_side) / 2)
    img_top = round((tank_top + tank_bottom - img_side) / 2)

    crop_img = image[img_top : img_top + img_side, img_left : img_left + img_side]

    if crop_img.shape[:2] != (img_side, img_side):
        raise ValueError("the square goes past the edge of the picture")

    return cv2.resize(crop_img, (size, size), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load a corresponding tank label from image name, the crop and scale the image."
    )
    parser.add_argument("img_str", type=str, help="name of the image without .jpg.")

    img_str = parser.parse_args().img_str

    crop_img = crop_by_tank(img_str, 320)

    cv2.imshow("cropped", crop_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
