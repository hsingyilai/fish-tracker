import numpy as np
from pathlib import Path

labels_dir = Path(__file__).parent / "data" / "labels"

for label_path in sorted(labels_dir.glob("*.txt")):
    if label_path.read_text():  # label is not empty
        print(label_path)
        print(label_path.stem)
