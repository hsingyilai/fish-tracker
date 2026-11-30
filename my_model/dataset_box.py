"""Load pictures, their tank labels and fish labels. Crop and output in a format for training or testing."""

import sys
from pathlib import Path

# let python look a folder up first when we import stuff
sys.path.insert(0, str(Path(__file__).parent.parent))
