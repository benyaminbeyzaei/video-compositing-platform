# Self-check of the matte stage's foot point.
# Run: prep/.venv/bin/python prep/test_object.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matte import foot_and_height


def test_foot_and_height():
    a = np.zeros((3, 50, 50))
    a[:2, 10:30, 20:31] = 1                                  # the last frame is empty and is skipped
    assert foot_and_height(a) == ([25.5, 30.0], 20.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
