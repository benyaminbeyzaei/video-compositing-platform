import numpy as np

from make_green import over


def test_over():
    rgba = np.array([[[200, 100, 50, 255], [200, 100, 50, 0], [255, 0, 0, 128]]], np.uint8)
    out = over(rgba, [0, 177, 64])
    assert out[0, 0].tolist() == [200, 100, 50]  # opaque: the object
    assert out[0, 1].tolist() == [0, 177, 64]  # clear: the backdrop
    assert out[0, 2].tolist() == [128, 88, 32]  # half: the mix, rounded
