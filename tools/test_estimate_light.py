import numpy as np

from estimate_light import smooth, sun_strength


def test_sun_strength_inverts_ground_gain():
    ratio = np.array([0.61, 0.66, 0.78])
    q = 1 / ratio ** 2.2 - 1
    k = np.array([1.0, 0.25, 0.6])
    gain = (1 + k[:, None] * q) / (1 + q)
    assert np.allclose(sun_strength(gain, ratio), k)


def test_smooth_is_centred():
    assert np.allclose(smooth(np.array([0.0, 0, 5, 0, 0])), [5 / 3, 5 / 4, 1, 5 / 4, 5 / 3])
