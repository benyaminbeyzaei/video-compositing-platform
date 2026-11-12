import numpy as np

from shadow_ratio import shadow_ratio


def test_finds_shadow_and_skips_object():
    bg = np.full((200, 400, 3), [80.0, 140.0, 60.0])
    ref = bg.copy()
    ref[150:160, 210:300] *= [0.6, 0.65, 0.8]  # shadow to the right of the feet
    ref[50:155, 190:210] = [200.0, 30.0, 30.0]  # red object, darker in green and blue only
    assert np.allclose(shadow_ratio(ref, bg, foot=(200, 155), head=(200, 55)), [0.6, 0.65, 0.8])
