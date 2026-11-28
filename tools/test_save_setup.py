import pytest

from save_setup import merge

SETUP = {"theta_deg": 8.0, "f": 1244.4, "sun": [-0.5, 0.7, -0.5], "shadow": [0.6, 0.6, 0.6], "light": "lamp", "lamp": [-1.5, 7.0, 2.0]}


def test_merge_keeps_other_values():
    old = {"shadow": [0.616, 0.667, 0.784], "setup": {"f": 1.0}, "objects": {"a": {"object_height": 1.0, "x": 1}, "b": {"object_height": 2.0}}}
    new = {"setup": SETUP, "objects": {"a": {"object_height": 1.5}}}
    assert merge(old, new) == {"shadow": [0.616, 0.667, 0.784], "setup": SETUP,
                               "objects": {"a": {"object_height": 1.5, "x": 1}, "b": {"object_height": 2.0}}}


def test_merge_rejects_other_text():
    with pytest.raises(ValueError):
        merge({}, {"shadow": [1, 1, 1]})


def test_merge_rejects_the_old_four_keys():
    with pytest.raises(ValueError):
        merge({}, {"setup": {k: SETUP[k] for k in ("theta_deg", "f", "sun", "shadow")}, "objects": {}})
