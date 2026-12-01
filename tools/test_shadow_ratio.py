import numpy as np

from shadow_ratio import shadow_ratio


def test_finds_shadow_and_skips_object():
    bg = np.full((200, 400, 3), [80.0, 140.0, 60.0])
    ref = bg.copy()
    ref[150:160, 210:300] *= [0.6, 0.65, 0.8]  # shadow to the right of the feet
    ref[50:155, 190:210] = [200.0, 30.0, 30.0]  # red object, darker in green and blue only
    assert np.allclose(shadow_ratio(ref, bg, foot=(200, 155), head=(200, 55)), [0.6, 0.65, 0.8])


def test_object_mask_keeps_dark_object_out():
    bg = np.full((200, 400, 3), [80.0, 140.0, 60.0])
    ref = bg.copy()
    ref[150:160, 210:300] *= 0.6  # shadow
    ref[55:155, 190:210] *= 0.2  # dark object, darker than the shadow in every channel
    obj = np.zeros((200, 400), bool)
    obj[55:155, 190:210] = True
    assert np.allclose(shadow_ratio(ref, bg, foot=(200, 155), head=(200, 55), obj=obj), [0.6] * 3)


def test_object_mask_scales_and_places_tile(tmp_path):
    from PIL import Image
    from shadow_ratio import object_mask

    tile = np.zeros((10, 10, 4), np.uint8)
    tile[2:8, 3:7, 3] = 255  # object: rows 2-7, columns 3-6; foot pixel (5, 8)
    Image.fromarray(tile).save(tmp_path / "t.png")
    # 1 m is 4 tile px; foot - head = 0.5 m * 8 px/m = 4 px, so the tile is drawn at scale 2 with its foot on (50, 80)
    mask = object_mask(tmp_path / "t.png", {"foot": [5, 8], "px_per_m": 4}, 0.5, (50, 80), (50, 76), (120, 120))
    rows, cols = np.where(mask)
    # object at rows 80 - 12 .. 80 + 0 and columns 50 - 4 .. 50 + 4 at scale 2, grown by 3 px (one more for the bilinear edge)
    assert abs(rows.min() - (68 - 3)) <= 1 and abs(rows.max() - (79 + 3)) <= 1
    assert abs(cols.min() - (46 - 3)) <= 1 and abs(cols.max() - (53 + 3)) <= 1
