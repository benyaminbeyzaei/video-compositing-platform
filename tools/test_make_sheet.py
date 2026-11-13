import numpy as np
from PIL import Image

from make_sheet import make_sheet


def test_frame_2_reads_back(tmp_path):
    rng = np.random.default_rng(0)
    tiles = [rng.integers(0, 256, (4, 4, 4), dtype=np.uint8) for _ in range(3)]
    sheet, layout = make_sheet(tiles)
    assert layout == {'columns': 8, 'rows': 1, 'frames': 3, 'tile': 4}
    Image.fromarray(sheet).save(tmp_path / 'sheet.png')
    back = np.asarray(Image.open(tmp_path / 'sheet.png'))[0:4, 8:12]  # frame 2: row 0, column 2
    t = tiles[2].astype(int)
    assert (back[..., 3] == t[..., 3]).all()
    assert (back[..., :3] == np.round(t[..., :3] * t[..., 3:] / 255)).all()


def test_long_loop_stays_near_square():
    for n, size, columns in [(64, 512, 8), (150, 512, 13), (300, 384, 18)]:
        _, layout = make_sheet([np.zeros((size, size, 4), np.uint8)] * n)
        assert layout['columns'] == columns and max(layout['columns'], layout['rows']) * size <= 8192, layout
