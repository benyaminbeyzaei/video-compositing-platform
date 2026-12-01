"""Default source and dense prediction raster for compositor heads."""

import argparse
from pathlib import Path

NATIVE_HW = (720, 1280)
LEGACY_HW = (384, 672)
CARLA_GEOMETRY = Path(__file__).resolve().parents[1] / "data/geometry_labels_720p"


def resolution_flags(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--legacy-384p",
        dest="hw",
        action="store_const",
        const=LEGACY_HW,
        help="Reproduce the older 672×384 dense-head raster",
    )
    group.add_argument("--native-720p", dest="hw", action="store_const", const=NATIVE_HW, help=argparse.SUPPRESS)
    parser.set_defaults(hw=NATIVE_HW)
