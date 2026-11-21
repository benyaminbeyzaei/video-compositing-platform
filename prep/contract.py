# Small helpers for the stages' check(folder) functions (docs/CONTRACTS.md): each raises ContractError with the file and
# what is wrong.
import json, math, os

from PIL import Image


class ContractError(Exception):
    pass


def need(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        raise ContractError(f"{path} is missing")
    return path


def read_json(folder, name, keys=()):
    """The JSON file, which must hold every key in keys."""
    path = need(folder, name)
    data = json.load(open(path))
    missing = [k for k in keys if k not in data]
    if missing:
        raise ContractError(f"{path} lacks {', '.join(missing)}")
    return data


def picture(folder, name, mode, size=None):
    """The PNG file opened, which must have this PIL mode and, if given, this (width, height)."""
    path = need(folder, name)
    im = Image.open(path)
    if im.mode != mode:
        raise ContractError(f"{path} has mode {im.mode}, not {mode}")
    if size is not None and im.size != tuple(size):
        raise ContractError(f"{path} is {im.size[0]} x {im.size[1]} px, not {size[0]} x {size[1]}")
    return im


def within(where, what, value, lo, hi):
    """value must be a finite number in lo..hi."""
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
        raise ContractError(f"{where}: {what} = {value!r} is not a number in {lo}..{hi}")


def check_made_with(where, cam):
    """The camera values an output was made with (metric_depth.made_with)."""
    within(where, "camera.f", cam.get("f"), 1, 1e6)
    within(where, "camera.theta_deg", cam.get("theta_deg"), -90, 90)
    within(where, "camera.h", cam.get("h"), 1e-3, 1e4)
