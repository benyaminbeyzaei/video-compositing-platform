# Live method for testing the frame kind: a flat colour at 1280 x 720 with the frame number and the keys held.
from PIL import Image, ImageDraw, ImageFont

TITLE = "Test frames (no model)"
VERSION = 1
KIND = "frame"
FPS = 30
OPTIONS = ()
font = None


def open(request):
    global font
    font = ImageFont.load_default(size=72)


def step(t, keys):
    n = round(t * FPS)
    picture = Image.new("RGB", (1280, 720), (40, 70, 110))
    draw = ImageDraw.Draw(picture)
    draw.text((80, 240), f"frame {n}", fill="white", font=font)
    draw.text((80, 380), "keys: " + (" ".join(k.removeprefix("Key") for k in keys) or "none"), fill="white", font=font)
    return picture, {}
