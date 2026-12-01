# Depth stage: the metric depth picture of the plate for the page's depth test. The methods agree.py, depthpro2.py and
# fit.py differ only in how metric_depth.estimate ties the models to the ground; write() is shared.
# inputs: {"plate": <folder with plate.png>, "camera": <folder with camera.json>}
# params: {"page": <the background's page name for a saved set-up, default the out folder's name>, "setup": <{f,
#          theta_deg}, given by prep/run.py>, "cache": <default out/cache>}
#   -> out/depth/0000.png, out/depth/0000.json with the picture's scale inv_zc_max (prep/run.py copies it into
#      web/clips/<page>.json, where the page reads it) (docs/CONTRACTS.md)
import json, os, sys

import numpy as np
from PIL import Image

from contract import ContractError, check_made_with, picture, read_json, within
from metric_depth import camera, estimate, made_with, recipe
from models import DEPTHPRO2, ROOT

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import depth_png


def write(inputs, out, params, method):
    page = params.get("page") or os.path.basename(os.path.abspath(out))
    plate = np.asarray(Image.open(f"{inputs['plate']}/plate.png").convert("RGB"))
    cam = camera(inputs["camera"], page, params.get("setup"))
    zc = estimate(plate, cam, params.get("cache") or f"{out}/cache", method, params.get("size", DEPTHPRO2))
    inv_zc_max = depth_png(zc, f"{out}/depth/0000.png")
    json.dump(
        {"camera": made_with(cam), "recipe": recipe(method), "inv_zc_max": inv_zc_max},
        open(f"{out}/depth/0000.json", "w"),
    )


def check(folder):
    picture(folder, "depth/0000.png", "RGB")
    made = read_json(folder, "depth/0000.json", ["camera", "recipe", "inv_zc_max"])
    check_made_with(f"{folder}/depth/0000.json", made["camera"])
    within(f"{folder}/depth/0000.json", "inv_zc_max", made["inv_zc_max"], 1e-9, 1e9)
    if made["recipe"].get("method") not in ("agree", "agree2", "fit"):
        raise ContractError(f"{folder}/depth/0000.json: unknown recipe {made['recipe']}")
