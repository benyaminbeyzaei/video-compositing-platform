# Depth stage (optional, pair.py --depth): the metric depth picture of the plate for the page's depth test. The methods
# agree.py and fit.py differ only in how metric_depth.estimate ties the models to the ground; write() is shared.
# inputs: {"plate": <folder with plate.png>, "camera": <folder with camera.json>}
# params: {"page": <the background's page name, default the out folder's name>, "cache": <default out/cache>}
#   -> out/depth/0000.png, out/depth/0000.json and {"depth": {"inv_zc_max"}} in web/clips/<page>.json (docs/CONTRACTS.md)
import json, os, sys

import numpy as np
from PIL import Image

from contract import ContractError, check_made_with, picture, read_json
from metric_depth import camera, estimate, made_with, recipe
from models import ROOT

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import write_depth_png


def write(inputs, out, params, method):
    page = params.get("page") or os.path.basename(os.path.abspath(out))
    plate = np.asarray(Image.open(f"{inputs['plate']}/plate.png").convert("RGB"))
    cam = camera(inputs["camera"], page)
    zc = estimate(plate, cam, params.get("cache") or f"{out}/cache", method)
    png = os.path.abspath(f"{out}/depth/0000.png")
    os.chdir(ROOT)  # write_depth_png writes web/clips/<page name>.json relative to the repository root
    write_depth_png(zc, png, page)
    json.dump({"camera": made_with(cam), "recipe": recipe(method)}, open(f"{os.path.dirname(png)}/0000.json", "w"))


def check(folder):
    picture(folder, "depth/0000.png", "RGB")
    made = read_json(folder, "depth/0000.json", ["camera", "recipe"])
    check_made_with(f"{folder}/depth/0000.json", made["camera"])
    if made["recipe"].get("method") not in ("agree", "fit"):
        raise ContractError(f"{folder}/depth/0000.json: unknown recipe {made['recipe']}")
