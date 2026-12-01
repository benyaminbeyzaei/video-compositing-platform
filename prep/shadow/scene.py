# The object's first shadow from the background's own light: finds the cast shadows on the clean plate's ground, measures
# how dark they are per colour channel, and finds the sun direction that would cast them from the scene's standing things.
# Shadow stage, scene method.
# inputs: {"plate": <folder with plate.png>, "camera": <folder with camera.json>, "rows": <folder with depth/rows.png>}
# params: {"page": <the background's page name, for a saved set-up's f and theta_deg; default the out folder's name>,
#          "setup": <{f, theta_deg} of the saved set-up, given by prep/run.py; then page is not read>, "cache": <folder for the models' outputs, default out/cache>}
#   -> out/shadow.json ("sun", "sun_source", "sun_confidence", ["sun_reason"], "shadow", "shadow_source",
#      "sun_estimates", "shadow_warnings", "shadow_recipe"; prep/assemble.py copies them into clip.json) and
#      out/depth/shadow_mask.png (docs/CONTRACTS.md)
# Reads the ground rows (a ground pixel holds its own row) and metric_depth's estimate of the plate. prep/README.md,
# Shadow from the scene, says how it was tested. World: X right, Y up, Z forward; the sun is a unit vector from the ground
# towards it.
import json, os

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, binary_opening, label, uniform_filter

from metric_depth import camera, estimate, ground_mask, ground_zc, made_with, world_points

VERSION = 1
RECIPE = {"method": "shadow", "version": 1}  # recorded in shadow.json; the store follows VERSION
DARK = 0.15  # log units, about 14 %: a shadow is at least this much darker than the lit ground in every channel
TONE = 0.6  # log units: the channels' darkening may differ by at most this (blue sky light), more is another material
MIN_REGION = 5e-4  # share of the picture: smaller dark spots are texture
SMOOTH = 7  # px: the box filter on log colour before thresholding (grass texture)
BAND = 4  # px: the bands inside and outside a region's edge for its darkness, SMOOTH // 2 + 1 away from it
STRIDE = 6  # px: the march is scored on every STRIDE-th ground pixel (the fine pass on half of it)
MIN_THING = 1e-3  # share of the picture: smaller standing pieces cast no shadow in the march
FAR = 30.0  # metres: farther things cast no shadow (monocular depth is too squeezed out there)
MARCH, STEPS, THICK = (
    10.0,
    48,
    0.45,
)  # metres, as the page's background shadows (web/main.js litFrom), thickness widened
PEAK = 2.0  # best match over the median match: below, the direction is not clear
MIN_MATCH = 0.15  # and the best match must be at least this (match())
EXPLAINED = 0.2  # a dark region is a cast shadow of the found sun when this share of it is predicted
AGREE_DEG = 20  # the two cues agree when their sun azimuths are this close
DEFAULT_SHADOW = [0.65, 0.65, 0.65]  # the page's defaults (web/main.js)


def ground_from_rows(rows):
    """Ground pixels: those whose ground row is their own row (within 3 rows)."""
    own = np.arange(rows.shape[0])[:, None] + 0.5
    return np.abs(rows - own) <= 3


def read_rows(folder):
    """depth/rows.png as rows (nan beyond the ground), as the rows stage writes it."""
    v = np.asarray(Image.open(f"{folder}/depth/rows.png").convert("RGB")).astype(np.int64)
    v = v[..., 0] * 256 + v[..., 1]
    return np.where(v == 0, np.nan, (v - 1) / json.load(open(f"{folder}/depth/rows.json"))["scale"])


def lit_ground(logc, ground):
    """The lit ground's log colour per row and channel: per band of 8 rows the 70th percentile over the ground (most of a
    lawn is lit), then a quadratic in the row through them, refitted once without bands far off it."""
    h = logc.shape[0]
    bands = [(r, logc[r : r + 8][ground[r : r + 8]]) for r in range(0, h, 8)]
    bands = [(r + 4, np.percentile(v, 70, axis=0)) for r, v in bands if len(v) >= 50]
    y = np.array([r for r, _ in bands], float)
    v = np.array([p for _, p in bands])
    if len(y) < 3:
        return None
    rows = np.arange(h, dtype=float)
    out = np.empty((h, 3))
    for c in range(3):
        k = np.polyfit(y, v[:, c], 2)
        off = np.abs(v[:, c] - np.polyval(k, y))
        keep = off <= 3 * np.median(off) + 1e-6
        out[:, c] = np.polyval(np.polyfit(y[keep], v[keep, c], 2), rows)
    return out


def shadow_mask(rgb, ground):
    """Cast shadows on the ground: darker than the lit ground at that row by DARK or more in all three channels, with
    channels darkened alike (TONE), smoothed over SMOOTH px, cleaned into filled regions of at least MIN_REGION of the picture.
    Dark ground that is not shadow (soil, a path) is found too; the direction step tells them apart."""
    lin = (rgb / 255.0) ** 2.2
    logc = np.stack([uniform_filter(np.log(lin[..., c] + 1e-3), SMOOTH) for c in range(3)], -1)
    lit = lit_ground(logc, ground)
    if lit is None:
        return np.zeros(ground.shape, bool)
    d = lit[:, None, :] - logc
    m = ground & (d.min(-1) > DARK) & (d.max(-1) - d.min(-1) < TONE)
    m = binary_opening(m, np.ones((3, 3)))
    lab, n = label(m)
    sizes = np.bincount(lab.ravel())
    big = np.flatnonzero(sizes >= MIN_REGION * m.size)
    return binary_fill_holes(np.isin(lab, big[big > 0])) & ground


def darkness(rgb, mask, ground):
    """Shadowed / lit per channel (sRGB values, like tools/shadow_ratio.py): per region the 25th percentile in a band BAND
    px wide inside its edge over the same in a band outside (lit ground only), both kept SMOOTH // 2 + 1 px off the edge,
    which the smoothing blurs. The same percentile on both sides cancels the texture, and under leaves it takes the full
    shadow between the sunflecks, as an object's solid shadow is. Then the median over regions weighted by the inner
    band's size (about the edge's length). None when no region has both bands."""
    lab, n = label(mask)
    gap = SMOOTH // 2 + 1
    ratios, weights = [], []
    for k in range(1, n + 1):
        r = lab == k
        inner = binary_erosion(r, iterations=gap)
        inside = inner & ~binary_erosion(inner, iterations=BAND)
        outer = binary_dilation(r, iterations=gap)
        outside = binary_dilation(outer, iterations=BAND) & ~outer & ground & ~binary_dilation(mask, iterations=gap)
        if inside.sum() < 20 or outside.sum() < 20:
            continue
        ratios.append(np.percentile(rgb[inside], 25, 0) / np.maximum(np.percentile(rgb[outside], 25, 0), 1))
        weights.append(inside.sum())
    if not ratios:
        return None
    ratios, weights = np.array(ratios), np.array(weights, float)
    out = []
    for c in range(3):  # weighted median
        o = np.argsort(ratios[:, c])
        cum = np.cumsum(weights[o])
        out.append(float(ratios[o, c][np.searchsorted(cum, cum[-1] / 2)]))
    return out


def sun_vector(az, el):
    """Azimuth (compass angle, 0 = forward +Z, 90 = right +X) and elevation in degrees -> unit vector to the sun."""
    a, e = np.radians(az), np.radians(el)
    return np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def sun_angles(s):
    return float(np.degrees(np.arctan2(s[0], s[2]))) % 360, float(np.degrees(np.arctan2(s[1], np.hypot(s[0], s[2]))))


def march_depth(zc, cam, ground, rows):
    """The depth the march tests against, as the page's G-buffer: the flat ground's depth on the ground (by the depth or
    by the ground rows); only things that stand on the found ground (a ground row), nearer than FAR, cast a shadow, not
    the sky or the backdrop beyond it, and only things of at least MIN_THING of the picture: the blade tips of grass tufts
    and low plants would otherwise cast shadows onto their own dark gaps."""
    flat = ground_mask(zc, cam) | ground
    things, _ = label(~flat & np.isfinite(rows) & (zc < FAR))
    sizes = np.bincount(things.ravel())
    big = np.flatnonzero(sizes >= MIN_THING * zc.size)
    caster = np.isin(things, big[big > 0])
    return np.where(flat, ground_zc(cam, *zc.shape), np.where(caster, zc, np.inf))


def predict(points, zc, cam, sun):
    """For world points on the ground: True where the march towards the sun lands behind the pictured surface (nearer
    than it by 3 % plus up to THICK metres), as the page's litFrom does, with hard thresholds and the thickness counted
    from the 3 %, so far things cast too."""
    t = MARCH * (np.arange(STEPS) + 0.5) / STEPS
    S = points[:, None, :] + t[None, :, None] * sun  # (N, STEPS, 3)
    th = np.radians(cam["theta_deg"])
    yc = (cam["h"] - S[..., 1]) * np.cos(th) - S[..., 2] * np.sin(th)
    zs = (cam["h"] - S[..., 1]) * np.sin(th) + S[..., 2] * np.cos(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam["cx"] + cam["f"] * S[..., 0] / zs
        v = cam["cy"] + cam["f"] * yc / zs
    h, w = zc.shape
    ok = (zs > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    dz = np.full(zs.shape, -1.0)
    dz[ok] = zs[ok] - zc[v[ok].astype(int), u[ok].astype(int)]
    return np.any((dz > 0.03 * zs) & (dz < 0.03 * zs + THICK), 1)


def match(pred, obs):
    """How well a predicted shadow matches the observed one: the share of the prediction that is dark (precision) times
    the square root of the share of the dark ground it covers (recall). Dark ground no sun could explain (soil, dark
    plants, shadows of things outside the picture) lowers every candidate's recall alike instead of ruling the score."""
    tp = (pred & obs).sum()
    return float(tp / max(pred.sum(), 1) * np.sqrt(tp / max(obs.sum(), 1)))


def search(observed, ground, zc, cam):
    """Tries suns (azimuth every 5 deg, elevation every 5 deg from 15 to 75) on every STRIDE-th ground pixel, then every
    degree within 5 deg of the best on twice as many. Returns (sun, best match, best over median match, coarse table)."""

    def at(stride):
        sel = np.zeros(ground.shape, bool)
        sel[::stride, ::stride] = True
        sel &= ground
        z = ground_zc(cam, *ground.shape)
        pts = world_points(np.where(sel, z, 1.0), cam)[sel]
        return pts, observed[sel]

    pts, obs = at(STRIDE)
    table = {
        (az, el): match(predict(pts, zc, cam, sun_vector(az, el)), obs)
        for az in range(0, 360, 5)
        for el in range(15, 80, 5)
    }
    (az0, el0), best = max(table.items(), key=lambda kv: kv[1])
    peak = best / max(np.median(list(table.values())), 1e-6)
    pts, obs = at(STRIDE // 2)
    fine = {
        (az % 360, el): match(predict(pts, zc, cam, sun_vector(az, el)), obs)
        for az in range(az0 - 5, az0 + 6)
        for el in range(max(10, el0 - 5), min(85, el0 + 5) + 1)
    }
    (az, el), score = max(fine.items(), key=lambda kv: kv[1])
    return sun_vector(az, el), score, peak, table


def base_cue(observed, ground, rows, zc, cam):
    """The second cue: for each standing thing (connected pixels with a ground row that are not ground, at least 0.2 % of
    the picture), the shadow region touching its lowest rows points away from the sun; its far end gives the azimuth, its
    length against the thing's height the elevation. The thing with the largest touching shadow is used. None if none."""
    h, w = ground.shape
    things, n = label(np.isfinite(rows) & ~ground & np.isfinite(zc))
    shadows, _ = label(observed)
    zg = ground_zc(cam, h, w)
    P = world_points(np.where(np.isfinite(zg), zg, 1.0), cam)
    best = None
    for k in range(1, n + 1):
        t = things == k
        if t.sum() < 2e-3 * t.size:
            continue
        vs, us = np.nonzero(t)
        foot_v = vs.max()
        foot = t & (np.arange(h)[:, None] >= foot_v - 3)
        touch = np.unique(shadows[binary_dilation(foot, iterations=6)])
        touch = touch[touch > 0]
        if not len(touch):
            continue
        sh = np.isin(shadows, touch)
        fu = int(np.median(us[vs >= foot_v - 3]))
        base = P[min(foot_v + 1, h - 1), fu]
        d = P[sh] - base
        far = np.argmax(np.hypot(d[:, 0], d[:, 2]))
        length = float(np.hypot(d[far, 0], d[far, 2]))
        # the thing's height: its top pixel's ray at the base's distance
        top_v = vs.min()
        zb = zg[min(foot_v + 1, h - 1), fu]
        height = float(world_points(np.full((h, w), zb), cam)[top_v, fu][1])
        if length < 0.2 or height <= 0:
            continue
        if best is None or sh.sum() > best[0]:
            az = float(np.degrees(np.arctan2(-d[far, 0], -d[far, 2]))) % 360  # the sun is opposite the shadow
            best = (int(sh.sum()), az, float(np.degrees(np.arctan2(height, length))), height, length)
    return (
        None
        if best is None
        else {
            "azimuth": round(best[1], 1),
            "elevation": round(best[2], 1),
            "height_m": round(best[3], 2),
            "length_m": round(best[4], 2),
        }
    )


def explained(mask, ground, zc, cam, sun):
    """The dark regions of which at least EXPLAINED is predicted by the sun (every other pixel in each direction tested):
    its cast shadows, without the soil and dark plants."""
    sel = np.zeros(ground.shape, bool)
    sel[::2, ::2] = True
    sel &= mask
    pred = np.zeros(ground.shape, bool)
    pred[sel] = predict(world_points(np.where(sel, ground_zc(cam, *ground.shape), 1.0), cam)[sel], zc, cam, sun)
    lab, n = label(mask)
    hit = np.bincount(lab[sel], weights=pred[sel], minlength=n + 1) / np.maximum(
        np.bincount(lab[sel], minlength=n + 1), 1
    )
    keep = np.flatnonzero(hit >= EXPLAINED)
    return np.isin(lab, keep[keep > 0])


def angle_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def analyse(rgb, rows, zc, cam):
    """Everything from one picture: the fields for clip.json, and the shadow mask (for pictures)."""
    ground = ground_from_rows(rows)
    mask = shadow_mask(rgb, ground)
    share = float(mask.sum() / max(ground.sum(), 1))
    est = {"shadow_share_of_ground": round(share, 4)}
    sun, why, cast = None, "", mask
    if mask.any():
        zm = march_depth(zc, cam, ground, rows)
        s, score, peak, _ = search(mask, ground, zm, cam)
        az, el = sun_angles(s)
        est["march"] = {
            "azimuth": round(az, 1),
            "elevation": round(el, 1),
            "match": round(score, 3),
            "peak": round(peak, 2),
        }
        cue = base_cue(mask, ground, rows, zm, cam)
        est["base"] = cue
        if peak >= PEAK and score >= MIN_MATCH:
            sun = s
            if cue is None:
                est["chosen"], conf = "march (no thing with a shadow at its base)", "medium"
            elif angle_diff(cue["azimuth"], az) <= AGREE_DEG:
                est["chosen"], conf = "march (the base cue agrees)", "high"
            else:
                est["chosen"], conf = (
                    (
                        f"march (the base cue is {angle_diff(cue['azimuth'], az):.0f} deg off; the march "
                        "uses every shadow, the base cue one)"
                    ),
                    "low",
                )
        else:
            why = f"no clear direction (best match {score:.2f}, {peak:.2f} times the median)"
    else:
        why = "no cast shadow found on the ground"
    fields = {}
    if sun is None:
        fields.update(sun=None, sun_source="default", sun_confidence=None, sun_reason=why)
        est["chosen"] = "default"
    else:
        fields.update(sun=[round(float(x), 6) for x in sun], sun_source="estimated", sun_confidence=conf)
        cast = explained(mask, ground, zm, cam, sun)
    ratio = darkness(rgb, cast, ground) if cast.any() else None
    warnings = []
    if ratio is not None:
        if any(not 0.2 <= r <= 0.95 for r in ratio):
            warnings.append(f"darkness {[round(r, 3) for r in ratio]} outside 0.2 to 0.95: not used")
            ratio = None
        elif ratio[2] < ratio[0]:
            warnings.append("shadow darker in blue than in red: unusual under a sky")
    fields.update(
        shadow=[round(r, 3) for r in ratio] if ratio else DEFAULT_SHADOW,
        shadow_source="estimated" if ratio else "default",
    )
    est["darkness_from"] = "the regions the found sun explains" if cast is not mask else "every dark region"
    fields["sun_estimates"] = est
    fields["shadow_warnings"] = warnings
    return fields, mask


def run(inputs, out, params):
    """Estimates the shadow of the background and writes it into shadow.json; depth/shadow_mask.png keeps the dark
    regions found."""
    page = params.get("page") or os.path.basename(os.path.abspath(out))
    rgb = np.asarray(Image.open(f"{inputs['plate']}/plate.png").convert("RGB")).astype(float)
    cam = camera(inputs["camera"], page, params.get("setup"))
    zc = estimate(rgb.astype(np.uint8), cam, params.get("cache") or f"{out}/cache")
    fields, mask = analyse(rgb, read_rows(inputs["rows"]), zc, cam)
    os.makedirs(f"{out}/depth", exist_ok=True)
    Image.fromarray(mask).save(f"{out}/depth/shadow_mask.png")
    fields["shadow_recipe"] = {**RECIPE, "camera": made_with(cam)}
    json.dump(fields, open(f"{out}/shadow.json", "w"), indent=2)
    print(
        f"shadow: direction {fields['sun_source']}"
        + (
            f" ({fields['sun_reason']})"
            if fields["sun"] is None
            else " compass %.1f deg, height %.1f deg, confidence %s"
            % (*sun_angles(fields["sun"]), fields["sun_confidence"])
        )
        + f"; darkness {fields['shadow_source']} {fields['shadow']}; {json.dumps(fields['sun_estimates'])}"
    )
