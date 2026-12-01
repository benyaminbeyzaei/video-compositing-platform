"""Do the frozen V-JEPA 2.1 ViT-B features carry what step 1 needs?

Works on a SAMPLE of takes (not all clips): fit simple linear read-outs on some takes,
show what they give on held-out example takes from other sites.

Two read-outs:
  global : pooled background features -> vanishing-line row v0, focal f, camera height h
  dense  : each feature block -> inverse depth; the ground plane fitted to the predicted
           depth gives v0 again (no camera labels used at test time)
"""

import json
import math
import subprocess
import sys

import cv2
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

W, H, CX, CY = 1280, 720, 640.0, 360.0
FEATS = sys.argv[1]
N_FIT, N_SHOW = 30, 10
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)

d = np.load(FEATS)
L = json.loads(str(d["labels"]))
takes = {}
BAD = {i for i, c in enumerate(L) if c["h"] < 0.25}  # camera-height label unusable (sloped site)
for i, c in enumerate(L):
    if i not in BAD:
        takes.setdefault((c["src"], c["take"]), []).append(i)


def pick(src, mp, n):
    ks = sorted(k for k in takes if k[0] == src and L[takes[k][0]]["map"] == mp)
    return [ks[j] for j in rng.choice(len(ks), size=n, replace=False)]


sample = (
    pick("c150", "Town07", 16)
    + pick("c150", "Town10HD_Opt", 16)
    + pick("b01", "Town07", 4)
    + pick("b01", "Town10HD_Opt", 4)
)
show = sample[12:16] + sample[28:32] + sample[35:36] + sample[39:40]  # 4 + 4 + 1 + 1 held-out takes
show_sites = {L[takes[k][0]]["site"] for k in show}
fit = [k for k in sample if k not in show and L[takes[k][0]]["site"] not in show_sites]
idx_fit = [i for k in fit for i in takes[k]]
idx_show = [i for k in show for i in takes[k]]
print(
    "sample: %d takes of %d; read-outs fitted on %d takes (%d clips), shown on %d held-out takes (%d clips) from other sites"
    % (len(sample), len(takes), len(fit), len(idx_fit), len(show), len(idx_show))
)


def targets(ii):
    return np.array([[L[i]["v0"] / H, math.log(L[i]["f"]), math.log(L[i]["h"])] for i in ii])


def ridge_fit(Xa, Ya, Xb, groups):
    """Standardise, choose the ridge strength by leave-take-out on the fitting takes, predict Xb."""
    sc = StandardScaler().fit(Xa)
    Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    ug = sorted(set(groups))
    groups = np.array(groups)
    best = None
    for alpha in (10.0, 100.0, 1000.0, 10000.0):
        err = 0.0
        for fold in range(5):
            te = np.isin(groups, ug[fold::5])
            m = Ridge(alpha=alpha).fit(Xa[~te], Ya[~te])
            err += ((m.predict(Xa[te]) - Ya[te]) ** 2 / Ya.var(0)).sum()
        if best is None or err < best[0]:
            best = (err, alpha)
    return Ridge(alpha=best[1]).fit(Xa, Ya).predict(Xb), best[1]


def step1_errors(i, v0, f, h):
    """Errors that matter for step 1 on clip i, given predicted v0 (px), f (px), h (m)."""
    c = L[i]
    out = dict(v0=abs(v0 - c["v0"]), f=100 * abs(f / c["f"] - 1), h=100 * abs(h / c["h"] - 1))
    if np.isfinite(c["v_near"]) and c["v_near"] - c["v0"] > 30 and c["v_far"] - c["v0"] > 15:
        ratio = lambda q: (c["v_far"] - q) / (c["v_near"] - q)
        out["size"] = 100 * abs(ratio(v0) / ratio(c["v0"]) - 1) if c["v_near"] - v0 > 5 else float("nan")
        vm = 0.5 * (c["v_near"] + c["v_far"])
        t_true = math.atan((CY - c["v0"]) / c["f"])
        t_pred = math.atan((CY - v0) / f)
        side = lambda q, t, hh: (vm - q) * math.cos(t) / hh
        fs = lambda q, t, ff: (vm - q) * math.cos(t) / ff
        out["side"] = 100 * abs(side(v0, t_pred, h) / side(c["v0"], t_true, c["h"]) - 1)
        out["ratio"] = 100 * abs(fs(v0, t_pred, f) / fs(c["v0"], t_true, c["f"]) - 1)
    return out


def summarise(name, errs):
    keys = ("v0", "f", "h", "size", "side", "ratio")
    med = {k: np.nanmedian([e.get(k, np.nan) for e in errs]) for k in keys}
    p90 = {k: np.nanpercentile([e.get(k, np.nan) for e in errs], 90) for k in keys}
    print(
        "  %-34s v0 %5.0f px (90%%: %4.0f) | f %4.0f %% | h %4.0f %% | size along path %5.1f %% (90%%: %5.1f) | sideways rate %4.0f %% | forward/sideways %4.0f %%"
        % (name, med["v0"], p90["v0"], med["f"], med["h"], med["size"], p90["size"], med["side"], med["ratio"])
    )


grp = [L[i]["take"] for i in idx_fit]
Ya = targets(idx_fit)
print("\nGLOBAL READ-OUT (median error over the held-out example clips)")
# baselines
role_mean = {}
for r in {L[i]["role"] for i in idx_fit}:
    role_mean[r] = Ya[[L[i]["role"] == r for i in idx_fit]].mean(0)
allmean = Ya.mean(0)
errs = [
    step1_errors(i, *(lambda y: (y[0] * H, math.exp(y[1]), math.exp(y[2])))(role_mean.get(L[i]["role"], allmean)))
    for i in idx_show
]
summarise("baseline: average for that camera type", errs)
P, a = ridge_fit(d["rgb_rows"][idx_fit], Ya, d["rgb_rows"][idx_show], grp)
summarise(
    "baseline: raw colour per image row",
    [step1_errors(i, p[0] * H, math.exp(p[1]), math.exp(p[2])) for i, p in zip(idx_show, P)],
)
results = {}
for tag, name in (("w", "wide 384x672"), ("s", "square 384x384")):
    for li, layer in enumerate((5, 8, 11)):
        Xa = np.concatenate(
            [
                d[tag + "_glob"][idx_fit][:, li],
                d[tag + "_rows"][idx_fit][:, li].astype(np.float32).reshape(len(idx_fit), -1),
            ],
            1,
        )
        Xb = np.concatenate(
            [
                d[tag + "_glob"][idx_show][:, li],
                d[tag + "_rows"][idx_show][:, li].astype(np.float32).reshape(len(idx_show), -1),
            ],
            1,
        )
        P, a = ridge_fit(Xa, Ya, Xb, grp)
        results[(tag, layer)] = P
        summarise(
            "V-JEPA %s, layer %d" % (name, layer + 1),
            [step1_errors(i, p[0] * H, math.exp(p[1]), math.exp(p[2])) for i, p in zip(idx_show, P)],
        )


# ---------------------------------------------------------------- dense read-out
def depth_grid(c):
    t = (c["start"] + 64) / 30.0
    dp = c["path"].replace("/rgb.", "/depth.")
    if dp.endswith(".mp4"):
        buf = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                "%.4f" % t,
                "-i",
                dp,
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
        ).stdout
        z = np.frombuffer(buf, np.uint8).reshape(H, W).astype(np.float64) * 100.0 / 255.0
    else:
        buf = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                "%.4f" % t,
                "-i",
                dp,
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
        ).stdout
        b = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float64)
        z = np.minimum(1000.0 * (b[..., 2] + 256.0 * b[..., 1] + 65536.0 * b[..., 0]) / (256.0**3 - 1), 100.0)
    return cv2.resize(1.0 / np.maximum(z, 0.5), (21, 12), interpolation=cv2.INTER_AREA)


def plane_v0(q):
    """Vanishing-line row from a 12 x 21 grid of inverse depth: RANSAC affine fit on the lower rows."""
    vv, uu = np.mgrid[0:12, 0:21]
    u = (uu + 0.5) * W / 21
    v = (vv + 0.5) * H / 12
    sel = vv >= 4
    u, v, q = u[sel], v[sel], q[sel]
    A = np.c_[u, v, np.ones(len(u))]
    r = np.random.default_rng(0)
    best = None
    for _ in range(300):
        j = r.choice(len(u), 3, replace=False)
        try:
            p = np.linalg.solve(A[j], q[j])
        except np.linalg.LinAlgError:
            continue
        if p[1] <= 0:
            continue
        inl = np.abs(A @ p - q) < 0.06 * np.abs(q) + 2e-4
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 6:
        return float("nan")
    p = np.linalg.lstsq(A[best], q[best], rcond=None)[0]
    return -(p[0] * CX + p[2]) / p[1]


print("\nDENSE READ-OUT (each feature block -> inverse depth, then the ground plane -> v0)")
Dfit = np.stack([depth_grid(L[i]) for i in idx_fit])
Dshow = np.stack([depth_grid(L[i]) for i in idx_show])
Xa = d["w_grid"][idx_fit].astype(np.float32).reshape(-1, 768)
Xb = d["w_grid"][idx_show].astype(np.float32).reshape(-1, 768)
sc = StandardScaler().fit(Xa)
m = Ridge(alpha=100.0).fit(sc.transform(Xa), np.log(Dfit.reshape(-1)))
Pd = np.exp(m.predict(sc.transform(Xb))).reshape(Dshow.shape)
rel = np.abs(Pd / Dshow - 1)
print(
    "  per-block depth error on held-out clips: median %.0f %%, mean %.0f %%   (blocks nearer than 100 m: median %.0f %%)"
    % (100 * np.median(rel), 100 * rel.mean(), 100 * np.median(rel[Dshow > 0.0101]))
)
e_true, e_pred = [], []
for n, i in enumerate(idx_show):
    c = L[i]
    v_t, v_p = plane_v0(Dshow[n]), plane_v0(Pd[n])
    e_true.append(step1_errors(i, v_t, c["f"], c["h"]) if np.isfinite(v_t) else {})
    e_pred.append(step1_errors(i, v_p, c["f"], c["h"]) if np.isfinite(v_p) else {})
summarise("ground fit on TRUE block depth", e_true)
summarise("ground fit on PREDICTED block depth", e_pred)

print(
    "\nEXAMPLES (held-out clips; global read-out from V-JEPA wide, last layer; dense = ground fit on predicted depth)"
)
P = results[("w", 11)]
print(
    "  %-26s %-8s | v0 true / global / dense | f true / pred | h true / pred | size error along the path: global, dense"
    % ("take, camera", "type")
)
for n, i in enumerate(idx_show):
    c = L[i]
    p = P[n]
    eg = step1_errors(i, p[0] * H, math.exp(p[1]), math.exp(p[2]))
    ed = e_pred[n]
    vd = plane_v0(Pd[n])
    print(
        "  %-26s %-8s | %5.0f / %5.0f / %5.0f px   | %5.0f / %5.0f   | %4.2f / %4.2f m  | %s, %s"
        % (
            c["take"][-14:] + " " + c["cam"],
            c["role"],
            c["v0"],
            p[0] * H,
            vd,
            c["f"],
            math.exp(p[1]),
            c["h"],
            math.exp(p[2]),
            ("%.1f %%" % eg["size"]) if "size" in eg and np.isfinite(eg["size"]) else "n/a",
            ("%.1f %%" % ed["size"]) if "size" in ed and np.isfinite(ed["size"]) else "n/a",
        )
    )
