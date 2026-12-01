"""Full-resolution occlusion errors on held-out stored-object evaluation windows.

Run: python -m compositor.occlusion_metrics [--device cuda] [--limit N]
The reference is the saved, quantized training target reconstructed with the exact
runtime firmness and paste operations. Its error measures the label/resize pipeline,
not a mathematical lower bound on all possible 192-square predictions. Generated
samples are excluded because their original full-resolution labels are not stored.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import os

import numpy as np
import torch

from . import numbers as N, occhead as OH, occlusion as OC, takes as T


def decompose(pred, reference, truth, inside):
    """All fractions use the original complete-object area as their denominator."""
    pred, reference, truth, inside = [np.asarray(x, dtype=bool) for x in (pred, reference, truth, inside)]
    area = int(inside.sum())
    if not area:
        raise ValueError("empty complete object")
    model_wrong = pred != truth
    reference_wrong = reference != truth
    frac = lambda x: float((x & inside).sum()) / area
    return dict(
        pixels=area,
        total=frac(model_wrong),
        representation=frac(reference_wrong),
        prediction_disagreement=frac(pred != reference),
        introduced=frac(model_wrong & ~reference_wrong),
        corrected=frac(~model_wrong & reference_wrong),
        shared=frac(model_wrong & reference_wrong),
    )


def reconstruct(probability, win, hw):
    firm = ((probability.float() - OC.SURE[0]) / (OC.SURE[1] - OC.SURE[0])).clamp(0, 1)
    return OH.paste(firm, win, hw).cpu().numpy()


def summarize(rows):
    keys = ("total", "representation", "prediction_disagreement", "introduced", "corrected", "shared", "crop_error")
    return dict(
        windows=len(rows),
        views=len({r["view"] for r in rows}),
        **{k: float(np.mean([r[k] for r in rows])) for k in keys},
    )


def evaluate(folder=OC.OUT, manifest=None, device=None, limit=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    views = N.load_manifest(manifest)["views"]
    data, info = OC.load_samples(folder, device=device, lazy=True)
    tokens, token_info = OC.load_tokens(folder, device=device)
    path = os.path.join(folder, "occ.pt")
    head, extra = OH.load(path, device)
    if extra.get("held_out") != "split":
        raise ValueError("this evaluation requires a checkpoint trained with held_out=split")
    if token_info["ids"] != [v["id"] for v in views]:
        raise ValueError("token order does not match the manifest")
    if head.size != data["target"].shape[-1]:
        raise ValueError("checkpoint and saved target resolutions differ")
    groups = defaultdict(list)
    for i, m in enumerate(info["samples"]):
        if not m.get("made") and views[m["view"]].get("split") in ("eval", "eval_town"):
            groups[m["view"]].append(i)
    if limit is not None:
        groups = dict(list(groups.items())[:limit])
    rows = []
    for j, (view, indices) in enumerate(groups.items()):
        v = views[view]
        take = T.Take(v["take"])
        frames = [info["samples"][i]["frame"] for i in indices]
        full = take.mask("fg", v["cam"], "mask_full", frames)
        truth = take.mask("comp", v["cam"], "mask_visible", frames) & full
        with torch.inference_mode():
            ctx = head.context(tokens[view : view + 1])
            for start in range(0, len(indices), 24):
                ids = indices[start : start + 24]
                b = OC.batch_of(data, tokens, torch.tensor(ids))
                logits = head(ctx.expand(len(ids), -1, -1, -1), b["frame"], b["alpha"], b["geom"], b["win"])
                prob = logits.sigmoid()
                for k, i in enumerate(ids):
                    n = start + k
                    m = info["samples"][i]
                    w = data["win"][i].numpy()
                    win = (round(float(w[0]) * take.W), round(float(w[1]) * take.H), m["side"])
                    predicted = reconstruct(prob[k, 0], win, (take.H, take.W))
                    reference = reconstruct(b["target"][k, 0], win, (take.H, take.W))
                    r = decompose(predicted > 0.5, reference > 0.5, truth[n], full[n])
                    inside = b["alpha"][k, 0] > 0.5
                    r["crop_error"] = float(
                        (((prob[k, 0] > 0.5) != (b["target"][k, 0] > 0.5)) & inside).sum() / inside.sum().clamp_min(1)
                    )
                    rows.append(
                        dict(r, sample=i, view=v["id"], split=v["split"], kind=m["kind"], object=m.get("object"))
                    )
        print("view %d/%d: %s, %d windows" % (j + 1, len(groups), v["id"], len(indices)), flush=True)
    if not rows:
        raise ValueError("no held-out stored-object windows")
    summary = {"all": summarize(rows)}
    for field in ("split", "kind", "object"):
        for value in sorted({r[field] for r in rows}, key=str):
            summary["%s:%s" % (field, value)] = summarize([r for r in rows if r[field] == value])
    result = dict(
        checkpoint_sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
        scope="held-out stored objects; saved evaluation windows and clip features; macro average over windows",
        definition="total = representation + introduced - corrected; prediction_disagreement = introduced + corrected",
        reference="saved uint8 visible-alpha target -> runtime firmness -> bilinear paste -> threshold 0.5; round-trip baseline, not a lower bound",
        limited_views=limit,
        summary=summary,
        rows=rows,
    )
    output = os.path.join(folder, "resolution_metrics%s.json" % ("_limit%d" % limit if limit is not None else ""))
    with open(output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(output)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=OC.OUT)
    p.add_argument("--manifest")
    p.add_argument("--device")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    evaluate(args.out, args.manifest, args.device, args.limit)
