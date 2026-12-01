"""Controlled joint camera/occlusion LoRA pilot on real 16-frame video clips.

Launch in an isolated interpreter through compositor/vjepa/vj_joint_lora.py.
Only the frozen prefix activations are cached; gradients flow through the last
blocks, LoRA, and both heads. Cached final JEPA features cannot train adapters.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import camhead as CH, ground as G, numbers as N, occhead as OH, occlusion as OC


class QVLoRA(nn.Module):
    """Add separate rank-r updates to Q/V of a fused QKV projection; K is frozen."""

    def __init__(self, base, rank=4, alpha=4):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        if base.out_features != 3 * base.in_features:
            raise ValueError("requires a square-width fused QKV projection")
        self.base = base
        self.base.requires_grad_(False)
        d = base.in_features
        self.aq = nn.Parameter(torch.empty(rank, d))
        self.bq = nn.Parameter(torch.zeros(d, rank))
        self.av = nn.Parameter(torch.empty(rank, d))
        self.bv = nn.Parameter(torch.zeros(d, rank))
        nn.init.kaiming_uniform_(self.aq, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.av, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        q = F.linear(F.linear(x, self.aq), self.bq) * self.scale
        v = F.linear(F.linear(x, self.av), self.bv) * self.scale
        return y + torch.cat([q, torch.zeros_like(q), v], dim=-1)


def attach_lora(encoder, rank=4, blocks=2):
    if not 0 < blocks <= len(encoder.blocks):
        raise ValueError("invalid number of adapted blocks")
    encoder.requires_grad_(False)
    start = len(encoder.blocks) - blocks
    for block in encoder.blocks[start:]:
        base = block.attn.qkv
        block.attn.qkv = QVLoRA(base, rank, rank).to(base.weight.device)
    return start


def adapter_parameters(encoder):
    return {n: p for n, p in encoder.named_parameters() if p.requires_grad}


def enable_adapters(encoder, enabled):
    for m in encoder.modules():
        if isinstance(m, QVLoRA):
            m.enabled = enabled


def tail_features(encoder, prefix, start, checkpoint=False):
    x = prefix
    for block in encoder.blocks[start:]:

        def run(t, layer=block):
            return layer(t, mask=None, T=8, H_patches=24, W_patches=42, return_attn=False, mode="video")[0]

        if checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint as ckpt

            x = ckpt(run, x, use_reentrant=False)
        else:
            x = run(x)
    x = encoder.norms_block[-1](x)
    return x.float().reshape(x.shape[0], 8, 24 * 42, x.shape[-1]).mean(dim=1)


def capture_prefix(encoder, video, start):
    captured = []

    class Ready(Exception):
        pass

    def capture(module, args):
        captured.append(args[0].detach())
        raise Ready()

    hook = encoder.blocks[start].register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            encoder(video)
    except Ready:
        pass
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("failed to capture the frozen prefix")
    return captured[0]


def select_views(views, samples, counts, seed, include_camera_only=False):
    """Stratify within existing splits; never move a place between splits."""
    by_view = defaultdict(list)
    for i, sample in enumerate(samples):
        by_view[sample["view"]].append(i)
    result = {}
    rng = np.random.default_rng(seed)
    for split, count in counts.items():
        strata = defaultdict(list)
        for i, v in enumerate(views):
            if v.get("split") != split or v["flags"] or (i not in by_view and not include_camera_only):
                continue
            kinds = {samples[j]["kind"] for j in by_view[i]}
            strata[(v.get("town"), v["source"], bool(kinds & {"part", "hidden"}))].append(i)
        for values in strata.values():
            rng.shuffle(values)
        keys = sorted(strata, key=str)
        chosen = []
        while len(chosen) < count and any(strata.values()):
            rng.shuffle(keys)
            for key in keys:
                if strata[key] and len(chosen) < count:
                    chosen.append(strata[key].pop())
        result[split] = chosen
    return result, by_view


def fixed_crops(indices, samples, count, rng):
    selected = []
    for kind in OC.KINDS:
        group = [i for i in indices if samples[i]["kind"] == kind]
        rng.shuffle(group)
        selected += group[: max(1, count // 3)]
    rest = [i for i in indices if i not in selected]
    rng.shuffle(rest)
    return (selected + rest)[:count]


def cache_records(views, samples, counts, seed, include_camera_only=False, all_crops=False):
    selected, by_view = select_views(views, samples, counts, seed, include_camera_only=include_camera_only)
    rng = np.random.default_rng(seed)
    records = []
    for split, indices in selected.items():
        for vi in indices:
            v = views[vi]
            g = G.GroundCamera(*v["numbers"])
            crops = list(by_view[vi]) if all_crops else fixed_crops(by_view[vi], samples, 12, rng)
            for augmented in (False, True):
                if augmented:
                    new, back, par = CH.sample_augmentation(g, np.random.default_rng([seed, vi]), plain=0.0)
                else:
                    new, back, par = g, np.eye(3), dict(pitch=0.0, roll=0.0, zoom=1.0, flip=False)
                records.append(
                    dict(
                        view=vi,
                        id=v["id"],
                        split=split,
                        augmented=augmented,
                        y=CH.targets(new).tolist(),
                        back=back.tolist(),
                        par=par,
                        crops=[] if augmented else crops,
                    )
                )
    return selected, records


def prepare_cache(
    encoder, start, source, out, counts, seed, include_camera_only=False, all_crops=False, prefix_seed=None
):
    import vj_views as V

    views = N.load_manifest(os.path.join(source, "manifest.json"))["views"]
    info = json.load(open(os.path.join(source, "samples.json")))
    selected, records = cache_records(views, info["samples"], counts, seed, include_camera_only, all_crops)
    seed_array, seed_rows = None, {}
    if prefix_seed:
        seed_info = json.load(open(os.path.join(prefix_seed, "records.json")))
        if seed_info["prefix_start_block"] != start or seed_info["seed"] != seed:
            raise ValueError("prefix seed configuration differs")
        seed_array = np.load(os.path.join(prefix_seed, "prefix.npy"), mmap_mode="r")
        seed_rows = {(r["view"], r["augmented"]): i for i, r in enumerate(seed_info["records"])}
    path = os.path.join(out, "prefix.npy")
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(records), 8064, 768))

    def decode(record):
        if (record["view"], record["augmented"]) in seed_rows:
            return None
        v = views[record["view"]]
        sampled = V.sampled_frames(v["n"])
        s = V.window_starts(len(sampled), 16, 1)[0]
        indices = [sampled[min(s + j, len(sampled) - 1)] for j in range(16)]
        frame = V.decode(v["video"], indices)
        if frame is None:
            raise RuntimeError("cannot decode " + v["id"])
        grid = CH.sampling_grid(np.array(record["back"]), (V.BASE[1], V.BASE[0]), (v["W"], v["H"]), V.INPUT)
        x = torch.from_numpy(frame.copy()).permute(0, 3, 1, 2).float() / 255
        x = F.grid_sample(
            x, grid[None].expand(16, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False
        )
        x = (x - torch.tensor(V.MEAN)[None, :, None, None]) / torch.tensor(V.STD)[None, :, None, None]
        return x.transpose(0, 1)[None].contiguous()

    verified = False
    with ThreadPoolExecutor(4) as pool:
        for i, (record, x) in enumerate(zip(records, V.ahead(pool, decode, records, depth=4))):
            if x is None:
                cache[i] = seed_array[seed_rows[(record["view"], record["augmented"])]]
                continue
            x = x.cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                prefix = capture_prefix(encoder, x, start)
                if not verified:
                    full = encoder(x).float().reshape(1, 8, 1008, 768).mean(1)
                    from_tail = tail_features(encoder, prefix, start)
                    torch.testing.assert_close(from_tail, full, rtol=2e-3, atol=2e-3)
                    verified = True
                cache[i] = prefix[0].cpu().numpy()
            if (i + 1) % 20 == 0 or i + 1 == len(records):
                print(
                    "cache %d/%d %s %s augmented=%s"
                    % (i + 1, len(records), record["split"], record["id"], record["augmented"]),
                    flush=True,
                )
    cache.flush()
    plan = dict(
        seed=seed,
        counts={k: len(v) for k, v in selected.items()},
        selected=selected,
        records=records,
        cache_shape=list(cache.shape),
        prefix_tail_equivalence_verified=verified,
        source=os.path.abspath(source),
        include_camera_only=include_camera_only,
        all_crops=all_crops,
        seeded_clips=len(seed_rows),
        prefix_start_block=start,
        encoder_checkpoint=os.path.abspath(N.CKPT),
        encoder_checkpoint_bytes=os.path.getsize(N.CKPT),
        encoder_checkpoint_mtime_ns=os.stat(N.CKPT).st_mtime_ns,
        manifest_sha256=hashlib.sha256(open(os.path.join(source, "manifest.json"), "rb").read()).hexdigest(),
    )
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump(plan, f, indent=2)
    return plan


def summarize(rows):
    camera = [r for r in rows if r["task"] == "camera"]
    occ = [r for r in rows if r["task"] == "occlusion"]
    out = dict(
        camera_loss=float(np.mean([r["loss"] for r in camera])), occlusion_loss=float(np.mean([r["loss"] for r in occ]))
    )
    for augmented, label in ((False, "plain"), (True, "augmented")):
        group = [r for r in camera if r["augmented"] == augmented]
        out["camera_" + label] = dict(
            views=len(group),
            **{
                k: float(np.median([r["errors"][k] for r in group]))
                for k in ("down_deg", "v0_px", "tilt_deg", "f_pct", "h_pct", "units")
            },
        )
    for made, label in ((False, "stored"), (True, "generated"), (None, "all")):
        for kind in ("all", "part", "clear", "hidden"):
            group = [r for r in occ if (made is None or r["made"] == made) and (kind == "all" or r["kind"] == kind)]
            if group:
                out["occlusion_%s_%s" % (label, kind)] = dict(
                    windows=len(group), wrong_percent=100 * float(np.mean([r["wrong"] for r in group]))
                )
    return out


def occ_batch(data, record, samples, train=False, rng=None):
    indices = record["crops"]
    if train:
        indices = fixed_crops(indices, samples, 8, rng)
    dummy = torch.zeros(int(data["view"].max()) + 1, 1, 1)
    b = OC.batch_of(data, dummy, torch.tensor(indices), train=train)
    return indices, b


def evaluate(encoder, start, prefixes, plan, camera, occ, data, samples, splits, use_lora, max_views=None):
    encoder.eval()
    camera.eval()
    occ.eval()
    enable_adapters(encoder, use_lora)
    rows = []
    allowed = None
    if max_views is not None:
        allowed = set(r["view"] for r in plan["records"] if r["split"] in splits)
        allowed = set(sorted(allowed)[:max_views])
    with torch.no_grad():
        for ci, record in enumerate(plan["records"]):
            if record["split"] not in splits or (allowed is not None and record["view"] not in allowed):
                continue
            prefix = torch.from_numpy(np.array(prefixes[ci : ci + 1])).cuda()
            target = torch.tensor(record["y"], dtype=torch.float32, device="cuda")[None]
            with torch.autocast("cuda", dtype=torch.float16):
                features = tail_features(encoder, prefix, start)
                y = camera(CH.pool_tokens(features, 24, 42)).float()
                cam_loss = CH.loss(y, target)
            rows.append(
                dict(
                    task="camera",
                    view=record["view"],
                    split=record["split"],
                    augmented=record["augmented"],
                    loss=float(cam_loss),
                    y=y[0].cpu().tolist(),
                    target=record["y"],
                    errors=N.number_errors(y[0].cpu().numpy(), np.array(record["y"])),
                )
            )
            if record["crops"]:
                indices, b = occ_batch(data, record, samples)
                with torch.autocast("cuda", dtype=torch.float16):
                    ctx = occ.context(features)
                    logits = occ(
                        ctx.expand(len(indices), -1, -1, -1), b["frame"], b["alpha"], b["geom"], b["win"]
                    ).float()
                inside = b["weight"] > 0
                wrong = (((logits > 0) != (b["target"] > 0.5)) & inside).flatten(1).sum(1) / inside.flatten(1).sum(
                    1
                ).clamp_min(1)
                for j, sample in enumerate(indices):
                    m = samples[sample]
                    rows.append(
                        dict(
                            task="occlusion",
                            sample=sample,
                            view=record["view"],
                            split=record["split"],
                            kind=m["kind"],
                            made=bool(m.get("made")),
                            wrong=float(wrong[j]),
                            loss=float(OH.loss(logits[j : j + 1], b["target"][j : j + 1], b["weight"][j : j + 1])),
                        )
                    )
    return dict(summary={split: summarize([r for r in rows if r["split"] == split]) for split in splits}, rows=rows)


def checkpoint_state(camera, occ, encoder):
    return dict(
        camera={k: v.detach().cpu().clone() for k, v in camera.state_dict().items()},
        occlusion={k: v.detach().cpu().clone() for k, v in occ.state_dict().items()},
        adapter={k: v.detach().cpu().clone() for k, v in adapter_parameters(encoder).items()},
    )


def restore_state(state, camera, occ, encoder):
    camera.load_state_dict(state["camera"])
    occ.load_state_dict(state["occlusion"])
    with torch.no_grad():
        for key, p in adapter_parameters(encoder).items():
            p.copy_(state["adapter"][key].to(p))


def balanced_validation(result, baseline):
    a, b = result["summary"]["val"], baseline["summary"]["val"]
    return 0.5 * (a["camera_loss"] / b["camera_loss"] + a["occlusion_loss"] / b["occlusion_loss"])


def train_arm(name, use_lora, encoder, start, prefixes, plan, data, samples, baseline, scales, args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    camera, _ = CH.load(args.camera, "cuda")
    occ, _ = OH.load(args.occlusion, "cuda")
    params = list(camera.parameters()) + list(occ.parameters())
    groups = [dict(params=params, lr=args.head_lr)]
    if use_lora:
        groups.append(dict(params=list(adapter_parameters(encoder).values()), lr=args.lora_lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    plain = [i for i, r in enumerate(plan["records"]) if r["split"] == "train" and not r["augmented"]]
    steps = args.epochs * math.ceil(len(plain) / args.accumulate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, 0.1 * steps)) * 0.5 * (1 + math.cos(math.pi * s / max(1, steps)))
    )
    # Camera effect-loss gradients can be large near the horizon. Start below
    # AMP's language-model-oriented default scale and let it handle overflows.
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    best = (1.0, checkpoint_state(camera, occ, encoder), 0)
    best_trained = (float("inf"), None, -1)
    history, checks = [], {}
    skipped_steps = 0
    if len(plain) == 0:
        raise ValueError("no training views")
    # A fixed-schedule replay can reproduce a candidate without repeating all
    # later epochs. The optimizer schedule still uses the original total steps.
    for epoch in range(min(args.epochs, getattr(args, "run_epochs", args.epochs))):
        encoder.eval()
        camera.train()
        occ.train()
        enable_adapters(encoder, use_lora)
        order = rng.permutation(plain)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for step, ci in enumerate(order):
            group_size = min(args.accumulate, len(order) - (step // args.accumulate) * args.accumulate)
            view_loss = 0.0
            for augmented, camera_weight in ((False, 0.25), (True, 0.25)):
                index = int(ci) + int(augmented)
                record = plan["records"][index]
                assert record["augmented"] == augmented and record["view"] == plan["records"][int(ci)]["view"]
                prefix = torch.from_numpy(np.array(prefixes[index : index + 1])).cuda()
                target = torch.tensor(record["y"], dtype=torch.float32, device="cuda")[None]
                with torch.autocast("cuda", dtype=torch.float16):
                    if use_lora:
                        features = tail_features(encoder, prefix, start, checkpoint=True)
                    else:
                        with torch.no_grad():
                            features = tail_features(encoder, prefix, start)
                    y = camera(CH.pool_tokens(features, 24, 42)).float()
                    camera_loss = CH.loss(y, target)
                    loss = camera_weight * camera_loss / scales["camera_loss"]
                    if not augmented:
                        indices, b = occ_batch(data, record, samples, train=True, rng=rng)
                        ctx = occ.context(features)
                        logits = occ(
                            ctx.expand(len(indices), -1, -1, -1), b["frame"], b["alpha"], b["geom"], b["win"]
                        ).float()
                        occ_loss = OH.loss(logits, b["target"], b["weight"])
                        loss = loss + 0.5 * occ_loss / scales["occlusion_loss"]
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite training loss")
                if use_lora and not augmented and not checks:
                    adapters = list(adapter_parameters(encoder).values())
                    cg = torch.autograd.grad(camera_loss, adapters, retain_graph=True, allow_unused=True)
                    og = torch.autograd.grad(occ_loss, adapters, retain_graph=True, allow_unused=True)
                    checks = dict(
                        camera_adapter_gradient_norm=float(
                            torch.sqrt(sum(g.float().square().sum() for g in cg if g is not None))
                        ),
                        occlusion_adapter_gradient_norm=float(
                            torch.sqrt(sum(g.float().square().sum() for g in og if g is not None))
                        ),
                    )
                    if not all(math.isfinite(v) and v > 0 for v in checks.values()):
                        raise RuntimeError("both tasks must reach the shared adapters")
                    print(name + " joint-gradient check " + json.dumps(checks), flush=True)
                scaler.scale(loss / group_size).backward()
                view_loss += float(loss.detach())
            total += view_loss
            if (step + 1) % args.accumulate == 0 or step + 1 == len(order):
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_([p for group in groups for p in group["params"]], 1.0)
                if not torch.isfinite(norm):
                    skipped_steps += 1
                    print("%s AMP skipped overflow step; scale %.1f" % (name, scaler.get_scale()), flush=True)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 64 == 0:
                print(
                    "%s epoch %d/%d views %d/%d loss %.4f"
                    % (name, epoch + 1, args.epochs, step + 1, len(order), total / (step + 1)),
                    flush=True,
                )
        result = evaluate(encoder, start, prefixes, plan, camera, occ, data, samples, ["val"], use_lora)
        criterion = balanced_validation(result, baseline)
        rec = dict(
            epoch=epoch + 1,
            training_loss=total / len(order),
            validation_relative_loss=criterion,
            validation=result["summary"]["val"],
        )
        history.append(rec)
        if criterion < best[0]:
            best = (criterion, checkpoint_state(camera, occ, encoder), epoch + 1)
        if criterion < best_trained[0]:
            best_trained = (criterion, checkpoint_state(camera, occ, encoder), epoch + 1)
        print(
            "%s epoch %d complete joint validation %.5f; best epoch %d" % (name, epoch + 1, criterion, best[2]),
            flush=True,
        )
        folder = os.path.join(args.out, name)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
    candidate_folder = os.path.join(folder, "best_trained")
    os.makedirs(candidate_folder, exist_ok=True)
    restore_state(best_trained[1], camera, occ, encoder)
    candidate_extra = dict(
        joint_lora=use_lora,
        adapter="adapter.pt",
        best_epoch=best_trained[2],
        held_out="split",
        pilot=True,
        accepted=best_trained[0] < 1.0,
        validation_relative_loss=best_trained[0],
    )
    CH.save(camera, os.path.join(candidate_folder, "head.pt"), candidate_extra)
    OH.save(occ, os.path.join(candidate_folder, "occ.pt"), candidate_extra)
    torch.save(
        dict(
            config=dict(rank=args.rank, blocks=args.blocks, alpha=args.rank, enabled=use_lora, backbone=N.CKPT),
            state=best_trained[1]["adapter"],
            extra=candidate_extra,
        ),
        os.path.join(candidate_folder, "adapter.pt"),
    )
    restore_state(best[1], camera, occ, encoder)
    extra = dict(joint_lora=use_lora, adapter="adapter.pt", best_epoch=best[2], held_out="split", pilot=True)
    CH.save(camera, os.path.join(folder, "head.pt"), extra)
    OH.save(occ, os.path.join(folder, "occ.pt"), extra)
    torch.save(
        dict(
            config=dict(rank=args.rank, blocks=args.blocks, alpha=args.rank, enabled=use_lora, backbone=N.CKPT),
            state=best[1]["adapter"],
            extra=extra,
        ),
        os.path.join(folder, "adapter.pt"),
    )
    result = evaluate(
        encoder, start, prefixes, plan, camera, occ, data, samples, ["val", "eval", "eval_town"], use_lora
    )
    result.update(
        best_epoch=best[2],
        best_joint_validation=best[0],
        gradient_checks=checks,
        history=history,
        amp_skipped_steps=skipped_steps,
    )
    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def load_adapted_encoder(adapter_path, device="cuda", backbone=None):
    """Load an experimental adapter for ordinary full-video JEPA inference."""
    import vj_load

    blob = torch.load(adapter_path, map_location="cpu", weights_only=True)
    backbone = backbone or blob["config"]["backbone"]
    if not os.path.isfile(backbone):
        # ICF bundles record a node-local training path. The released local
        # checkpoint has the same EMA encoder even when training staged only EMA.
        backbone = N.CKPT
    encoder = vj_load.load_encoder(N.REPO, backbone, device=device)[0]
    attach_lora(encoder, blob["config"]["rank"], blob["config"]["blocks"])
    parameters = adapter_parameters(encoder)
    if set(parameters) != set(blob["state"]):
        raise ValueError("adapter parameter names differ")
    with torch.no_grad():
        for key, p in parameters.items():
            p.copy_(blob["state"][key].to(p))
    enable_adapters(encoder, blob["config"]["enabled"])
    return encoder.eval()


def main(argv=None):
    import vj_load

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=os.path.join(OC.T.DATA, "occlusion_expanded"))
    p.add_argument("--out", required=True)
    p.add_argument("--camera", default=N.HEAD)
    p.add_argument("--occlusion", default=os.path.join(OC.T.DATA, "occlusion_expanded", "occ.pt"))
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--train-views", type=int, default=256)
    p.add_argument("--val-views", type=int, default=64)
    p.add_argument("--eval-views", type=int, default=128)
    p.add_argument("--town-views", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--head-lr", type=float, default=1e-5)
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20261116)
    p.add_argument("--cache-only", action="store_true")
    args = p.parse_args(argv)
    if min(args.train_views, args.val_views, args.eval_views, args.town_views, args.epochs, args.accumulate) <= 0:
        raise ValueError("view counts, epochs and accumulation must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    if os.path.isfile(os.path.join(args.out, "summary.json")):
        raise ValueError("completed experiment already exists")
    started = time.time()
    encoder = vj_load.load_encoder(N.REPO, N.CKPT, device="cuda")[0]
    start = attach_lora(encoder, args.rank, args.blocks)
    print("Adapter trainable parameters:", sum(p.numel() for p in adapter_parameters(encoder).values()), flush=True)
    path = os.path.join(args.out, "plan.json")
    counts = dict(train=args.train_views, val=args.val_views, eval=args.eval_views, eval_town=args.town_views)
    if os.path.isfile(path):
        plan = json.load(open(path))
        if (
            plan["source"] != os.path.abspath(args.source)
            or plan["counts"] != counts
            or plan["seed"] != args.seed
            or plan.get("prefix_start_block") != start
            or plan.get("encoder_checkpoint") != os.path.abspath(N.CKPT)
            or plan.get("encoder_checkpoint_bytes") != os.path.getsize(N.CKPT)
            or plan.get("encoder_checkpoint_mtime_ns") != os.stat(N.CKPT).st_mtime_ns
            or plan["manifest_sha256"]
            != hashlib.sha256(open(os.path.join(args.source, "manifest.json"), "rb").read()).hexdigest()
        ):
            raise ValueError("cached plan does not match requested experiment")
    else:
        plan = prepare_cache(encoder, start, args.source, args.out, counts, args.seed)
    if args.cache_only:
        return
    prefixes = np.load(os.path.join(args.out, "prefix.npy"), mmap_mode="r")
    data, info = OC.load_samples(args.source, device="cuda", lazy=True)
    camera, _ = CH.load(args.camera, "cuda")
    occ, _ = OH.load(args.occlusion, "cuda")
    hashes = {path: hashlib.sha256(open(path, "rb").read()).hexdigest() for path in (args.camera, args.occlusion)}
    baseline = evaluate(
        encoder, start, prefixes, plan, camera, occ, data, info["samples"], ["val", "eval", "eval_town"], False
    )
    with open(os.path.join(args.out, "baseline.json"), "w") as f:
        json.dump(baseline, f, indent=2)
    calibration = evaluate(
        encoder, start, prefixes, plan, camera, occ, data, info["samples"], ["train"], False, max_views=32
    )["summary"]["train"]
    scales = {k: calibration[k] for k in ("camera_loss", "occlusion_loss")}
    print("Training-only loss scales:", scales, flush=True)
    initial = {k: p.detach().cpu().clone() for k, p in adapter_parameters(encoder).items()}
    control = train_arm(
        "heads_only", False, encoder, start, prefixes, plan, data, info["samples"], baseline, scales, args
    )
    with torch.no_grad():
        for key, param in adapter_parameters(encoder).items():
            param.copy_(initial[key].to(param))
    lora = train_arm("joint_lora", True, encoder, start, prefixes, plan, data, info["samples"], baseline, scales, args)
    for path, sha in hashes.items():
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha
    assert all(p.grad is None for n, p in encoder.named_parameters() if not p.requires_grad)
    result = dict(
        config=vars(args),
        trainable_adapter_parameters=sum(p.numel() for p in adapter_parameters(encoder).values()),
        baseline=baseline["summary"],
        heads_only=control["summary"],
        joint_lora=lora["summary"],
        selected_epochs=dict(heads_only=control["best_epoch"], joint_lora=lora["best_epoch"]),
        gradient_checks=lora["gradient_checks"],
        original_checkpoint_hashes=hashes,
        original_checkpoints_unchanged=True,
        frozen_base_has_no_gradients=True,
        seconds=time.time() - started,
        scope="pilot subset, one central 16-frame video clip plus one fixed camera augmentation per view; crop-resolution occlusion metrics",
    )
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


def record_video(record, view):
    """Reproduce exactly the fixed video/warp used for a prefix-cache record."""
    import vj_views as V

    sampled = V.sampled_frames(view["n"])
    start = V.window_starts(len(sampled), 16, 1)[0]
    indices = [sampled[min(start + j, len(sampled) - 1)] for j in range(16)]
    frames = V.decode(view["video"], indices)
    if frames is None:
        raise RuntimeError("cannot decode " + view["id"])
    grid = CH.sampling_grid(np.array(record["back"]), (V.BASE[1], V.BASE[0]), (view["W"], view["H"]), V.INPUT)
    x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float() / 255
    x = F.grid_sample(x, grid[None].expand(16, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False)
    x = (x - torch.tensor(V.MEAN)[None, :, None, None]) / torch.tensor(V.STD)[None, :, None, None]
    return x.transpose(0, 1)[None].contiguous()


def evaluate_native(out):
    """Original-resolution stored-mask errors for the same pilot test windows."""
    from . import occlusion_metrics as M, takes as T

    torch.set_num_threads(4)
    summary = json.load(open(os.path.join(out, "summary.json")))
    plan = json.load(open(os.path.join(out, "plan.json")))
    source = plan["source"]
    views = N.load_manifest(os.path.join(source, "manifest.json"))["views"]
    data, info = OC.load_samples(source, device="cuda", lazy=True)
    samples = info["samples"]
    prefixes = np.load(os.path.join(out, "prefix.npy"), mmap_mode="r")
    encoder = load_adapted_encoder(os.path.join(out, "joint_lora", "adapter.pt"))
    start = len(encoder.blocks) - summary["config"]["blocks"]
    cameras = {}
    heads = {}
    for name in ("baseline", "heads_only", "joint_lora"):
        hp = summary["config"]["camera"] if name == "baseline" else os.path.join(out, name, "head.pt")
        op = summary["config"]["occlusion"] if name == "baseline" else os.path.join(out, name, "occ.pt")
        cameras[name] = CH.load(hp, "cuda")[0]
        heads[name] = OH.load(op, "cuda")[0]
    chosen = [
        (i, r)
        for i, r in enumerate(plan["records"])
        if r["split"] == "eval" and not r["augmented"] and any(not samples[k].get("made") for k in r["crops"])
    ]
    rows = {name: [] for name in heads}
    verified = False
    for j, (ci, record) in enumerate(chosen):
        v = views[record["view"]]
        take = T.Take(v["take"])
        indices = [k for k in record["crops"] if not samples[k].get("made")]
        frames = [samples[k]["frame"] for k in indices]
        full = take.mask("fg", v["cam"], "mask_full", frames)
        truth = take.mask("comp", v["cam"], "mask_visible", frames) & full
        prefix = torch.from_numpy(np.array(prefixes[ci : ci + 1])).cuda()
        dummy = torch.zeros(len(views), 1, 1)
        b = OC.batch_of(data, dummy, torch.tensor(indices))
        for name, head in heads.items():
            enable_adapters(encoder, name == "joint_lora")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                features = tail_features(encoder, prefix, start)
                if name == "joint_lora" and not verified:
                    video = record_video(record, v).cuda()
                    live = encoder(video).float().reshape(1, 8, 1008, 768).mean(1)
                    torch.testing.assert_close(features, live, rtol=2e-3, atol=2e-3)
                    # Check ordinary full-video inference with the saved pair of heads.
                    torch.testing.assert_close(
                        cameras[name](CH.pool_tokens(features, 24, 42)),
                        cameras[name](CH.pool_tokens(live, 24, 42)),
                        rtol=2e-3,
                        atol=2e-3,
                    )
                    verified = True
                ctx = head.context(features)
                logits = head(ctx.expand(len(indices), -1, -1, -1), b["frame"], b["alpha"], b["geom"], b["win"]).float()
            for k, sample in enumerate(indices):
                m = samples[sample]
                w = data["win"][sample].numpy()
                win = (round(float(w[0]) * take.W), round(float(w[1]) * take.H), m["side"])
                pred = M.reconstruct(logits[k, 0].sigmoid(), win, (take.H, take.W)) > 0.5
                ref = M.reconstruct(b["target"][k, 0], win, (take.H, take.W)) > 0.5
                r = M.decompose(pred, ref, truth[k], full[k])
                rows[name].append(dict(r, sample=sample, view=v["id"], kind=m["kind"]))
        if (j + 1) % 20 == 0 or j + 1 == len(chosen):
            print("native pilot views %d/%d" % (j + 1, len(chosen)), flush=True)
    result = dict(
        live_adapter_and_camera_inference_verified=verified,
        scope="original-resolution held-out stored-object windows from the pilot; same one-clip support across arms",
        conditions={},
    )
    for name, values in rows.items():
        groups = {}
        for kind in ("all", "part", "clear", "hidden"):
            group = [r for r in values if kind == "all" or r["kind"] == kind]
            if group:
                keys = ("total", "representation", "prediction_disagreement", "introduced", "corrected")
                groups[kind] = dict(
                    windows=len(group), **{k: 100 * float(np.mean([r[k] for r in group])) for k in keys}
                )
        result["conditions"][name] = dict(summary=groups, rows=values)
    with open(os.path.join(out, "full_resolution.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v["summary"] for k, v in result["conditions"].items()}, indent=2), flush=True)
    return result
