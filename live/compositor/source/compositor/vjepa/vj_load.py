"""Build the V-JEPA 2.1 ViT-B encoder from the official code and load the released weights.

The official code is imported from its own folder; the two third-party imports it needs
(timm.models.layers.drop_path, einops.rearrange) come from tiny stand-ins next to this
file, so no package is installed.
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load_encoder(repo, ckpt, device="cuda", out_layers=None):
    for p in (os.path.join(HERE, "shims"), repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    from app.vjepa_2_1.models import vision_transformer as vit_encoder

    enc = vit_encoder.vit_base(
        patch_size=16,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        n_output_distillation=1,
        out_layers=out_layers,
    )
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    keys = list(sd.keys())
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd["ema_encoder"].items()}
    missing = enc.load_state_dict(state, strict=True)
    enc = enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, keys, missing


if __name__ == "__main__":
    repo, ckpt = sys.argv[1], sys.argv[2]
    enc, keys, missing = load_encoder(repo, ckpt)
    n = sum(p.numel() for p in enc.parameters())
    print("checkpoint keys:", keys)
    print("load:", missing)
    print("encoder parameters: %.1f M" % (n / 1e6))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        x = torch.randn(1, 3, 16, 384, 384, device="cuda")
        y = enc(x)
        print("video clip 16x384x384 ->", tuple(y.shape))
        x = torch.randn(1, 3, 1, 384, 384, device="cuda")
        print("single image 384x384 ->", tuple(enc(x).shape))
        x = torch.randn(1, 3, 16, 384, 672, device="cuda")
        print("video clip 16x384x672 ->", tuple(enc(x).shape))
    import time

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        x = torch.randn(1, 3, 16, 384, 384, device="cuda")
        for i in range(25):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enc(x)
            torch.cuda.synchronize()
            if i == 5:
                ts = []
            if i >= 5:
                ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    print("forward 16x384x384, FP16: median %.1f ms" % ts[len(ts) // 2])
