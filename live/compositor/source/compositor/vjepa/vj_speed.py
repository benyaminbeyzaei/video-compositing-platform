"""Is the released V-JEPA 2.1 ViT-B fast enough for a 30 fps compositor on this machine?

A. encoder forward time at several input sizes (FP16, batch 1)
B. a stand-in for the per-frame path of step 4: upload a 720p background, warp a 512x512
   premultiplied object canvas with a 3x3 matrix, blend in linear light, download
C. a 30 fps loop for 10 s: per-frame path every frame, encoder refreshed once per second
   on two clips (background and object), either inline or from a second thread

Usage: python -I vj_speed.py REPO CKPT
"""

import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import vj_load  # noqa: E402

W, H = 1280, 720


def timed(fn, n=20, warm=5):
    ts = []
    for i in range(n + warm):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= warm:
            ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2], ts[int(len(ts) * 0.95) - 1]


def to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


class Overlay:
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        fg = torch.rand(1, 3, 512, 512, generator=g)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 512), torch.linspace(-1, 1, 512), indexing="ij")
        alpha = ((xx**2 + yy**2) < 0.8).float()[None, None]
        self.fg = torch.cat([to_linear(fg) * alpha, alpha], 1).cuda()  # premultiplied, linear light
        self.bg_cpu = torch.from_numpy(
            np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
        ).pin_memory()
        ys, xs = torch.meshgrid(
            torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij"
        )
        self.pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).cuda()  # H, W, 3

    def frame(self, k):
        s = 0.5 + 0.2 * np.sin(k / 30.0)
        C = torch.tensor(
            [[s, 0, 500 + 200 * np.sin(k / 50.0)], [0, s, 300.0], [0, 0, 1]], dtype=torch.float32, device="cuda"
        )
        bg = self.bg_cpu.cuda(non_blocking=True).permute(2, 0, 1)[None].float() / 255.0
        src = self.pix @ torch.linalg.inv(C).T  # output pixel -> canvas pixel
        grid = (src[..., :2] / src[..., 2:3]) / 255.5 - 1.0
        f = F.grid_sample(self.fg, grid[None], mode="bilinear", padding_mode="zeros", align_corners=True)
        out = f[:, :3] + (1 - f[:, 3:4]) * to_linear(bg)
        return (to_srgb(out).clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu()


def main():
    repo, ckpt = sys.argv[1:3]
    enc, _, _ = vj_load.load_encoder(repo, ckpt)
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        "| other use at start: %.1f GB" % (torch.cuda.mem_get_info()[1] / 2**30 - torch.cuda.mem_get_info()[0] / 2**30),
    )
    print("A. encoder forward, FP16, batch 1")
    for name, shape in (
        ("16 frames 384x384", (1, 3, 16, 384, 384)),
        ("16 frames 256x256", (1, 3, 16, 256, 256)),
        ("16 frames 384x672", (1, 3, 16, 384, 672)),
        ("8 frames 384x384", (1, 3, 8, 384, 384)),
        ("1 image 384x384", (1, 3, 1, 384, 384)),
        ("1 image 384x672", (1, 3, 1, 384, 672)),
        ("1 image 720x1280", (1, 3, 1, 720, 1280)),
    ):
        x = torch.randn(*shape, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            med, p95 = timed(lambda: enc(x))
            tokens = enc(x).shape[1]
        print("   %-20s %6d tokens  median %6.1f ms  p95 %6.1f ms" % (name, tokens, med, p95))

    ov = Overlay()
    k = [0]

    def one():
        k[0] += 1
        ov.frame(k[0])

    with torch.no_grad():
        med, p95 = timed(one, n=60)
    print(
        "B. per-frame stand-in for step 4 (upload, 3x3 warp, linear-light blend, download) at 1280x720: median %.1f ms, p95 %.1f ms"
        % (med, p95)
    )

    clip = torch.randn(1, 3, 16, 384, 384, device="cuda")

    def refresh():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            enc(clip)
            enc(clip)
            torch.cuda.synchronize()

    def loop(mode, seconds=10):
        stop = threading.Event()
        if mode == "thread":
            stream = torch.cuda.Stream()

            def worker():
                while not stop.is_set():
                    t0 = time.perf_counter()
                    with torch.cuda.stream(stream):
                        refresh()
                    stop.wait(max(0.0, 1.0 - (time.perf_counter() - t0)))

            th = threading.Thread(target=worker, daemon=True)
            th.start()
        times, late = [], 0
        t_start = time.perf_counter()
        for n in range(seconds * 30):
            due = t_start + n / 30.0
            now = time.perf_counter()
            if now < due:
                time.sleep(due - now)
            t0 = time.perf_counter()
            if mode == "inline" and n % 30 == 0:
                refresh()
            with torch.no_grad():
                ov.frame(n)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000
            times.append(dt)
            late += (time.perf_counter() - due) * 1000 > 33.4
        stop.set()
        a = np.array(times)
        print(
            "   %-34s frame time median %5.1f ms, p95 %5.1f ms, max %5.1f ms | frames finished late: %d of %d"
            % (mode, np.median(a), np.percentile(a, 95), a.max(), late, len(a))
        )

    print("C. 30 fps loop for 10 s, encoder refreshed once per second on two clips")
    loop("none")
    loop("inline")
    loop("thread")


if __name__ == "__main__":
    main()
