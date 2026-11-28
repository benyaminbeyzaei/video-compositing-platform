# Live method: the clip's object with its full mask (as given_mask) and a third panel, "visibility": per tile pixel, how
# much of the object a trained occlusion head (_occ_head.py) says is not hidden behind the background. The page multiplies
# the object by it instead of its own hiding. The background's scene maps are made once per loop when it opens.
import json
import subprocess
import time

import numpy as np

import given_mask  # live/server.py puts live/methods/ and prep/ on the path

VERSION = 1
KIND = 'object_layer'
FPS = 30
OPTIONS = ('clip', 'visibility')
mode, frames, boxes, centres, pictures, maps, step_f, view, last = 'model', None, None, None, None, None, 1, None, {}


def preload():
    """Only on a GPU: on the laptop it would load the 1.66 GB encoder at every start --local, for every method."""
    import torch
    if torch.cuda.is_available():
        import _occ_head as oh
        oh.head(), oh.encoder()


def decode(path, crop, size):
    """Every frame of the video's rectangle crop (x, y, w, h), scaled to size (w, h) with the area filter: uint8 [N, h, w, 3]."""
    x, y, w, h = crop
    out = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-vf',
                          f'crop={w}:{h}:{x}:{y}:exact=1,scale={size[0]}:{size[1]}:flags=area', '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True)
    return np.frombuffer(bytearray(out.stdout), np.uint8).reshape(-1, size[1], size[0], 3)


def open(request, background):
    """request: {"clip"} as given_mask; "visibility": "model" (default) or "split" (a test pattern: the left half of the
    tile hidden, the right half shown; no background or model needed). background: the folder start --bg copied."""
    global mode, frames, boxes, centres, pictures, maps, step_f, view
    import torch
    import _occ_head as oh
    mode = request.get('visibility', 'model')
    if mode not in ('model', 'split'):
        raise ValueError(f'visibility: "model" or "split", not {mode!r}')
    info = given_mask.open(request)
    frames = torch.from_numpy(np.stack([np.asarray(p) for p in given_mask.frames])).to(oh.DEVICE)
    boxes = oh.placements(frames[..., 3])
    r = torch.arange(oh.TILE, device=oh.DEVICE, dtype=torch.float64) + 0.5
    centres = torch.stack(torch.meshgrid(r, r, indexing='ij')[::-1], -1)  # tile pixel centres (x, y)
    info = {**info, 'panels': ['colour', 'alpha', 'visibility']}
    if mode == 'split':
        return info
    if background is None or not (background / 'clip.json').exists():
        raise ValueError('learned_hiding needs the background: start the session with tools/live_session.py start --bg <name>')
    clip = json.loads((background / 'clip.json').read_text())
    video = background / ('movers/atlas.mp4' if (clip.get('movers') or {}).get('path') == 'frame_diff' else 'atlas.mp4')
    if not video.exists():
        raise ValueError(f'{video.name} is missing in the background folder: start the session with start --bg <name>')
    bx, by, bw, bh = clip['atlas']['background']  # the picture; the band below it holds other data
    view = oh.view(bw, bh)
    from camera.vjepa_head import BASE, model_view
    vx, vy, wc, hc = model_view(bw, bh)
    pictures = torch.from_numpy(decode(video, (bx + vx, by + vy, wc, hc), (oh.MW, oh.MH))).to(oh.DEVICE).permute(0, 3, 1, 2)
    step_f = oh.step_of(clip['fps'])
    maps = oh.scene_maps(decode(video, (bx + vx, by + vy, wc, hc), (BASE[1], BASE[0])), step_f)
    z = torch.zeros(1, 3, oh.SIZE, oh.SIZE, device=oh.DEVICE)
    with torch.no_grad(), torch.autocast(oh.DEVICE, dtype=torch.float16, enabled=oh.DEVICE == 'cuda'):
        oh.head()(maps[:1], z, z[:, :1], torch.zeros(1, 6, device=oh.DEVICE), torch.zeros(1, 4, device=oh.DEVICE))  # warm-up
    return {**info, 'scene_maps': len(maps)}  # the program adds the background's name to the hello


def step(t, keys, state):
    import torch
    import _occ_head as oh
    i = int(t * FPS) % len(frames)
    rgba, box = frames[i], boxes[i].tolist()
    a = time.perf_counter()
    b = c = None
    if mode == 'split':
        vis = torch.ones(oh.TILE, oh.TILE, device=oh.DEVICE)
        vis[:, :oh.TILE // 2] = 0
    elif state is None or np.isnan(box[0]):  # nothing to place yet: the object shown whole
        vis = torch.ones(oh.TILE, oh.TILE, device=oh.DEVICE)
    else:  # the tile's box corners and foot, by the page's projection, to model pixels (a few CPU scalars)
        x0, y0, x1, y1, u, v = box
        p = oh.page_to_model(oh.tile_to_page(torch.tensor([[x0, y0], [x1, y0], [x0, y1], [x1, y1], [u, v]], dtype=torch.float64), state), view)
        bm = (p[:4, 0].min().item(), p[:4, 1].min().item(), p[:4, 0].max().item(), p[:4, 1].max().item())
        foot = (p[4, 0].item(), p[4, 1].item())
        win = oh.window(bm, foot)
        geom = torch.from_numpy(oh.geometry(win, bm, foot, (oh.MH, oh.MW)))[None].to(oh.DEVICE)
        where = torch.from_numpy(oh.window_in_picture(win, (oh.MH, oh.MW)))[None].to(oh.DEVICE)
        k = state['frame'] % len(pictures)
        j = oh.map_index(k, len(pictures), step_f) if len(maps) > 1 else 0
        frame = (oh.crop(pictures[k], win) / 255.0)[None]
        alpha = oh.alpha_window(win, lambda m: oh.page_to_tile(oh.model_to_page(m, view), state), rgba[..., 3] / 255.0,
                                state['tile_foot'][1])[None, None].float()
        oh.sync()
        b = time.perf_counter()
        with torch.no_grad(), torch.autocast(oh.DEVICE, dtype=torch.float16, enabled=oh.DEVICE == 'cuda'):
            logits = oh.head()(maps[j:j + 1], frame, alpha, geom, where)
        v192 = ((torch.sigmoid(logits.float())[0, 0] - oh.SURE[0]) / (oh.SURE[1] - oh.SURE[0])).clamp(0, 1)
        oh.sync()
        c = time.perf_counter()
        vis = oh.vis_to_tile(v192, win, oh.page_to_model(oh.tile_to_page(centres, state), view))
        last.update(map=j, win=win, vis=v192)
    if b is None:
        oh.sync()
        b = c = time.perf_counter()
    al = rgba[..., 3:].int()
    colour = (rgba[..., :3].int() * al // 255).to(torch.uint8)
    grey = torch.round(vis * 255).to(torch.uint8)[..., None].expand(-1, -1, 3)
    picture = torch.cat([colour, rgba[..., 3:].expand(-1, -1, 3), grey], 1).cpu().numpy()
    ms = lambda x, y: round((y - x) * 1000, 2)
    return picture, {'inputs_ms': ms(a, b), 'head_ms': ms(b, c), 'pack_ms': ms(c, time.perf_counter())}
