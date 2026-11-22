"""Writes the pictures and short loops of the story article (app/article.html) into app/article/, from data/.

One example throughout: the park background (park-v1) and its fox, prepared from two plain videos by each config.
The stage pictures are the catalogue's (run tools/build_catalog.py first); the evaluation pictures are drawn from the
same captured frames, with the same box and difference, that tools/evaluate.py measured (tools/measure.py), and every
number drawn into a picture is computed while drawing and checked against the result file it was reported in.

    .venv/bin/python tools/build_article.py
"""
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from build_catalog import checker, horizon_row  # noqa: E402
from measure import load_frames, mad, measure, object_boxes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'prep'))
import score_background  # noqa: E402  the camera score itself

DATA = ROOT / 'data'
OUT = ROOT / 'app' / 'article'
EVAL = DATA / 'out' / 'p029-eval'  # tools/evaluate.py's captures
TRUTH = DATA / 'clips' / 'park-v1'
CASE = 'park-v1 from videos'
FRAME = 75  # the frame shown in the evaluation pictures
# The camera configs, each with the colour it is drawn in (distinct on the photo, and named in every legend).
CAMERAS = {'default': (64, 132, 255), 'camera-moge2': (255, 150, 30), 'camera-geocalib': (235, 70, 200),
           'depthpro2': (60, 205, 90)}
TITLES = {'default': 'Default', 'camera-moge2': 'MoGe-2 camera', 'camera-geocalib': 'GeoCalib camera',
          'depthpro2': 'Depth Pro 2'}


def font(size):
    return ImageFont.load_default(size)


def result(config, bench='v1'):
    return json.loads((ROOT / 'results' / f'{config}.{bench}.json').read_text())


def same(drawn, reported, what, source='result file'):
    """The number computed while drawing must be the reported one."""
    if abs(drawn - reported) > 1e-9:
        sys.exit(f'error: {what}: drawn {drawn} but the {source} says {reported}')
    print(f'{what}: {drawn:.4f} ({source} {reported:.4f})')


def jpeg(img, name, width=1280):
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    img.convert('RGB').save(OUT / name, quality=85)


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-threads', '2', *map(str, args)], check=True)


def loop(inp, name, width, seconds=5, framerate=None):
    """A short muted H.264 loop."""
    src = ['-framerate', framerate, '-i', inp] if framerate else ['-i', inp]
    ffmpeg(*src, '-t', seconds, '-vf', f'scale={width}:-2,format=yuv420p', '-an', '-c:v', 'libx264', '-crf', 28,
           '-preset', 'slow', '-movflags', '+faststart', OUT / name)


def capture_folder(config, case=CASE, bench='v1'):
    """The folder tools/evaluate.py captured this config's pair into: named after its runs' store keys."""
    runs = result(config, bench)['cases'][case]['runs']
    keys = [json.loads((ROOT / r / 'run.json').read_text())['keys'] for r in runs]
    return EVAL / 'runs' / hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


# ---- the stages ----
def stages():
    bg, obj = DATA / 'catalog' / 'bg' / 'default.park-v1', DATA / 'catalog' / 'obj' / 'default.park-v1-obj'
    for src, name in [(bg / 'plate.jpg', 'plate.jpg'), (bg / 'horizon.jpg', 'camera.jpg'), (bg / 'depth.jpg', 'depth.jpg'),
                      (bg / 'rows.jpg', 'rows.jpg'), (bg / 'shadow.jpg', 'shadow.jpg'), (bg / 'normals.jpg', 'normals.jpg'),
                      (obj / 'cutout.jpg', 'cutout.jpg'), (obj / 'mask.jpg', 'mask.jpg'), (obj / 'edge.png', 'edge.png'),
                      (obj / 'normals.jpg', 'obj-normals.jpg')]:
        if not src.exists():
            sys.exit(f'error: {src.relative_to(ROOT)} is missing: run tools/build_catalog.py first')
        shutil.copyfile(src, OUT / name)

    sheet_picture()

    bg_video = json.loads((DATA / 'runs' / 'default' / 'park-v1' / 'clip.json').read_text())['input']['path']
    obj_video = json.loads((DATA / 'runs' / 'default' / 'park-v1-obj' / 'clip.json').read_text())['input']['path']
    loop(bg_video, 'background.mp4', 640)
    loop(obj_video, 'object.mp4', 360)
    ours = capture_folder('default') / 'ours'
    loop(ours / '%04d.png', 'composite.mp4', 640, framerate=30)
    jpeg(Image.open(ours / f'{FRAME:04d}.png'), 'composite.jpg')
    light_chart()


def sheet_picture():
    """The packed object sheet the page reads, every tile cut to where the fox is in any frame, on a checker."""
    run = DATA / 'runs' / 'default' / 'park-v1-obj'
    layout = json.loads((run / 'matte.json').read_text())['object_sheet']
    sheet, size = Image.open(run / 'object_sheet.png').convert('RGBA'), layout['tile']
    tiles = [sheet.crop((size * (i % layout['columns']), size * (i // layout['columns']),
                         size * (i % layout['columns'] + 1), size * (i // layout['columns'] + 1))) for i in range(layout['frames'])]
    u0, v0, u1, v1 = np.array([t.getchannel('A').getbbox() for t in tiles]).T
    box = (u0.min() - 4, v0.min() - 4, u1.max() + 4, v1.max() + 4)
    w, h, gap = box[2] - box[0], box[3] - box[1], 4
    out = Image.new('RGB', (layout['columns'] * (w + gap) - gap, layout['rows'] * (h + gap) - gap), (127, 127, 127))
    for i, t in enumerate(tiles):
        part = np.asarray(t.crop(box)).astype(np.float32)  # colour premultiplied by alpha: add (1 - alpha) x checker
        back = np.asarray(checker((w, h), 4)).astype(np.float32)
        rgb = (part[..., :3] + back * (1 - part[..., 3:] / 255)).clip(0, 255).astype(np.uint8)
        out.paste(Image.fromarray(rgb), ((i % layout['columns']) * (w + gap), (i // layout['columns']) * (h + gap)))
    jpeg(out, 'sheet.jpg')


def light_chart():
    """The light stage's output on the cloud clip (the park's light is steady), as an SVG line: ground brightness per frame."""
    light = json.loads((DATA / 'runs' / 'default' / 'lawn-cloud-v1' / 'light.json').read_text())
    ys = [sum(f['gain']) / 3 for f in light['frames']]
    w, h, left, bottom = 640, 220, 48, 30
    def x(i): return left + (w - left - 12) * i / (len(ys) - 1)
    def y(v): return 12 + (h - bottom - 12) * (1 - v / 1.1)
    points = ' '.join(f'{x(i):.1f},{y(v):.1f}' for i, v in enumerate(ys))
    ticks = ''.join(f'<line x1="{left}" x2="{w - 12}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                    f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>' for v in (0, 0.5, 1))
    xt = ''.join(f'<text x="{x(i):.1f}" y="{h - 8}" text-anchor="middle">{i}</text>' for i in (0, 50, 100, len(ys) - 1))
    (OUT / 'light.svg').write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Ground brightness per frame">
<style>text{{font:12px system-ui,sans-serif;fill:#5d5d63}} line{{stroke:#dcdcd8}} polyline{{fill:none;stroke:#2257c9;stroke-width:2.5}}
@media (prefers-color-scheme: dark){{text{{fill:#a3a3aa}} line{{stroke:#34343a}} polyline{{stroke:#7ea6ff}}}}</style>
{ticks}{xt}<polyline points="{points}"/></svg>
''')
    print(f'light: {len(ys)} frames, lowest {min(ys):.3f} at frame {ys.index(min(ys))}')


# ---- the evaluation ----
def label(img, lines, colour=None):
    """The picture with a strip of text under it; a colour swatch before the first line when given."""
    f, pad, line_h = font(18), 10, 26
    out = Image.new('RGB', (img.width, img.height + pad * 2 + line_h * len(lines)), (28, 28, 30))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    for k, text in enumerate(lines):
        x, y = pad, img.height + pad + k * line_h
        if colour and k == 0:
            d.rectangle([x, y + 4, x + 14, y + 18], fill=colour)
            x += 22
        d.text((x, y), text, font=f, fill=(236, 236, 238) if k == 0 else (190, 190, 196))
    return out


def tile(out_frame, ref_frame, box, scale=2):
    """The method's box next to its difference from the truth: |output - reference| per pixel, mean over the colours (the
    mean over the box is measure.py's number), bright red where it is large (full red at 32 of 255)."""
    t, b, l, r = box
    a, ref = out_frame[t:b, l:r].astype(np.int16), ref_frame[t:b, l:r].astype(np.int16)
    diff = np.abs(a - ref).mean(axis=2)
    base = ref.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.35
    k = np.clip(diff / 32, 0, 1)[..., None]
    heat = base * (1 - k) + np.array([255, 60, 50]) * k
    size = ((r - l) * scale, (b - t) * scale)
    pic, hot = (Image.fromarray(x.clip(0, 255).astype(np.uint8)).resize(size, Image.NEAREST) for x in (a, heat))
    both = Image.new('RGB', (size[0] * 2 + 6, size[1]), (28, 28, 30))
    both.paste(pic, (0, 0))
    both.paste(hot, (size[0] + 6, 0))
    return both, float(diff.mean())


def score_tile(folder, truth, reported, title, colour=None, frame=FRAME):
    """One tile from a capture folder, its case mean measured exactly as tools/evaluate.py does; returns (picture, mean, frame
    error). reported: the result file's number, which the measured mean must equal."""
    m = measure(folder, truth / 'reference', truth / 'track.json')  # the box error does not depend on measure's other inputs
    out, ref = load_frames(folder), load_frames(truth / 'reference')
    box = object_boxes(truth / 'track.json', *out.shape[:3])[frame]
    pic, frame_error = tile(out[frame], ref[frame], box)
    same(frame_error, mad(out[frame], ref[frame], box), f'{title}, frame {frame}', 'measure.mad')
    same(m['error_box']['mean'], reported, f'{title}, object box mean')
    return label(pic, [title, f'frame {frame}: {frame_error:.2f}   mean of {len(out)} frames: {reported:.3f}'], colour), \
        m['error_box']['mean'], frame_error


def evaluation():
    ref = load_frames(TRUTH / 'reference')
    box = object_boxes(TRUTH / 'track.json', *ref.shape[:3])[FRAME]
    t, b, l, r = box
    for frame, name in ((ref[FRAME], 'eval-box.jpg'), (load_frames(capture_folder('default') / 'ours')[FRAME], 'eval-box-default.jpg')):
        whole = Image.fromarray(frame)
        ImageDraw.Draw(whole).rectangle([l, t, r - 1, b - 1], outline=(255, 210, 0), width=3)
        jpeg(whole, name)
    truth, zero = tile(ref[FRAME], ref[FRAME], box)  # the truth against itself: no difference
    jpeg(label(truth, ['The truth (rendered)', f'frame {FRAME}, against itself: {zero:.2f}']), 'eval-truth.jpg')

    d = result('default')
    numbers = {}
    for config, colour in CAMERAS.items():
        c = result(config)['cases'][CASE]['end_to_end']['ours']
        img, numbers[config], _ = score_tile(capture_folder(config) / 'ours', TRUTH, c['box'], TITLES[config], colour)
        jpeg(img, f'eval-{config}.jpg')
    plain = d['cases'][CASE]['end_to_end']['plain']
    img, numbers['plain'], _ = score_tile(capture_folder('default') / 'plain', TRUTH, plain['box'], 'Plain composite')
    jpeg(img, 'eval-plain.jpg')
    bare = d['cases']['park-v1']['end_to_end']['bare']  # the rendered clip with no object at all
    img, numbers['bare'], _ = score_tile(EVAL / 'exact' / 'park-v1' / 'bare', TRUTH, bare['box'], 'No object at all')
    jpeg(img, 'eval-bare.jpg')
    return numbers


def camera_figures():
    """The camera score drawn: each config's horizon row (solid) against the true one (dashed white) on the park's plate,
    and where each camera puts the true walk's feet (dots) against the true foot pixels (white)."""
    plate = Image.open(DATA / 'runs' / 'default' / 'park-v1' / 'plate.png').convert('RGB')
    true = json.loads((TRUTH / 'clip.json').read_text())
    track = json.loads((TRUTH / 'track.json').read_text())['frames']
    horizon, walk = plate.copy(), plate.copy()
    dh, dw = ImageDraw.Draw(horizon), ImageDraw.Draw(walk)
    v = horizon_row(true['camera'])
    for x in range(0, plate.width, 28):
        dh.line([(x, v), (x + 14, v)], fill=(255, 255, 255), width=3)
    for fr in track[::5]:
        u, vv = fr['foot']
        dw.ellipse([u - 4, vv - 4, u + 4, vv + 4], fill=(255, 255, 255))
    legend_h, legend_w = ['true horizon (dashed)'], ['true feet (white)']
    for config, colour in CAMERAS.items():
        run = ROOT / result(config)['cases'][CASE]['runs'][0]
        s = score_background.score(run, 'park-v1')
        reported = result(config)['cases'][CASE]['stages']['camera']
        same(s['horizon_px'], reported['horizon_px'], f'{config}, horizon px')
        same(s['foot_mean_px'], reported['foot_mean_px'], f'{config}, walk px')
        cam = json.loads((run / 'clip.json').read_text())['camera']
        dh.line([(0, horizon_row(cam)), (plate.width, horizon_row(cam))], fill=colour, width=2)
        k = s['h_ratio']
        for fr in track[::5]:
            u, vv = score_background.project(cam, fr['x'] * k, 0, fr['z'] * k)
            dw.ellipse([u - 4, vv - 4, u + 4, vv + 4], fill=colour)
        legend_h.append((colour, f'{TITLES[config]}: {s["horizon_px"]:+.1f} px'))
        legend_w.append((colour, f'{TITLES[config]}: {s["foot_mean_px"]:.0f} px off on average'))
    for img, d, legend in ((horizon, dh, legend_h), (walk, dw, legend_w)):
        f = font(22)
        d.rectangle([12, 12, 470, 20 + 32 * len(legend)], fill=(0, 0, 0))
        d.text((24, 18), legend[0], font=f, fill=(255, 255, 255))
        for k, (colour, text) in enumerate(legend[1:], 1):
            d.rectangle([24, 22 + 32 * k, 42, 40 + 32 * k], fill=colour)
            d.text((52, 18 + 32 * k), text, font=f, fill=(255, 255, 255))
    jpeg(horizon, 'eval-horizon.jpg')
    jpeg(walk, 'eval-walk.jpg')


HARDER = {'park-movers-v1': 100, 'park-dolly-v1': 140, 'park-pullback-v1': 140}  # each clip and the frame shown


def harder_figures(config='camera-moge2'):
    """The clips where things move (bench v2), each prepared by one config: its clean plate next to its composite at one
    frame with the true object box (yellow); the box mean and the walk error are measured again and checked against
    results/<config>.v2.json."""
    for clip, frame in HARDER.items():
        case, truth = f'{clip} from videos', DATA / 'clips' / clip
        c = result(config, 'v2')['cases'][case]
        run = ROOT / c['runs'][0]
        folder = capture_folder(config, case, 'v2') / 'ours'
        _, mean, _ = score_tile(folder, truth, c['end_to_end']['ours']['box'], f'{clip}, {TITLES[config]}', frame=frame)
        s = score_background.score(run, clip)
        same(s['foot_mean_px'], c['stages']['camera']['foot_mean_px'], f'{clip}, {config}, walk px')
        motion = json.loads((run / 'plate.json').read_text())['camera_motion_px']
        out = load_frames(folder)
        t, b, l, r = object_boxes(truth / 'track.json', *out.shape[:3])[frame]
        composite = Image.fromarray(out[frame])
        ImageDraw.Draw(composite).rectangle([l, t, r - 1, b - 1], outline=(255, 210, 0), width=3)
        plate = Image.open(run / 'plate.png').convert('RGB')
        both = Image.new('RGB', (plate.width * 2 + 12, plate.height), (28, 28, 30))
        both.paste(plate, (0, 0))
        both.paste(composite, (plate.width + 12, 0))
        both = both.resize((both.width // 2, both.height // 2), Image.LANCZOS)
        jpeg(label(both, [f'{clip}: the clean plate (left), frame {frame} with the true box (right)',
                          f'{TITLES[config]}: object box {mean:.3f}, feet {s["foot_mean_px"]:.0f} px off, '
                          f'plate motion check {motion:.1f} px']), f'harder-{clip}.jpg')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stages()
    evaluation()
    camera_figures()
    harder_figures()
    total = sum(f.stat().st_size for f in OUT.iterdir())
    print(f'{OUT.relative_to(ROOT)}: {len(list(OUT.iterdir()))} files, {total / 1e6:.1f} MB')
    if total > 20e6:
        sys.exit('error: app/article/ is over 20 MB')


if __name__ == '__main__':
    main()
