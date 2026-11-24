"""Builds the videos app/generative.html shows side by side: for each case, the plain paste, ours, the model on each of
them (full frame and crop) and the clip's reference render, one H.264 video each, plus videos/index.json listing them.
  python gen/sidebyside.py <inputs> <outputs>        (the folders of gen/harmonize.py)
Writes <outputs>/videos/<case>/<stream>.mp4; a stream whose frames are missing is left out."""
import json, subprocess, sys
from pathlib import Path

STREAMS = [  # (file name, label, frame folder under inputs / outputs / the clip)
    ("plain", "Plain paste (no shadow, hard edge)", "inputs", "plain"),
    ("ours", "Ours", "inputs", "ours"),
    ("plain-full", "Model on the plain paste, full frame", "outputs", "plain-full"),
    ("ours-full", "Model on ours, full frame", "outputs", "ours-full"),
    ("plain-crop", "Model on the plain paste, crop", "outputs", "plain-crop"),
    ("ours-crop", "Model on ours, crop", "outputs", "ours-crop"),
    ("reference", "Reference render (the truth)", "clips", "reference"),
]


def main():
    inputs, outputs = Path(sys.argv[1]), Path(sys.argv[2])
    cases = []
    for case in sorted(d.name for d in inputs.iterdir() if d.is_dir()):
        roots = {"inputs": inputs / case, "outputs": outputs / case, "clips": Path("data/clips") / case}
        streams = []
        for name, label, root, folder in STREAMS:
            frames = roots[root] / folder
            if not (frames / "0000.png").exists():
                continue
            video = outputs / "videos" / case / f"{name}.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", f"{frames}/%04d.png",
                            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", video], check=True)
            streams.append({"label": label, "src": f"{case}/{name}.mp4"})
        cases.append({"name": case, "streams": streams})
        print(case, len(streams), "videos")
    (outputs / "videos" / "index.json").write_text(json.dumps({"cases": cases}, indent=1))


if __name__ == "__main__":
    main()
