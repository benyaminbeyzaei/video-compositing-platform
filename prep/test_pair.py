# Checks prep/pair.py's size logic without running any model: every step's output exists, so each is skipped.
# Run: prep/.venv/bin/python prep/test_pair.py      (prints ok)
import contextlib, io, json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pair


def run(*flags):
    sys.argv = ["pair.py", "bg.mp4", "obj.mp4", "--name", "t", *flags]
    out = io.TextIOWrapper(io.BytesIO())  # pair.py reconfigures stdout, which a StringIO cannot
    with contextlib.redirect_stdout(out):
        pair.main()
    out.flush()
    return out.buffer.getvalue().decode()


def test_height_round_trip_and_low_confidence_note():
    with tempfile.TemporaryDirectory() as root:
        pair.ROOT, pair.PREP = root, os.path.join(root, "prepared")
        for d in ("t-bg", "t-obj", "../web"):
            os.makedirs(os.path.join(pair.PREP, d), exist_ok=True)
        bg = {"fps": 30, "camera": {"h": 1.6}, "warnings": [], "confidence": "low"}
        obj = {"object_height": 0.6, "tile": {"px_per_m": 181.667}}
        for name, data in (("t-bg", bg), ("t-obj", obj)):
            json.dump(data, open(os.path.join(pair.PREP, name, "clip.json"), "w"))
        open(os.path.join(pair.PREP, "t-obj", "object_normal_model_sheet.png"), "w").close()
        open(os.path.join(pair.PREP, "t-bg", "light.json"), "w").close()
        os.makedirs(os.path.join(pair.PREP, "t-bg", "gbuffer"))
        open(os.path.join(pair.PREP, "t-bg", "gbuffer", "gbuffer.json"), "w").close()
        ppm = lambda: json.load(open(os.path.join(pair.PREP, "t-obj", "clip.json")))["tile"]["px_per_m"]
        printed = run("--object-height", "1.2")
        assert abs(ppm() - 90.8335) < 1e-6, ppm()
        assert "confidence low" in printed and "normals: skipped" in printed and "gbuffer: skipped" in printed and "&normals=model" in printed, printed
        run()  # no flag: the size stays
        assert abs(ppm() - 90.8335) < 1e-6, ppm()
        run("--object-height", "0.6")
        assert abs(ppm() - 181.667) < 1e-6, ppm()
        entries = json.load(open(os.path.join(root, "web", "clips.local.json")))
        assert [e["name"] for e in entries] == ["t-bg", "t-obj"], entries


if __name__ == "__main__":
    test_height_round_trip_and_low_confidence_note()
    print("ok")
