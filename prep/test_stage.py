# Checks prep/stage.py without any model: toy methods of the light stage that break its contract make the stage's check
# fail with a message that names the file and what is wrong; one that keeps it passes.
# Run: prep/.venv/bin/python prep/test_stage.py      (prints ok)
import json, os, sys, tempfile, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage
from contract import ContractError


def toy(name, write):
    """A method light.<name> whose run() calls write(out); found by stage.run like a method file."""
    m = types.ModuleType(f"light.{name}")
    m.VERSION, m.run = 1, lambda inputs, out, params: write(out)
    sys.modules[m.__name__] = m


def light(data):
    return lambda out: json.dump(data, open(f"{out}/light.json", "w"))


def fails(method, *words):
    with tempfile.TemporaryDirectory() as out:
        try:
            stage.run("light", method, {}, out, {})
        except ContractError as e:
            assert all(w in str(e) for w in words), e
            return
    raise AssertionError(f"{method} broke the contract but its check passed")


toy("keeps", light({"source": "estimated", "frames": [{"gain": [1, 1, 1]}, {"gain": [0.9, 0.9, 1.1]}]}))
toy("nothing", lambda out: None)
toy("negative_gain", light({"source": "estimated", "frames": [{"gain": [1, 1, 1]}, {"gain": [1, -0.5, 1]}]}))
toy("two_channels", light({"source": "estimated", "frames": [{"gain": [1, 1]}]}))
toy("no_frames", light({"source": "estimated"}))

with tempfile.TemporaryDirectory() as out:
    stage.run("light", "keeps", {}, out, {})
fails("nothing", "light.json is missing")
fails("negative_gain", "light.json", "frames[1].gain[1] = -0.5", "0..100")
fails("two_channels", "light.json", "frame 0 has 2 gains, not 3")
fails("no_frames", "light.json lacks frames")
print("ok")
