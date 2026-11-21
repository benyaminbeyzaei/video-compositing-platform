# Runs one method of one stage and checks its output against the stage's contract (docs/CONTRACTS.md).
# Run: prep/.venv/bin/python prep/stage.py <stage> <method> --in name=path ... --out <folder> [--params '<json>']
# The method is the file prep/<stage>/<method>.py, its run(inputs, out, params); the check is check(out) in
# prep/<stage>/__init__.py.
import argparse, importlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run(stage, method, inputs, out, params):
    m = importlib.import_module(f"{stage}.{method}")
    os.makedirs(out, exist_ok=True)
    m.run(inputs, out, params)
    importlib.import_module(stage).check(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("method")
    p.add_argument("--in", dest="inputs", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--out", required=True)
    p.add_argument("--params", default="{}", help="settings as a JSON object")
    a = p.parse_args()
    methods = sorted(f[:-3] for f in os.listdir(f"{HERE}/{a.stage}") if f.endswith(".py") and f != "__init__.py") \
        if os.path.isfile(f"{HERE}/{a.stage}/__init__.py") else []
    if a.method not in methods:
        sys.exit(f"no method {a.stage}/{a.method}" + (f"; methods: {', '.join(methods)}" if methods else
                                                       f": {a.stage} is not a stage folder in {HERE}"))
    if not all("=" in i for i in a.inputs):
        sys.exit("--in takes name=path")
    inputs = {k: os.path.abspath(v) for k, v in (i.split("=", 1) for i in a.inputs)}
    t = time.time()
    run(a.stage, a.method, inputs, os.path.abspath(a.out), json.loads(a.params))
    print(f"{a.stage} {a.method} (version {importlib.import_module(f'{a.stage}.{a.method}').VERSION}): "
          f"{time.time() - t:.0f} s, contract ok")


if __name__ == "__main__":
    main()
