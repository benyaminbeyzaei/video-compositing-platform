# The stage scorers for tools/evaluate.py, which runs in the tools' environment: one score as JSON on stdout.
# Run: prep/.venv/bin/python prep/score.py config <config>           the resolved config, method versions, machine
#      prep/.venv/bin/python prep/score.py camera <folder> <clip>     a run's camera against a rendered clip
#      prep/.venv/bin/python prep/score.py rows-stills                the ground rows' ordering on data/clips/depth-test-v1/
import json, sys


def main(what, *args):
    if what == "config":
        import run

        config = run.load_config(args[0])
        versions = {s: run.module(s, e["method"]).VERSION for s, e in config["stages"].items()}
        return {"config": config, "versions": versions, "machine": run.machine()}
    if what == "camera":
        import score_background

        return score_background.score(*args)
    if what == "rows-stills":
        import score_rows

        return score_rows.stage_scores()
    raise SystemExit(f"unknown score {what!r}")


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:])))
