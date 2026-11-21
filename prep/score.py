# The stage scorers for tools/evaluate.py, which runs in the tools' environment: one score as JSON on stdout.
# Run: prep/.venv/bin/python prep/score.py config <config>                 the resolved config, method versions, machine
#      prep/.venv/bin/python prep/score.py camera|cutout|shadow <folder> <clip>   a run's folder against a rendered clip
#      prep/.venv/bin/python prep/score.py light <light.json> <clip>
#      prep/.venv/bin/python prep/score.py depth-stills <depth method>   ordering and edges on data/clips/depth-test-v1/
#      prep/.venv/bin/python prep/score.py shadow-stills                  direction and darkness on the test stills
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
    if what == "cutout":
        import score_object
        return score_object.numbers(args[0], score_object.truth(args[1]))
    if what == "light":
        import score_light
        s = score_light.score(*args)
        return {k: v for k, v in s.items() if k not in ("k", "true")}
    if what == "shadow":
        import score_shadow
        return score_shadow.run_score(*args)
    if what == "depth-stills":
        import score_depth
        return score_depth.stage_scores(args[0])
    if what == "shadow-stills":
        import score_shadow
        return {r["still"]: {k: r[k] for k in ("compass_error", "height_error", "darkness_error")}
                for r in score_shadow.still_scores()}
    raise SystemExit(f"unknown score {what!r}")


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:])))
