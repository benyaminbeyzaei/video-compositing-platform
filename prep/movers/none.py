# Movers stage, none method: "nothing moves". Today's behaviour and the path for videos that hardly change: the page
# loads nothing extra. inputs: any (none read)   params: none   -> out/movers/movers.json (docs/CONTRACTS.md)
import json, os

VERSION = 1


def write(out, method, reason, measured=None):
    os.makedirs(f"{out}/movers", exist_ok=True)
    record = {"path": "none", "method": method, "reason": reason, **({"measured": measured} if measured else {})}
    json.dump(record, open(f"{out}/movers/movers.json", "w"), indent=2)


def run(inputs, out, params):
    write(out, "none", "forced by the config")
