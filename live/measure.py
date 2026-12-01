"""Measures the live path the browser uses (tools/serve.py's /api/live/stream to the session's GPU program), live/README.md.

    .venv/bin/python live/measure.py [--port 8000] [--seconds 10]

Prints one JSON object: the session, the round trip of a small message (median, 95th percentile, of 100), and per method
the pictures per second received, the bytes per picture and each timing the GPU program sent over --seconds; for each
frame method also the delay from a key change to the first picture made after it (30 changes). Times are taken on this machine; decoding and drawing in the
browser come on top.
"""

import argparse, asyncio, json, time, urllib.request

import aiohttp


def pct(values, q):
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * len(v)))], 1)


def summary(values):
    return {"median": pct(values, 0.5), "p95": pct(values, 0.95), "n": len(values)}


async def pictures(ws):
    """The next picture's header and size, skipping text messages."""
    async for msg in ws:
        if msg.type == aiohttp.WSMsgType.BINARY:
            head, _, jpg = msg.data.partition(b"\n")
            return json.loads(head), len(jpg)
        if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data)["type"] == "error":
            raise RuntimeError(json.loads(msg.data)["message"])
    raise RuntimeError("the stream closed")


async def method_run(url, name, kind, seconds):
    async with aiohttp.ClientSession() as http, http.ws_connect(url, max_msg_size=0) as ws:
        await ws.send_json({"type": "open", "method": name, "request": {}})
        await pictures(ws)  # the first picture: the method is open
        frames, sizes, gpu, parts, t0 = [], [], [], {}, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            head, size = await pictures(ws)
            frames.append(head["frame"])
            sizes.append(size)
            gpu.append(head["timings"]["step_ms"] + head["timings"]["encode_ms"])
            for k, v in head["timings"].items():
                parts.setdefault(k, []).append(v)
        out = {
            "kind": kind,
            "fps": round((len(frames) - 1) / (time.perf_counter() - t0), 1),
            "frames_skipped": frames[-1] - frames[0] + 1 - len(frames),
            "bytes": summary(sizes),
            "gpu_ms": summary(gpu),
            "timings": {k: summary(v) for k, v in parts.items()},
        }
        if kind == "frame":
            delays = []
            for k in range(30):
                t = time.perf_counter() * 1000
                await ws.send_json({"type": "keys", "keys": ["KeyD"] if k % 2 == 0 else [], "t": t})
                while (await pictures(ws))[0]["key_t"] != t:
                    pass
                delays.append(time.perf_counter() * 1000 - t)
                await asyncio.sleep(0.2)
            out["key_to_picture_ms"] = summary(delays)
        return out


async def main(args):
    base = f"http://127.0.0.1:{args.port}"
    status = json.load(urllib.request.urlopen(base + "/api/live/status"))
    if status["state"] != "connected":
        raise SystemExit(f"no connected session ({status['state']}): tools/live_session.py start")
    url = f"ws://127.0.0.1:{args.port}/api/live/stream"
    async with aiohttp.ClientSession() as http, http.ws_connect(url) as ws:
        rtts = []
        for _ in range(100):
            t = time.perf_counter()
            await ws.send_json({"type": "ping", "t": t})
            while json.loads((await ws.receive()).data)["type"] != "pong":
                pass
            rtts.append((time.perf_counter() - t) * 1000)
    result = {
        "date": time.strftime("%Y-%m-%d"),
        "gpu": status["gpu"],
        "mode": status["mode"],
        "node": status.get("node"),
        "round_trip_ms": summary(rtts),
    }
    for m in status["methods"]:
        result[m["name"]] = await method_run(url, m["name"], m["kind"], args.seconds)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--seconds", type=float, default=10)
    asyncio.run(main(p.parse_args()))
