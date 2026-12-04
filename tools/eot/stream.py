"""eot-bench's rows (fetch.py's output) streamed to a server's `/v2/listen` in real time, N at a time: each row's
messages kept with when they arrived after its first audio went (`at_ms`), or the error that ended it.

    python stream.py --url ws://127.0.0.1:8000 --dir <fetch.py's output> --out streams.jsonl --parallel 64 \\
        --query eot_threshold=0.5
"""

import argparse
import asyncio
import json
from pathlib import Path

RATE = 16_000
# 20 ms of linear16.
STEP = 2 * RATE // 50


def query(extra: str) -> str:
    """The `/v2` query: the wideband copy as linear16, then `extra`, `/v2`'s own parameters."""
    base = f"model=flux-general-en&encoding=linear16&sample_rate={RATE}"
    return f"{base}&{extra}" if extra else base


async def one(url: str, query: str, pcm: bytes, speed: float = 1.0, step: int = STEP) -> dict:
    """`pcm` sent `step` bytes at a time, one every 20 ms over `speed`, then CloseStream; every message the server
    sends until it closes."""
    import websockets

    # A loaded server can step slower than real time: no client pings to time out on.
    async with websockets.connect(f"{url}/v2/listen?{query}", max_size=None, ping_interval=None) as ws:
        request_id = ws.response.headers.get("dg-request-id")
        got: list[dict] = []
        loop = asyncio.get_running_loop()
        t0 = loop.time()

        async def read():
            async for m in ws:
                if isinstance(m, str):
                    got.append({**json.loads(m), "at_ms": round((loop.time() - t0) * 1000)})

        reader = asyncio.create_task(read())
        for k in range(0, len(pcm), step):
            await ws.send(pcm[k: k + step])
            due = t0 + (k // step + 1) * 0.02 / speed
            await asyncio.sleep(max(0.0, due - loop.time()))
        await ws.send(json.dumps({"type": "CloseStream"}))
        await asyncio.wait_for(reader, 300)
    return {"request_id": request_id, "messages": got}


async def stream_rows(args) -> None:
    d = Path(args.dir)
    rows = [json.loads(line) for line in open(d / "rows.jsonl")][: args.rows]
    sem = asyncio.Semaphore(args.parallel)
    q = query(args.query)
    with open(args.out, "w") as out:

        async def go(row: dict) -> None:
            async with sem:
                pcm = (d / "audio" / f"{row['id']}.s16").read_bytes()
                try:
                    r = await one(args.url, q, pcm, args.speed)
                except Exception as e:  # noqa: BLE001 - kept for score.py, which refuses the run
                    r = {"error": f"{type(e).__name__}: {e}"}
                out.write(json.dumps({"id": row["id"], **r}) + "\n")
                out.flush()

        await asyncio.gather(*(go(row) for row in rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="ws://host:port")
    ap.add_argument("--dir", required=True, help="fetch.py's output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=64, help="rows streaming at a time")
    ap.add_argument("--query", default="", help="/v2's parameters, eot_threshold=0.5 say; none: its defaults")
    ap.add_argument("--rows", type=int, default=None, help="only the first N rows")
    ap.add_argument("--speed", type=float, default=1.0, help="times real time")
    asyncio.run(stream_rows(ap.parse_args()))


if __name__ == "__main__":
    main()
