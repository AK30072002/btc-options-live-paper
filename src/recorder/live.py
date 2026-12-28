"""Connects to the exchanges, keeps the second-by-second record, and saves the milliseconds around each sudden change."""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import time
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np

from btcopt import feeds
from btcopt.market import ASSETS

from .watch import COLS, Market

BYBIT = "wss://stream.bybit.com/v5/public/linear"
CLOSE = ("order", "burst", "absorbed", "refill", "eaten", "swing", "breakout", "flip")       # for these the milliseconds are kept
AN_HOUR = 5                                     # at most so many in an hour and market, or the record would grow by gigabytes


def micro(url: str) -> str:
    """Binance gives microseconds when asked."""
    return url + ("&" if "?" in url else "?") + "timeUnit=MICROSECOND" if "binance.vision" in url else url


def lines(key: str) -> list[tuple]:
    """Name, address, first message, reader, ping and kind of every line of one market."""
    a, deep = ASSETS[key], feeds.DEEP[key]
    out = [(f"{key} {v}", micro(u), h, p, g, "trade") for v, (u, h, p, g) in feeds.sources(a).sockets.items()]
    out += [(f"{key} {n}", u, h, p, g, "deep") for n, u, h, p, g in feeds.book_lines(a)]
    out += [(f"{key} bybit {w}", BYBIT, [{"op": "subscribe", "args": [f"orderbook.{d}.{deep}"]}], feeds.Books("bybit").bybit if d > 1 else top, {"op": "ping"}, w) for d, w in ((50, "fast"), (1, "top"))]
    return out


def top(m: dict) -> list:
    """The best price only, every 10 milliseconds. Its numbers may jump, because every message is complete."""
    from btcopt.market import Depth

    if not str(m.get("topic", "")).startswith("orderbook.1."):
        return []
    d = m["data"]
    rows = lambda x: tuple((float(p), float(n)) for p, n in x or [])  # noqa: E731
    return [Depth("bybit", feeds._when(m.get("cts") or m["ts"]), True, rows(d.get("b")), rows(d.get("a")))]


def put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(path.suffix + ".new")
    t.write_bytes(data)
    os.replace(t, path)


def stamp(ts: float) -> str:
    return time.strftime("%Y%m%d-%H", time.gmtime(ts))


class Keep:
    """Files by the hour: seconds/<hour>-<market>.npy.gz, raw/<hour>.jsonl.gz, signs/<hour>.jsonl"""

    def __init__(self, folder: Path):
        self.folder = folder
        self.rows: dict[tuple[str, str], list] = {}
        self.signs: dict[str, list[dict]] = {}
        self.raw: dict[str, list[str]] = {}
        for p in sorted((folder / "signs").glob("*.jsonl"))[-2:]:
            self.signs[p.stem] = [json.loads(x) for x in p.read_text().splitlines()]
        for p in sorted((folder / "raw").glob("*.jsonl.gz"))[-1:]:
            self.raw[p.name[:-9]] = gzip.decompress(p.read_bytes()).decode().splitlines()

    def row(self, key: str, r: list[float]) -> None:
        k = (stamp(r[0]), key)
        if k not in self.rows:
            p = self.folder / "seconds" / f"{k[0]}-{key}.npy.gz"
            self.rows[k] = [list(x) for x in read(p)] if p.exists() else []
        self.rows[k].append(r)

    def sign(self, s: dict) -> None:
        self.signs.setdefault(stamp(s["at"]), []).append(s)

    def save(self, now: float) -> None:
        old = stamp(now - 3700)
        for (h, key), x in list(self.rows.items()):
            b = np.asarray(x, "f8").tobytes()
            put(self.folder / "seconds" / f"{h}-{key}.npy.gz", gzip.compress(b, 6, mtime=0))
            if h <= old:
                del self.rows[h, key]
        for h, x in list(self.signs.items()):
            put(self.folder / "signs" / f"{h}.jsonl", "".join(json.dumps(s, separators=(",", ":")) + "\n" for s in x).encode())
            if h <= old:
                del self.signs[h]
        for h, y in list(self.raw.items()):
            put(self.folder / "raw" / f"{h}.jsonl.gz", gzip.compress("\n".join(y).encode(), 6, mtime=0))
            if h <= old:
                del self.raw[h]


def read(p: Path) -> np.ndarray:
    return np.frombuffer(gzip.decompress(p.read_bytes()), "f8").reshape(-1, len(COLS))


def warm(m: Market, folder: Path, now: float) -> None:
    """Carries on after a hand-over: the last hour of prices and the usual amount of trade come from the record."""
    x = [read(p) for p in sorted((folder / "seconds").glob(f"*-{m.key}.npy.gz"))[-3:]]
    if not x:
        return
    x = np.concatenate(x)
    x = x[(x[:, 0] > now - 3700) & (x[:, 0] < now)]
    if len(x) < 300 or now - x[-1, 0] > 900:
        return
    c = {k: i for i, k in enumerate(COLS)}
    m.first, m.cvd = float(x[0, 0]), float(x[-1, c["cvd"]])
    for r in x:
        m.prices.append((float(r[0]), float(r[1])))
        if r[0] > now - 1800:
            d = float(r[c["bought"]] + r[c["sold"]])
            m.total.append((float(r[0]), d))
            m.half += d


async def record(folder: Path, seconds: float, every: float = 300.0) -> int:
    st, keep, end = feeds.Status(), Keep(folder), time.time() + seconds
    ms = {k: Market(k, ASSETS[k].digits) for k in ASSETS}
    for m in ms.values():
        warm(m, folder, time.time())
    jobs = []
    for k, m in ms.items():
        got = {}
        for name, url, hello, parse, ping, kind in lines(k):
            jobs.append(feeds.listen(name, url, hello, parse, ping, partial(m.on, line=kind), st, quiet=60 if k == "BTC" else 900))
            got[name] = kind
        a = ASSETS[k]
        jobs.append(feeds.poll_trades(partial(m.on, line="trade"), st, feeds.REST, symbol=a.perp, lot=a.lot))
    tasks = [asyncio.create_task(j) for j in jobs]
    seen = dict.fromkeys(ms, 0)
    ask: list[tuple[float, str, dict]] = []                       # raw records that still need their next seconds
    used: dict[str, deque] = {k: deque() for k in ms}
    began, saved, second, faults = time.time(), time.time(), 0, 0
    try:
        while time.time() < end:
            now = time.time()
            for k, m in ms.items():
                try:
                    m.tick10(now)
                    if int(now) != second:
                        r = m.tick1(now)
                        if r:
                            keep.row(k, r)
                except Exception as x:  # noqa: BLE001 one bad second must not end a week
                    faults += 1
                    print(f"{k}: {type(x).__name__}: {x}", flush=True)
                    if faults > 200:
                        raise
                for s in m.signs[seen[k]:]:
                    keep.sign(s)
                    while used[k] and used[k][0] < now - 3600:
                        used[k].popleft()
                    if s["kind"] in CLOSE and len(used[k]) < AN_HOUR:
                        used[k].append(now)
                        ask.append((now + 20, k, s))
                if len(m.signs) > 400:
                    del m.signs[:200]
                seen[k] = len(m.signs)
            second = int(now)
            for x in [x for x in ask if now >= x[0]]:
                ask.remove(x)
                _, k, s = x
                rows = [r for r in ms[k].raw if r[0] >= (s["at"] - 10) * 1e9]
                keep.raw.setdefault(stamp(s["at"]), []).append(json.dumps(dict(market=k, kind=s["kind"], side=s["side"], at=s["at"], ts=s["ts"], price=s["price"], rows=rows), separators=(",", ":")))
            if now - saved >= every or now + 30 > end > now + 28:
                saved = now
                _save(folder, keep, ms, st, began, faults)
            await asyncio.sleep(max(0.0, 0.1 - (time.time() - now)))
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        _save(folder, keep, ms, st, began, faults)
    return sum(m.now > 0 for m in ms.values())


def _save(folder: Path, keep: Keep, ms: dict[str, Market], st: feeds.Status, began: float, faults: int) -> None:
    keep.save(time.time())
    speed = {}
    for k, m in ms.items():
        for name, x in m.late.items():
            v = sorted(x)
            if len(v) >= 20:
                speed[f"{k} {name}"] = dict(unit="microseconds" if m.unit[name] else "milliseconds", half=round(v[len(v) // 2] / 1000, 2), most=round(v[int(0.9 * len(v))] / 1000, 2), n=len(v))
    put(folder / "lines.json", json.dumps(dict(at=time.time(), began=began, faults=faults, speed=speed, state=st.state, count=st.count, drops=st.drops), indent=1).encode())
