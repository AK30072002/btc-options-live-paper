"""Everything the running test has published so far. The test itself keeps only its last 200 messages and two hours of orders, so they are collected here."""
from __future__ import annotations

import gzip
import json
import re
from bisect import bisect_right
from pathlib import Path

from btcopt import feeds
from btcopt.market import ASSETS

DAYS = 9                                   # candles from so many days before the test
SAID = re.compile(r"^(?P<name>.+?) (?P<way>up|down) \((?P<mode>live|finished) candle\) at (?P<price>[\d,.]+): (?P<why>.*?)(?:; not taken: (?P<no>.*))?$")
WINDOWS = (60, 300, 900)


def empty() -> dict:
    return dict(test="", began=0.0, hours=0.0, over=False, seen=0.0, news=[], calendar=[],
                markets={k: dict(events=[], now=[], positions={}, tracks=[], minutes=[], flow={}, snaps={}, candles=[], last=0.0) for k in ASSETS})


def load(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes())) if path.exists() else empty()


def save(a: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(a, separators=(",", ":"), ensure_ascii=False).encode(), 9, mtime=0))


def add_state(a: dict, state: dict, readme: str = "") -> None:
    """One published state of the test. The order does not matter and the same one may come twice."""
    if a["test"] and state["tag"] != a["test"]:
        raise SystemExit(f"The notes are about {a['test']}, but the results are of {state['tag']}.")
    a["test"], a["began"], a["hours"], a["over"] = state["tag"], state["began"], state["hours"], a["over"] or state["over"]
    for k, e in state["engines"].items():
        m = a["markets"][k]
        seen = {(x["ts"], x["text"]) for x in m["events"]}
        m["events"] = sorted(m["events"] + [x for x in e["events"] if (x["ts"], x["text"]) not in seen], key=lambda x: x["ts"])
        newer = e["last"] >= m["last"]
        for p in e["desk"]["positions"]:
            if newer or str(p["id"]) not in m["positions"]:
                m["positions"][str(p["id"])] = p
        if newer:
            m["tracks"], m["minutes"], m["last"] = [t for t in e["tracks"] if t["kind"] != "near"], e["minutes"], e["last"]
        for x in readme.splitlines() if readme else []:
            if x.startswith(f"- {ASSETS[k].name} now: ") and (not m["now"] or m["now"][-1][0] < e["last"]):
                m["now"].append([e["last"], x.split(" now: ", 1)[1].rstrip(".")])
        _orders(m, e)
    a["seen"] = max([a["seen"], *(m["last"] for m in a["markets"].values())])


def _orders(m: dict, e: dict) -> None:
    """Dollars bought and sold: minute by minute for the whole week, and to the second before each signal."""
    b: dict[int, list[float]] = {}
    who: dict[str, dict[int, tuple[float, float]]] = {}
    for v, f in e["venues"].items():
        for s, up, down, *_ in f["b"]:
            x = b.setdefault(int(s), [0.0, 0.0])
            x[0] += up
            x[1] += down
            who.setdefault(v, {})[int(s)] = (up, down)
    if not b:
        return
    first = min(b)
    for s in {s // 60 * 60 for s in b if s // 60 * 60 >= first}:
        x = [sum(b[q][i] for q in range(s, s + 60, 5) if q in b) for i in (0, 1)]
        if s + 60 <= e["last"] or str(s) not in m["flow"]:
            m["flow"][str(s)] = [round(x[0]), round(x[1])]
    for ts in {t["ts"] for t in e["tracks"] if t["kind"] == "signal"} | {p["decided"] for p in e["desk"]["positions"] if p["mode"] == "live"}:
        if str(ts) in m["snaps"] or ts - WINDOWS[-1] < first:
            continue
        near = lambda d, w: [round(sum(x[i] for s, x in d.items() if ts - w <= s <= ts - 5)) for i in (0, 1)]  # noqa: E731
        m["snaps"][str(ts)] = dict(all=[near(b, w) for w in WINDOWS], who={v: near(d, 300) for v, d in who.items() if sum(near(d, 300))})


def add_candles(a: dict, now: float, rest: str = feeds.REST) -> list[str]:
    """The missing minutes of Delta's own chart. Where an exchange does not answer, the prices that the test itself wrote down are used."""
    wrong = []
    for k, m in a["markets"].items():
        have = m["candles"]
        start = have[-1][0] - 600 if have else a["began"] - DAYS * 86400
        try:
            h = feeds.candles(now, int((now - start) // 60) + 1, rest, ASSETS[k])
            got = {float(t): [float(t), float(o), float(x), float(y), float(c), round(float(v))] for t, o, x, y, c, v in zip(h.ts, h.o, h.h, h.l, h.c, h.value)}
            m["candles"] = sorted(({r[0]: r for r in have} | got).values())
        except ConnectionError as x:
            wrong.append(f"{ASSETS[k].name}: no new candles ({x})")
    return wrong


def rows(m: dict) -> list[list[float]]:
    """Candles, filled up where nothing traded in a minute or the exchange did not answer."""
    out = {r[0]: r for r in m["candles"]}
    last = None
    for t, p, *_ in m["minutes"]:                       # price at the end of each minute, as the test saw it
        s = float((t - 1) // 60 * 60)
        if s not in out:
            o = last if last is not None else p
            out[s] = [s, o, max(o, p), min(o, p), p, 0.0]
        last = p
    return sorted(out.values())


class Orders:
    """Who was in a hurry: more bought or more sold, as a share of what was traded."""

    def __init__(self, m: dict):
        self.t = [r[0] for r in m["minutes"]]
        self.one, self.five, self.vwap = ([r[i] for r in m["minutes"]] for i in (2, 3, 8))
        self.snaps = m["snaps"]
        f = sorted((int(k), v) for k, v in m["flow"].items())
        self.ft, self.fv = [x[0] for x in f], [x[1] for x in f]

    def _row(self, ts: float) -> int | None:
        i = bisect_right(self.t, ts) - 1
        return i if i >= 0 and ts - self.t[i] < 180 else None

    def share(self, ts: float, minutes: int) -> float | None:
        s = self.snaps.get(str(ts))
        if s and minutes * 60 in WINDOWS:
            b, d = s["all"][WINDOWS.index(minutes * 60)]
            return (b - d) / (b + d) if b + d else None
        if minutes > 5:
            i, j = bisect_right(self.ft, ts - minutes * 60 - 60), bisect_right(self.ft, ts - 60)
            if j - i >= 0.9 * minutes:
                b, d = (sum(x[q] for x in self.fv[i:j]) for q in (0, 1))
                return (b - d) / (b + d) if b + d else None
        i = self._row(ts)
        if i is None:
            return None
        if minutes == 1:
            return self.one[i]
        x = [self.five[j] for j in range(i, max(-1, i - minutes), -5) if self.five[j] is not None]
        return sum(x) / len(x) if x else None

    def average(self, ts: float) -> float | None:
        """The average price of the day so far, weighted by volume."""
        i = self._row(ts)
        return self.vwap[i] if i is not None else None
