"""What price did after each sign. Reads only the record, so it can be repeated at any time and gives the same answer."""
from __future__ import annotations

import json
from math import erf, sqrt
from pathlib import Path

import numpy as np

from .live import read
from .watch import COLS

AFTER = (60, 300, 900, 3600)
C = {k: i for i, k in enumerate(COLS)}


def seconds(folder: Path, key: str) -> np.ndarray:
    x = [read(p) for p in sorted((folder / "seconds").glob(f"*-{key}.npy.gz"))]
    if not x:
        return np.zeros((0, len(COLS)))
    x = np.concatenate(x)
    x = x[np.argsort(x[:, 0], kind="stable")]
    return x[np.r_[True, np.diff(x[:, 0]) > 0.2]]


def signs(folder: Path) -> list[dict]:
    return [json.loads(r) for p in sorted((folder / "signs").glob("*.jsonl")) for r in p.read_text().splitlines()]


class Path_:
    """The price of one market, second by second."""

    def __init__(self, x: np.ndarray):
        self.t, self.p = x[:, 0], x[:, C["mid"]]
        d = np.zeros(len(self.p))
        if len(d) > 10:
            d[10:] = (self.p[10:] - self.p[:-10]) ** 2
        self.v = np.cumsum(d)

    def at(self, ts: float) -> float | None:
        """The last price at or before this moment; none if the record has a hole there."""
        i = int(np.searchsorted(self.t, ts, "right")) - 1
        return float(self.p[i]) if i >= 0 and ts - self.t[i] < 5 else None

    def usual(self, ts: float, span: float) -> float:
        """What price usually moved in so many seconds, from the half hour before. Nothing later is used."""
        j = int(np.searchsorted(self.t, ts, "right")) - 1
        i = int(np.searchsorted(self.t, ts - 1800))
        if j - i < 600:
            return 0.0
        return sqrt((self.v[j] - self.v[i]) / (j - i) * span / 10)

    def first(self, ts: float, side: int, step: float, limit: float) -> int | None:
        """+1 if price went `step` our way first, -1 if the other way, 0 if neither in time, none if not known yet."""
        i, p = int(np.searchsorted(self.t, ts, "right")), self.at(ts)
        j = int(np.searchsorted(self.t, ts + limit, "right"))
        if p is None or not step or i >= len(self.t):
            return None
        d = side * (self.p[i:j] - p)
        hit = np.flatnonzero(np.abs(d) >= step)
        if len(hit):
            return 1 if d[hit[0]] > 0 else -1
        return 0 if len(self.t) and self.t[-1] >= ts + limit else None


def judge(folder: Path) -> list[dict]:
    ways = {}
    out = []
    for s in signs(folder):
        k = s["market"]
        if k not in ways:
            ways[k] = Path_(seconds(folder, k))
        w = ways[k]
        p = w.at(s["at"])
        if p is None:
            continue
        r = dict(s, moves={h: None if (q := w.at(s["at"] + h)) is None else s["side"] * (q - p) for h in AFTER})
        r["usual"] = w.usual(s["at"], 900)
        r["first"] = w.first(s["at"], s["side"], r["usual"], 7200)
        if s["kind"] == "magnet":
            r["first"] = w.first(s["at"], s["side"], abs(s["wall"] - s["mid"]), 1800)
        out.append(r)
    return out


def luck(x: list[bool], group: list) -> tuple[float, int]:
    """How often a coin would be so far from half. Signs of the same ten minutes count as one."""
    g: dict = {}
    for a, b in zip(x, group):
        g.setdefault(b, []).append(a)
    m = [np.mean(v) for v in g.values()]
    if len(m) < 2:
        return 1.0, len(m)
    sd = max(float(np.std(m, ddof=1)), 0.05) / sqrt(len(m))
    z = abs(float(np.mean(m)) - 0.5) / sd
    return 1 - erf(z / sqrt(2)), len(m)


def table(rs: list[dict], kinds) -> list[dict]:
    out = []
    for k in kinds:
        v = [r for r in rs if r["kind"] == k]
        if not v:
            continue
        done = [r for r in v if r["first"]]
        p, n = luck([r["first"] > 0 for r in done], [(r["market"], int(r["at"] // 600)) for r in done]) if done else (1.0, 0)
        row = dict(kind=k, n=len(v), first=float(np.mean([r["first"] > 0 for r in done])) if done else None, done=len(done), groups=n, luck=p)
        for h in AFTER:
            m = [r["moves"][h] for r in v if r["moves"][h]]
            row[f"way{h}"], row[f"move{h}"], row[f"n{h}"] = (float(np.mean([x > 0 for x in m])), float(np.mean(m)), len(m)) if m else (None, None, 0)
        out.append(row)
    return out


FEATURES = [
    ("Orders of the last 10 seconds go with it", lambda b, s: b["orders10"] * s >= 0.3), ("Orders of the last minute go with it", lambda b, s: b["orders60"] * s >= 0.2),
    ("Orders of the last minute go against it", lambda b, s: b["orders60"] * s <= -0.2), ("Sudden volume, 3 times the usual", lambda b, s: b["busy10"] >= 3),
    ("More orders waiting behind price", lambda b, s: b["book5"] * s >= 0.3), ("More orders waiting ahead of price", lambda b, s: b["book5"] * s <= -0.3),
    ("A large wall ahead", lambda b, s: b["wall_over" if s > 0 else "wall_under"] > 0), ("A large wall behind", lambda b, s: b["wall_under" if s > 0 else "wall_over"] > 0),
    ("A single large order in the last 20 seconds", lambda b, s: "order" in b["recent"]), ("A wall filled up again in the last 20 seconds", lambda b, s: "refill" in b["recent"]),
    ("A wall was eaten in the last 20 seconds", lambda b, s: "eaten" in b["recent"]), ("A wall was taken away in the last 20 seconds", lambda b, s: "vanish" in b["recent"]),
]


def compare(rs: list[dict], kind: str) -> list[dict]:
    """Did the ones that went on look different from the ones that turned round?"""
    v = [r for r in rs if r["kind"] == kind and r["first"] and "before" in r]
    out = []
    for name, f in FEATURES:
        on = [r["first"] > 0 for r in v if f(r["before"], r["side"])]
        no = [r["first"] > 0 for r in v if not f(r["before"], r["side"])]
        if not on or not no:
            continue
        a, b, n, m = np.mean(on), np.mean(no), len(on), len(no)
        q = (sum(on) + sum(no)) / (n + m)
        z = abs(a - b) / sqrt(max(q * (1 - q), 1e-9) * (1 / n + 1 / m))
        out.append(dict(name=name, n=n, on=float(a), n0=m, off=float(b), luck=1 - erf(z / sqrt(2))))
    return sorted(out, key=lambda r: r["luck"])
