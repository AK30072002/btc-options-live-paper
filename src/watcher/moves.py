"""The large moves of the week, and what the system did in each of them."""
from __future__ import annotations

import re
from dataclasses import dataclass

from btcopt.setups import SETUPS

from .archive import SAID
from .cases import Case, label
from .chart import Chart

LARGE = {"BTC": 0.007, "GOLD": 0.004, "SILVER": 0.010}         # a move that could pay for the costs several times


@dataclass(slots=True)
class Move:
    market: str
    a: float
    b: float
    p: float
    q: float
    done: bool

    @property
    def side(self) -> int:
        return 1 if self.q > self.p else -1

    @property
    def share(self) -> float:
        return self.q / self.p - 1


def find(ch: Chart, market: str, began: float) -> list[Move]:
    """From turning point to turning point; a turn counts once price has come back by half a large move."""
    k = ch.between(began, 1e18)
    t, c = ch.t[k], ch.c[k]
    if len(c) < 30:
        return []
    need, back = LARGE[market], LARGE[market] / 2
    lo = hi = 0
    turns: list[int] = []
    side = 0
    for i in range(1, len(c)):
        lo, hi = (i if c[i] < c[lo] else lo), (i if c[i] > c[hi] else hi)
        if side >= 0 and c[i] <= c[hi] * (1 - back) and hi >= (turns[-1] if turns else 0):
            turns.append(hi)
            side, lo = -1, i
        elif side <= 0 and c[i] >= c[lo] * (1 + back) and lo >= (turns[-1] if turns else 0):
            turns.append(lo)
            side, hi = 1, i
    ends = [0, *turns, hi if side > 0 else lo] if turns else [0, max(lo, hi)]
    out = []
    for n, (a, b) in enumerate(zip(ends, ends[1:])):
        if b > a and abs(c[b] / c[a] - 1) >= need:
            out.append(Move(market, float(t[a]) + 60, float(t[b]) + 60, float(c[a]), float(c[b]), n < len(ends) - 2))
    return out


def tell(m: Move, cs: list[Case], market: dict) -> dict:
    """What the system did while price moved, and why it did not take part."""
    own = [c for c in cs if c.market == m.market and c.account and m.a <= c.trade["entry_ts"] <= m.b]
    good, bad = [c for c in own if c.side == m.side], [c for c in own if c.side != m.side]
    base = [c for c in cs if c.market == m.market and c.base and m.a <= c.ts <= m.b and not c.account]
    help_ = [c for c in cs if c.market == m.market and not c.base and c.side == m.side and m.a <= c.ts <= m.b]
    late = [p for p in market["positions"].values() if p["counts"] is False and p["mode"] == "live" and p["setup"] in ("swing", "scalp", "pullback") and p["reason"].startswith("not filled") and m.a <= p["decided"] <= m.b and p["side"] == m.side]
    why = []
    word = "rise" if m.side > 0 else "fall"
    if late:
        why.append(f"{len(late)} order{'s' if len(late) > 1 else ''} in the right direction waited for a better price and {'were' if len(late) > 1 else 'was'} never filled")
    no = [c for c in base if c.side == m.side and c.refused and "already" not in c.refused]
    for x in dict.fromkeys(c.refused.replace("before the option ends", "in time") for c in no):
        why.append(f"a signal in the right direction was refused: {x}")
    views = [label(c.why) for c in cs if c.market == m.market and c.base and m.a <= c.ts <= m.b and label(c.why)] + [x for t, x in market["now"] if m.a <= t <= m.b]
    wrong = [v for v in views if re.search(r"1h sideways|nowhere", v) or ("1h down" if m.side > 0 else "1h up") in v or "sideways (" in v]
    if views and len(wrong) >= 0.5 * len(views):
        why.append(f"in this time the system saw no {'up' if m.side > 0 else 'down'} trend: {max(set(wrong), key=wrong.count)}")
    if not good and not why:
        lost = [c for c in base if c.side == m.side and not c.why]
        why.append("a signal in the right direction was not traded, but its message was not kept" if lost else "none of the main setups was confirmed in this direction")
    first = min(help_, key=lambda c: c.ts) if help_ else None
    return dict(move=m, word=word, good=good, bad=bad, why=why, first=first and (SETUPS[first.setup], first.ts, first.price), seen=len(help_))


def said(market: dict, a: float, b: float) -> list[tuple[float, str]]:
    return [(e["ts"], e["text"]) for e in market["events"] if e["kind"] == "signal" and a <= e["ts"] <= b and SAID.match(e["text"])]
