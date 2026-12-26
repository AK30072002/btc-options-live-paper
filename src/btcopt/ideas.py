"""Ideas from the eight reels of December 2026, each reduced to something that can be measured live.

value_area   reel 8   yesterday's volume profile: value area low, point of control, value area high. It no longer changes.
absorbed     reel 8   sellers push, but price does not fall as it usually does for that much selling
interest     reel 2   how unusual the rise in open interest is (the live form of the MWPL sheet)
tired        reel 6   TD Sequential: nine candles in a row, each beyond the close four candles before
pocket       reel 7   break of structure, then back into the 0.618 to 0.65 pocket where a fair value gap lies
link, fits   reels 1 and 3   how closely two markets move together, and how much more of the same risk may be taken
Track        reel 5   every signal has a coin-flip twin; and the version with a near target that wins about nine times in ten
shuffled     reel 4   the same trades in 1,000 other orders
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import log, sqrt

import numpy as np

from .market import Candle


# -- places --------------------------------------------------------------------------------------
def value_area(high: Sequence[float], low: Sequence[float], value: Sequence[float], share: float = 0.70, rows: int = 120) -> tuple[float, float, float] | None:
    """Low, point of control and high of the area where 70% of the money traded. Each minute's money is spread over its range."""
    h, l, v = (np.asarray(x, float) for x in (high, low, value))  # noqa: E741
    if len(h) < 60 or v.sum() <= 0 or h.max() <= l.min():
        return None
    bottom, step = float(l.min()), float(h.max() - l.min()) / rows
    a = np.clip(((l - bottom) / step).astype(int), 0, rows - 1)
    b = np.clip(((h - bottom) / step).astype(int), 0, rows - 1)
    d = np.zeros(rows + 1)
    each = v / (b - a + 1)
    np.add.at(d, a, each)
    np.add.at(d, b + 1, -each)
    p = np.cumsum(d)[:rows]
    lo = hi = top = int(p.argmax())
    got = p[top]
    while got < share * p.sum():
        under, over = p[lo - 1] if lo else -1.0, p[hi + 1] if hi < rows - 1 else -1.0
        if over >= under:
            hi += 1
            got += over
        else:
            lo -= 1
            got += under
    return bottom + lo * step, bottom + (top + 0.5) * step, bottom + (hi + 1) * step


def _pivots(h: list[float], l: list[float], k: int = 2) -> tuple[list[int], list[int]]:  # noqa: E741
    r = range(k, len(h) - k)
    return ([i for i in r if h[i] == max(h[i - k:i + k + 1]) and h[i] > h[i - 1]], [i for i in r if l[i] == min(l[i - k:i + k + 1]) and l[i] < l[i - 1]])


def _pocket_up(h: list[float], l: list[float], price: float, atr: float) -> tuple[float, float] | None:  # noqa: E741
    highs, lows = _pivots(h, l)
    if not highs:
        return None
    top = highs[-1]
    under = [i for i in lows if i < top]
    if not under:
        return None
    start = under[-1]
    for i in reversed(under):                       # the whole leg: back to the lowest swing low since the last higher one
        if l[i] < l[start]:
            start = i
        elif l[i] > l[start] + atr:
            break
    before = [i for i in highs if i < start]
    if not before or h[top] <= h[before[-1]] or min(l[top:]) < l[start]:
        return None                                 # no break of structure, or the leg has failed already
    leg = h[top] - l[start]
    if leg < 2.5 * atr:
        return None
    lo, hi, tol = h[top] - 0.65 * leg, h[top] - 0.618 * leg, 0.1 * atr
    if not lo - tol <= price <= hi + tol:
        return None
    gaps = [(h[i - 1], l[i + 1]) for i in range(start + 1, top) if h[i - 1] < l[i + 1] and h[i - 1] <= hi + tol and l[i + 1] >= lo - tol]
    return (min(g[0] for g in gaps), h[top]) if gaps else None


def pocket(candles: Sequence[Candle], price: float, atr: float) -> tuple[int, float, float] | None:
    """Side, the far edge of the gap (the stop goes behind it) and the swing that is the target."""
    c = list(candles)[-80:]
    if len(c) < 12 or atr <= 0:
        return None
    up = _pocket_up([x.high for x in c], [x.low for x in c], price, atr)
    if up:
        return 1, up[0], up[1]
    dn = _pocket_up([-x.low for x in c], [-x.high for x in c], -price, atr)
    return (-1, -dn[0], -dn[1]) if dn else None


# -- timing ----------------------------------------------------------------------------------------
def td_count(closes: Sequence[float]) -> int:
    """+n: the last n closes were each above the close four candles before. -n: below."""
    n = side = 0
    for i in range(len(closes) - 1, 3, -1):
        s = (closes[i] > closes[i - 4]) - (closes[i] < closes[i - 4])
        if s == 0 or (side and s != side):
            break
        side, n = s, n + 1
    return side * n


def tired(closes: Sequence[float]) -> int:
    """+1 if a fall reached its ninth candle within the last three, so buyers may take over; -1 after a rise."""
    c = list(closes)
    for back in range(3):
        n = td_count(c[:len(c) - back])
        if 9 <= abs(n) <= 13:
            return -1 if n > 0 else 1
    return 0


# -- who is trapped ----------------------------------------------------------------------------------
def effect(rows: Sequence[tuple], atr: float) -> tuple[float, float] | None:
    """How far a minute of orders usually moves price, in average 5-minute ranges, and the spread around that."""
    r = [x for x in list(rows)[-181:] if x[1] and x[2] is not None]
    if len(r) < 20 or atr <= 0:
        return None
    t, p, f = (np.array([x[i] for x in r], float) for i in range(3))
    ok = np.diff(t) < 90
    y, f = (np.diff(p) / atr)[ok], f[1:][ok]
    if len(y) < 15:
        return None
    b = float(f @ y / (f @ f + 1.0))
    return b, float((y - b * f).std())


def absorbed(rows: Sequence[tuple], atr: float, recent: int = 15) -> tuple[float, float] | None:
    """From one row a minute (time, price, net orders of that minute): the net orders of the last 15 minutes, and how far price
    ended from where that much buying or selling usually takes it, in standard deviations. Orders -3 with +2 means that sellers were absorbed."""
    r = [x for x in list(rows)[-181:] if x[1] and x[2] is not None]
    if len(r) < 60 or atr <= 0:
        return None
    t, p, f = (np.array([x[i] for x in r], float) for i in range(3))
    ok = np.diff(t) < 90
    y, f = (np.diff(p) / atr)[ok], f[1:][ok]
    if len(y) < 50:
        return None
    b = float(f @ y / (f @ f + 1.0))                 # the usual effect of orders on price
    e = y - b * f
    s = float(e.std())
    return (float(f[-recent:].sum()), float(e[-recent:].sum()) / (s * sqrt(recent))) if s > 0 else None


def interest(points: Sequence[tuple[float, float]], now: float, minutes: int = 15) -> float | None:
    """Change of open interest over 15 minutes, measured in its usual 15-minute changes."""
    by = {int(t // 60): v for t, v in points if v and v > 0}
    if len(by) < 60:
        return None
    k = sorted(by)
    ch = [log(by[m] / by[m - minutes]) for m in k if m - minutes in by]
    last = next((m for m in range(int(now // 60), int(now // 60) - 3, -1) if m in by and m - minutes in by), None)
    if last is None or len(ch) < 30:
        return None
    s = float(np.sqrt(np.mean(np.square(ch))))
    return log(by[last] / by[last - minutes]) / s if s > 0 else 0.0


# -- one risk or two ------------------------------------------------------------------------------------
def link(a: Sequence[tuple], b: Sequence[tuple], start: float, weight: float = 120.0) -> float:
    """Correlation of the minute moves of two markets, pulled towards a starting value while there is little to go on."""
    x, y = ({int(r[0] // 60): r[1] for r in s[-300:] if r[1]} for s in (a, b))
    k = [m for m in x if m in y and m - 5 in x and m - 5 in y]
    if len(k) < 30:
        return start
    u, v = (np.array([log(s[m] / s[m - 5]) for m in k]) for s in (x, y))
    if u.std() == 0 or v.std() == 0:
        return start
    n = len(k) / 5                                   # five-minute moves overlap
    return float((n * np.corrcoef(u, v)[0, 1] + weight / 5 * start) / (n + weight / 5))


def fits(open_risks: Sequence[tuple[float, float]], want: float, most: float) -> float:
    """How much of `want` may be added so that all risks together, sqrt(sum of r_i r_j rho_ij), stay within `most`.
    open_risks: signed risk (minus if it is a bet the other way) and its correlation with the new trade; open risks count as moving together."""
    held = abs(sum(r for r, _ in open_risks))
    along = sum(r * c for r, c in open_risks)
    room = along ** 2 - held ** 2 + most ** 2
    return max(0.0, min(want, sqrt(room) - along)) if room > 0 else 0.0


# -- skill or luck ----------------------------------------------------------------------------------------
@dataclass(slots=True)
class Track:
    """A signal followed on price alone: no contract, no fill, no account."""

    of: int
    kind: str              # signal, flip (the coin-flip twin: the other side) or near (near target, far stop)
    setup: str
    side: int
    ts: float
    price: float
    stop: float            # distances
    target: float
    until: float
    cost: float            # in price, there and back
    end: float = 0.0
    move: float = 0.0      # in our favour at the end

    def follow(self, now: float, price: float) -> bool:
        m = self.side * (price - self.price)
        if m <= -self.stop or m >= self.target or now >= self.until:
            self.end, self.move = now, m
            return True
        return False

    @property
    def r(self) -> float:
        return self.move / self.stop

    @property
    def after(self) -> float:
        """Result after costs for each unit lost at the stop."""
        return (self.move - self.cost) / (self.stop + self.cost)


NEAR = 9.0                 # the stop is nine times as far as the target: without any skill, 9 of 10 win


def tracks(n: int, setup: str, side: int, now: float, price: float, stop: float, target: float, hold: float, atr: float, cost: float, end: float) -> list[Track]:
    near = max(0.5 * atr, 3 * cost)
    return [Track(n, "signal", setup, side, now, price, stop, target, now + hold, cost), Track(n, "flip", setup, -side, now, price, stop, target, now + hold, cost),
            Track(n, "near", setup, side, now, price, NEAR * near, near, end, cost)]


def shuffled(net: Sequence[float], times: int = 1000, seed: int = 7) -> dict | None:
    """The deepest fall from a peak, as it happened and in 1,000 other orders of the same trades."""
    x = np.asarray(net, float)
    if len(x) < 5:
        return None
    fall = lambda s: float(np.max(np.maximum.accumulate(np.r_[0.0, np.cumsum(s)]) - np.r_[0.0, np.cumsum(s)]))  # noqa: E731
    g = np.random.default_rng(seed)
    d = np.sort([fall(g.permutation(x)) for _ in range(times)])
    return dict(happened=fall(x), usual=float(d[times // 2]), bad=float(d[int(times * 0.95)]))
