"""The live order book, and what happens to its walls: unusually large orders waiting at one price.

held     traders in a hurry ran into it, it stayed, and price did not get through
pulled   it was taken away before it traded, so it was never a real wish to buy or sell
eaten    it really traded and price went through
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import floor

from .market import Depth, Trade

TIMES = 4.0          # a wall is this many times what usually waits in a step of the same width
STAYS = 15.0         # seconds it must have been there before price came to it
HEAVY = 0.30         # this share of the wall must have been traded into it
LEFT = 0.50          # and this share must still be there
LATE = 3.0           # seconds that trades may arrive after the change of the book


@dataclass(slots=True)
class Wall:
    venue: str
    side: int                # +1 buyers waiting under the price, -1 sellers waiting above it
    low: float               # in the prices of its exchange
    high: float
    seen: float
    peak: float              # largest size, in Bitcoin or ounces
    size: float
    times: float
    met: float = 0.0         # when price came to it
    hit: float = 0.0         # traded into it since then
    held: float = 0.0        # when it had passed the test
    end: str = ""            # pulled or eaten
    over: float = 0.0        # when it was gone; late trades may still explain it for a moment
    lost: float = 0.0        # how much was gone then
    lasted: bool = False

    @property
    def key(self) -> float:
        """A number for this wall, so that it is traded once."""
        return round(self.seen, 1) + (0.05 if self.venue == "delta" else 0.0)


@dataclass(slots=True)
class Ladder:
    """One exchange's order book."""

    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    ts: float = 0.0

    def put(self, d: Depth) -> None:
        if d.fresh:
            self.bids, self.asks = {}, {}
        for mine, new in ((self.bids, d.bids), (self.asks, d.asks)):
            for p, n in new:
                if n > 0:
                    mine[p] = n
                else:
                    mine.pop(p, None)
        self.ts = d.ts

    def best(self) -> tuple[float, float] | None:
        if not self.bids or not self.asks:
            return None
        b, a = max(self.bids), min(self.asks)
        return (b, a) if b < a else None


class Eye:
    """Watches the walls of one exchange."""

    def __init__(self, venue: str, tick: float = 0.0):
        self.venue, self.tick, self.book = venue, tick, Ladder()
        self.walls: list[Wall] = []
        self.count = dict(seen=0, away=0, met=0, held=0, pulled=0, eaten=0)
        self.mid = 0.0
        self.usual: dict[int, float] = {}               # what usually waits in one step, slowly renewed
        self.ended: deque[Wall] = deque(maxlen=50)

    def depth(self, d: Depth) -> None:
        if d.fresh:
            self.walls.clear()                          # after a break nobody knows what happened to them
        self.book.put(d)
        if d.fresh:
            p = sorted([*self.book.bids, *self.book.asks])
            self.tick = min((round(b - a, 6) for a, b in zip(p, p[1:]) if b - a > 1e-6), default=self.tick)

    def trade(self, t: Trade) -> None:
        for w in self.walls:
            if t.side == -w.side and w.low - self.tick / 2 <= t.price <= w.high + self.tick / 2:
                w.met = w.met or t.ts
                w.hit += t.btc

    def step(self, now: float, reach: float, minute: float) -> None:
        """reach: how far from the price to look. minute: what usually trades here in a minute, in dollars."""
        q = self.book.best()
        if q is None or not self.tick or now - self.book.ts > 15:
            self.walls.clear()
            return
        bid, ask = q
        self.mid = mid = (bid + ask) / 2
        width = max(self.tick, round(mid * 1e-4 / self.tick) * self.tick)
        reach = max(reach, 15 * width)
        for side, rows in ((1, self.book.bids), (-1, self.book.asks)):
            bins: dict[int, float] = {}
            for p, n in rows.items():
                if abs(p - mid) <= reach:
                    k = floor(p / width + 1e-9)
                    bins[k] = bins.get(k, 0.0) + n
            self._follow(now, side, rows, bid, ask)
            if len(bins) < 6:
                continue
            v = sorted(bins.values())
            typical = v[len(v) // 2]
            u = self.usual[side] = typical if side not in self.usual else self.usual[side] + 0.02 * (typical - self.usual[side])
            for k, n in bins.items():
                if n < TIMES * u or n * mid < 0.25 * minute:
                    continue
                lo, hi = k * width, (k + 1) * width - self.tick
                if any(w.side == side and w.low <= hi + 1.5 * self.tick and lo <= w.high + 1.5 * self.tick for w in self.walls):
                    continue
                if (hi if side > 0 else -lo) >= (bid if side > 0 else -ask):       # price is already in it: not something waiting ahead
                    continue
                self.walls.append(Wall(self.venue, side, lo, hi, now, n, n, n / u))

    def _follow(self, now: float, side: int, rows: dict[float, float], bid: float, ask: float) -> None:
        for w in [w for w in self.walls if w.side == side]:
            w.size = sum(n for p, n in rows.items() if w.low - self.tick / 2 <= p <= w.high + self.tick / 2)
            w.peak = max(w.peak, w.size)
            if not w.lasted and not w.over and now - w.seen >= STAYS:
                w.lasted = True
                self.count["seen"] += 1
            if not w.met and (bid <= w.high if side > 0 else ask >= w.low):
                w.met = now
            through = ask <= w.low if side > 0 else bid >= w.high
            if not through and w.size >= 0.4 * w.peak:
                w.over = 0.0
            elif not w.over:
                w.over, w.lost = now, w.peak - w.size
            if w.over:
                if now - w.over < LATE:
                    continue
                w.end = "eaten" if w.met and w.hit >= 0.5 * w.lost else "pulled"
                self.walls.remove(w)
                if w.met and w.met - w.seen >= STAYS:
                    self.count["met"] += not w.held
                    self.count[w.end] += 1
                    self.ended.append(w)
                elif w.lasted:
                    self.count["away"] += 1
            elif w.met and not w.held and w.met - w.seen >= STAYS and now - w.met >= 5 and w.hit >= HEAVY * w.peak and w.size >= LEFT * w.peak:
                w.held = now
                self.count["held"] += 1
                self.count["met"] += 1


@dataclass(frozen=True, slots=True)
class Seen:
    """A wall in the prices that we trade at."""

    wall: Wall
    low: float
    high: float
    dollars: float


def standing(eyes: list[Eye], price: float) -> list[Seen]:
    return [Seen(w, w.low * price / e.mid, w.high * price / e.mid, w.size * e.mid) for e in eyes if e.mid for w in e.walls if w.lasted and not w.over]


@dataclass(frozen=True, slots=True)
class Stuck:
    """Heavy orders one way, and price that did not go with them: somebody took them all, with orders that the book need not show."""

    side: int              # +1 sellers are stuck, so the trade is up
    edge: float            # the lowest (or highest) price they reached
    seen: float
    push: float            # net orders, in what usually trades in that time
    seconds: float


def stuck(prices: list[tuple[float, float]], now: float, push: float | None, seconds: float, atr: float, effect: tuple[float, float] | None) -> Stuck | None:
    """effect: how far a minute of usual size, all one way, moves price in average ranges, and how much that varies."""
    p = [(t, x) for t, x in prices if t >= now - seconds]
    if not push or effect is None or atr <= 0 or len(p) < 0.6 * seconds or abs(push) < 0.6:
        return None
    side, n = -1 if push > 0 else 1, seconds / 60
    moved, (b, s) = side * (p[-1][1] - p[0][1]) / atr, effect
    if moved < -0.1 or s <= 0 or moved - b * push * side * n < s * n ** 0.5:
        return None
    x = [v for _, v in p]
    return Stuck(side, min(x) if side > 0 else max(x), now, push, seconds)
