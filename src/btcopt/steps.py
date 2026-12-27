"""The base of the system: every trade climbs down the timeframes, on candles that are still forming.

1 hour and 4 hours     trend or sideways. Trades go with the trend; sideways, only from the edge of the range back inside.
15 minutes             the setup. All the ideas from the videos and reels are looked for here. At least one must have a clear reason: somebody
                       on the other side who has to trade. A chart pattern may support a setup but never starts one.
5 minutes              the entry: price breaks the previous 5-minute candle our way, with orders behind it.

swing      a 15-minute setup confirmed on 5 minutes. The target is a level of the 1- or 4-hour chart, days away if need be, but it must be
           likely enough to be reached before the option ends.
scalp      the 5 minutes did not confirm for a quarter of an hour, so one step down: a 5-minute setup confirmed on 1 minute. Half the risk.
pullback   while the 15 minutes run our way, a small trade against them when the 5 minutes turn. Two fifths of the risk, out at the average.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import ideas
from .market import Candle
from .setups import Moment, Signal, block

GO, SOON, OLD = 900.0, 3600.0, 72 * 3600.0       # seconds: when to step down, how long a setup waits, how long a swing may last
SHARE = {"swing": 1.0, "scalp": 0.5, "pullback": 0.4}
REST = {"swing": 1800.0, "scalp": 900.0, "pullback": 1800.0}
DAY = 86400.0                                    # a price that was traded may be traded again after this long
# Who is on the other side, and why must they trade? Every other idea is a chart pattern or a level.
REASONS = {"sweep of the last": "stop-losses were forced out", "sweep of a level": "stop-losses of many were forced out", "did not move price": "those who pushed are stuck", "waiting order held": "somebody large took them all",
           "left its range": "the wrong side has to get out", "return to the broken": "those who sold the break are stuck"}


def because(why: str) -> list[str]:
    """The ideas in a text that have a clear reason."""
    return [k for k in REASONS if k in why]


@dataclass(slots=True)
class View:
    """One timeframe at this moment. The last candle is the one still forming."""

    c: list[Candle]
    atr: float
    trend: int
    fast: float | None
    slow: float | None
    seconds: int
    age: float                    # share of the forming candle that has passed


@dataclass(frozen=True, slots=True)
class Trend:
    side: int                     # +1, -1, or 0 for sideways
    why: str
    low: float                    # range of the last six hours, without the last half hour
    high: float


@dataclass(slots=True)
class Setup:
    side: int
    edge: float                   # the trade is wrong beyond this price
    why: list[str]
    since: float
    key: float
    moved: bool = False           # stepped down to 5 and 1 minutes


def trend(m: Moment) -> Trend | None:
    h1, h4, q = m.tf["1h"], m.tf["4h"], m.tf["15m"]
    if len(q.c) < 27 or h1.fast is None or h4.fast is None:
        return None
    p = [c.close for c in q.c[-25:]]
    ground = sum(abs(b - a) for a, b in zip(p, p[1:]))
    straight = (p[-1] - p[0]) / ground if ground else 0.0
    low, high = min(c.low for c in q.c[-26:-2]), max(c.high for c in q.c[-26:-2])
    say = lambda t: "up" if t > 0 else "down" if t < 0 else "sideways"  # noqa: E731
    both = f"1h {say(h1.trend)}, 4h {say(h4.trend)}"
    if not h1.trend or h4.trend == -h1.trend:
        return Trend(0, both, low, high)
    if straight * h1.trend < 0.15:
        return Trend(0, f"{both}, but the last 6 hours went nowhere", low, high)
    return Trend(h1.trend, both, low, high)


def _sweep(c: list[Candle], side: int, price: float, atr: float) -> float | None:
    """A candle took out the low of the one before it and price is back above (video 4). A short wick does not count (video 18). Gives the tip."""
    for now, old in ((c[-1], c[-2]), (c[-2], c[-3])):
        level, tip = (old.low, now.low) if side > 0 else (old.high, now.high)
        if side * (level - tip) >= 0.15 * atr and side * (price - level) >= 0.05 * atr:
            return tip
    return None


def _hunt(v: View, side: int, price: float, atr: float) -> tuple[float, int] | None:
    """Many see the same floor, so their stop-losses lie together below it (reel "liquidity sweep"). Price takes them out, comes back above the floor
    and breaks the small high before the fall. Gives the tip and how often the floor was touched. For a ceiling everything is turned round."""
    c = v.c[-60:]
    low, high = ([side * (x.low if side > 0 else x.high) for x in c], [side * (x.high if side > 0 else x.low) for x in c])
    n = len(c)
    for s in range(n - 1, max(n - 4, 8), -1):                         # the candle that took the floor out
        touch = [i for i in range(2, s - 2) if low[i] == min(low[i - 2:i + 3]) and low[i] < low[i - 1]]
        for last in reversed(touch):
            same = [i for i in touch if i <= last and abs(low[i] - low[last]) <= 0.35 * atr]
            if len(same) < 2 or same[-1] - same[0] < 4:
                continue
            floor, tip = min(low[i] for i in same), min(low[s:])
            if low[s] <= floor - 0.15 * atr and min(low[same[0]:s]) >= floor - 0.15 * atr and side * price > max(floor + 0.05 * atr, *high[last + 1:s]):
                return side * tip, len(same)
    return None


def _returned(m: Moment, v: View, side: int) -> tuple[float, str] | None:
    """The old ceiling is the new floor (reel "liquidity walls"): price closed beyond a turning point of the 4- or 1-hour chart, left it, and is back at it now."""
    a, p, done = v.atr, m.price, v.c[:-1]
    tip = min(x.low for x in v.c[-2:]) if side > 0 else max(x.high for x in v.c[-2:])
    for k in ("4h", "1h"):
        b = m.tf[k].c[:-1]
        hi, lo = ideas._pivots([x.high for x in b], [x.low for x in b])
        for i in reversed(hi if side > 0 else lo):
            x = b[i].high if side > 0 else b[i].low
            if not 0 < side * (p - x) <= 0.8 * a or side * (tip - x) > 0.25 * a:
                continue                                             # not at it
            n = next((n for n in range(len(done) - 1, -1, -1) if side * (done[n].close - x) <= 0), None)      # the last close on the old side
            if n is None or len(done) - n < 3 or done[n].start < b[i].start + m.tf[k].seconds:
                continue
            after = done[n + 1:]
            far = max(side * ((c.high if side > 0 else c.low) - x) for c in after)
            if far >= a and side * (after[0].close - x) >= 0.1 * a and min(side * ((c.low if side > 0 else c.high) - x) for c in [*after[1:], v.c[-1]]) >= -0.3 * a:
                return x - side * 0.3 * a, f"return to the broken {k} {'high' if side > 0 else 'low'}"
    return None


def find(m: Moment, v: View, side: int, name: str) -> tuple[float, list[str]] | None:
    """Every idea that sees a setup on this timeframe for this side, those with a clear reason first, and the price that would prove them wrong."""
    a, p, seen = v.atr, m.price, []
    low = lambda n: min(x.low for x in v.c[-n:]) if side > 0 else max(x.high for x in v.c[-n:])  # noqa: E731
    k = ideas.pocket(v.c, p, a)
    if k and k[0] == side:
        seen.append((k[1], f"{name} pullback to 0.618 with a fair value gap"))
    tip = _sweep(v.c, side, p, a)
    if tip is not None:
        seen.append((tip, f"{name} sweep of the last {'low' if side > 0 else 'high'}"))
    got = _hunt(v, side, p, a)
    if got:
        seen.append((got[0], f"{name} sweep of a level touched {got[1]} times, the small {'high' if side > 0 else 'low'} broke"))
    for c in m.crowds:
        near, far = (c.high, c.low) if side > 0 else (c.low, c.high)
        if c.side == side and side * (low(2) - far) >= -0.3 * a and side * (low(2) - near) <= 0.25 * a and side * (p - near) <= 0.8 * a and side * (p - far) > 0:
            seen.append((far - side * 0.3 * a, f"back where {'buyers' if side > 0 else 'sellers'} committed"))
            break
    back = _returned(m, v, side) if name == "15m" else None
    if back:
        seen.append(back)
    if v.trend == side and v.fast and v.slow and side * (low(2) - v.fast) <= 0.1 * a and side * (p - v.slow) > 0 and side * (p - v.fast) <= 0.6 * a:
        seen.append((v.slow - side * 0.2 * a, f"{name} pullback to its average"))
    at = [(abs(low(2) - x), x, t) for x, t in m.marks if side * (p - x) > 0 and abs(low(2) - x) <= 0.25 * a and side * (p - x) <= 0.8 * a and "large orders" not in t
          and not any(c.side == -side and c.low <= x <= c.high for c in m.crowds)]      # much volume is no support where the other side led
    if at:
        _, x, t = min(at)
        seen.append((min(low(3), x - 0.2 * a) if side > 0 else max(low(3), x + 0.2 * a), f"holds at {t}"))
    b = block(m)
    if b and b.side == side and (not m.pace or m.pace.runs(side)):
        seen.append((b.stop, "left a zone of large orders"))
    if m.stuck and m.stuck.side == side and m.now - m.stuck.seen <= 300:
        seen.append((m.stuck.edge, f"heavy {'selling' if side > 0 else 'buying'} did not move price"))
    if any(s.wall.held and s.wall.side == side and abs(p - s.low) <= a for s in m.walls):
        s = next(s for s in m.walls if s.wall.held and s.wall.side == side)
        seen.append((s.low if side > 0 else s.high, "a large waiting order held"))
    if m.pace and m.pace.state == "fast" and m.pace.runs(side) and m.pace.since >= 2:
        seen.append(((m.pace.high if side > 0 else m.pace.low) - side * 0.3 * a, "left its range and stays outside"))
    if m.tired == side:
        seen.append((low(4), "nine candles in a row, the last move is tired"))
    ok = [(e, t) for e, t in seen if 0 < side * (p - e) <= 2.5 * a]
    if not ok or ok == [x for x in ok if x[1].startswith("nine")]:
        return None
    edges = sorted((side * (p - e), e) for e, _ in ok)
    return edges[len(edges) // 2][1], sorted((t for _, t in ok), key=lambda t: not because(t))


def confirmed(m: Moment, v: View, side: int) -> bool:
    """The forming candle breaks the one before it our way and stands near its own end, and orders are behind it."""
    c, old = v.c[-1], v.c[-2]
    size = c.high - c.low
    if size <= 0 or v.age < 0.15 or side * (m.price - (old.high if side > 0 else old.low)) <= 0 or side * (c.close - c.open) <= 0:
        return False
    if side * (m.price - (c.high + c.low) / 2) < 0.1 * size or -side in (m.evidence.get("breadth"), m.evidence.get("futures")):
        return False
    if v.seconds >= 300:
        return (m.push5 or 0) * side >= 0.05 and (m.push1 or 0) * side >= 0.1
    return (m.push1 or 0) * side >= 0.15 and (m.now15 or 0) * side >= 0


def levels(m: Moment, side: int) -> list[float]:
    """Distances to the turning points of the 1- and 4-hour charts and the other prices that matter, nearest first."""
    out = [p for p, t in m.marks if "large orders" not in t and "last hour" not in t]
    for k in ("1h", "4h"):
        c = m.tf[k].c[:-1]
        hi, lo = ideas._pivots([x.high for x in c], [x.low for x in c])
        out += [c[i].high for i in hi] if side > 0 else [c[i].low for i in lo]
    return sorted({round(side * (p - m.price), 6) for p in out if side * (p - m.price) > 0})


@dataclass(slots=True)
class Steps:
    setup: Setup | None = None
    last: dict[str, float] = field(default_factory=dict)
    used: dict[float, float] = field(default_factory=dict)      # price areas that were traded, and when
    passed: float = 0.0                                          # the latest area that had only a chart pattern
    count: dict[str, int] = field(default_factory=dict)
    now: str = ""

    def _n(self, k: str) -> None:
        self.count[k] = self.count.get(k, 0) + 1

    def _free(self, k: str, now: float) -> bool:
        return now - self.last.get(k, -1e12) >= REST[k]

    def _signal(self, m: Moment, k: str, side: int, edge: float, least: float, goals: list[float], hold: float, why: str, key: float) -> Signal | None:
        """The stop goes behind the setup, never nearer than three times the costs. Goals are distances, the nearest first."""
        risk = max(side * (m.price - edge) + 0.15 * m.atr, least, 3 * m.cost)
        need = max((2.0 if k == "swing" else 1.3) * risk, 5 * m.cost)
        goals = [g for g in goals if g >= need][:4] or ([need * 1.5] if k == "swing" else [])
        if not goals:
            self._n(f"{k}: no target worth its costs")
            self.last[k] = m.now - REST[k] + 300                       # asked again in five minutes
            return None
        self.last[k] = m.now
        self.used[key] = m.now
        return Signal(k, side, m.price - side * risk, m.price + side * goals[0], hold, 0.0, why, key, share=SHARE[k], goals=tuple(goals))

    def look(self, m: Moment) -> list[Signal]:
        t = trend(m)
        if t is None:
            self.now = "not enough candles yet"
            return []
        q, five, one, out = m.tf["15m"], m.tf["5m"], m.tf["1m"], []
        where = {1: "trend up", -1: "trend down", 0: "sideways"}[t.side]
        s = self.setup
        if s and (m.now - s.since > SOON or s.side * (m.price - s.edge) <= 0 or t.side == -s.side):
            self.setup = s = None                                   # too old, proven wrong, or the trend has turned
        if s is None:
            s = self.setup = self._arm(m, q, t)
        self.now = f"{where} ({t.why}); " + (f"15m setup {'up' if s.side > 0 else 'down'}, waiting for the {'1m' if s.moved else '5m'} entry" if s else "no 15m setup")
        room = [t.high - 0.1 * (t.high - t.low) - m.price, m.price - t.low - 0.1 * (t.high - t.low)]
        if s:
            goals = levels(m, s.side)
            if t.side == 0:                                          # in a range the other end is as far as it goes
                far = room[0 if s.side > 0 else 1]
                goals = [g for g in goals if g < far] + ([far] if far > 0 else [])
            if self._free("swing", m.now) and confirmed(m, five, s.side):
                self._n("confirmed on 5m")
                x = self._signal(m, "swing", s.side, s.edge, 1.2 * m.atr, goals, OLD if t.side else 8 * 3600.0, f"{t.why}; {', '.join(s.why)}; 5m entry", s.key)
                self.setup = None
                out += [x] if x else []
            elif m.now - s.since >= GO:
                if not s.moved:
                    s.moved = True
                    self._n("stepped down to 1m")
                f = find(m, five, s.side, "5m")
                if f and self._free("scalp", m.now) and confirmed(m, one, s.side):
                    self._n("confirmed on 1m")
                    x = self._signal(m, "scalp", s.side, f[0], 0.8 * m.atr, goals, 5400.0, f"{t.why}; 15m: {s.why[0]}; {', '.join(f[1])}; 1m entry", s.key + 0.3)
                    out += [x] if x else []
        if t.side and q.trend == t.side and q.fast and self._free("pullback", m.now):
            out += self._back(m, q, five, one, -t.side, t)
        return out

    def _arm(self, m: Moment, q: View, t: Trend) -> Setup | None:
        wide = t.high - t.low
        for side in (t.side,) if t.side else (1, -1):
            if m.pace and m.pace.runs(-side):
                continue                                             # never against a run
            if not t.side and (wide <= 0 or (m.price - t.low if side > 0 else t.high - m.price) > 0.25 * wide):
                continue                                             # sideways: only from the edge
            f = find(m, q, side, "15m")
            if f is None or (not t.side and len(f[1]) < 2):
                continue
            key = float(round(side * f[0] / max(q.atr, 1e-9), 0))
            if m.now - self.used.get(key, -1e12) < DAY:
                continue
            if not any(because(x) for x in f[1]):
                if key != self.passed:
                    self.passed = key
                    self._n("chart pattern only")
                continue
            self._n("15m setups")
            return Setup(side, f[0], f[1], m.now, key)
        return None

    def _back(self, m: Moment, q: View, five: View, one: View, side: int, t: Trend) -> list[Signal]:
        """The 15 minutes have run ahead of their average and the 5 minutes turn: a small trade back to it."""
        far = side * (q.fast - m.price)
        if far < 1.0 * q.atr or (m.pace and m.pace.state == "fast" and m.pace.runs(-side)):
            return []
        tip = _sweep(five.c, side, m.price, five.atr)
        if tip is None or not confirmed(m, one, side):
            return []
        self._n("pullbacks")
        x = self._signal(m, "pullback", side, tip, 0.8 * m.atr, [far], 5400.0, f"{t.why}; 15m ran {far / q.atr:.1f} ranges ahead of its average, 5m sweep of the last {'low' if side > 0 else 'high'}; 1m entry", round(m.now / 60) + 0.7)
        return [x] if x else []

    def dump(self) -> dict:
        return dict(last=self.last, used=sorted(self.used.items()), count=self.count, passed=self.passed, setup=None if self.setup is None else [getattr(self.setup, k) for k in Setup.__slots__])

    @classmethod
    def load(cls, d: dict) -> "Steps":
        return cls(Setup(*d["setup"]) if d.get("setup") else None, d["last"], {k: t for k, t in d["used"]}, d.get("passed", 0.0), d["count"])
