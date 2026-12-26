"""The setups. Each is one question about this moment, so the same code answers it twice:

live     every second, on the candle still forming. These are the trades that count.
closed   only when a 5-minute candle has finished. Followed for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .market import Candle, Zone
from .odds import NAMES
from .options import push_from
from .walls import Seen

SETUPS = {"locks": "Four locks", "wall": "Wall test", "day_trend": "Day trend", "order_flow": "Order flow", "block": "Large orders", "sweep": "Failed breakout"}


@dataclass(slots=True)
class Moment:
    """Everything the setups may look at. In closed mode all of it comes from finished candles."""

    now: float
    price: float
    atr: float                       # average 5-minute range
    trends: tuple[int, int, int]     # 5m, 15m, 1h
    vwap: float | None
    moved: float                     # since midnight UTC, in units of what a random day would have moved by now
    bar: Candle                      # the 5-minute candle: forming (live) or just finished (closed)
    swing_low: float                 # of the hour before this candle
    swing_high: float
    push1: float | None              # net orders over 1 and 5 minutes on all exchanges
    push5: float | None
    evidence: dict[str, int] = field(default_factory=dict)
    p_up: float = 0.5
    zones: list[Zone] = field(default_factory=list)
    levels: tuple[float, float, float] | None = None      # yesterday's value area low, point of control, value area high
    lately: tuple[float, float] = (0.0, 0.0)              # lowest and highest price of the last 90 minutes
    pocket: tuple[int, float, float] | None = None        # side, far edge of the gap, swing to aim at
    tired: int = 0                                        # +1 a fall looks used up, -1 a rise
    absorbed: tuple[float, float] | None = None           # net orders of 15 minutes, and how far price refused to follow
    interest: float | None = None                         # rise of open interest against its usual change
    walls: list[Seen] = field(default_factory=list)       # large orders waiting in the book now
    marks: list[tuple[float, str]] = field(default_factory=list)      # prices that matter, and what they are
    now15: float | None = None                            # net orders of the last 15 seconds
    cost: float = 0.0                                     # there and back, in price


@dataclass(frozen=True, slots=True)
class Signal:
    setup: str
    side: int
    stop: float
    target: float
    hold: float                      # seconds
    push: float                      # steady push per dollar expected in our favour
    why: str
    key: float = 0.0                 # marks one zone, so that it is used once
    locks: int = 0


def _risk(m: Moment, side: int, level: float, most: float) -> float | None:
    """Distance to a stop just behind a level, if that is a sensible distance."""
    d = side * (m.price - level) + 0.1 * m.atr
    return d if 0.8 * m.atr <= d <= most * m.atr else None


def day_trend(m: Moment) -> Signal | None:
    if m.vwap is None or abs(m.price - m.vwap) < 0.15 * m.atr:
        return None
    side = 1 if m.price > m.vwap else -1
    if m.trends.count(side) < 2 or -side in m.trends or abs(m.moved) < 1.0:
        return None
    return Signal("day_trend", side, m.price - side * 2 * m.atr, m.price + side * 6 * m.atr, 4 * 3600, push_from(0.515, m.atr),
                  f"price {'above' if side > 0 else 'below'} VWAP, trends agree, {abs(m.moved):.1f} times a normal day's move so far")


def order_flow(m: Moment) -> Signal | None:
    e = m.evidence
    side = e.get("exchanges", 0)
    if not side or side * sum(e.values()) < 4 or -side in (e.get("futures"), e.get("vwap")):
        return None
    p = m.p_up if side > 0 else 1 - m.p_up
    if p < 0.5:
        return None
    risk = _risk(m, side, m.swing_low if side > 0 else m.swing_high, 2.0) or 1.2 * m.atr
    return Signal("order_flow", side, m.price - side * risk, m.price + side * 2 * risk, 2 * 3600, push_from(p, m.atr),
                  f"odds {p:.0%}: " + ", ".join(NAMES[k].lower() for k, v in e.items() if v == side))


def block(m: Moment) -> Signal | None:
    for z in reversed(m.zones):
        edge = z.high if z.side > 0 else z.low
        out = z.side * (m.price - edge)
        if m.now - z.made > 3600 or not 0.05 * m.atr <= out <= 0.8 * m.atr:
            continue
        if (m.push1 or 0) * z.side < 0.1 or m.vwap is None or z.side * (m.price - m.vwap) < 0:
            continue
        risk = _risk(m, z.side, z.low if z.side > 0 else z.high, 3.0) or 1.2 * m.atr
        return Signal("block", z.side, m.price - z.side * risk, m.price + z.side * 2 * risk, 2 * 3600, 0.0,
                      f"left the zone {z.low:,.0f} to {z.high:,.0f}, where {z.times:.1f} times the usual orders traded", z.made)
    return None


def sweep(m: Moment) -> Signal | None:
    """Price ran past the last hour's high or low, came back inside, and orders turned with it."""
    b = m.bar
    for side, level, tip in ((1, m.swing_low, b.low), (-1, m.swing_high, b.high)):
        past, back = side * (level - tip), side * (m.price - level)
        if past < 0.1 * m.atr or back < 0.1 * m.atr or (m.push1 or 0) * side < 0.1:
            continue
        risk = _risk(m, side, tip, 3.0) or 0.8 * m.atr
        return Signal("sweep", side, m.price - side * risk, m.price + side * 2 * risk, 2 * 3600, 0.0,
                      f"ran {past:,.0f} past {level:,.0f} and came back", b.start)
    return None


def _places(m: Moment) -> list[tuple[int, str, float, float | None, float]]:
    """Where a trade may begin: side, what it is, the level the stop goes behind, a target if the place gives one, and a name for the place."""
    out, a = [], m.atr
    if m.levels:
        val, poc, vah = m.levels
        lo, hi = m.lately
        if lo < val - 0.1 * a and val + 0.05 * a <= m.price <= val + 1.5 * a:
            out.append((1, f"back above yesterday's value area low {val:,.2f}", max(lo, m.price - 4 * a), None, round(val, 2)))
        if hi > vah + 0.1 * a and vah - 1.5 * a <= m.price <= vah - 0.05 * a:
            out.append((-1, f"back below yesterday's value area high {vah:,.2f}", min(hi, m.price + 4 * a), None, round(vah, 2)))
    if m.pocket:
        side, edge, swing = m.pocket
        out.append((side, "in the 0.618 pocket, where a fair value gap lies", edge, swing, round(swing, 2)))
    for rule, what in ((sweep, "failed breakout"), (block, "large orders")):
        s = rule(m)
        if s:
            out.append((s.side, f"{what}: {s.why}", s.stop, None, s.key or round(m.price / max(a, 1e-9))))
    return out


def locks(m: Moment) -> Signal | None:
    """The new idea: four locks. A trade needs a good place, orders on its side, and at least one of: the other side is trapped, or time is
    on its side. Readings that move together share one lock, so the same news is never counted twice."""
    a, e = m.atr, m.evidence
    best = None
    for side, what, edge, swing, name in _places(m):
        orders = (m.push1 or 0) * side >= 0.15 and (m.p_up - 0.5) * side >= 0 and e.get("breadth", 0) != -side and e.get("futures", 0) != -side
        if not orders:
            continue
        trapped = bool(m.absorbed) and m.absorbed[0] * side <= -1.5 and (m.absorbed[1] * side >= 1.0 or (m.interest or 0) >= 1.0)
        timing = m.tired == side or e.get("frames", 0) == side
        n = 2 + trapped + timing
        if n < 3 or (best and best.locks >= n):
            continue
        stop = max(1.2 * a, min(4 * a, side * (m.price - edge) + 0.15 * a))
        goals = [x for x in ((swing,) if swing else (m.levels[1], m.levels[2] if side > 0 else m.levels[0]) if m.levels else ()) if side * (x - m.price) >= 1.5 * stop]
        target = min(side * (x - m.price) for x in goals) if goals else 2 * stop
        why = [what, f"orders {m.push1:+.2f}"] + (["the other side is trapped"] if trapped else []) + (["the last move is tired" if m.tired == side else "trend agrees"] if timing else [])
        best = Signal("locks", side, m.price - side * stop, m.price + side * min(target, 4 * stop), 3 * 3600, push_from(m.p_up if side > 0 else 1 - m.p_up, a), "; ".join(why), float(hash((name, int(m.now // 5400))) % 10 ** 9), n)
    return best


def wall(m: Moment) -> Signal | None:
    """Heavy orders ran into a wall at a price that matters, the wall stayed, and price did not get through. The trade goes away from the wall,
    because those who ran into it are stuck. If the wall is pulled or eaten later, the reason for the trade is gone too."""
    a, best = m.atr, None
    for s in m.walls:
        w = s.wall
        side, near, far = w.side, s.high if w.side > 0 else s.low, s.low if w.side > 0 else s.high
        off = side * (m.price - near)
        if not w.held or m.now - w.held > 600 or not 0.03 * a <= off <= 0.6 * a or (m.now15 or 0) * side < -0.1:
            continue
        at = min(((max(s.low - p, p - s.high, 0.0), name, p) for p, name in m.marks), default=None)
        if at is None or at[0] > 0.35 * a:
            continue
        risk = max(0.8 * a, side * (m.price - far) + 0.2 * a)
        if risk > 3 * a or (best and best[0] >= w.times):
            continue
        ahead = [p for p, _ in m.marks] + [x.low if x.wall.side < 0 else x.high for x in m.walls if x.wall.side == -side]
        goals = [d for p in ahead if max(1.5 * risk, 5 * m.cost) <= (d := side * (p - m.price)) <= 4 * risk]
        target = min(goals) if goals else min(4 * risk, max(2.5 * risk, 5.2 * m.cost))
        why = f"wall of ${s.dollars / 1e6:,.1f} m {'under' if side > 0 else 'over'} the price at {at[1]}, {w.times:.0f} times the usual size, held against {w.hit / w.peak:.0%} of its size"
        best = (w.times, Signal("wall", side, m.price - side * risk, m.price + side * target, 3 * 3600, 0.0, why, round(w.seen, 1) + (0.05 if w.venue == "delta" else 0.0)), w)
    return best[1] if best else None


RULES = {"locks": locks, "wall": wall, "day_trend": day_trend, "order_flow": order_flow, "block": block, "sweep": sweep}
REST = {"locks": 600.0, "wall": 300.0, "day_trend": 4 * 3600.0, "order_flow": 600.0, "block": 300.0, "sweep": 300.0}      # seconds before the same setup may fire again


class Watcher:
    """Asks the rules, and keeps one signal from being counted twice."""

    def __init__(self) -> None:
        self.last: dict[str, float] = {}
        self.used: set[tuple[str, float]] = set()

    def look(self, m: Moment) -> list[Signal]:
        out = []
        for name, rule in RULES.items():
            if m.now - self.last.get(name, -1e12) < REST[name]:
                continue
            s = rule(m)
            if s is None or (s.key and (name, s.key) in self.used):
                continue
            self.last[name] = m.now
            if s.key:
                self.used.add((name, s.key))
            out.append(s)
        return out
