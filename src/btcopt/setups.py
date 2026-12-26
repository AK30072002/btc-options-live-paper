"""The four setups. Each is one question about this moment, so the same code answers it twice:

live     every second, on the candle still forming. These are the trades that count.
closed   only when a 5-minute candle has finished. Followed for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .market import Candle, Zone
from .odds import NAMES
from .options import push_from

SETUPS = {"day_trend": "Day trend", "order_flow": "Order flow", "block": "Large orders", "sweep": "Failed breakout"}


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
    multipliers: dict[str, float] = field(default_factory=dict)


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


RULES = {"day_trend": day_trend, "order_flow": order_flow, "block": block, "sweep": sweep}
REST = {"day_trend": 4 * 3600.0, "order_flow": 600.0, "block": 300.0, "sweep": 300.0}      # seconds before the same setup may fire again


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
