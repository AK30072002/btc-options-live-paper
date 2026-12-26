"""Bitcoin options: prices, and what a trade is worth on average before it is taken. Same method as the NIFTY system."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from math import ceil, erf, floor, log, pi, sqrt

import numpy as np

YEAR = 365 * 86400.0
LOT = 0.001               # Bitcoin per contract
BINS = 12
# The forecast can be wrong: slower, as expected, or faster (size of moves, chance).
SPREAD = ((0.690, 0.25), (0.936, 0.5), (1.331, 0.25))


@dataclass(slots=True)
class Contract:
    symbol: str
    call: bool
    strike: float
    expiry: float
    bid: float = 0.0
    bid_size: float = 0.0
    ask: float = 0.0
    ask_size: float = 0.0
    ts: float = 0.0       # time of the last quote
    iv: float | None = None
    oi: float = 0.0
    tick: float = 0.1     # smallest price step
    lot: float = LOT
    linear: bool = False  # a future: gains one dollar for each dollar of the market
    flip: float = 0.0     # a short future is kept as buying (flip minus price), so that one set of rules serves both sides

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


def parse_symbol(s: str) -> Contract | None:
    """C-BTC-90000-271226 is a call at 90,000 that expires on 27 December 2026 at 5:30 PM India time."""
    p = s.split("-")
    if len(p) != 4 or p[0] not in "CP" or p[1] != "BTC":
        return None
    d = datetime.strptime(p[3], "%d%m%y").replace(hour=12, tzinfo=timezone.utc)
    return Contract(s, p[0] == "C", float(p[2]), d.timestamp())


def both_sides(symbol: str, lot: float, tick: float, flip: float) -> tuple[Contract, Contract]:
    """A perpetual future as two things that can be bought: the long and the short."""
    return (Contract(f"{symbol} long", True, 0.0, 1e12, tick=tick, lot=lot, linear=True), Contract(f"{symbol} short", False, 0.0, 1e12, tick=tick, lot=lot, linear=True, flip=flip))


def _n(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def price(s: float, k: float, t: float, vol: float, call: bool) -> float:
    if t <= 0 or vol <= 0:
        return max(0.0, s - k if call else k - s)
    q = vol * sqrt(t)
    d1 = log(s / k) / q + q / 2
    return s * _n(d1) - k * _n(d1 - q) if call else k * _n(q - d1) - s * _n(-d1)


def delta(s: float, k: float, t: float, vol: float, call: bool) -> float:
    q = vol * sqrt(max(t, 1e-9))
    d = _n(log(s / k) / q + q / 2)
    return d if call else d - 1


def implied(p: float, s: float, k: float, t: float, call: bool) -> float | None:
    if t <= 0 or p <= max(0.0, s - k if call else k - s) + 1e-9:
        return None
    lo, hi = 0.01, 8.0
    if price(s, k, t, hi, call) < p:
        return None
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if price(s, k, t, m, call) < p else (lo, m)
    return (lo + hi) / 2


def _cdf(x: np.ndarray) -> np.ndarray:
    k = 1 / (1 + 0.2316419 * np.abs(x))
    tail = np.exp(-x * x / 2) / sqrt(2 * pi) * k * (0.319381530 + k * (-0.356563782 + k * (1.781477937 + k * (-1.821255978 + k * 1.330274429))))
    return np.where(x >= 0, 1 - tail, tail)


def prices(s: np.ndarray, k: float, t: np.ndarray, vol: float, call: bool) -> np.ndarray:
    q = vol * np.sqrt(np.maximum(t, 1e-12))
    d1 = np.log(s / k) / q + q / 2
    w = 1 if call else -1
    return w * (s * _cdf(w * d1) - k * _cdf(w * (d1 - q)))


def fee(spot, premium, rate: float, cap: float, gst: float, lot: float = LOT):
    """Dollars for one contract, one way."""
    return np.minimum(rate * spot, cap * premium) * lot * (1 + gst)


@dataclass(frozen=True, slots=True)
class Endings:
    move: np.ndarray      # dollars in our favour
    time: np.ndarray
    chance: np.ndarray
    kind: np.ndarray      # 0 stop, 1 target, 2 time

    def share(self, kind: int) -> float:
        return float(self.chance[self.kind == kind].sum())


@lru_cache(maxsize=4096)
def _grid(size: float, target: float, push: float, lasts: float):
    """Chance of ending at the stop and target in each time bin, and where the rest finish. Measured in stop distances."""
    var = size * size
    down = max(6, ceil(7 / size))
    dx = 1 / down
    up = max(1, round(min(target, 7 * size + abs(push) * var) / dx))
    n = ceil(max(BINS, 3 * var / dx ** 2) / BINS) * BINS
    q = var / n / dx ** 2
    drift = max(-0.9 * q, min(0.9 * q, push * var / n / dx))
    p = np.zeros(down + up + 1)
    p[down] = 1.0
    at_stop, at_target = np.zeros(BINS), np.zeros(BINS)
    for k in range(n):
        i = k * BINS // n
        d = drift if k < lasts * n else 0.0
        a, b = (q + d) / 2, (q - d) / 2
        inner = p[1:-1]
        new = p.copy()
        new[1:-1] = inner * (1 - a - b)
        new[2:] += a * inner
        new[:-2] += b * inner
        at_stop[i] += new[0]
        at_target[i] += new[-1]
        new[0] = new[-1] = 0.0
        p = new
    return at_stop, at_target, (np.arange(down + up + 1) - down) * dx, p


def _r(x: float) -> float:
    return float(f"{x:.3g}")


def endings(now: float, until: float, stop: float, target: float, sd: float, push: float = 0.0, lasts: float = 1e9) -> Endings:
    """stop, target and sd in dollars. push is k from the odds: the chance of +d before -d is 1 / (1 + exp(-k d))."""
    on = min(1.0, lasts / max(until - now, 1.0))
    when = now + (np.arange(BINS) + 0.5) / BINS * (until - now)
    m, t, c, kind = [], [], [], []
    for size, w in SPREAD:
        s, g, x, rest = _grid(_r(max(0.02, min(size * sd / stop, 40.0))), _r(target / stop), _r(push * stop / 2), round(on, 2))
        keep = rest > 1e-9
        m += [np.full(BINS, -stop), np.full(BINS, target), x[keep] * stop]
        t += [when, when, np.full(keep.sum(), until)]
        c += [w * s, w * g, w * rest[keep]]
        kind += [np.zeros(BINS, int), np.ones(BINS, int), np.full(keep.sum(), 2)]
    c = np.concatenate(c)
    return Endings(np.concatenate(m), np.concatenate(t), c / c.sum(), np.concatenate(kind))


def push_from(p_up: float, barrier: float) -> float:
    p = min(max(p_up, 1e-6), 1 - 1e-6)
    return log(p / (1 - p)) / barrier


DEAR = "the costs are too large for this target"


def wait_price(c: Contract) -> float:
    """Where a waiting buy order goes: the middle of the gap, and at least one step above the best bid, so that a seller meets it first."""
    if c.ask - c.bid < 1.5 * c.tick:
        return c.ask                      # no room in between
    return round(max(floor(c.mid / c.tick + 1e-6) * c.tick, c.bid + c.tick), 6)


@dataclass(frozen=True, slots=True)
class Value:
    contract: Contract
    average: float        # dollars per contract after all costs
    win: float
    loss: float           # dollars per contract if the stop is hit straight away
    cost: float           # dollars per contract for the gap and fees, there and back
    iv: float
    delta: float


def worth(c: Contract, spot: float, side: int, e: Endings, now: float, fees: tuple[float, float, float], buy: float | None = None) -> Value | None:
    left, lot = c.expiry - now, c.lot
    half, buy = (c.ask - c.bid) / 2, buy or c.ask
    s = spot + side * e.move
    if c.linear:
        out = c.mid + e.move - half
        pay = (out - buy) * lot - fee(spot, buy, *fees, lot) - fee(s, out, *fees, lot)
        worst = float(e.move[e.kind == 0][0])
        round_trip = float((buy - c.mid + half) * lot + 2 * fee(spot, buy, *fees, lot))
        return Value(c, float(np.dot(e.chance, pay)), float(e.chance[pay > 0].sum()), float(round_trip - worst * lot), round_trip, 0.0, 1.0)
    iv = implied(c.mid, spot, c.strike, left / YEAR, c.call)
    if iv is None:
        return None
    out = np.maximum(0.0, prices(s, c.strike, (c.expiry - e.time) / YEAR, iv, c.call) - half)
    buy_fee = fee(spot, buy, *fees)
    pay = (out - buy) * LOT - buy_fee - fee(s, out, *fees)
    stop = float(e.move[e.kind == 0][0])
    k = e.kind == 0
    soon = float(np.dot(e.chance[k], e.time[k]) / e.chance[k].sum()) - now if e.chance[k].sum() > 0 else 0.0       # the option loses time value until the stop is hit
    at = max(0.0, price(spot + side * stop, c.strike, (left - soon) / YEAR, iv, c.call) - half)
    loss = (buy - at) * LOT + buy_fee + fee(spot, at, *fees)
    return Value(c, float(np.dot(e.chance, pay)), float(e.chance[pay > 0].sum()), float(loss), float((buy - c.mid + half) * LOT + buy_fee + fee(spot, c.bid, *fees)), iv,
                 delta(spot, c.strike, left / YEAR, iv, c.call))


def usable(c: Contract, now: float, max_spread: float, min_left: float) -> bool:
    return 0 < c.bid < c.ask and now - c.ts < 30 and c.expiry - now > min_left and c.ask - c.bid <= max_spread * c.mid


def parity(chain: list[Contract], now: float) -> tuple[dict[str, float], dict]:
    """Call minus put plus strike must be the same number for every strike of one expiry. Where a pair breaks ranks by more than its own bid-ask gaps,
    one of its two quotes is old or wrong. Gives the contracts that look too dear, by how much, and what was seen."""
    pairs: dict[float, dict[float, dict[bool, Contract]]] = {}
    for c in chain:
        if not c.linear and 0 < c.bid < c.ask and now - c.ts < 30 and c.expiry - now > 3600:
            pairs.setdefault(c.expiry, {}).setdefault(c.strike, {})[c.call] = c
    dear, rows, worst, future = {}, 0, 0.0, None
    for _, ks in sorted(pairs.items()):
        got = [(k, x[True], x[False]) for k, x in ks.items() if len(x) == 2]
        if len(got) < 5:
            continue
        f = float(np.median([a.mid - b.mid + k for k, a, b in got]))
        future = future or f
        for k, a, b in got:
            rows += 1
            off = a.mid - b.mid + k - f
            if abs(off) > (a.ask - a.bid + b.ask - b.bid) / 2 + 2 * a.tick:
                dear[a.symbol if off > 0 else b.symbol] = abs(off)
                worst = max(worst, abs(off))
    return dear, dict(rows=rows, odd=len(dear), worst=worst, future=future)


def best_contract(chain: list[Contract], spot: float, side: int, e: Endings, now: float, risk: float, capital: float, fees: tuple[float, float, float],
                  max_spread: float, min_left: float, most_cost: float = float("inf"), wait: bool = False, leverage: float = 1.0, avoid: dict[str, float] | None = None) -> tuple[Value, int] | str | None:
    """The strike and expiry with the best average for the money at risk, and how many contracts. Money in dollars.
    most_cost is in Bitcoin points. DEAR means that there are usable options, but all of them cost more than that."""
    best, dear = None, False
    for c in chain:
        if c.call is not (side > 0) or (not c.linear and abs(c.strike / spot - 1) > 0.03) or not usable(c, now, max_spread, min_left) or c.symbol in (avoid or {}):
            continue
        buy = wait_price(c) if wait else c.ask
        v = worth(c, spot, side, e, now, fees, buy)
        if v is None or v.loss <= 0 or (not c.linear and not 0.15 <= abs(v.delta) <= 0.85):
            continue
        if v.cost / c.lot / abs(v.delta) > most_cost:
            dear = True
            continue
        lots = int(min(risk / v.loss, 0.9 * leverage * capital / (spot * c.lot) if c.linear else 0.9 * capital / (buy * LOT), c.ask_size))
        if lots < 1:
            continue
        score = v.average / v.loss          # per dollar at risk, so that small and large contracts compare fairly
        if best is None or score > best[2]:
            best = (v, lots, score)
    return best[:2] if best else DEAR if dear else None
