"""Prices, live candles and order flow. Everything here is true at this second, including the candle still forming."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")

VENUES = {"delta": "Delta India", "binance": "Binance", "bybit": "Bybit", "okx": "OKX", "deribit": "Deribit", "coinbase": "Coinbase", "kraken": "Kraken"}
FUTURES = ("delta", "bybit", "okx", "deribit")      # these trade the perpetual future; the others trade real Bitcoin


@dataclass(frozen=True, slots=True)
class Asset:
    """One market. Bitcoin is traded through its options. Gold and silver through Delta's perpetual futures."""

    key: str
    name: str
    perp: str
    lot: float                                    # Bitcoin, or ounces, in one contract
    tick: float
    venues: tuple[tuple[str, str], ...]
    futures: tuple[str, ...]
    options: bool = False
    rate: float = 0.0003                          # fee each way, share of the value of the contract
    rough_cost: float = 0.0009                    # there and back, share of the price, until a real trade has been priced
    digits: int = 0


BTC = Asset("BTC", "Bitcoin", "BTCUSD", 0.001, 0.5, tuple(VENUES.items()), FUTURES, options=True)
GOLD = Asset("GOLD", "Gold", "XAUTUSD", 0.001, 0.01, (("delta", "Delta India, XAUT"), ("paxg", "Delta India, PAXG"), ("binance", "Binance"), ("bybit", "Bybit"), ("okx", "OKX"),
             ("deribit", "Deribit"), ("coinbase", "Coinbase"), ("kraken", "Kraken")), ("delta", "paxg", "bybit", "okx", "deribit"), rate=0.0001, rough_cost=0.00025, digits=1)
SILVER = Asset("SILVER", "Silver", "SILVERUSD", 0.1, 0.01, (("delta", "Delta India, silver"), ("slvon", "Delta India, SLVON"), ("bybit", "Bybit"), ("okx", "OKX"), ("deribit", "Deribit")),
               ("delta", "slvon", "bybit", "okx", "deribit"), rate=0.0001, rough_cost=0.0007, digits=2)
ASSETS = {a.key: a for a in (BTC, GOLD, SILVER)}


def with_binance_futures(a: Asset) -> Asset:
    """The largest Bitcoin market. Binance does not serve its futures to every country (not to the USA, where GitHub's computers stand), so this must be switched on."""
    return replace(a, venues=(*a.venues, ("binancef", "Binance Futures")), futures=(*a.futures, "binancef")) if a.key == "BTC" else a


HOLIDAYS = {(1, 1), (12, 25)}                       # days on which New York does not trade metals


def metals_open(ts: float) -> bool:
    """Gold and silver have their main market in New York: Sunday 18:00 to Friday 17:00 there, with an hour off each day. In winter Monday 4:30 to Saturday 3:30 in India.
    Delta's contracts trade on at the weekend, but nobody large stands behind the price then."""
    t = datetime.fromtimestamp(ts, NEW_YORK)
    d = t.date() + timedelta(days=t.hour >= 18)      # the trading day begins in the evening
    return t.hour != 17 and d.weekday() < 5 and (d.month, d.day) not in HOLIDAYS
STEP = 5                                             # seconds per flow bucket


@dataclass(frozen=True, slots=True)
class Trade:
    venue: str
    ts: float
    price: float
    btc: float
    side: int          # +1 the buyer was in a hurry, -1 the seller was


@dataclass(frozen=True, slots=True)
class OptionTrade:
    symbol: str
    ts: float
    price: float
    size: float        # contracts
    side: int          # -1 the seller was in a hurry, so the best waiting buyer was hit


@dataclass(frozen=True, slots=True)
class Quote:
    symbol: str
    ts: float
    bid: float
    bid_size: float    # contracts
    ask: float
    ask_size: float


@dataclass(frozen=True, slots=True)
class Depth:
    """Waiting orders of one exchange: all of them (fresh), or only the prices that changed. Size 0 takes a price away."""

    venue: str
    ts: float
    fresh: bool
    bids: tuple[tuple[float, float], ...]      # price, and Bitcoin or ounces waiting there
    asks: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class Mark:
    symbol: str
    ts: float
    spot: float
    iv: float | None = None
    oi: float | None = None


@dataclass(slots=True)
class Candle:
    start: int
    open: float
    high: float
    low: float
    close: float


class Frame:
    """One timeframe. `run` is the candle still forming; it changes with every price."""

    def __init__(self, seconds: int, keep: int = 300):
        self.sec = seconds
        self.done: deque[Candle] = deque(maxlen=keep)
        self.run: Candle | None = None
        self.fast = self.slow = None        # averages of closed candles, 20 and 50
        self.atr = 0.0
        self.count = 0

    def feed(self, ts: float, o: float, h: float, l: float, c: float) -> Candle | None:
        """Adds a price or a finished smaller candle. Returns the candle that has just closed, if any."""
        k = int(ts // self.sec * self.sec)
        r, closed = self.run, None
        if r is not None and k < r.start:
            return None                      # late data never rewrites a finished candle
        if r is None or k > r.start:
            if r is not None:
                self._close(r)
                closed = r
            self.run = Candle(k, o, h, l, c)
        else:
            r.high, r.low, r.close = max(r.high, h), min(r.low, l), c
        return closed

    def _tr(self, r: Candle) -> float:
        p = self.done[-1].close if self.done else r.open
        return max(r.high, p) - min(r.low, p)

    def _close(self, r: Candle) -> None:
        self.count += 1
        self.atr += (self._tr(r) - self.atr) / min(self.count, 14)
        self.fast = r.close if self.fast is None else self.fast + (r.close - self.fast) * 2 / 21
        self.slow = r.close if self.slow is None else self.slow + (r.close - self.slow) * 2 / 51
        self.done.append(r)

    def range(self, live: bool) -> float:
        """Average range. Live, it already grows when the candle being formed is unusually long."""
        if not live or self.run is None or self.count < 2:
            return self.atr
        return max(self.atr, self.atr + (self._tr(self.run) - self.atr) / 14)

    def trend(self, live: bool) -> int:
        if self.count < 50 or self.fast is None:
            return 0
        f, s = self.fast, self.slow
        c = self.done[-1].close
        if live and self.run is not None:
            c = self.run.close
            f, s = f + (c - f) * 2 / 21, s + (c - s) * 2 / 51
        return 1 if c > f > s else -1 if c < f < s else 0


@dataclass(slots=True)
class Bucket:
    start: int
    bought: float = 0.0     # dollars
    sold: float = 0.0
    high: float = float("-inf")
    low: float = float("inf")


class Flow:
    """Dollars bought and sold on one exchange, in 5-second steps."""

    KEEP = 7200

    def __init__(self) -> None:
        self.b: deque[Bucket] = deque()
        self._all = 0.0                    # dollars traded in the buckets kept
        self.first: float | None = None
        self.last = 0.0
        self.trades = 0
        self.bought = self.sold = 0.0

    def add(self, t: Trade) -> None:
        k = int(t.ts // STEP * STEP)
        if self.first is None:
            self.first = t.ts
        if not self.b or k > self.b[-1].start:
            self.b.append(Bucket(k))
            while self.b[0].start < k - self.KEEP:
                old = self.b.popleft()
                self._all -= old.bought + old.sold
        b, v = self.b[-1], t.price * t.btc
        self._all += v
        if t.side > 0:
            b.bought += v
            self.bought += v
        else:
            b.sold += v
            self.sold += v
        b.high, b.low = max(b.high, t.price), min(b.low, t.price)
        self.trades += 1
        self.last = t.ts

    def window(self, now: float, seconds: float) -> list[Bucket]:
        out = []
        for b in reversed(self.b):
            if b.start + STEP <= now - seconds:
                break
            out.append(b)
        return out

    def net(self, now: float, seconds: float) -> float:
        return sum(b.bought - b.sold for b in self.window(now, seconds))

    def total(self, now: float, seconds: float) -> float:
        return sum(b.bought + b.sold for b in self.window(now, seconds))

    def usual(self, now: float, seconds: float) -> float | None:
        """What normally trades in this many seconds, from the last two hours. Needs 15 minutes first."""
        if self.first is None or now - self.first < 900 or self._all <= 0:
            return None
        return self._all * seconds / min(now - self.first, self.KEEP)

    def dump(self) -> dict:
        return dict(first=self.first, last=self.last, trades=self.trades, bought=round(self.bought), sold=round(self.sold),
                    b=[[b.start, round(b.bought), round(b.sold), b.high, b.low] for b in self.b])

    def load(self, d: dict, resume: float) -> None:
        """Totals always come back. The recent orders only if the break was short enough for them to still say what is usual."""
        self.trades, self.bought, self.sold = d["trades"], d["bought"], d["sold"]
        if d.get("b") and resume - d["last"] < 600:
            self.first, self.last = d["first"], d["last"]
            self.b = deque(Bucket(*b) for b in d["b"])
            self._all = float(sum(b.bought + b.sold for b in self.b))


@dataclass(frozen=True, slots=True)
class Zone:
    """Where a burst of large one-sided orders traded."""

    side: int
    low: float
    high: float
    made: float
    times: float


@dataclass(slots=True)
class Board:
    """All exchanges together."""

    flows: dict[str, Flow] = field(default_factory=lambda: {v: Flow() for v in VENUES})
    futures: tuple[str, ...] = FUTURES
    one_scale: bool = True             # all exchanges quote nearly the same price

    @classmethod
    def of(cls, a: Asset) -> "Board":
        return cls({k: Flow() for k, _ in a.venues}, a.futures, a.options)

    def add(self, t: Trade) -> None:
        self.flows[t.venue].add(t)

    def ready(self, now: float) -> list[str]:
        return [v for v, f in self.flows.items() if f.usual(now, 60) and now - f.last < 60]

    def push(self, now: float, seconds: float = 300, only: tuple[str, ...] | None = None) -> float | None:
        """Net dollars bought, as a share of what usually trades. +0.3 means net buying worth 30% of a normal period."""
        v = [k for k in self.ready(now) if only is None or k in only]
        usual = sum(self.flows[k].usual(now, seconds) for k in v)
        return max(-3.0, min(3.0, sum(self.flows[k].net(now, seconds) for k in v) / usual)) if usual else None

    def busy(self, now: float, seconds: float = 300) -> float | None:
        v = self.ready(now)
        usual = sum(self.flows[k].usual(now, seconds) for k in v)
        return sum(self.flows[k].total(now, seconds) for k in v) / usual if usual else None

    def agree(self, now: float, seconds: float = 300) -> tuple[int, int, int]:
        """How many exchanges are net buying, net selling, and how many there are."""
        v = self.ready(now)
        p = [self.flows[k].net(now, seconds) / self.flows[k].usual(now, seconds) for k in v]
        return sum(x > 0.03 for x in p), sum(x < -0.03 for x in p), len(v)

    def burst(self, now: float, seconds: float = 60, times: float = 2.5, lean: float = 0.25) -> Zone | None:
        """An unusual, one-sided burst in the last minute, on all exchanges together."""
        v = self.ready(now)
        usual = sum(self.flows[k].usual(now, seconds) for k in v)
        bs = [b for k in v for b in self.flows[k].window(now, seconds)]
        total, net = sum(b.bought + b.sold for b in bs), sum(b.bought - b.sold for b in bs)
        if not usual or total < times * usual or abs(net) < lean * total:
            return None
        d = self.flows["delta"].window(now, seconds) or (bs if self.one_scale else [])      # the zone is drawn on the prices we trade against
        if not d:
            return None
        return Zone(1 if net > 0 else -1, min(b.low for b in d), max(b.high for b in d), now, total / usual)
