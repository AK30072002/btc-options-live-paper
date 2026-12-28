"""One market, message by message. Finds the sudden changes that the reference videos talk about, at the moment they happen.

order      one single large order (video 6: 285 lots in one trade; an order that fills in pieces has one time stamp)
burst      many orders one way within three seconds, and price goes along
absorbed   the same, but price does not go along: somebody took them all (video 12)
refill     price is at a wall, much has traded into it, and it fills up again (reel "liquidity walls": refills)
eaten      a wall really traded away and price is through (same reel: shrinks, then price runs to the next zone)
vanish     a wall taken away as price came near (same reel: vanishes, likely a spoof)
flip       price comes back to a wall that was eaten (same reel: breaks, old resistance becomes the new floor)
magnet     a large wall ahead: does price go there? (same reel: walls pull price like a magnet)
walk       a large order that keeps moving after price (reel "it was an algorithm")
swing      the waiting orders near price change sides within three seconds
thin       one side of the book empties within seconds
diverge    a new high or low of the hour while fewer orders are behind it than at the last one (heatmap reel: the line below the chart)
breakout   price leaves the range of the last hour
edge       price leaves the range of the last 15 minutes

Every sign says a direction (`side`), decided by the videos and fixed on 28 December 2026 before anything was measured.
"""
from __future__ import annotations

import time
from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass

from btcopt.market import Depth, Trade
from btcopt.walls import Ladder

WARM = 600.0                                     # seconds before anything counts as unusual
LATE = {"bybit": 3.0, "delta": 12.0}             # seconds; Delta's list of trades is usually 2 to 4 seconds late, and at times 13
BPS = (2, 5, 10, 25)                             # distances from the price, in hundredths of a percent
VENUES = ("delta", "binance", "bybit", "okx", "deribit", "coinbase", "kraken", "paxg", "slvon", "binancef")
COLS = ["ts", "mid", "spread", "delta_mid", *(f"{v}_{s}{b}" for v in ("fast", "delta") for b in BPS for s in ("bid", "ask")), "bought", "sold", "orders", "largest", "cvd", "refilled_bid", "refilled_ask"]


@dataclass(slots=True)
class Wall:
    venue: str
    side: int                                    # +1 buyers waiting under the price
    low: float
    high: float
    seen: float
    peak: float
    size: float
    times: float
    lasted: bool = False
    met: float = 0.0
    hit: float = 0.0                             # traded into it since price came
    back: float = 0.0                            # filled up again since price came
    said: bool = False
    gone: float = 0.0
    lost: float = 0.0


class Usual:
    """What is large here? The size that is passed about `an_hour` times an hour, from the last two hours."""

    def __init__(self, an_hour: float, keep: float = 7200.0):
        self.an_hour, self.keep, self.q, self.v = an_hour, keep, deque(), []

    def add(self, ts: float, x: float) -> None:
        self.q.append((ts, x))
        insort(self.v, x)
        while self.q[0][0] < ts - self.keep:
            _, old = self.q.popleft()
            del self.v[bisect_left(self.v, old)]

    def large(self) -> float | None:
        span = self.q[-1][0] - self.q[0][0] if self.q else 0.0
        if span < WARM:
            return None
        return self.v[-min(len(self.v), max(1, round(self.an_hour * span / 3600)))]


class Market:
    def __init__(self, key: str, digits: int = 0):
        self.key, self.digits = key, digits
        self.fast = Ladder()                              # Bybit, 50 prices each side, every 20 milliseconds
        self.deep = {"bybit": Ladder(), "delta": Ladder()}
        self.tick = {"bybit": 0.0, "delta": 0.0}
        self.walls: dict[str, list[Wall]] = {"bybit": [], "delta": []}
        self.typical: dict[tuple[str, int], float] = {}
        self.broken: deque[tuple[float, float, int, str, bool]] = deque(maxlen=20)      # time, price, side, venue, price has been away
        self.walked: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
        self.first = self.now = 0.0
        self.mid = 0.0
        self.cvd = 0.0
        self.sec = [0.0, 0.0, 0, 0.0, 0.0, 0.0]            # bought, sold, orders, largest, refilled at the bid, at the ask
        self.flow: deque[tuple[float, float]] = deque()    # time and signed dollars of the last 60 seconds
        self.total: deque[tuple[float, float]] = deque()   # dollars in each second of the last half hour
        self.half = 0.0
        self.open: dict[str, list] = {}                    # an order that may still be filling, by exchange
        self.big = Usual(12)
        self.prices: deque[tuple[float, float]] = deque(maxlen=4200)       # one per second
        self.lean: deque[tuple[float, float]] = deque(maxlen=60)
        self.depth: deque[tuple[float, float, float]] = deque(maxlen=300)
        self.tops: dict[int, list[tuple[float, float, float]]] = {1: [], -1: []}
        self.wait: list[list] = []                         # bursts whose effect is not known yet
        self.told: dict[tuple, float] = {}
        self.signs: list[dict] = []
        self.raw: deque[tuple] = deque()                   # arrival in nanoseconds, exchange time in microseconds, what, price, size
        self.late: dict[str, deque] = {}
        self.unit: dict[str, bool] = {}                    # does this exchange give microseconds?
        self.best: tuple = ()
        self._var = (0.0, 0.0)

    # -- messages ----------------------------------------------------------------------------------
    def on(self, e, line: str, ns: int | None = None) -> None:
        ns = ns or time.time_ns()
        us = round(e.ts * 1e6)
        self.now = max(self.now, ns / 1e9)
        self.first = self.first or self.now
        name = f"{e.venue} {'book' if isinstance(e, Depth) else 'trades'}" + (" fast" if line == "fast" else " price" if line == "top" else "")
        self.late.setdefault(name, deque(maxlen=2000)).append(ns / 1e3 - us)
        self.unit[name] = self.unit.get(name, False) or us % 1000 not in (0, 999, 1)
        if isinstance(e, Trade):
            self._trade(e, ns, us)
        elif line == "fast":
            self.fast.put(e)
            q = self.fast.best()
            if q:
                self.mid = (q[0] + q[1]) / 2
        elif line == "top":
            if e.bids and e.asks:
                top = (e.bids[0], e.asks[0])
                if top != self.best:
                    self.best = top
                    self._keep((ns, us, "book", e.bids[0][0], e.bids[0][1], e.asks[0][0], e.asks[0][1]))
        else:
            self._deep(e)

    def _keep(self, row: tuple) -> None:
        self.raw.append(row)
        while self.raw[0][0] < row[0] - 45_000_000_000:
            self.raw.popleft()

    def _trade(self, e: Trade, ns: int, us: int) -> None:
        d = e.price * e.btc
        self._keep((ns, us, e.venue, e.price, e.btc * e.side))
        self.sec[0 if e.side > 0 else 1] += d
        self.cvd += e.side * d
        self.flow.append((ns / 1e9, e.side * d))
        o = self.open.get(e.venue)
        if o and o[0] == us and o[1] == e.side:
            o[2] += d
            o[3] = e.price
        else:
            if o:
                self._order(e.venue, o)
            self.open[e.venue] = [us, e.side, d, e.price, ns / 1e9]
        for w in self.walls.get(e.venue, ()):
            if e.side == -w.side and w.low - self.tick[e.venue] / 2 <= e.price <= w.high + self.tick[e.venue] / 2:
                w.met = w.met or ns / 1e9
                w.hit += e.btc

    def _order(self, venue: str, o: list) -> None:
        """An order is over when the same exchange sends one with another time."""
        self.sec[2] += 1
        if o[2] > abs(self.sec[3]):
            self.sec[3] = o[1] * o[2]
        most = self.big.large()
        self.big.add(o[4], o[2])
        if most and o[2] >= max(most, 0.1 * self.half / max(1, len(self.total)) * 60):       # and at least a tenth of what usually trades in a minute
            self.say("order", o[1], o[3], o[2], ts=o[0] / 1e6, venue=venue, rest=1.0, detail=f"{venue}, one order")

    def _deep(self, e: Depth) -> None:
        v = e.venue
        book = self.deep[v]
        if e.fresh:
            book.put(e)
            self.walls[v].clear()
            p = sorted([*book.bids, *book.asks])
            self.tick[v] = min((round(b - a, 6) for a, b in zip(p, p[1:]) if b - a > 1e-6), default=self.tick[v])
            return
        near = [w for w in self.walls[v] if w.met]
        if near:
            for side, new in ((1, e.bids), (-1, e.asks)):
                old = book.bids if side > 0 else book.asks
                for p, n in new:
                    more = n - old.get(p, 0.0)
                    if more > 0:
                        for w in near:
                            if w.side == side and w.low - self.tick[v] / 2 <= p <= w.high + self.tick[v] / 2:
                                w.back += more
                                self.sec[4 if side > 0 else 5] += more * p
        book.put(e)

    # -- a sign ------------------------------------------------------------------------------------
    def say(self, kind: str, side: int, price: float, dollars: float = 0.0, ts: float | None = None, venue: str = "", rest: float = 30.0, detail: str = "", **more) -> dict | None:
        k = (kind, side, venue)
        if self.now - self.first < WARM or self.now - self.told.get(k, 0.0) < rest or not self.mid:
            return None
        self.told[k] = self.now
        s = dict(ts=round(ts or self.now, 6), at=round(self.now, 6), market=self.key, kind=kind, side=side, price=round(price, 4), mid=self.mid, dollars=round(dollars), venue=venue, detail=detail, **more)
        self.signs.append(s)
        return s

    # -- ten times a second --------------------------------------------------------------------------
    def tick10(self, now: float) -> None:
        self.now = max(self.now, now)
        for v, o in list(self.open.items()):                 # nothing came after it, so it is over
            if now - o[4] > 0.25:
                self._order(v, o)
                del self.open[v]
        while self.flow and self.flow[0][0] < now - 60:
            self.flow.popleft()
        if not self.mid or not self.fast.bids:
            return
        b, a = self._near(self.fast, 5)
        lean = (b - a) / (b + a) if b + a else 0.0
        self.lean.append((now, lean))
        then = [x for t, x in self.lean if t >= now - 3]
        for side in (1, -1):
            if side * lean >= 0.5 and min(side * x for x in then) <= -0.5:
                self.say("swing", side, self.mid, max(a, b), detail="waiting orders within 0.05% changed sides in three seconds")
        self._burst(now)

    def _near(self, book: Ladder, bps: float) -> tuple[float, float]:
        q = book.best()
        if not q:
            return 0.0, 0.0
        m = (q[0] + q[1]) / 2
        lo, hi = m * (1 - bps / 1e4), m * (1 + bps / 1e4)
        return sum(p * n for p, n in book.bids.items() if p >= lo), sum(p * n for p, n in book.asks.items() if p <= hi)

    def _burst(self, now: float) -> None:
        x = [d for t, d in self.flow if t >= now - 3]
        up, down = sum(d for d in x if d > 0), -sum(d for d in x if d < 0)
        usual = self.half / max(1, len(self.total)) * 3
        if len(self.total) >= WARM and usual > 0 and up + down >= 5 * usual and max(up, down) >= 0.7 * (up + down):
            side = 1 if up > down else -1
            if now - self.told.get(("push", side), 0.0) >= 30:
                self.told["push", side] = now
                old = next((p for t, p in reversed(self.prices) if t <= now - 3), self.mid)
                self.wait.append([now, side, old, up + down, (up + down) / usual])
        for w in [w for w in self.wait if now - w[0] >= 5]:
            self.wait.remove(w)
            went = w[1] * (self.mid - w[2])
            step = self._usual(8)
            if step:
                kind = "burst" if went >= step else "absorbed" if went <= 0.25 * step else ""
                if kind:
                    self.say(kind, w[1] if kind == "burst" else -w[1], self.mid, w[3], detail=f"{w[4]:.0f} times the usual orders in three seconds, {'bought' if w[1] > 0 else 'sold'}")

    def _usual(self, seconds: float) -> float:
        """What price usually moves in so many seconds, from the last half hour."""
        n = len(self.prices)
        if n < 300:
            return 0.0
        if self.prices[-1][0] != self._var[0]:
            p = [x for _, x in self.prices][-1800:]
            d = [(p[i + 10] - p[i]) ** 2 for i in range(0, len(p) - 10, 10)]
            self._var = (self.prices[-1][0], sum(d) / len(d) / 10)
        return (self._var[1] * seconds) ** 0.5

    # -- once a second -------------------------------------------------------------------------------
    def tick1(self, now: float) -> list[float] | None:
        self.now = max(self.now, now)
        if not self.mid or not self.fast.bids or now - self.fast.ts > 30:
            self.sec = [0.0, 0.0, 0, 0.0, 0.0, 0.0]
            return None
        d = self.sec[0] + self.sec[1]
        self.total.append((now, d))
        self.half += d
        while self.total[0][0] < now - 1800:
            self.half -= self.total.popleft()[1]
        for v in self.walls:
            self._walls(now, v)
        q, dq = self.fast.best(), self.deep["delta"].best()
        near = [x for b in BPS for x in self._near(self.deep["bybit"], b)] + [x for b in BPS for x in self._near(self.deep["delta"], b)]
        if near[4] and near[5]:
            self.depth.append((now, near[4], near[5]))
            self._thin()
        self._edges(now)
        self.prices.append((now, self.mid))
        row = [now, self.mid, q[1] - q[0] if q else 0.0, sum(dq) / 2 if dq else 0.0, *near, *self.sec[:2], self.sec[2], self.sec[3], self.cvd, *self.sec[4:]]
        self.sec = [0.0, 0.0, 0, 0.0, 0.0, 0.0]
        return row

    def _thin(self) -> None:
        if len(self.depth) < 120:
            return
        b, a = (sorted(x[i] for x in self.depth)[len(self.depth) // 2] for i in (1, 2))
        _, nb, na = self.depth[-1]
        _, ob, oa = self.depth[-4]
        if na < 0.4 * a and nb > 0.8 * b and oa > 0.6 * a:
            self.say("thin", 1, self.mid, na, rest=60, detail="sell orders within 0.1% fell below 40% of usual")
        if nb < 0.4 * b and na > 0.8 * a and ob > 0.6 * b:
            self.say("thin", -1, self.mid, nb, rest=60, detail="buy orders within 0.1% fell below 40% of usual")

    def _edges(self, now: float) -> None:
        """Price at a new high or low of the last hour, or of the last 15 minutes. From here it either goes on or turns round."""
        for span, kind, rest in ((3600, "breakout", 900), (900, "edge", 300)):
            p = [(t, x) for t, x in self.prices if now - span <= t < now - 5]
            if len(p) < span / 2:
                continue
            hi, lo = max(x for _, x in p), min(x for _, x in p)
            for side, edge in ((1, hi), (-1, lo)):
                if side * (self.mid - edge) <= 0:
                    continue
                last = max((t for t, x in p if x == edge), default=now)
                word = "hour" if kind == "breakout" else "15 minutes"
                self.say(kind, side, self.mid, 0.0, rest=rest, detail=f"{'above' if side > 0 else 'below'} the {'high' if side > 0 else 'low'} of the last {word}, {edge:,.{self.digits}f}",
                         edge=edge, old=round(now - last), before=self.before(now))
                if kind == "breakout":
                    self._diverge(now, side)

    def _diverge(self, now: float, side: int) -> None:
        """Compares the sum of all orders with the last high or low of the hour at least ten minutes ago."""
        old = self.tops[side]
        if old and now - old[-1][0] > 600:
            if side * (self.cvd - old[-1][2]) < 0:
                self.say("diverge", -side, self.mid, abs(self.cvd - old[-1][2]), rest=900, detail=f"a new {'high' if side > 0 else 'low'} of the hour with fewer orders behind it")
            old.append((now, self.mid, self.cvd))
        elif old:
            old[-1] = (now, self.mid, self.cvd)
        else:
            old.append((now, self.mid, self.cvd))
        del old[:-3]

    def before(self, now: float) -> dict:
        """What the last seconds looked like, to be compared later: did the ones that went on look different?"""
        f = lambda w: (sum(d for t, d in self.flow if t >= now - w), sum(abs(d) for t, d in self.flow if t >= now - w))  # noqa: E731
        out = {}
        for w in (10, 60):
            n, g = f(w)
            out[f"orders{w}"] = round(n / g, 3) if g else 0.0
            out[f"busy{w}"] = round(g / max(1.0, self.half / max(1, len(self.total)) * w), 2)
        for b in (5, 25):
            x, y = self._near(self.deep["bybit"], b)
            out[f"book{b}"] = round((x - y) / (x + y), 3) if x + y else 0.0
        for s in (1, -1):
            w = [w for ws in self.walls.values() for w in ws if w.side == s and w.lasted and not w.gone]
            out["wall_under" if s > 0 else "wall_over"] = round(max((x.size * self.mid for x in w), default=0.0))
        out["recent"] = sorted({s["kind"] for s in self.signs[-40:] if s["at"] >= now - 20})
        return out

    # -- walls -----------------------------------------------------------------------------------------
    def _walls(self, now: float, v: str) -> None:
        book, tick = self.deep[v], self.tick[v]
        q = book.best()
        if q is None or not tick or now - book.ts > 15:
            self.walls[v].clear()
            return
        bid, ask = q
        mid = (bid + ask) / 2
        width = max(tick, round(mid * 1e-4 / tick) * tick)
        for side, rows in ((1, book.bids), (-1, book.asks)):
            self._follow(now, v, side, rows, bid, ask, tick)
            bins: dict[int, float] = {}
            for p, n in rows.items():
                if abs(p - mid) <= 40 * width:
                    k = int(p / width + 1e-9)
                    bins[k] = bins.get(k, 0.0) + n
            if len(bins) < 6:
                continue
            x = sorted(bins.values())
            m = x[len(x) // 2]
            u = self.typical[v, side] = m if (v, side) not in self.typical else self.typical[v, side] + 0.02 * (m - self.typical[v, side])
            minute = self.half / max(1, len(self.total)) * 60
            for k, n in bins.items():
                lo, hi = k * width, (k + 1) * width - tick
                if n < 4 * u or n * mid < 0.25 * minute or (hi if side > 0 else -lo) >= (bid if side > 0 else -ask):
                    continue
                if any(w.side == side and w.low <= hi + 1.5 * tick and lo <= w.high + 1.5 * tick for w in self.walls[v]):
                    continue
                self.walls[v].append(Wall(v, side, lo, hi, now, n, n, n / u))
                self._walk(now, v, side, (lo + hi) / 2, n, mid)
        for i, (t, p, side, venue, away) in enumerate(self.broken):              # a floor that broke: does it turn into a ceiling?
            if venue != v or not p:
                continue
            step = self._usual(120)
            d = -side * (mid - p)                                                # how far price is on the far side of it
            if now - t > 3600 or d < -step:
                self.broken[i] = (t, 0.0, side, venue, False)
            elif not away and step and d >= step:
                self.broken[i] = (t, p, side, venue, True)
            elif away and d <= 2 * tick:
                self.broken[i] = (t, 0.0, side, venue, False)
                self.say("flip", -side, mid, venue=v, detail=f"back at the {'buy' if side > 0 else 'sell'} wall at {p:,.{self.digits}f} that was eaten {(now - t) / 60:.0f} minutes ago")

    def _walk(self, now: float, v: str, side: int, price: float, size: float, mid: float) -> None:
        """The same size again within three seconds, closer to where price is going."""
        old = [(w.gone, v, side, (w.low + w.high) / 2, max(w.peak, 1e-9)) for w in self.walls[v] if w.side == side and w.gone]
        old = sorted(x for x in old if now - x[0] <= 3 and 0.7 <= size / x[4] <= 1.4)
        chain = self.walked.setdefault((v, side), [])
        if chain and now - chain[-1][0] > 120:
            chain.clear()
        if old and side * (price - old[-1][3]) > 0:                              # a buy wall that climbs, or a sell wall that comes down
            if not chain:
                chain.append((old[-1][0], old[-1][3], old[-1][4]))
            chain.append((now, price, size))
            if len(chain) >= 4 and v == "bybit":                                  # Delta's market maker moves its orders with price all day long
                self.say("walk", side, mid, size * mid, venue=v, rest=300, detail=f"a {'buy' if side > 0 else 'sell'} order of this size moved {len(chain) - 1} times after price")
        elif old:
            chain.clear()

    def _follow(self, now: float, v: str, side: int, rows: dict, bid: float, ask: float, tick: float) -> None:
        mid = (bid + ask) / 2
        for w in [w for w in self.walls[v] if w.side == side]:
            w.size = sum(n for p, n in rows.items() if w.low - tick / 2 <= p <= w.high + tick / 2)
            w.peak = max(w.peak, w.size)
            away = side * (mid - (w.high if side > 0 else w.low))
            if not w.lasted and now - w.seen >= 15 and not w.gone:
                w.lasted = True
                if away >= self._usual(60) > 0:
                    self.say("magnet", -side, mid, w.size * mid, venue=v, rest=300, detail=f"{'buy' if side > 0 else 'sell'} wall {w.times:.0f} times the usual size at {w.low:,.{self.digits}f}", wall=round(w.high if side > 0 else w.low, 4))
            if not w.met and (bid <= w.high if side > 0 else ask >= w.low):
                w.met = now
            again = max(w.back, w.hit - (w.peak - w.size))                       # an iceberg fills up unseen: much is traded and the size stays
            if w.met and w.lasted and not w.said and w.hit >= 0.5 * w.peak and again >= 0.5 * w.hit and w.size >= 0.5 * w.peak:
                w.said = True
                self.say("refill", side, mid, w.hit * mid, venue=v, detail=f"{'buy' if side > 0 else 'sell'} wall at {w.low:,.{self.digits}f} took {w.hit / w.peak:.0%} of its size and filled up again")
            through = ask <= w.low if side > 0 else bid >= w.high
            if not through and w.size >= 0.4 * w.peak:
                w.gone = 0.0
            elif not w.gone:
                w.gone, w.lost = now, w.peak - w.size
            if w.gone and now - w.gone >= LATE[v]:                               # trades may arrive after the change of the book
                self.walls[v].remove(w)
                if w.met and w.hit >= 0.5 * w.lost and w.lasted:
                    self.say("eaten", -side, mid, w.hit * mid, venue=v, detail=f"{'buy' if side > 0 else 'sell'} wall at {w.low:,.{self.digits}f} traded away")
                    self.broken.append((now, w.low if side > 0 else w.high, side, v, False))
                elif v == "bybit" and w.lasted and (w.met or away <= self._usual(30)):
                    self.say("vanish", -side, mid, w.peak * mid, venue=v, rest=60, detail=f"{'buy' if side > 0 else 'sell'} wall at {w.low:,.{self.digits}f} was taken away")
