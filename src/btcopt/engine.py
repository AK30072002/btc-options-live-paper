"""Puts everything together. It is fed events and told the time, so tests can run a whole day in seconds."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, replace
from math import sqrt

import numpy as np

from . import ideas
from .crowd import Profile
from .desk import BESIDE, GONE, Desk
from .feeds import Event
from .forecast import History, Start, VolForecast, fit_start, frames_say, sign
from .market import BTC, Asset, Board, Candle, Depth, Frame, Mark, OptionTrade, Quote, Trade, Zone, metals_open
from .odds import KEYS, LiveOdds
from .pace import Pace, pace, say
from .options import YEAR, Contract, both_sides, implied, parity, parse_symbol
from .settings import Settings
from .setups import SETUPS, Moment, Signal, Watcher
from .steps import Steps, View
from .walls import Eye, Stuck, Wall, standing, stuck

FRAMES = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
SAID = {"live": "live", "closed": "finished"}
QUIET = 15.0             # seconds without a price that count as a gap


class Engine:
    def __init__(self, cfg: Settings, asset: Asset = BTC):
        self.cfg, self.asset = cfg, asset
        self.names = dict(asset.venues)
        self.frames = {k: Frame(s) for k, s in FRAMES.items()}
        self.board = Board.of(asset)
        self.desk = Desk(cfg, asset)
        self.odds = LiveOdds()
        self.start_odds = Start()
        self.vol = VolForecast()
        self.chain: dict[str, Contract] = {}
        self.price: float | None = None
        self.index: float | None = None          # what the options settle on
        self.quote: Quote | None = None
        self.first = self.last = 0.0              # first and latest price
        self.now = 0.0
        self.gaps: list[tuple[float, float]] = []
        self.live_eye, self.closed_eye = Watcher(), Watcher()
        self.old_eye = Watcher(("locks", "wall"))  # the same two setups as they were before they learned to wait
        self.is_open = (lambda now: True) if asset.options else metals_open      # may new trades begin?
        self.steps = Steps()                       # the base: trend, setup, entry
        self.desk.move = lambda a, b: self.vol.move(a, b, self.price)
        self.paced: dict[str, int] = {}            # minutes in each pace
        self._said: tuple[float, str] = (0.0, "")
        self.zones: dict[str, list[Zone]] = {"live": [], "closed": []}
        self.minutes: list[tuple] = []            # one row a minute, for the report
        self.events: deque[dict] = deque(maxlen=200)
        self.waiting: deque[tuple[float, float]] = deque(maxlen=400)     # time, how one-sided the best quotes are
        self._pv = self._vv = 0.0
        self._day = -1
        self._day_open: float | None = None
        self._steps = 0.0                          # ground covered minute by minute since midnight UTC
        self._count = 0
        self._last_minute: float | None = None
        self._second = 0.0
        self._calm_from = 0.0
        self._check: list[tuple[int, int]] = []    # live trades waiting to be compared with the finished candle
        self.moment: Moment | None = None
        self.flip = 0.0                            # short futures are kept as flip minus price
        self.today: list[tuple[float, float, float]] = []      # high, low and dollars of each finished minute since midnight UTC
        self._traded = 0.0
        self.levels: tuple[float, float, float] | None = None  # yesterday's value area
        self.who, self.who_before = Profile(), Profile()       # where trade was, who was in a hurry and how long: today and yesterday, all exchanges
        self.crowds: list = []
        self.recent: deque[tuple[float, float, float]] = deque(maxlen=110)     # time, high and low of the last finished minutes
        self.oi: deque[tuple[float, float]] = deque(maxlen=2000)
        self.tracks: list[ideas.Track] = []
        self._open_tracks: list[ideas.Track] = []
        self._n = 0
        self.ends = float("inf")                   # when the test ends
        self._trapped: tuple = (None, None)        # renewed once a minute
        self.eyes = {v: Eye(v) for v in ("delta", "bybit")}      # the order books
        self.marks: list[tuple[float, str]] = []   # prices that matter, renewed once a minute
        self.seconds: deque[tuple[float, float]] = deque(maxlen=150)       # price once a second
        self._effect: tuple[float, float] | None = None
        self._stuck: Stuck | None = None
        self._reach = float("inf")
        self._wall_of: dict[int, Wall] = {}        # the wall that a trade leans on
        self.pairs = dict(checks=0, rows=0, odd=0, worst=0.0)     # calls against puts

    # -- before the start ----------------------------------------------------------------------------------
    def warm(self, delta_candles: History, market: History | None) -> None:
        """delta_candles build the chart. market (with buyers and sellers) sets the starting odds and the forecast."""
        for i in range(len(delta_candles)):
            t, o, h, l, c, v = (float(x[i]) for x in (delta_candles.ts, delta_candles.o, delta_candles.h, delta_candles.l, delta_candles.c, delta_candles.value))  # noqa: E741
            for f in self.frames.values():
                f.feed(t, o, h, l, c)
            self._minute_done(t, c)
            self._new_day(t, o)
            self.today.append((h, l, v))
            self.recent.append((t, h, l))
            self._pv, self._vv = self._pv + (h + l + c) / 3 * v, self._vv + v
        m = market if market is not None and len(market) > 20_000 else delta_candles
        self.vol.fit(m)
        if self._last_minute:
            self.vol.last = self._last_minute        # the forecast now follows the price we trade against
        self._crowd_before(m)
        self.start_odds = fit_start(m)
        self.odds = LiveOdds.from_history(self.start_odds)

    def _crowd_before(self, m: History) -> None:
        """Yesterday and the part of today before the start, from the exchange that also says who was in a hurry."""
        if m.taker_buy is None or not len(m) or not self._last_minute:
            return
        x = self._last_minute / float(m.c[-1])
        for p, d in ((self.who_before, self._day - 1), (self.who, self._day)):
            for i in np.flatnonzero(m.ts // 86400 == d):
                b = float(m.taker_buy[i])
                p.candle(float(m.h[i]) * x, float(m.l[i]) * x, b, float(m.value[i]) - b)

    def _new_day(self, ts: float, price: float) -> None:
        d = int(ts // 86400)
        if d != self._day:
            if self.today:
                self.levels = ideas.value_area(*zip(*self.today)) or self.levels
            self.today = []
            self.who_before, self.who = self.who, Profile()
            self._day, self._pv, self._vv, self._day_open, self._steps, self._count = d, 0.0, 0.0, price, 0.0, 0

    def _minute_done(self, ts: float, close: float) -> None:
        if self._last_minute is not None:
            self._steps += abs(close - self._last_minute)
            self._count += 1
        self._last_minute = close

    def yesterday(self, h: History) -> None:
        """Yesterday's value area from another exchange's candles, moved to the price level we trade at. For markets that trade little on Delta."""
        day = int(time.time() // 86400) - 1 if not self.last else int(self.last // 86400) - 1
        k = h.ts // 86400 == day
        lv = ideas.value_area(h.h[k], h.l[k], h.value[k]) if k.sum() > 60 else None
        if lv and self._last_minute:
            x = self._last_minute / float(h.c[-1])
            self.levels = tuple(v * x for v in lv)

    def interest_before(self, points: list[tuple[float, float]]) -> None:
        self.oi.extend(points)

    # -- live events ------------------------------------------------------------------------------------------
    def on(self, e: Event) -> None:
        if isinstance(e, Depth):
            self.eyes[e.venue].depth(e)
        elif isinstance(e, Trade):
            self.board.add(e)
            if self.price:
                self.who.trade(self.price, e.price * e.btc, e.side)      # at the price we trade against, whatever that exchange shows
            if e.venue in self.eyes:
                self.eyes[e.venue].trade(e)
            if e.venue == "delta":
                self._new_day(e.ts, e.price)
                v = e.price * e.btc
                self._pv, self._vv = self._pv + e.price * v, self._vv + v
                self._traded += v
                if self.flip:
                    n = e.btc / self.asset.lot
                    self.desk.on_trade(f"{self.asset.perp} long", e.ts, e.price, n, e.side)
                    self.desk.on_trade(f"{self.asset.perp} short", e.ts, self.flip - e.price, n, -e.side)
        elif isinstance(e, Quote):
            if e.symbol == self.asset.perp:
                if e.bid > 0 and e.ask > e.bid:
                    self._price(e)
            else:
                c = self._contract(e.symbol)
                if c:
                    c.bid, c.bid_size, c.ask, c.ask_size, c.ts = e.bid, e.bid_size, e.ask, e.ask_size, e.ts
        elif isinstance(e, OptionTrade):
            self.desk.on_trade(e.symbol, e.ts, e.price, e.size, e.side)
        elif isinstance(e, Mark):
            if self.asset.options:
                self.index = e.spot or self.index
            if e.symbol == self.asset.perp and e.oi and (not self.oi or e.ts - self.oi[-1][0] >= 30):
                x = e.oi
                if self.oi and not 0.5 < x / self.oi[-1][1] < 2:
                    x *= self.asset.lot            # live it is counted in contracts, in the history in Bitcoin or ounces
                    if not 0.5 < x / self.oi[-1][1] < 2:
                        self.oi.clear()
                        x = e.oi
                self.oi.append((e.ts, x))
            c = self._contract(e.symbol) if e.symbol != self.asset.perp else None
            if c:
                c.iv, c.oi = e.iv, e.oi or c.oi

    def _contract(self, s: str) -> Contract | None:
        if s not in self.chain:
            c = parse_symbol(s) if self.asset.options else None
            if c is None:
                return None
            self.chain[s] = c
        return self.chain[s]

    def _price(self, q: Quote) -> None:
        p, ts = (q.bid + q.ask) / 2, q.ts
        if ts < self.last:
            return
        if self.last and ts - self.last > QUIET:
            self.gaps.append((self.last, ts))
            self.odds.drop()
            self._calm_from = ts + 30
            self.log(ts, "gap", f"no prices for {ts - self.last:.0f} seconds")
        self.first = self.first or ts
        self.last, self.price, self.quote, self.now = ts, p, q, ts
        self._new_day(ts, p)
        if not self.asset.options:
            self._both(q)
        if q.bid_size + q.ask_size > 0 and (not self.waiting or ts - self.waiting[-1][0] >= 0.5):
            self.waiting.append((ts, (q.bid_size - q.ask_size) / (q.bid_size + q.ask_size)))
        done = {}
        for k, f in self.frames.items():
            c = f.feed(ts, p, p, p, p)
            if c is not None:
                done[k] = c
        if "1m" in done:
            self.vol.minute(done["1m"].start, done["1m"].close)
            k = done["1m"]
            self._minute_done(k.start, k.close)
            self.today.append((k.high, k.low, self._traded))
            self.who.minute(k.high, k.low)
            self.recent.append((k.start, k.high, k.low))
            self._traded = 0.0
            self._each_minute(ts)
        if "5m" in done:
            self._closed(ts, done["5m"])
        self.desk.on_price(ts, p)
        if self._open_tracks:
            self._open_tracks = [t for t in self._open_tracks if not t.follow(ts, p)]

    def _both(self, q: Quote) -> None:
        """The future as something to buy (long) and something to sell short."""
        self.index = (q.bid + q.ask) / 2
        if not self.flip:
            self.flip = float(round(2 * self.index))
        s = self.asset.perp
        if f"{s} long" not in self.chain:
            for c in both_sides(s, self.asset.lot, self.asset.tick, self.flip):
                self.chain[c.symbol] = c
        a, b = self.chain[f"{s} long"], self.chain[f"{s} short"]
        a.bid, a.bid_size, a.ask, a.ask_size, a.ts = q.bid, q.bid_size, q.ask, q.ask_size, q.ts
        b.bid, b.bid_size, b.ask, b.ask_size, b.ts = self.flip - q.ask, q.ask_size, self.flip - q.bid, q.bid_size, q.ts

    # -- what the setups see --------------------------------------------------------------------------------------
    @property
    def vwap(self) -> float | None:
        return self._pv / self._vv if self._vv else None

    def _evidence(self, now: float, price: float, atr: float, trends: tuple[int, int, int], ago: float | None) -> tuple[dict[str, int], float | None, float | None]:
        b = self.board
        p5, p1, fut = b.push(now, 300), b.push(now, 60), b.push(now, 300, self.asset.futures)
        up, down, n = b.agree(now)
        mom = sign((price - ago) / atr, 0.4) if ago is not None and atr else 0
        w = [x for t, x in self.waiting if t > now - 60]
        e = dict(momentum=mom, vwap=sign((price - self.vwap) / atr, 0.15) if self.vwap and atr else 0, volume=mom if (b.busy(now) or 0) >= 1.3 else 0, exchanges=sign(p5, 0.10),
                 futures=sign(fut, 0.10), waiting=sign(float(np.mean(w)), 0.25) if len(w) > 20 else 0,
                 breadth=0 if n < 3 else 1 if up / n >= 0.6 and up > down else -1 if down / n >= 0.6 and down > up else 0, frames=frames_say(trends))
        return e, p1, p5

    def _moved(self, price: float) -> float:
        """Net move since midnight UTC, against what aimless steps of the same size would give."""
        if not self._count or not self._steps or self._day_open is None:
            return 0.0
        return (price - self._day_open) / (self._steps / self._count * sqrt(self._count))

    def look(self, now: float, live: bool, finished: Candle | None = None) -> Moment | None:
        f5, f1 = self.frames["5m"], self.frames["1m"]
        if self.price is None or f5.count < 20 or (not live and finished is None):
            return None
        price = self.price if live else finished.close
        atr = f5.range(live)
        trends = tuple(self.frames[k].trend(live) for k in ("5m", "15m", "1h"))
        done = list(f5.done)
        if live:
            r = f5.run
            bar, before = Candle(r.start, r.open, r.high, r.low, r.close), done[-12:]
            if now - r.start < 90 and done:                     # just after a candle change the last one still belongs to this moment
                p = done[-1]
                bar, before = Candle(p.start, p.open, max(p.high, r.high), min(p.low, r.low), r.close), done[-13:-1]
        else:
            bar, before = finished, done[-13:-1]
        if len(before) < 6:
            return None
        ago = next((c.close for c in reversed(f1.done) if c.start <= now - 360), None)
        e, p1, p5 = self._evidence(now, price, atr, trends, ago)
        side = "live" if live else "closed"
        p = self.odds.read(e) if live else self.odds.chance(e)
        seen = done[-80:] + ([Candle(f5.run.start, f5.run.open, f5.run.high, f5.run.low, f5.run.close)] if live else [])
        near = [(h, l) for t, h, l in self.recent if t > now - 5400] + [(price, price)]
        extra = dict(levels=self.levels, lately=(min(x[1] for x in near), max(x[0] for x in near)), pocket=ideas.pocket(seen, price, atr), tired=ideas.tired([c.close for c in seen[-24:]]),
                     absorbed=self._trapped[0], interest=self._trapped[1], walls=standing(list(self.eyes.values()), price), now15=self.board.push(now, 15), cost=self._cost(price),
                     marks=self.marks + [(max(c.high for c in before), "the last hour's high"), (min(c.low for c in before), "the last hour's low")]
                     + [(x, "a zone of large orders") for z in self.zones[side][-4:] if now - z.made > 600 for x in (z.low, z.high)], reach=self._reach, stuck=self._stuck, crowds=self.crowds)
        box = [(h, l) for t, h, l in self.recent if now - 6000 < t <= now - 660]      # the 90 minutes before the last ten
        extra["pace"] = pace([c.close for c in list(f1.done)[-60:]] + [price], min(x[1] for x in box), max(x[0] for x in box), atr) if len(box) > 60 else None
        if live:
            extra["tf"] = {k: self._view(f, now) for k, f in self.frames.items() if f.run}
        return Moment(now, price, atr, trends, self.vwap, self._moved(price), bar, min(c.low for c in before), max(c.high for c in before), p1, p5, e, p, self.zones[side], **extra)

    @staticmethod
    def _view(f: Frame, now: float) -> View:
        r = f.run
        c, a, b = r.close, f.fast, f.slow
        return View([*list(f.done)[-120:], Candle(r.start, r.open, r.high, r.low, r.close)], f.range(True), f.trend(True), None if a is None or f.count < 50 else a + (c - a) * 2 / 21,
                    None if b is None or f.count < 50 else b + (c - b) * 2 / 51, f.sec, (now - r.start) / f.sec)

    # -- time -----------------------------------------------------------------------------------------------------
    def step(self, now: float) -> None:
        """Called several times a second. Fills what is due, and once a second asks the setups on the candle still forming."""
        self.now = max(self.now, now)
        if self.price is None:
            return
        for kind, p in self.desk.fill(now, self.price, self.chain):
            self._tell(kind, p)
        if now - self._second < 1.0 or now - self.last > QUIET or now < self._calm_from:
            return
        self._second = now
        atr = self.frames["5m"].range(True)
        for v, eye in self.eyes.items():
            eye.step(now, 2 * atr, self.board.flows[v].usual(now, 60) or 0.0)
        self.seconds.append((now, self.price))
        for n in (60, 120):
            self._stuck = stuck(list(self.seconds), now, self.board.push(now, n), n, atr, self._effect) or self._stuck
        if self._stuck and self._stuck.side * (self.price - self._stuck.edge) < -0.02 * atr:
            self._stuck = None                                 # price did go through in the end
        m = self.moment = self.look(now, True)
        if m is None or not self.board.ready(now):
            return
        self.odds.follow(now, m.price, m.atr)
        self._burst(now, "live", 60)
        if not self.is_open(now):
            self.steps.now = "the main market in New York is closed, so nothing is traded"
            self._guard(now, m)
            return
        for s in [*(self.steps.look(m) if len(m.tf) == len(FRAMES) else []), *self.live_eye.look(m)]:
            self._follow(s, m)
            p = self._take(s, "live", m)
            if p:
                self._check.append((p.id, p.side))
                if s.setup == "wall":
                    self._lean(p.id, s, m)
        for s in self.old_eye.look(replace(m, pace=None)):
            sd = self.vol.move(now, now + 7200, self.price)
            if sd and self.index:
                self.desk.before(s, now, self.price, self.index, sd, list(self.chain.values()))
        self._turned(now, "live", m)
        self._guard(now, m)
        word = say(m.pace)
        if m.pace and word != self._said[1] and now - self._said[0] >= 300:
            self._said = (now, word)
            self.log(now, "pace", f"{self.asset.name}: {word}. Range {m.pace.low:,.{self.asset.digits}f} to {m.pace.high:,.{self.asset.digits}f}, {m.pace.straight:.0%} of the last hour's ground was real progress")

    def _burst(self, now: float, mode: str, seconds: float) -> None:
        z, zs = self.board.burst(now, seconds), self.zones[mode]
        if z is None:
            return
        if zs and zs[-1].side == z.side and now - zs[-1].made < 300:
            o = zs.pop()                              # the same burst going on: widen the zone
            z = Zone(z.side, min(z.low, o.low), max(z.high, o.high), o.made, max(z.times, o.times))
        zs.append(z)
        del zs[:-12]

    def _closed(self, now: float, c: Candle) -> None:
        """A 5-minute candle has finished: ask the same questions of finished candles only."""
        if not self.board.ready(now) or now < self._calm_from:
            return
        self._burst(now, "closed", 300)
        m = self.look(now, False, c)
        if m is None:
            return
        for i, side in self._check:                   # was the live signal still there at the close?
            p = next(x for x in self.desk.positions if x.id == i)
            fresh = Watcher().look(m)
            p.agreed = any(s.setup == p.setup and s.side == side for s in fresh)
        self._check.clear()
        for s in self.closed_eye.look(m) if self.is_open(now) else []:
            self._take(s, "closed", m)
        self._turned(now, "closed", m)

    def _turned(self, now: float, mode: str, m: Moment) -> None:
        """Orders on all exchanges and in futures have both turned round, or the wall that a trade leans on is gone while price is still near it."""
        for i, w in list(self._wall_of.items()) if mode == "live" and self.cfg.early_exit else []:
            p = next((x for x in self.desk.live if x.id == i), None)
            if p is None or p.exit_due:
                del self._wall_of[i]
            elif w.end:
                del self._wall_of[i]
                if not p.entry_ts:
                    self.desk.cancel(p, now, GONE[w.end])
                    self._tell("missed", p)
                elif p.side * (m.price - p.spot) < 0.8 * m.atr:
                    self.desk.turned(p, now, GONE[w.end])
        for p in self.desk.live if self.cfg.early_exit else []:
            if p.mode == mode and p.setup == "order_flow" and p.entry_ts and not p.exit_due and m.evidence["exchanges"] == m.evidence["futures"] == -p.side:
                self.desk.turned(p, now)

    def _guard(self, now: float, m: Moment) -> None:
        for p in self.desk.live if self.cfg.early_exit else []:
            if p.mode == "live" and p.counts and p.entry_ts and not p.exit_due:
                self.desk.guard(p, now, m.price)
                if p.setup == "swing" and not p.exit_due and m.tf and m.tf["1h"].trend == -p.side and m.tf["15m"].trend == -p.side:
                    self.desk.turned(p, now, "the 15m and 1h trend turned")

    def _lean(self, i: int, s: Signal, m: Moment) -> None:
        w = next((x.wall for x in m.walls if x.wall.held and x.wall.key == s.key), None)
        if w:
            self._wall_of[i] = w

    def _cost(self, price: float) -> float:
        """What a trade costs there and back, in price: as the latest contract was priced, or a rough share."""
        return self.desk.cost_points or price * self.asset.rough_cost

    def _marked(self, now: float) -> list[tuple[float, str]]:
        """Prices where many have reason to act."""
        out = []
        if self.levels:
            out += list(zip(self.levels, ("yesterday's value area low", "yesterday's most traded price", "yesterday's value area high")))
        today = ideas.value_area(*zip(*self.today)) if len(self.today) >= 60 else None
        if today:
            out += list(zip(today, ("today's value area low", "today's most traded price", "today's value area high")))
        ks = [c for c in self.chain.values() if not c.linear and c.oi > 0 and c.expiry - now > 3600]
        if ks and self.price:
            first, by = min(c.expiry for c in ks), {}
            for c in ks:
                if c.expiry == first and abs(c.strike / self.price - 1) < 0.03:
                    by[c.strike] = by.get(c.strike, 0.0) + c.oi
            out += [(k, f"the {k:,.0f} strike, one of the three largest") for k in sorted(by, key=by.get, reverse=True)[:3]]
        return out

    def _follow(self, s: Signal, m: Moment) -> None:
        """Every live signal, taken or not, is also followed on price alone, beside its coin-flip twin and the version with a near target."""
        cost = self._cost(m.price)
        busy = {(t.setup, t.kind) for t in self._open_tracks}
        new = [t for t in ideas.tracks(self._n + 1, s.setup, s.side, m.now, m.price, s.side * (m.price - s.stop), s.side * (s.target - m.price), s.hold, m.atr, cost, self.ends)
               if (t.setup, "near" if t.kind == "near" else "signal") not in busy]
        if new:
            self._n += 1
            self.tracks += new
            self._open_tracks += new

    def _take(self, s: Signal, mode: str, m: Moment):
        sd = self.vol.move(m.now, m.now + 7200, self.price)
        if not sd or not self.index:
            self.desk.skip(mode, "no forecast or index price yet")
            return None
        if self.asset.options:
            self.desk.avoid = parity(list(self.chain.values()), m.now)[0]
        p = self.desk.decide(s, mode, m.now, self.price, self.index, sd, list(self.chain.values()))
        self.log(m.now, "signal", f"{SETUPS[s.setup]} {'up' if s.side > 0 else 'down'} ({SAID[mode]} candle) at {self.price:,.{self.asset.digits}f}: {s.why}" + ("" if p else f"; not taken: {self.desk.why}"))
        return p

    def _each_minute(self, now: float) -> None:
        for s in [s for s, c in self.chain.items() if c.expiry < now - 3600 and not any(p.symbol == s for p in self.desk.live)]:
            del self.chain[s]
        b = self.board
        a = self.frames["5m"].range(True)
        self.minutes.append((round(now), self.price, b.push(now, 60), b.push(now, 300), a, self.odds.p, self.vol.yearly(now, self.price), self.implied_vol(now), self.vwap, len(b.ready(now))))
        self._trapped = ideas.absorbed(self.minutes, a), ideas.interest(self.oi, now)
        q = self.moment.pace if self.moment else None
        self.paced[q.state if q else "starting"] = self.paced.get(q.state if q else "starting", 0) + 1
        self.crowds = self.who.crowds() + self.who_before.crowds()
        self.marks, self._effect = self._marked(now), ideas.effect(self.minutes, a)
        sd = self.vol.move(now, now + 3 * 3600, self.price)
        self._reach = sd * self.price if sd else float("inf")
        if self.asset.options:
            _, x = parity(list(self.chain.values()), now)
            q = self.pairs
            self.pairs = dict(checks=q["checks"] + bool(x["rows"]), rows=q["rows"] + x["rows"], odd=q["odd"] + x["odd"], worst=max(q["worst"], x["worst"]))

    def implied_vol(self, now: float) -> float | None:
        """What at-the-money options assume, from the nearest usable expiry."""
        if not self.index or not self.asset.options:
            return None
        ok = [c for c in self.chain.values() if 0 < c.bid < c.ask and now - c.ts < 60 and c.expiry - now > 6 * 3600]
        if not ok:
            return None
        first = min(c.expiry for c in ok)
        near = sorted((c for c in ok if c.expiry == first), key=lambda c: abs(c.strike - self.index))[:4]
        iv = [v for c in near if (v := implied(c.mid, self.index, c.strike, (c.expiry - now) / YEAR, c.call))]
        return sum(iv) / len(iv) if iv else None

    # -- telling -----------------------------------------------------------------------------------------------------
    def log(self, ts: float, kind: str, text: str) -> None:
        self.events.append(dict(ts=ts, kind=kind, text=text))

    def _tell(self, kind: str, p) -> None:
        if p.mode in BESIDE:
            return
        who = f"{SETUPS[p.setup]} ({SAID[p.mode]} candle)"
        if kind == "waiting":
            self.log(p.placed, "order", f"{who}: waiting for {p.lots} x {p.symbol} at ${p.shown(p.limit):,.2f}, at once it would be ${p.shown(p.ask0):,.2f}")
        elif kind == "open":
            self.log(p.entry_ts, "open", f"{who}: in, {p.lots} x {p.symbol} at ${p.shown(p.buy):,.2f}, stop {p.stop:,.{self.asset.digits}f}, target {p.target:,.{self.asset.digits}f}")
        elif kind == "close":
            self.log(p.exit_ts, "close", f"{who}: out, {p.symbol} at ${p.shown(p.sell):,.2f}, {p.reason}, {'−' if p.net < 0 else '+'}₹{abs(p.net):,.0f} after ₹{p.costs:,.0f} of costs")
        else:
            self.log(p.exit_ts, "missed", f"{who}: {p.reason}")

    def finish(self, now: float) -> None:
        """The test is over: sell everything at the current bid."""
        for t in self._open_tracks:
            if self.price:
                t.until = min(t.until, now)
                t.follow(now, self.price)
        self._open_tracks = []
        for p in self.desk.live:
            c = self.chain.get(p.symbol)
            if p.entry_ts and (c is None or c.bid <= 0):          # no price is not a price of zero
                p.exit_ts, p.reason, p.counts, p.net, p.gross, p.costs = now, "the test ended, and there was no price", False, 0.0, 0.0, 0.0
            elif p.entry_ts:
                self.desk.leave(p, now - self.cfg.fill_delay, "the test ended")
            else:
                p.exit_ts, p.reason, p.counts = now, "not filled: the test ended", False
        for kind, p in self.desk.fill(now + 121, self.price or 0.0, self.chain):
            p.exit_ts = now
            self._tell(kind, p)

    # -- restart ----------------------------------------------------------------------------------------------------------
    def dump(self) -> dict:
        eye = lambda w: dict(last=w.last, used=sorted(w.used))  # noqa: E731
        return dict(first=self.first, last=self.last, gaps=self.gaps, desk=self.desk.dump(), odds=self.odds.dump(), minutes=self.minutes, events=list(self.events),
                    live=eye(self.live_eye), closed=eye(self.closed_eye), start=dict(w=self.start_odds.w, sd=self.start_odds.sd, checks=self.start_odds.checks, right=self.start_odds.right),
                    quality=self.vol.quality, venues={k: f.dump() for k, f in self.board.flows.items()},
                    flip=self.flip, levels=self.levels, who=dict(day=self._day, now=self.who.dump(), before=self.who_before.dump()), tracks=[asdict(t) for t in self.tracks], n=self._n,
                    walls={v: e.count for v, e in self.eyes.items()}, pairs=self.pairs, old=eye(self.old_eye), paced=self.paced, steps=self.steps.dump())

    def load(self, d: dict, resume: float | None = None) -> None:
        self.first, self.last, self.gaps = d["first"], d["last"], [tuple(g) for g in d["gaps"]]
        self.desk.load(d["desk"])
        self.odds = LiveOdds.load(d["odds"])
        self.minutes = [tuple(m) for m in d["minutes"]]
        self.events.extend(d["events"])
        for w, k in ((self.live_eye, "live"), (self.closed_eye, "closed"), (self.old_eye, "old")):
            if k in d:
                w.last, w.used = d[k]["last"], {tuple(u) for u in d[k]["used"]}
        self.paced = d.get("paced", {})
        self.steps = Steps.load(d["steps"]) if d.get("steps") else self.steps
        self.start_odds = Start(**d["start"])
        self.flip, self._n = d.get("flip", 0.0), d.get("n", 0)
        self.levels = tuple(d["levels"]) if d.get("levels") else self.levels
        if (w := d.get("who")) and w["day"] == self._day:
            self.who, self.who_before = Profile.load(w["now"]), Profile.load(w["before"])
        self.tracks = [ideas.Track(**t) for t in d.get("tracks", [])]
        self._open_tracks = [t for t in self.tracks if not t.end]
        for v, c in d.get("walls", {}).items():
            self.eyes[v].count = c
        self.pairs = d.get("pairs", self.pairs)
        for k, v in d["venues"].items():
            self.board.flows[k].load(v, time.time() if resume is None else resume)

    def view(self) -> dict:
        now, m, b = self.now, self.moment, self.board
        f = self.frames["5m"]
        run = [f.run] if f.run else []
        return dict(
            now=now, price=self.price, index=self.index, first=self.first, gaps=len(self.gaps),
            candles=[[c.start, c.open, c.high, c.low, c.close] for c in list(f.done)[-90:] + run], vwap=self.vwap, atr=f.range(True),
            trends={k: x.trend(True) for k, x in self.frames.items()}, moved=m.moved if m else None, pace=say(m.pace) if m else None, steps=self.steps.now, range=[m.pace.low, m.pace.high] if m and m.pace else None,
            odds=dict(p=self.odds.p, table=self.odds.table(), **self.odds.score()),
            venues=[dict(name=self.names[v], kind="future" if v in self.asset.futures else "spot", ready=v in b.ready(now), push1=_push(fl, now, 60), push5=_push(fl, now, 300), net5=fl.net(now, 300),
                         trades=fl.trades, quiet=now - fl.last if fl.last else None) for v, fl in b.flows.items()],
            push1=b.push(now, 60), push5=b.push(now, 300), busy=b.busy(now), vol=dict(forecast=self.vol.yearly(now, self.price), implied=self.implied_vol(now)),
            open=[dict(id=p.id, mode=p.mode, setup=SETUPS[p.setup], side=p.side, symbol=p.symbol, lots=p.lots, buy=p.shown(p.buy), stop=p.stop, target=p.target, until=p.until, counts=p.counts, filled=bool(p.entry_ts),
                       net=self.desk.marked(p, self.price or 0, self.chain.get(p.symbol)), risk=p.risk, average=p.average, why=p.why) for p in self.desk.live if p.mode not in BESIDE],
            closed=[dict(id=p.id, mode=p.mode, setup=SETUPS[p.setup], side=p.side, symbol=p.symbol, lots=p.lots, buy=p.shown(p.buy), sell=p.shown(p.sell), entry=p.entry_ts, exit=p.exit_ts, reason=p.reason, gross=p.gross,
                         costs=p.costs, net=p.net, counts=p.counts) for p in sorted(self.desk.done, key=lambda p: p.exit_ts) if p.entry_ts and p.mode not in BESIDE][-60:],
            cash=self.desk.cash, events=list(self.events)[-60:], skipped=self.desk.skipped, keys=KEYS)


def _push(f, now: float, seconds: float) -> float | None:
    u = f.usual(now, seconds)
    return f.net(now, seconds) / u if u else None
