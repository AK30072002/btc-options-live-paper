"""A made-up Bitcoin market, for tests and for the demo. `edge` makes price follow the orders; 0 means it does not."""
from __future__ import annotations

from math import exp, sqrt
from pathlib import Path

import numpy as np

from .engine import Engine
from .feeds import PERP
from .forecast import History
from .market import BTC, Asset, Mark, OptionTrade, Quote, Trade
from .options import YEAR, Contract, price
from .report import write
from .settings import Settings
from .together import Book, write_all

SIZE = {"delta": 0.6, "binance": 2.5, "bybit": 3.0, "okx": 2.0, "deribit": 0.8, "coinbase": 1.2, "kraken": 0.5}


def history(end: float, minutes: int, last: float, rng, vol: float, edge: float = 0.0) -> History:
    ts = np.arange(end - minutes * 60, end, 60.0)
    lively = np.exp(np.cumsum(rng.normal(0, 0.02, minutes)) * 0.3)
    lively /= lively.mean()
    lean = np.zeros(minutes)
    for i in range(1, minutes):
        lean[i] = 0.9 * lean[i - 1] + rng.normal(0, 0.44)
    sd = vol / sqrt(YEAR / 60) * lively
    r = rng.normal(0, 1, minutes) * sd + edge * np.r_[0, np.tanh(lean[:-1])] * sd
    c = np.exp(np.cumsum(r))
    c *= last / c[-1]
    o = np.r_[c[0], c[:-1]]
    w = np.abs(rng.normal(0, 0.5, (2, minutes))) * sd * c
    v = 3e6 * lively * np.exp(rng.normal(0, 0.4, minutes))
    return History(ts, o, np.maximum(o, c) + w[0], np.minimum(o, c) - w[1], c, v, v * (0.5 + 0.15 * np.tanh(lean)))


class Market:
    def __init__(self, start: float, seed: int = 1, edge: float = 0.0, spot: float = 90_000.0, vol: float = 0.45, iv: float = 0.45, asset: Asset = BTC):
        self.asset, self.step, self.oi = asset, asset.tick, 1e4
        self.rng, self.edge, self.vol, self.iv = np.random.default_rng(seed), edge, vol, iv
        self.now, self.spot, self.lean = start, spot, 0.0
        day = start // 86400 * 86400 + 43200
        self.expiries = [d for d in (day, day + 86400, day + 2 * 86400, day + 6 * 86400) if d > start]

    def contracts(self) -> list[Contract]:
        from datetime import datetime, timezone
        mid = round(self.spot / 500) * 500
        out = []
        for e in self.expiries:
            if e <= self.now:
                continue
            d = datetime.fromtimestamp(e, timezone.utc).strftime("%d%m%y")
            out += [Contract(f"{'C' if c else 'P'}-BTC-{k}-{d}", c, float(k), e) for k in range(mid - 3000, mid + 3001, 500) for c in (True, False)]
        return out

    def option_quote(self, c: Contract) -> Quote:
        p = max(1.0, price(self.spot, c.strike, (c.expiry - self.now) / YEAR, self.iv, c.call))
        h = max(1.0, 0.008 * p)
        return Quote(c.symbol, self.now, round(max(0.5, p - h), 1), 900, round(p + h, 1), 900)

    def second(self) -> list:
        """One second of the market."""
        g, out = self.rng, []
        self.now += 1
        self.lean = 0.997 * self.lean + g.normal(0, 0.077)
        sd = self.vol / sqrt(YEAR)
        for part in (0.0, 0.5):
            self.spot *= exp((g.normal(0, 1) * sd + self.edge * sd * np.tanh(self.lean) * 0.35) / sqrt(2))
            p, t = round(self.spot / self.step) * self.step, self.now + part
            tilt = 0.5 + 0.25 * np.tanh(self.lean) if self.edge else 0.5
            out.append(Quote(self.asset.perp, t, p - self.step, 1000 * tilt * g.uniform(0.6, 1.4), p + self.step, 1000 * (1 - tilt) * g.uniform(0.6, 1.4)))
        up = 0.5 + 0.2 * np.tanh(self.lean)
        burst = 6.0 if g.random() < 0.0004 or getattr(self, "_burst", 0) > self.now else 1.0
        if burst > 1 and getattr(self, "_burst", 0) <= self.now:
            self._burst = self.now + 45
        scale = 90_000 / self.spot
        for v, _ in self.asset.venues:
            size = SIZE.get(v, 0.5) * scale
            if g.random() < 0.6:
                out.append(Trade(v, self.now + 0.2, p, size * burst * g.lognormal(-0.7, 0.9) / 10, 1 if g.random() < up else -1))
        return out


def play(cfg: Settings, hours: float, edge: float, seed: int, folder: Path | None, start: float = 1_798_250_400.0, days: int = 40) -> dict | Engine:
    m, sellers = Market(start, seed, edge), np.random.default_rng(seed + 1000)
    en = Engine(cfg)
    h = history(start, days * 1440, m.spot, m.rng, m.vol, edge * 0.35)
    tail = slice(-9 * 1440, None)
    en.warm(History(*(getattr(h, k)[tail] for k in ("ts", "o", "h", "l", "c", "value"))), h)
    en.index = m.spot
    cs = m.contracts()
    for n in range(int(hours * 3600)):
        for e in m.second():
            en.on(e)
        en.index = m.spot
        if n % 1800 == 0:
            cs = m.contracts()
        if n % 5 == 0:
            for c in cs:
                if abs(c.strike / m.spot - 1) < 0.031 and c.expiry > m.now + 60:
                    en.on(m.option_quote(c))
        for s in en.desk.waiting:              # now and then somebody sells at the bid
            if sellers.random() < 0.01:
                en.on(OptionTrade(s, m.now + 0.5, en.chain[s].bid, float(np.ceil(sellers.lognormal(3.5, 1.2))), -1))
        en.step(m.now + 0.6)
    en.finish(m.now + 1)
    return en if folder is None else write(en, folder, hours, start, m.now, demo=True)


def play_all(cfg: Settings, hours: float, edge: float, seed: int, folder: Path | None, start: float = 1_798_250_400.0, days: int = 20) -> dict | Book:
    """All markets of the settings together, each made up on its own."""
    b, ms = Book(cfg), {}
    for i, (k, en) in enumerate(b.engines.items()):
        en.is_open = lambda now: True              # made-up prices know no weekend
        spot, vol = {"BTC": (90_000.0, 0.45), "GOLD": (3_600.0, 0.18), "SILVER": (43.0, 0.35)}[k]
        m = ms[k] = Market(start, seed * 10 + i, edge, spot, vol, asset=en.asset)
        h = history(start, days * 1440, m.spot, m.rng, m.vol, edge * 0.35)
        tail = slice(-9 * 1440, None)
        en.warm(History(*(getattr(h, x)[tail] for x in ("ts", "o", "h", "l", "c", "value"))), h)
        en.index, en.ends = m.spot, start + hours * 3600
    sellers, cs = np.random.default_rng(seed + 1000), []
    for n in range(int(hours * 3600)):
        for k, m in ms.items():
            en = b.engines[k]
            for e in m.second():
                en.on(e)
            if n % 30 == 0:
                m.oi *= exp(m.rng.normal(0, 0.001))
                en.on(Mark(en.asset.perp, m.now, m.spot, None, m.oi))
            if en.asset.options:
                en.index = m.spot
                if n % 1800 == 0:
                    cs = m.contracts()
                if n % 5 == 0:
                    for c in cs:
                        if abs(c.strike / m.spot - 1) < 0.031 and c.expiry > m.now + 60:
                            en.on(m.option_quote(c))
                for s in en.desk.waiting:
                    if sellers.random() < 0.01:
                        en.on(OptionTrade(s, m.now + 0.5, en.chain[s].bid, float(np.ceil(sellers.lognormal(3.5, 1.2))), -1))
            en.step(m.now + 0.6)
    for en in b.engines.values():
        en.finish(start + hours * 3600 + 1)
    return b if folder is None else write_all(b, folder, hours, start, start + hours * 3600)
