"""btc check | btc run --hours 12 | btc demo | btc report"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from statistics import median

from . import feeds, report
from .engine import Engine
from .market import ASSETS, Asset, Depth, Mark, OptionTrade, Quote, Trade, with_binance_futures
from .options import parse_symbol
from .settings import Settings
from .together import Book, markdown_all, write_all

log = logging.getLogger("btcopt")


class Run:
    """One test: a folder that holds its state, so that a restart carries on where it stopped."""

    def __init__(self, cfg: Settings, folder: Path, hours: float, tag: str = "", part: float | None = None, send: float | None = None):
        """tag names a test that several computers carry on in turn, part is the hours this one gives, send the minutes between reports to GitHub."""
        self.cfg, self.folder, self.hours, self.tag, self.send = cfg, folder, hours, tag, send
        self.leave_at = time.time() + part * 3600 if part else float("inf")
        self.over = False
        self.faults = 0
        self.socket_trades: set[str] = set()      # markets for which Delta's socket has started to send trades, so its list is no longer needed
        folder.mkdir(parents=True, exist_ok=True)
        self.state = folder / "state.json"
        self.book = Book(cfg)
        self.engines = self.book.engines
        self.engine: Engine = next(iter(self.engines.values()))      # the first market, usually Bitcoin
        self.began = time.time()
        self.status = feeds.Status()
        self.rest, self.socket, self.binance, self.okx, self.bybit = feeds.REST, feeds.SOCKET, feeds.BINANCE, feeds.OKX, feeds.BYBIT
        self.sources = {k: feeds.sources(e.asset) for k, e in self.engines.items()}
        self.expiries: list[str] = []
        self.latest = "{}"         # what the live page shows
        self.late: deque[float] = deque(maxlen=300)
        self.shift = 0.0           # how far this computer's clock is ahead of the exchange's

    @property
    def ends(self) -> float:
        return self.began + self.hours * 3600

    def save(self, over: bool = False) -> None:
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(began=self.began, hours=self.hours, over=over, tag=self.tag, engines=self.book.dump()), default=report._plain))
        tmp.replace(self.state)

    def restore(self, old: dict, resume: float | None = None) -> None:
        self.began, self.hours = old["began"], old["hours"]
        self.book.load(old.get("engines") or {"BTC": old["engine"]}, resume)

    def on(self, k: str, e: Trade | Quote | Mark) -> None:
        en = self.engines[k]
        if en is self.engine and isinstance(e, Quote) and e.symbol == en.asset.perp:
            self.late.append(time.time() - e.ts)
        elif isinstance(e, Trade) and e.venue == "delta":
            self.socket_trades.add(k)
        en.on(e)

    def listed(self, k: str, e: Trade) -> None:
        if k not in self.socket_trades:
            self.engines[k].on(e)

    def clock(self) -> float:
        """The exchange's time. A clock on this computer that is seconds wrong would otherwise spoil every candle."""
        if len(self.late) >= 20:
            m = median(self.late)
            if abs(m - self.shift) > 2:
                self.shift = m if abs(m) > 2 else 0.0
                print(f"This computer's clock differs from the exchange's by {m:.0f} seconds; the test follows the exchange.", flush=True)
        return time.time() - self.shift

    def prepare(self) -> None:
        """Recent history for the chart, the starting odds and the forecast; then the option chain."""
        now = time.time()
        old = json.loads(self.state.read_text()) if self.state.exists() else None
        if old:
            self.began, self.hours = old["began"], old["hours"]
            print(f"Carrying on with the test that began at {report.ist(self.began)}.")
        print("Reading recent 1-minute candles…", flush=True)
        with ThreadPoolExecutor(2 * len(self.engines)) as pool:            # all markets at once: a hand-over then costs less time
            got = {k: pool.submit(self.read, en.asset, self.sources[k], now) for k, en in self.engines.items()}
        for k, en in self.engines.items():
            self.warm(en, self.sources[k], *got[k].result())
        if old:
            self.restore(old)
        else:
            self.began = time.time()
        for en in self.engines.values():
            en.ends = self.ends
        if self.engine.asset.options:
            self.use_chain(*feeds.chain(self.rest))

    def read(self, a: Asset, src: feeds.Sources, now: float) -> tuple:
        """Delta's recent candles, those of a larger exchange, and open interest."""
        market, interest = None, []
        recent = feeds.candles(now, 9 * 1440, self.rest, a)
        try:
            if src.binance:
                market = feeds.binance_candles(now, self.cfg.history_days * 1440, self.binance, src.binance)
            elif src.okx:
                market = feeds.okx_candles(now, 15 * 1440, src.okx, self.okx)
        except ConnectionError as x:
            print(f"{a.name}: no candles from the larger exchange ({x}); using Delta's own.")
        larger = market is not None and len(market) > 0
        try:
            interest = feeds.interest_before(a, now, self.rest)
        except (ConnectionError, KeyError, TypeError) as x:
            print(f"{a.name}: no history of open interest ({x})")
        return recent, market if larger else feeds.candles(now, self.cfg.history_days * 1440, self.rest, a), larger, interest

    def warm(self, en: Engine, src: feeds.Sources, recent, market, larger: bool, interest: list) -> None:
        a = en.asset
        en.warm(recent, market)
        if src.okx and larger:
            en.yesterday(market)
        en.interest_before(interest)
        s, q, lv = en.start_odds, en.vol.quality, en.levels
        print(f"{a.name}: starting odds from {s.checks:,} past moments" + (f", right {s.right:.1%} of the time on the part kept aside" if s.right else "") +
              (f"; movement forecast error {q['forecast_error']:.3f} against {q['last_half_hour_error']:.3f}" if q else "") +
              (f"; yesterday's value area {lv[0]:,.2f} to {lv[2]:,.2f}, most at {lv[1]:,.2f}" if lv else "; no value area for yesterday"), flush=True)

    def use_chain(self, cs: list, ev: list) -> bool:
        """True if the list of expiries has changed."""
        now = time.time()
        for e in ev:
            self.engine.on(e)
        for c in cs:
            if mine := self.engine.chain.get(c.symbol):
                mine.tick = c.tick
        far = sorted({(c.expiry, c.symbol.split("-")[-1]) for c in cs if c.expiry - now > self.cfg.min_hours_left * 3600})
        held = {p.symbol.split("-")[-1] for p in self.engine.desk.live}
        new = [x for _, x in far][: self.cfg.expiries]
        new += sorted(held - set(new))
        changed, self.expiries = new != self.expiries, new
        return changed

    async def go(self, port: int | None) -> dict:
        en, again = self.engine, asyncio.Event()
        jobs = [asyncio.create_task(j) for k, x in self.engines.items() for j in feed(x.asset, self.sources[k], partial(self.on, k), partial(self.listed, k), self.status, self.rest, self.socket, self.okx,
                                                                                            again if x.asset.options else None, lambda: self.expiries, self.bybit)]
        if en.asset.options:
            jobs.append(asyncio.create_task(feeds.poll_option_trades(lambda: en.desk.waiting, en.on, self.status, self.rest)))
        web = None
        if port:
            from .web import serve
            web = serve(self, port)
            print(f"Live page: http://127.0.0.1:{port}")
        print(f"Running until {report.ist(self.ends)} India time. Leave this window open and the computer awake.", flush=True)
        saved = told = asked = drawn = time.time()
        sent = saved - (self.send or 0) * 60 + 120          # the first report after two minutes shows that sending works
        sending: asyncio.Task | None = None
        try:
            if self.ends - self.leave_at < min(900, self.hours * 360):              # nobody else is needed for the last minutes
                self.leave_at = float("inf")
            while time.time() < min(self.ends, self.leave_at):
                await asyncio.sleep(0.1)
                now = time.time()
                self.step()
                if web and now - drawn > 1:
                    drawn = now
                    self.latest = json.dumps(en.view() | dict(began=self.began, ends=self.ends, state=self.status.state), default=report._plain)
                if now - saved > 15:
                    saved = now
                    self.save()
                if now - told > 300:
                    told = now
                    self.tell()
                    write_all(self.book, self.folder, self.hours, self.began, now)
                if self.send and now - sent > self.send * 60 and (sending is None or sending.done()):
                    sent = now
                    self.save()
                    self.files(write_all(self.book, self.folder, self.hours, self.began, now))
                    sending = asyncio.create_task(asyncio.to_thread(publish, self.folder, 1))
                if en.asset.options and now - asked > 600:
                    asked = now
                    try:
                        if self.use_chain(*await asyncio.to_thread(feeds.chain, self.rest)):
                            again.set()
                    except ConnectionError as x:
                        log.warning("option list: %s", x)
        finally:
            for j in jobs:
                j.cancel()
            await asyncio.gather(*jobs, *([sending] if sending else []), return_exceptions=True)
            self.save()
            if web:
                web.shutdown()
        if time.time() < self.ends:                 # this computer's part is over, the test is not
            s = write_all(self.book, self.folder, self.hours, self.began, time.time())
            self.files(s)
            return s
        return self.end(self.clock())

    def step(self) -> None:
        """One bad moment must not end a 12-hour test, but it is written down, and a lasting fault does stop it."""
        now = self.clock()
        for en in self.engines.values():
            try:
                en.step(now)
            except Exception as x:  # noqa: BLE001
                self.faults += 1
                log.exception("step")
                en.log(time.time(), "error", f"{type(x).__name__}: {x}")
                if self.faults > 50:
                    raise

    def files(self, s: dict) -> None:
        (self.folder / "README.md").write_text(markdown_all(s, self.over), encoding="utf-8")

    def end_late(self) -> dict:
        """The time ran out while nobody was watching. What is still open is closed at the last minute seen, at the price Delta recorded for it."""
        for en in self.engines.values():
            self._last_prices(en)
        return self.end(max(e.last for e in self.engines.values()))

    def _last_prices(self, en: Engine) -> None:
        now, a = en.last, en.asset
        en.price = feeds.price_at(a.perp, now, self.rest) or (en.minutes[-1][1] if en.minutes else None)
        if not a.options:
            if en.price and en.flip:
                en._both(Quote(a.perp, now, en.price - a.tick, 1e9, en.price + a.tick, 1e9))
            return
        for p in [p for p in en.desk.live if p.entry_ts]:
            c, m = parse_symbol(p.symbol), feeds.price_at(f"MARK:{p.symbol}", now, self.rest)
            if m:
                half = max((q.ask0 or q.buy) - (q.mid0 or q.buy_mid) for q in en.desk.live if q.entry_ts and q.symbol == p.symbol)      # the gap that stood when it was bought
                c.bid, c.ask, c.bid_size, c.ask_size, c.ts = max(m - half, 0.0), m + half, 1e9, 1e9, now
                en.chain[p.symbol] = c
                p.note = "; ".join(x for x in (p.note, "closed at the price Delta recorded") if x)

    def end(self, now: float) -> dict:
        for en in self.engines.values():
            en.finish(min(now, en.last + 60) if en.last else now)
        s = write_all(self.book, self.folder, self.hours, self.began, now)
        self.over = True
        self.save(over=True)
        self.files(s)
        return s

    def tell(self) -> None:
        now, parts = time.time(), []
        for en in self.engines.values():
            d = en.desk
            px = f"{en.price:,.{en.asset.digits}f}" if en.price else "no price yet"
            parts.append(f"{en.asset.name} {px} ({len(en.board.ready(now))} of {len(en.names)} exchanges, {sum(p.counts and bool(p.entry_ts) for p in d.done)} trades, {sum(p.counts for p in d.live)} open, {len(en.tracks) // 3} signals)")
        print(f"{report.ist(now, '%H:%M')}  account {report.rs(self.book.cash, False)}  " + "  ".join(parts), flush=True)


def feed(a: Asset, src: feeds.Sources, on, listed, st: feeds.Status, rest: str, socket: str, okx: str, again=None, expiries=lambda: [], bybit: str = feeds.BYBIT) -> list:
    """Every live line of one market."""
    tag = "" if a.options else f"{a.key} "
    jobs = [feeds.listen(f"{tag}delta", socket, [], partial(feeds.delta, perp=a.perp, lot=a.lot), None, on, st, again, lambda: feeds.delta_hello(expiries() if a.options else [], a.perp))]
    jobs.append(feeds.poll_trades(listed, st, rest, symbol=a.perp, lot=a.lot))
    jobs += [feeds.poll_trades(on, st, rest, 3.0, s, lot, v) for v, s, lot in src.also]
    for n, (u, h, p, ping) in src.sockets.items():
        if n == "okx" and not a.options:
            try:
                size = feeds.okx_size(h[0]["args"][0]["instId"], okx)
            except (ConnectionError, KeyError, IndexError):
                size = src.okx_size
            p = partial(p, size=size)
        jobs.append(feeds.listen(f"{tag}{n}", u, h, p, ping, on, st, quiet=60 if a.options else 900))
    if "binancef" in dict(a.venues):
        jobs.append(feeds.poll_binance_futures(on, st))
    jobs += [feeds.listen(f"{tag}{n}", u, h, p, ping, on, st, quiet=60 if a.options else 900) for n, u, h, p, ping in feeds.book_lines(a, socket, bybit)]
    return jobs


def pick(cfg: Settings, fresh: bool) -> Path:
    """The folder of the test that was interrupted, or a new one. Earlier tests are never overwritten."""
    base = Path(cfg.data_dir) / "runs"
    for f in sorted(base.glob("*/state.json"), reverse=True)[:1]:
        old = json.loads(f.read_text())
        if old.get("over"):
            break
        if not fresh and time.time() < old["began"] + old["hours"] * 3600:
            return f.parent
        run = Run(cfg, f.parent, old["hours"])           # its time is over, or a fresh start was asked for: write down what there is
        run.restore(old)
        run.end_late()
        print(f"The test that began at {report.ist(run.began)} did not run to its end. Its report: {f.parent / 'report.html'}")
    return base / datetime.now().strftime("%Y%m%d-%H%M%S")


def fetch(tag: str, base: Path, at: Path | None = None) -> Path:
    """Takes over the test with this name from the `results` branch, or gives an empty folder for a new one."""
    git = lambda *a: subprocess.run(["git", *a], cwd=at, check=True, capture_output=True, text=True).stdout  # noqa: E731
    folder = base / tag
    if (folder / "state.json").exists():
        return folder
    for n in range(5):
        try:
            if git("ls-remote", "--heads", "origin", "results").strip():       # an error here must never look like "nothing there"
                git("fetch", "--depth=1", "origin", "results")
                if "state.json" in git("ls-tree", "--name-only", "FETCH_HEAD").split():
                    s = git("show", "FETCH_HEAD:state.json")
                    if json.loads(s).get("tag") == tag:
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / "state.json").write_text(s)
            return folder
        except subprocess.CalledProcessError as x:
            print("GitHub did not answer:", x.stderr.strip()[-200:], flush=True)
            time.sleep(5 * 2 ** n)
    raise SystemExit("The state of the test could not be read from GitHub. Nothing was changed.")


def awake(seconds: float) -> subprocess.Popen | None:
    """Asks the computer not to fall asleep while the test runs."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # until this program ends
        print("The computer will stay awake by itself until the test ends. Do not close the lid.")
        return None
    n = str(int(seconds) + 60)
    for cmd in (["systemd-inhibit", "--what=idle:sleep", "--who=btc", "--why=12-hour paper test", "sleep", n], ["caffeinate", "-i", "-t", n]):
        if shutil.which(cmd[0]):
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
            time.sleep(0.5)
            if p.poll() is None:
                print("The computer will stay awake by itself until the test ends. Do not close the lid.")
                return p
    print("Please switch off automatic sleep yourself until the test ends.")
    return None


def _markets() -> int:
    """Which gold and silver contracts each exchange has, with today's activity."""
    metal = ("XAU", "XAG", "PAXG", "XAUT", "SLV", "GOLD", "SILVER")
    has = lambda s: any(m in str(s).upper() for m in metal)  # noqa: E731

    def show(name: str, url: str, rows, line) -> None:
        try:
            got = [r for r in rows(feeds.get(url, 2)) if has(r)]
            print(f"== {name}: {len(got)}")
            for r in got[:14]:
                print("  ", line(r))
        except Exception as x:  # noqa: BLE001
            print(f"== {name}: {x}")

    pick = lambda r, *k: {x: r.get(x) for x in k}  # noqa: E731
    show("Delta products", f"{feeds.REST}/v2/products?contract_types=perpetual_futures&page_size=1000", lambda d: d["result"],
         lambda r: pick(r, "symbol", "description", "contract_value", "contract_unit_currency", "tick_size", "taker_commission_rate", "maker_commission_rate", "state", "trading_status"))
    show("Delta tickers", f"{feeds.REST}/v2/tickers?contract_types=perpetual_futures", lambda d: d["result"], lambda r: pick(r, "symbol", "close", "spot_price", "turnover_usd", "oi", "oi_value_usd", "funding_rate", "quotes"))
    show("Delta options on metals", f"{feeds.REST}/v2/tickers?contract_types=call_options&underlying_asset_symbols=XAUT,PAXG", lambda d: d["result"], lambda r: pick(r, "symbol", "turnover_usd", "quotes"))
    show("Binance spot", "https://data-api.binance.vision/api/v3/ticker/24hr", lambda d: d, lambda r: pick(r, "symbol", "lastPrice", "quoteVolume", "count"))
    show("OKX swaps", "https://www.okx.com/api/v5/market/tickers?instType=SWAP", lambda d: d["data"], lambda r: pick(r, "instId", "last", "volCcy24h"))
    show("Bybit linear", "https://api.bybit.com/v5/market/tickers?category=linear", lambda d: d["result"]["list"], lambda r: pick(r, "symbol", "lastPrice", "turnover24h"))
    show("Kraken", "https://api.kraken.com/0/public/AssetPairs", lambda d: list(d["result"].values()), lambda r: pick(r, "wsname"))
    show("Coinbase", "https://api.exchange.coinbase.com/products", lambda d: d, lambda r: pick(r, "id", "status"))
    show("Deribit", "https://www.deribit.com/api/v2/public/get_instruments?currency=any&kind=future", lambda d: d["result"], lambda r: pick(r, "instrument_name", "contract_size"))
    for s in ("XAUTUSD", "PAXGUSD", "SLVONUSD"):
        try:
            r = feeds.get(f"{feeds.REST}/v2/trades/{s}", 2)["result"]
            a, b = float(r[0]["timestamp"]), float(r[-1]["timestamp"])
            print(f"{s}: latest {len(r)} trades cover {(a - b) / 1e6:.0f} seconds, newest {report.ist(a / 1e6)}")
            now = int(time.time())
            for p in ("", "MARK:", "OI:"):
                c = feeds.get(f"{feeds.REST}/v2/history/candles?resolution=1m&symbol={p}{s}&start={now - 1800}&end={now}", 2)["result"] or []
                print(f"   {p or 'price'} candles in 30 minutes: {len(c)}; {json.dumps(c[:1])}")
        except Exception as x:  # noqa: BLE001
            print(s, x)
    return 0


async def _raw(seconds: float) -> int:
    """What Delta really sends, word for word: the number of messages of each kind and the first two of each."""
    import websockets

    try:
        r = feeds.get(f"{feeds.REST}/v2/trades/{feeds.PERP}")["result"]
        print(f"REST: {len(r)} latest trades, for example {json.dumps(r[:2])}")
    except ConnectionError as x:
        print("REST trades:", x)
    n: dict[str, int] = {}
    async with websockets.connect(feeds.SOCKET, max_size=2 ** 24, close_timeout=2) as w:
        for h in feeds.delta_hello([]):
            print("sent", json.dumps(h))
            await w.send(json.dumps(h))
        end = time.time() + seconds
        while time.time() < end:
            try:
                m = await asyncio.wait_for(w.recv(), 5)
            except TimeoutError:
                continue
            try:
                k = str(json.loads(m).get("type"))
            except (ValueError, AttributeError):
                k = "not an object"
            n[k] = n.get(k, 0) + 1
            if n[k] <= 2:
                print(k, "->", str(m)[:900])
    print(n)
    return 0


async def _books(seconds: float, markets: str, at: Path) -> int:
    """Listens to the order books and trades for a while and keeps them in a file, so that the wall watcher can be tried on real ones."""
    import gzip

    st, n, first = feeds.Status(), {}, {}
    at.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(at, "wt") as f:
        def keep(k: str, e) -> None:
            if isinstance(e, Depth):
                row = [k, "D", e.venue, round(e.ts, 3), int(e.fresh), e.bids, e.asks]
                if e.fresh:
                    b, a = [p for p, _ in e.bids], [p for p, _ in e.asks]
                    print(f"{k} {e.venue}: complete book, {len(b)} + {len(a)} prices, {min(b)} to {max(b)} and {min(a)} to {max(a)}", flush=True)
            elif isinstance(e, Trade):
                row = [k, "T", e.venue, round(e.ts, 3), e.price, e.btc, e.side]
            elif isinstance(e, Quote) and e.symbol == ASSETS[k].perp:
                row = [k, "Q", "delta", round(e.ts, 3), e.bid, e.bid_size, e.ask, e.ask_size]
            else:
                return
            key = (k, row[1], row[2])
            n[key] = n.get(key, 0) + 1
            first.setdefault(key, time.time() - e.ts)
            f.write(json.dumps([round(time.time(), 3), *row]) + "\n")

        jobs = []
        for k in (x.strip() for x in markets.split(",")):
            a = ASSETS[k]
            jobs += feed(a, feeds.sources(a), partial(keep, k), partial(keep, k), st, feeds.REST, feeds.SOCKET, feeds.OKX)
            if not jobs:
                return 1
        ts = [asyncio.create_task(j) for j in jobs]
        await asyncio.sleep(seconds)
        for t in ts:
            t.cancel()
        await asyncio.gather(*ts, return_exceptions=True)
    for key, v in sorted(n.items()):
        print(*key, v, f"first one {first[key]:.2f} s late")
    print(", ".join(f"{k}: {v} ({st.drops.get(k, 0)} breaks)" for k, v in st.state.items()))
    print(f"{at}: {at.stat().st_size / 1e6:.1f} MB")
    return 0


async def _check(seconds: float, markets: str, futures: bool = False) -> int:
    st, got, ok = feeds.Status(), {}, True
    assets = {k: with_binance_futures(a) if futures else a for k, a in ASSETS.items()}
    cs, ev = feeds.chain()
    now, spot = time.time(), next((e.spot for e in ev if isinstance(e, Mark) and e.spot), 0.0)
    near = {c.symbol for c in sorted((c for c in cs if c.expiry > now + 3600), key=lambda c: (c.expiry, abs(c.strike - spot)))[:6]}
    exps = sorted({(c.expiry, c.symbol.split("-")[-1]) for c in cs if c.expiry > now})
    print(f"Option chain: {len(cs)} contracts, {len(exps)} expiries, nearest {report.ist(exps[0][0])}")

    def keep(k: str, e) -> None:
        what = f"{e.venue} book" if isinstance(e, Depth) else f"{e.venue} trades" if isinstance(e, Trade) else "option trades" if isinstance(e, OptionTrade) else "quotes" if isinstance(e, Quote) else "marks"
        got.setdefault((k, what), []).append(e)

    jobs = [feeds.poll_option_trades(lambda: near, partial(keep, "BTC"), st)]
    keys = [k.strip() for k in markets.split(",")]
    for k in keys:
        a = assets[k]
        jobs += feed(a, feeds.sources(a), partial(keep, k), partial(keep, k), st, feeds.REST, feeds.SOCKET, feeds.OKX, None, lambda: [x for _, x in exps[:2]])
    ts = [asyncio.create_task(j) for j in jobs]
    await asyncio.sleep(seconds)
    for t in ts:
        t.cancel()
    await asyncio.gather(*ts, return_exceptions=True)
    for k in keys:
        a = assets[k]
        q, m = [e for e in got.get((k, "quotes"), []) if e.symbol == a.perp], [e for e in got.get((k, "marks"), []) if e.symbol == a.perp]
        print(f"== {a.name}: {len(q)} quotes of {a.perp}, last {q[-1].bid if q else '-'} / {q[-1].ask if q else '-'}; open interest {m[-1].oi if m else '-'}")
        n = 0
        for v, label in a.venues:
            x = got.get((k, f"{v} trades"), [])
            n += bool(x)
            print(f"   {label:22s} {len(x):6d} trades  {x[-1] if x else ''}")
        for v in ("delta", "bybit"):
            x = got.get((k, f"{v} book"), [])
            d = next((e for e in x if e.fresh), None)
            print(f"   {v} order book: {len(x)} messages" + (f", {len(d.bids)} + {len(d.asks)} prices from {min(p for p, _ in d.bids):,} to {max(p for p, _ in d.asks):,}" if d and d.bids and d.asks else ""))
        ok &= bool(q) and (n >= 2 or not a.options)
    print(f"Option trades: {len(got.get(('BTC', 'option trades'), []))}. Lines: " + ", ".join(f"{k}: {v}" for k, v in st.state.items()))
    print("Ready." if ok else "Not ready: Delta's quotes for every market and at least two exchanges for Bitcoin are needed.")
    return 0 if ok else 1


def publish(folder: Path, tries: int = 5) -> bool:
    """Sends the report, and what is needed to carry on, to the `results` branch of this repository, with your own git login."""
    at, folder = Path.cwd(), folder.resolve()
    git = lambda *a, **k: subprocess.run(["git", *a], cwd=at, check=True, capture_output=True, text=True, **k).stdout.strip()  # noqa: E731
    try:
        tree = "".join(f"100644 blob {git('hash-object', '-w', str(folder / f))}\t{f}\n" for f in ("README.md", "report.html", "report.json", "state.json") if (folder / f).exists())
        t = git("mktree", input=tree)
        c = git("commit-tree", t, "-m", f"Report {report.ist(time.time())}")
        for n in range(tries):
            try:
                git("push", "-f", "origin", f"{c}:refs/heads/results")
                print("The report is on GitHub, in the branch `results`.", flush=True)
                return True
            except subprocess.CalledProcessError:
                if n == tries - 1:
                    raise
                time.sleep(5 * 2 ** n)
    except (subprocess.CalledProcessError, OSError) as x:
        print("The report could not be sent to GitHub; it is still in", folder, "-", getattr(x, "stderr", x), flush=True)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="btc", description="Paper trading of Bitcoin options, gold and silver on live prices. It cannot place real orders.")
    ap.add_argument("--settings", default="config/settings.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="try every live feed for half a minute")
    c.add_argument("--seconds", type=float, default=30)
    c.add_argument("--markets", action="store_true", help="list the gold and silver contracts of each exchange")
    c.add_argument("--raw", action="store_true", help="show Delta's messages word for word")
    c.add_argument("--books", metavar="FILE", help="keep the order books and trades of these seconds in a file")
    r = sub.add_parser("run", help="the live test")
    r.add_argument("--hours", type=float, default=12)
    r.add_argument("--port", type=int, default=8060)
    r.add_argument("--fresh", action="store_true", help="start again instead of carrying on with a test that was interrupted")
    r.add_argument("--push", action="store_true", help="send the report to GitHub when the test ends")
    r.add_argument("--tag", default="", help="carry on the test with this name from GitHub, or begin it")
    r.add_argument("--close", action="store_true", help="only write down the test of that name if its time is over; never begin one")
    r.add_argument("--early", action="store_true", help="with --close: also if its time is not over, because it was stopped on purpose")
    r.add_argument("--part", type=float, help="hand over after this many hours")
    r.add_argument("--send", type=float, help="send the report to GitHub every so many minutes")
    d = sub.add_parser("demo", help="a made-up market, to see how it looks")
    d.add_argument("--hours", type=float, default=12)
    d.add_argument("--edge", type=float, default=0.0)
    d.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = Settings.load(a.settings)
    if a.cmd == "check":
        if a.books:
            return asyncio.run(_books(a.seconds, cfg.markets, Path(a.books)))
        return _markets() if a.markets else asyncio.run(_raw(a.seconds) if a.raw else _check(a.seconds, cfg.markets, cfg.binance_futures))
    if a.cmd == "demo":
        from .sim import play_all
        folder = Path(cfg.data_dir) / "demo"
        s = play_all(cfg, a.hours, a.edge, a.seed, folder)
    else:
        folder = fetch(a.tag, Path(cfg.data_dir) / "runs") if a.tag else pick(cfg, a.fresh)
        run, guard = Run(cfg, folder, a.hours, a.tag, a.part, a.send), None
        if a.tag and run.state.exists():
            old = json.loads(run.state.read_text())
            if old["over"]:
                print("This test has already ended.")
                return 0
            if time.time() >= old["began"] + old["hours"] * 3600 or (a.close and a.early):
                run.restore(old)
                run.hours = min(run.hours, (max(e.last for e in run.engines.values()) - run.began) / 3600)
                s = run.end_late()
                print("\n".join(s["verdict"]))
                return 0 if publish(folder) else 1
        if a.close:
            print("There is no test with this name whose time is over.")
            return 1
        run.prepare()
        try:
            guard = None if os.environ.get("CI") else awake(run.ends - time.time())
            s = asyncio.run(run.go(a.port or None))
        except KeyboardInterrupt:
            print("\nStopped. Start the same command again to carry on.")
            return 1
        finally:
            if guard:
                guard.terminate()
    print("\n" + "\n".join(s["verdict"]) + f"\n\nReport: {folder / 'report.html'}")
    if a.cmd == "run" and a.push and not publish(folder):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
