"""btc check | btc run --hours 12 | btc demo | btc report"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import median

from . import feeds, report
from .engine import Engine
from .market import VENUES, Mark, Quote, Trade
from .settings import Settings

log = logging.getLogger("btcopt")


class Run:
    """One test: a folder that holds its state, so that a restart carries on where it stopped."""

    def __init__(self, cfg: Settings, folder: Path, hours: float):
        self.cfg, self.folder, self.hours = cfg, folder, hours
        folder.mkdir(parents=True, exist_ok=True)
        self.state = folder / "state.json"
        self.engine = Engine(cfg)
        self.began = time.time()
        self.status = feeds.Status()
        self.rest, self.socket, self.trades = feeds.REST, feeds.SOCKET, dict(feeds.TRADES)
        self.binance = feeds.BINANCE
        self.expiries: list[str] = []
        self.latest = "{}"         # what the live page shows
        self.late: deque[float] = deque(maxlen=300)
        self.shift = 0.0           # how far this computer's clock is ahead of the exchange's

    @property
    def ends(self) -> float:
        return self.began + self.hours * 3600

    def save(self, over: bool = False) -> None:
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(began=self.began, hours=self.hours, over=over, engine=self.engine.dump()), default=report._plain))
        tmp.replace(self.state)

    def on(self, e: Trade | Quote | Mark) -> None:
        if isinstance(e, Quote) and e.symbol == feeds.PERP:
            self.late.append(time.time() - e.ts)
        self.engine.on(e)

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
        recent = feeds.candles(now, 9 * 1440, self.rest)
        try:
            market = feeds.binance_candles(now, self.cfg.history_days * 1440, self.binance)
        except ConnectionError as x:
            print(f"Binance history is not available ({x}); using Delta's own candles.")
            market = feeds.candles(now, self.cfg.history_days * 1440, self.rest)
        self.engine.warm(recent, market)
        if old:
            self.engine.load(old["engine"])
        self.refresh_chain()
        s, q = self.engine.start_odds, self.engine.vol.quality
        print(f"Starting odds measured on {s.checks:,} past moments" + (f"; right {s.right:.1%} of the time on the part kept aside." if s.right else "."))
        if q:
            print(f"Movement forecast: error {q['forecast_error']:.3f}, against {q['last_half_hour_error']:.3f} for the last half hour alone.")

    def refresh_chain(self) -> bool:
        """True if the list of expiries has changed."""
        cs, ev = feeds.chain(self.rest)
        now = time.time()
        for e in ev:
            self.engine.on(e)
        far = sorted({(c.expiry, c.symbol.split("-")[-1]) for c in cs if c.expiry - now > self.cfg.min_hours_left * 3600})
        held = {p.symbol.split("-")[-1] for p in self.engine.desk.live}
        new = [x for _, x in far][: self.cfg.expiries]
        new += sorted(held - set(new))
        changed, self.expiries = new != self.expiries, new
        return changed

    async def go(self, port: int | None) -> dict:
        en, again = self.engine, asyncio.Event()
        jobs = [asyncio.create_task(feeds.listen("delta", self.socket, [], feeds.delta, None, self.on, self.status, again, lambda: feeds.delta_hello(self.expiries)))]
        jobs += [asyncio.create_task(feeds.listen(n, u, h, p, ping, self.on, self.status)) for n, (u, h, p, ping) in self.trades.items()]
        web = None
        if port:
            from .web import serve
            web = serve(self, port)
            print(f"Live page: http://127.0.0.1:{port}")
        print(f"Running until {report.ist(self.ends)} India time. Leave this window open and the computer awake.", flush=True)
        saved = told = asked = drawn = time.time()
        try:
            while time.time() < self.ends:
                await asyncio.sleep(0.1)
                now = time.time()
                en.step(self.clock())
                if web and now - drawn > 1:
                    drawn = now
                    self.latest = json.dumps(en.view() | dict(began=self.began, ends=self.ends, state=self.status.state), default=report._plain)
                if now - saved > 15:
                    saved = now
                    self.save()
                if now - told > 300:
                    told = now
                    self.tell()
                    report.write(en, self.folder, self.hours, self.began, now)
                if now - asked > 600:
                    asked = now
                    try:
                        if await asyncio.to_thread(self.refresh_chain):
                            again.set()
                    except ConnectionError as x:
                        log.warning("option list: %s", x)
        finally:
            for j in jobs:
                j.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            self.save()
            if web:
                web.shutdown()
        return self.end(self.clock())

    def end(self, now: float) -> dict:
        self.engine.finish(now)
        s = report.write(self.engine, self.folder, self.hours, self.began, now)
        self.save(over=True)
        return s

    def tell(self) -> None:
        en, d = self.engine, self.engine.desk
        up = [VENUES[v] for v in en.board.ready(time.time())]
        px = f"{en.price:,.0f}" if en.price else "no price yet"
        live, closed = d.results("live"), d.results("closed")
        print(f"{report.ist(time.time(), '%H:%M')}  Bitcoin {px}  account {report.rs(d.cash, False)}  live {len(live)} trades {report.rs(sum(p.net for p in live))}, finished {len(closed)} "
              f"{report.rs(sum(p.net for p in closed))}, open {len(d.live)}, exchanges {len(up)} of {len(VENUES)}", flush=True)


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
        run.began = old["began"]
        run.engine.load(old["engine"])
        run.end(run.engine.last)
        print(f"The test that began at {report.ist(run.began)} did not run to its end. Its report: {f.parent / 'report.html'}")
    return base / datetime.now().strftime("%Y%m%d-%H%M%S")


def awake(seconds: float) -> subprocess.Popen | None:
    """Asks Linux or macOS not to fall asleep while the test runs."""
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


async def _check(seconds: float) -> int:
    got: dict[str, list] = {}
    st = feeds.Status()
    cs, _ = feeds.chain()
    now = time.time()
    exps = sorted({(c.expiry, c.symbol.split("-")[-1]) for c in cs if c.expiry > now})
    print(f"Option chain: {len(cs)} contracts, {len(exps)} expiries, nearest {report.ist(exps[0][0])}")

    def keep(e) -> None:
        k = f"{e.venue} trades" if isinstance(e, Trade) else "delta quotes" if isinstance(e, Quote) else "delta marks"
        got.setdefault(k, []).append(e)

    jobs = [feeds.listen("delta", feeds.SOCKET, [], feeds.delta, None, keep, st, None, lambda: feeds.delta_hello([x for _, x in exps[:2]]))]
    jobs += [feeds.listen(n, u, h, p, g, keep, st) for n, (u, h, p, g) in feeds.TRADES.items()]
    ts = [asyncio.create_task(j) for j in jobs]
    await asyncio.sleep(seconds)
    for t in ts:
        t.cancel()
    await asyncio.gather(*ts, return_exceptions=True)
    for k in ["delta quotes", "delta marks"] + [f"{v} trades" for v in VENUES]:
        x = got.get(k, [])
        print(f"{k:18s} {len(x):6d}  {x[-1] if x else st.state.get(k.split()[0], 'nothing received')}")
    need = got.get("delta quotes") and any(isinstance(e, Quote) and e.symbol == feeds.PERP for e in got["delta quotes"]) and any(e.symbol != feeds.PERP for e in got["delta quotes"])
    marks = any(isinstance(e, Mark) and e.spot > 0 for e in got.get("delta marks", []))
    ok = bool(need and marks and sum(bool(got.get(f"{v} trades")) for v in VENUES) >= 2)
    print("Ready." if ok else "Not ready: Delta quotes, the index price and at least two exchanges are needed.")
    return 0 if ok else 1


def publish(folder: Path) -> None:
    """Sends only the report to the `results` branch of this repository, with your own git login."""
    at, folder = Path.cwd(), folder.resolve()
    git = lambda *a, **k: subprocess.run(["git", *a], cwd=at, check=True, capture_output=True, text=True, **k).stdout.strip()  # noqa: E731
    try:
        tree = "".join(f"100644 blob {git('hash-object', '-w', str(folder / f))}\t{f}\n" for f in ("report.html", "report.json"))
        t = git("mktree", input=tree)
        c = git("commit-tree", t, "-m", f"Report {report.ist(time.time())}")
        git("push", "-f", "origin", f"{c}:refs/heads/results")
        print("The report is on GitHub, in the branch `results`.")
    except (subprocess.CalledProcessError, FileNotFoundError) as x:
        print("The report could not be sent to GitHub; it is still in", folder, "-", getattr(x, "stderr", x))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="btc", description="Paper trading of Bitcoin options on live prices. It cannot place real orders.")
    ap.add_argument("--settings", default="config/settings.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="try every live feed for half a minute")
    c.add_argument("--seconds", type=float, default=30)
    r = sub.add_parser("run", help="the live test")
    r.add_argument("--hours", type=float, default=12)
    r.add_argument("--port", type=int, default=8060)
    r.add_argument("--fresh", action="store_true", help="start again instead of carrying on with a test that was interrupted")
    r.add_argument("--push", action="store_true", help="send the report to GitHub when the test ends")
    d = sub.add_parser("demo", help="a made-up market, to see how it looks")
    d.add_argument("--hours", type=float, default=12)
    d.add_argument("--edge", type=float, default=0.0)
    d.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = Settings.load(a.settings)
    if a.cmd == "check":
        return asyncio.run(_check(a.seconds))
    if a.cmd == "demo":
        from .sim import play
        folder = Path(cfg.data_dir) / "demo"
        s = play(cfg, a.hours, a.edge, a.seed, folder)
    else:
        folder = pick(cfg, a.fresh)
        run, guard = Run(cfg, folder, a.hours), None
        run.prepare()
        try:
            guard = awake(run.ends - time.time())
            s = asyncio.run(run.go(a.port or None))
        except KeyboardInterrupt:
            print("\nStopped. Start the same command again to carry on.")
            return 1
        finally:
            if guard:
                guard.terminate()
    print("\n" + "\n".join(s["verdict"]) + f"\n\nReport: {folder / 'report.html'}")
    if a.cmd == "run" and a.push:
        publish(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
