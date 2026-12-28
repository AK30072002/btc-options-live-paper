"""Does the movement forecast of gold follow when the market opens on Monday? The frozen version of the program is asked, with candles up to four moments."""
import tempfile, time
from pathlib import Path
from btcopt import feeds, ideas
from btcopt.cli import Run
from btcopt.engine import Engine
from btcopt.market import GOLD, SILVER
from btcopt.options import endings
from btcopt.settings import Settings

cfg = Settings.load("rules/config/settings.toml")
run = Run(cfg, Path(tempfile.mkdtemp()), 1, "", None, None)
T = {"04:30": 1798412400, "05:31": 1798416069, "06:01": 1798417902, "07:14": 1798422294, "now": time.time()}
for a in (GOLD, SILVER):
    for name, now in T.items():
        src, en = feeds.sources(a), Engine(cfg, a)
        recent, *rest = run.read(a, src, now)
        run.warm(en, src, recent, *rest)
        p = float(recent.c[-1])
        sd = {h: 100 * (en.vol.move(now, now + h * 3600, p) or 0) for h in (1, 8, 72)}
        f5 = en.frames["5m"]
        lows = {}
        for k in ("1h", "4h"):
            c = list(en.frames[k].done)
            hi, lo = ideas._pivots([x.high for x in c], [x.low for x in c])
            lows[k] = sorted(round(p - c[i].low, 2) for i in lo if c[i].low < p)[:5]
        atr = sum(c.high - c.low for c in list(f5.done)[-14:]) / 14
        print(f"{a.name} {name}: price {p:.2f}, last candle {time.strftime('%H:%M', time.gmtime(recent.ts[-1] + 19800))}, one standard deviation 1h {sd[1]:.3f}%  8h {sd[8]:.3f}%  72h {sd[72]:.3f}%, 5m range {atr:.2f}, distance to lows {lows}")
        for stop in (1.5 * atr, 3 * atr):
            print("    stop %.2f:" % stop, ", ".join(f"target {r}x: {endings(now, now + 72 * 3600, stop, r * stop, sd[72] / 100 * p, 0.0, 6 * 3600.0).share(1):.0%}" for r in (2, 3, 4, 6)), flush=True)
