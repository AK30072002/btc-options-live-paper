"""The watcher must judge fairly: only what was known at that second counts as a warning, and it must never lean on the running test."""
import json
from pathlib import Path

import numpy as np
import pytest

from btcopt.setups import SETUPS
from watcher import archive, cases, moves, news, notes
from watcher.chart import Bar, Chart, pattern, shape

T0 = 1798354800.0


def rows(close, t0=T0, wide=0.0):
    o, out = close[0], []
    for i, c in enumerate(close):
        out.append([t0 + 60 * i, o, max(o, c) + wide, min(o, c) - wide, c, 1e5])
        o = c
    return out


def path(seed=1, n=3000, p=50000.0, step=15.0):
    return p + np.cumsum(np.random.default_rng(seed).normal(0, step, n))


def case(**k):
    d = dict(market="BTC", setup="swing", side=1, ts=T0 + 60 * 2000, price=50000.0, stop=200.0, target=500.0, until=T0 + 60 * 2480, cost=47.0)
    return cases.Case(**(d | k))


def market(minutes=()):
    return dict(events=[], now=[], positions={}, tracks=[], minutes=list(minutes), flow={}, snaps={}, candles=[], last=0.0)


def test_nothing_later_is_used():
    c = path()
    ts = T0 + 60 * 2000
    cut = [r for r in rows(c) if r[0] + 60 <= ts]
    wild = rows(np.r_[c[:2000], c[2000:] * 3])
    a, b = Chart(cut), Chart(wild)
    p = float(c[1999])
    for tf in ("5m", "15m", "1h", "4h"):
        assert a.frame(tf, ts, p) == b.frame(tf, ts, p)
    assert a.moved(ts, p, 240) == b.moved(ts, p, 240) and a.turns(ts, p) == b.turns(ts, p)
    x, y = case(ts=ts, price=p), case(ts=ts, price=p)
    cases.look(x, a, archive.Orders(market()), [])
    cases.look(y, b, archive.Orders(market()), [])
    assert x.warn == y.warn and x.facts == y.facts


def test_candles_as_they_stood():
    ch = Chart(rows([100.0, 101, 102, 99, 98, 97, 103]))
    b = ch.frame("5m", T0 + 60 * 6 + 30, 105.0)
    assert [x.start for x in b] == [T0, T0 + 300] and b[-1].close == 105.0 and b[-1].high == 105.0 and b[-1].open == 98.0
    assert b[0] == Bar(T0, 100.0, 102.0, 98.0, 98.0)


def after(ups, **k):
    """A quiet chart, then the given closes after the signal."""
    c = case(**k)
    ch = Chart(rows(np.r_[50000 + 5 * np.sin(np.arange(2000)), ups]))
    return c, ch


@pytest.mark.parametrize("ups, move, end, want", [
    ([50100] * 5 + [50510] * 300, 500.0, 6, "right"),
    ([49900] * 5 + [49790] * 5 + [49400] * 300, -210.0, 7, "wrong"),
    ([49900] * 5 + [49790] * 5 + [50000] * 20 + [50520] * 280, -210.0, 7, "shaken"),
    ([50300] * 5 + [49790] * 5 + [49700] * 300, -210.0, 7, "turned"),
    ([50030] * 300, 30.0, 200, "costs"),
    ([49950] * 300, -50.0, 200, "nothing"),
])
def test_how_it_ended(ups, move, end, want):
    c, ch = after(ups, move=move)
    c.end = c.ts + 60 * end
    if want in ("costs", "nothing"):
        c.until = c.end
    cases.look(c, ch, archive.Orders(market()), [])
    cases.judge(c, ch, c.end + 4 * 3600 + 60)
    assert c.result == want
    assert c.flip is not None
    assert c.flip > 0 if want == "wrong" else True


def test_closed_too_early():
    c, ch = after([49950] * 30 + [50510] * 270, side=1)
    cases.look(c, ch, archive.Orders(market()), [])
    c.trade = dict(counts=True, exit_ts=c.ts + 600, net=-85.0, gross=93.0, reason="the 15m and 1h trend turned", best=20.0)
    cases.judge(c, ch, c.ts + 5 * 3600)
    assert c.result == "early" and "reached the target 2" in c.told


def test_too_early_to_say():
    c, ch = after([49900] * 5 + [49790] * 30, move=-210.0)
    c.end = c.ts + 420
    cases.look(c, ch, archive.Orders(market()), [])
    cases.judge(c, ch, c.end + 600)
    assert c.result == "wait"


def test_warnings_of_a_buy_in_a_falling_market():
    fall = np.r_[50000 + 8 * np.sin(np.arange(1760)), 50000 - 4 * np.arange(240)]
    c = case(price=float(fall[-1]), why="1h sideways, 4h sideways; 15m sweep of the last low; 5m entry")
    cases.look(c, Chart(rows(fall)), archive.Orders(market()), [dict(ts=c.ts - 60, title="US CPI", source="Calendar", markets=["BTC"], planned=True), dict(ts=c.ts - 60, title="up", source="x", markets=["BTC"], planned=False, tone=dict(BTC=1))])
    assert {"move4h", "move1h", "candle", "weak", "sideways", "event"} <= set(c.warn) and "news" not in c.warn
    c.result = "wrong"
    assert cases.cause(c)[0] == "move4h"
    s = case(price=float(fall[-1]), side=-1)
    cases.look(s, Chart(rows(fall)), archive.Orders(market()), [])
    assert not {"move4h", "move1h", "candle", "weak"} & set(s.warn) and "late" in s.warn


def test_state_twice_changes_nothing():
    v = dict(first=T0, last=T0 + 1800, trades=1, bought=1, sold=1, b=[[int(T0) + 5 * i, 100, 50, 1, 1] for i in range(360)])
    say = f"{SETUPS['swing']} up (live candle) at 50,000: 1h up, 4h up; heavy selling did not move price; 5m entry; not taken: too far; really"
    e = dict(last=T0 + 1800, events=[dict(ts=T0 + 1200, kind="signal", text=say)], minutes=[], venues=dict(delta=v), desk=dict(positions=[]),
             tracks=[dict(of=1, kind=k, setup="swing", side=q, ts=T0 + 1200, price=50000, stop=100, target=300, until=T0 + 9000, cost=47, end=0.0, move=0.0) for k, q in (("signal", 1), ("flip", -1), ("near", 1))])
    st = dict(tag="week-1", began=T0, hours=168, over=False, engines={k: e for k in ("BTC", "GOLD", "SILVER")})
    a = archive.empty()
    archive.add_state(a, st, "- Bitcoin now: trend up (1h up).")
    one = json.dumps(a)
    archive.add_state(a, st, "- Bitcoin now: trend up (1h up).")
    assert json.dumps(a) == one
    m = a["markets"]["BTC"]
    assert m["snaps"][str(T0 + 1200)]["all"] == [[1200, 600], [6000, 3000], [18000, 9000]] and m["flow"][str(int(T0))] == [1200, 600]
    c = cases.collect(a)[0]
    assert c.refused == "too far; really" and c.why.startswith("1h up") and not c.account
    with pytest.raises(SystemExit):
        archive.add_state(a, st | dict(tag="week-2"))


def test_large_moves():
    c = np.r_[np.linspace(50000, 50600, 60), np.linspace(50600, 50000, 60), np.linspace(50000, 50050, 60), np.linspace(50050, 49500, 60)]
    m = moves.find(Chart(rows(c)), "BTC", T0)
    assert [x.side for x in m] == [1, -1] and not m[-1].done and m[0].done
    assert not moves.find(Chart(rows(50000 + 100 * np.sin(np.arange(600) / 30))), "BTC", T0)


def test_news():
    xml = b"""<rss><channel><title>x</title>
    <item><title><![CDATA[Bitcoin slides as <b>Fed</b> rate hike | bets [grow]]]></title><link>https://a.b/c?utm=1</link><pubDate>Mon, 28 Dec 2026 01:41:23 +0000</pubDate></item>
    <item><title>US asked Iran for direct talks</title><link>javascript:alert(1)</link><pubDate>2026-12-28 02:42:20</pubDate></item>
    <item><title>A new game</title><link>https://a.b/d</link><pubDate>Mon, 28 Dec 2026 01:41:23 +0000</pubDate></item></channel></rss>"""
    a, b = news.parse(xml, "x")
    assert a["title"] == "Bitcoin slides as Fed rate hike bets grow" and a["link"] == "https://a.b/c" and a["tone"]["BTC"] == -1 and b["link"] == "" and b["tone"] == dict(BTC=1, GOLD=-1, SILVER=-1)
    assert b["ts"] - a["ts"] == 3657
    e = news.events(json.dumps([dict(title="CPI m/m", country="USD", date="2026-12-29T08:30:00-05:00", impact="High", forecast="0.2%", previous=""), dict(title="x", country="JPY", date="2026-12-29T08:30:00-05:00", impact="High")]).encode())
    assert len(e) == 1 and e[0]["title"] == "US CPI m/m (forecast 0.2%)" and e[0]["planned"]

    def broken(url):
        raise OSError
    z = archive.empty()
    assert len(news.add(z, 1798430000, broken)) == len(news.FEEDS) + 1


def test_words():
    assert "bought back" in shape(Bar(0, 100, 101, 90, 100.5), 10) and "full body" in shape(Bar(0, 100, 110, 100, 110), 10)
    assert pattern([Bar(0, 1, 2, 0, 1)] * 2 + [Bar(0, 100, 101, 95, 96), Bar(1, 96, 104, 95.5, 103)]) == "rising engulfing candle"
    r = cases.reasons("1h up, 4h sideways; 15m sweep of the last low, heavy selling did not move price; 5m entry", 1)
    assert len(r) == 2 and r[0].startswith("15m: price went past the last candle's low") and "not go down" in r[1]


def test_luck():
    rng = np.random.default_rng(5)
    done = []
    for i in range(400):
        c = case(ts=T0 + 3600 * i, end=1.0)
        if i % 2:
            c.warn["late"] = "x"
        if rng.random() < 0.5:
            c.warn["quiet"] = "x"
        c.move = 500.0 if rng.random() < (0.1 if i % 2 else 0.5) else -200.0
        done.append(c)
    w = {r["key"]: r for r in notes.warnings(done)}
    assert w["late"]["luck"] < 0.003 and notes._says(w["late"]) == "worse with it, quite clear" and notes._says(w["quiet"]) == "could be luck"


def test_it_cannot_touch_the_test():
    root = Path(__file__).parents[1]
    code = "".join(p.read_text() for p in (root / "src/watcher").glob("*.py"))
    assert "dispatches" not in code and "subprocess" not in code and "websockets" not in code and "/orders" not in code
