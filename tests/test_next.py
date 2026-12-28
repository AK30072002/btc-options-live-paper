"""The next version: where, who and how long; the sweep of a level that many see; Binance Futures."""
import json
from dataclasses import replace

import numpy as np
from test_all import T0, climbing, view

from btcopt import feeds
from btcopt.crowd import Crowd, Profile
from btcopt.engine import Engine
from btcopt.forecast import History
from btcopt.market import BTC, GOLD, Quote, Trade, with_binance_futures
from btcopt.settings import Settings
from btcopt.steps import _hunt, because, find
from btcopt.together import Book


def test_much_volume_counts_only_where_one_side_led_and_price_stayed():
    p = Profile(step=50.0)
    for k in range(200):
        p.candle(49_340, 49_310, 60.0, 40.0)                  # 200 minutes, buyers lead
    for k in range(200):
        p.candle(49_640, 49_610, 50.0, 50.0)                  # as much and as long, but nobody leads
    for k in range(4):
        p.candle(49_940, 49_910, 1_000.0, 4_000.0)            # sellers unload while price rushes through
    got, = p.crowds()
    assert (got.side, got.low, got.high, got.minutes) == (1, 49_300, 49_350, 200) and round(got.lead, 2) == .2 and round(got.share, 2) == .33
    assert Profile.load(json.loads(json.dumps(p.dump()))) == p and Profile().crowds() == []


def test_orders_of_every_exchange_count_at_the_price_we_trade_against():
    e = Engine(Settings())
    e.on(Quote("BTCUSD", T0, 49_999, 5, 50_001, 5))
    e.on(Trade("coinbase", T0 + 1, 50_060.0, 2.0, 1))
    e.on(Trade("okx", T0 + 1, 49_990.0, 1.0, -1))
    (k, (b, s, _)), = e.who.rows.items()
    assert k == int(50_000 // e.who.step) and (b, s) == (100_120.0, 49_990.0)


def test_the_day_before_the_start_is_read_and_survives_a_new_computer():
    t = np.arange(T0 // 86400 * 86400 - 86400, T0 // 86400 * 86400 + 3600, 60)
    n, one = len(t), np.ones(len(t))
    h = History(t, one * 50_000, one * 50_010, one * 49_990, one * 50_000, one * 1000, one * 700)
    e = Engine(Settings())
    e.warm(h, h)
    assert sum(r[2] for r in e.who_before.rows.values()) >= 1440 and n and {c.side for c in e.who_before.crowds()} == {1}
    e.on(Quote("BTCUSD", float(t[-1] + 60), 49_999, 5, 50_001, 5))
    e.on(Trade("okx", float(t[-1] + 61), 50_000.0, 1.0, 1))
    f = Engine(Settings())
    f.warm(h, h)
    f.load(json.loads(json.dumps(e.dump(), default=float)))
    assert f.who == e.who and f.who_before == e.who_before


def test_back_where_buyers_committed_supports_and_sellers_there_take_a_level_away():
    m = climbing()
    q = replace(m.tf["15m"], fast=None)
    buyers, sellers = Crowd(1, 89_850.0, 89_920.0, .1, .15, 150), Crowd(-1, 89_850.0, 89_920.0, .1, -.15, 150)
    at = [(89_905.0, "today's most traded price")]
    has = lambda **k: find(climbing(**k), q, 1, "15m")[1]  # noqa: E731
    assert "back where buyers committed" in has(crowds=[buyers]) and "back where buyers committed" not in has(crowds=[sellers])
    assert "holds at today's most traded price" in has(marks=at) and "holds at today's most traded price" not in has(marks=at, crowds=[sellers])
    assert not because("back where buyers committed")


def floor(last, tail=()):
    """Price falls to about 49,300 twice, then `last` is the candle that is forming."""
    return view([49_600, 49_500, 49_400, 49_305, 49_420, 49_520, 49_440, 49_300, 49_380, 49_420, 49_360, *tail], 900, 100.0, last=last)


def test_the_sweep_of_a_floor_that_many_see_needs_the_small_high_to_break():
    tip, n = _hunt(floor((49_360, 49_440, 49_240, 49_435)), 1, 49_435.0, 100.0)
    assert (tip, n) == (49_240, 2)
    assert _hunt(floor((49_360, 49_365, 49_240, 49_350)), 1, 49_350.0, 100.0) is None         # back above the floor, but the small high of 49,425 stands
    assert _hunt(floor((49_360, 49_440, 49_290, 49_435)), 1, 49_435.0, 100.0) is None         # the floor was never taken out
    assert _hunt(floor((49_360, 49_440, 49_240, 49_435), (49_200, 49_360, 49_380, 49_390, 49_370)), 1, 49_435.0, 100.0) is None      # broken before, so nobody's stops are left there
    v = floor((49_360, 49_440, 49_240, 49_435))
    turned = replace(v, c=[replace(c, open=99_000 - c.open, high=99_000 - c.low, low=99_000 - c.high, close=99_000 - c.close) for c in v.c])
    assert _hunt(turned, -1, 99_000 - 49_435.0, 100.0) == (99_000 - 49_240, 2)
    assert because("15m sweep of a level touched 2 times, the small high broke") == ["sweep of a level"]


def test_binance_futures_only_when_switched_on():
    assert "binancef" not in feeds.sources(BTC).sockets and "binancef" not in Book(Settings(), "BTC").engines["BTC"].board.flows
    b = Book(Settings(binance_futures=True), "BTC,GOLD")
    a = b.engines["BTC"].asset
    url, _, read, _ = feeds.sources(a).sockets["binancef"]
    assert url.endswith("/market/ws/btcusdt@aggTrade") and "binancef" in a.futures and b.engines["GOLD"].asset is GOLD and with_binance_futures(GOLD) is GOLD
    t, = read({"e": "aggTrade", "T": 1798395879883, "s": "BTCUSDT", "p": "50209.8", "q": "0.5", "m": True})
    b.engines["BTC"].on(t)
    assert (t.venue, t.side) == ("binancef", -1) and b.engines["BTC"].board.flows["binancef"].sold > 25_000
    assert b.engines["BTC"].board.ready(t.ts) == []                                           # an exchange that sends nothing, or too little so far, does not count


def test_the_settings_for_india_are_the_same_rules_with_binance_futures():
    a, b = Settings.load("config/settings.toml"), Settings.load("config/india.toml")
    assert b.binance_futures and not a.binance_futures and replace(b, binance_futures=False) == a


def test_the_check_lists_binance_futures_when_it_is_switched_on(monkeypatch, capsys):
    import asyncio

    from btcopt import cli
    seen = []

    def feed(a, src, *k, **kw):
        seen.append(set(src.sockets))
        return []

    async def nothing():
        return None
    monkeypatch.setattr(cli, "feed", feed)
    monkeypatch.setattr(cli.feeds, "poll_option_trades", lambda *a: nothing())
    monkeypatch.setattr(cli.feeds, "chain", lambda: ([type("C", (), dict(expiry=4e9, strike=1.0, symbol="C-BTC-1-311299"))()], []))
    for on in (True, False):
        asyncio.run(cli._check(0, "BTC", on))
        assert ("Binance Futures" in capsys.readouterr().out) == on == ("binancef" in seen[-1])


def test_binance_futures_second_way_in():
    import asyncio

    from btcopt import feeds

    asked, got = [], []

    def look(url):
        asked.append(url)
        n = int(url.split("fromId=")[1]) if "fromId" in url else 10
        if len(asked) == 4:
            raise ConnectionError("https://fapi.binance.com/fapi/v1/aggTrades: HTTP Error 451: ")
        return [dict(a=i, p="50000.5", q="0.2", T=1798426500000 + i, m=i % 2 == 0) for i in range(n, n + 1 if len(asked) == 1 else n + 3)]
    st = feeds.Status()
    st.state["binancef"] = "reconnecting: TimeoutError"
    asyncio.run(asyncio.wait_for(feeds.poll_binance_futures(got.append, st, every=0.0, look=look), 5))
    assert [round((t.ts - 1798426500) * 1000) for t in got] == [11, 12, 13, 14, 15, 16] and [t.side for t in got] == [1, -1] * 3
    assert st.state["binancef trades"] == "Binance does not serve this place" and len(asked) == 4      # a refusal is final


def test_binance_futures_waits_while_the_stream_works():
    import asyncio

    from btcopt import feeds

    async def go():
        st, asked = feeds.Status(), []
        st.state["binancef"] = "connected"
        t = asyncio.create_task(feeds.poll_binance_futures(lambda e: None, st, look=asked.append))
        await asyncio.sleep(0.05)
        t.cancel()
        return asked
    assert asyncio.run(go()) == []
