import asyncio
import json
import math
import re
import subprocess
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from btcopt import cli, feeds, ideas, report
from btcopt.desk import GONE, Desk
from btcopt.engine import Engine
from btcopt.forecast import VolForecast, fit_start
from btcopt.market import ASSETS, BTC, GOLD, SILVER, Board, Candle, Depth, Flow, Frame, Mark, Quote, Trade, Zone, metals_open
from btcopt.odds import KEYS, LiveOdds
from btcopt.options import LOT, YEAR, Contract, best_contract, endings, fee, implied, parity, parse_symbol, price, push_from, worth
from btcopt.settings import Settings
from btcopt.pace import Pace, pace
from btcopt.setups import Moment, Signal, Watcher, block, day_trend, locks, momentum, order_flow, sweep, wall
from btcopt.steps import Setup, Steps, View, _returned, because, confirmed, find, trend
from btcopt.sim import Market, history, play, play_all
from btcopt.together import Book, _twins, markdown_all
from btcopt.walls import Eye, Seen, Stuck, Wall, stuck

FEES = (0.0003, 0.035, 0.18)
T0 = 1_798_250_400.0          # 26 December 2026, 2:00 AM UTC


# -- reading the exchanges ------------------------------------------------------------------------
def test_delta_messages_in_the_documented_form():
    t = feeds.delta({"p": "72141.5", "r": "t", "s": 3.0, "sy": "BTCUSD", "t": 1775800366578410, "ts": 1775800367003029, "type": "trades"})[0]
    assert (t.side, t.price, t.btc) == (1, 72141.5, pytest.approx(.003)) and t.ts == pytest.approx(1775800366.57841)
    assert feeds.delta({"p": "72141.5", "r": "m", "s": 3.0, "sy": "BTCUSD", "t": 1775800366578410, "type": "trades"})[0].side == -1
    q = feeds.delta({"ap": "68519.0", "as": "285", "bp": "68518.0", "bs": "2452", "lts": 1775037882675402, "sy": "BTCUSD", "ts": 1775037882748105, "type": "ob_l1"})[0]
    assert (q.bid, q.bid_size, q.ask, q.ask_size) == (68518, 2452, 68519, 285)
    m, q = feeds.delta({"type": "ticker", "sp": "68500.1", "sy": "BTC-200426", "ts": 1775037882748105,
                        "d": [{"s": "C-BTC-68000-200426", "i": 1, "m": "900", "g": [".6", "0", "0", "0", "0"], "oi": ["120", "5"], "q": ["910.5", "40", "890", "55", None], "qiv": ["0.41", "0.39", "0.40"]}]})
    assert (m.spot, m.iv, m.oi) == (68500.1, .4, 120) and (q.bid, q.bid_size, q.ask, q.ask_size) == (890, 55, 910.5, 40)
    assert feeds.delta({"type": "heartbeat"}) == [] and feeds.delta({"type": "subscriptions", "channels": []}) == []


def test_who_was_in_a_hurry_on_every_exchange():
    side = lambda ev: [e.side for e in ev]  # noqa: E731
    assert side(feeds.binance({"e": "aggTrade", "p": "1", "q": "2", "T": 1775037882748, "m": True})) == [-1]
    assert side(feeds.bybit({"topic": "publicTrade.BTCUSDT", "data": [{"T": 1775037882748, "S": "Buy", "v": "1", "p": "5"}]})) == [1]
    assert side(feeds.okx({"arg": {"channel": "trades"}, "data": [{"ts": "1775037882748", "px": "5", "sz": "10", "side": "sell"}]})) == [-1]
    assert feeds.okx({"arg": {"channel": "trades"}, "data": [{"ts": "1775037882748", "px": "5", "sz": "10", "side": "sell"}]})[0].btc == pytest.approx(.1)
    assert feeds.deribit({"method": "subscription", "params": {"data": [{"timestamp": 1775037882748, "price": 50000, "amount": 1000, "direction": "buy"}]}})[0].btc == pytest.approx(.02)
    c = feeds.coinbase({"type": "match", "time": "2026-12-26T02:00:01.500000Z", "price": "5", "size": "1", "side": "buy"})[0]
    assert c.side == -1 and c.ts == pytest.approx(T0 + 1.5)       # the waiting order bought, so a seller was in a hurry
    assert side(feeds.kraken({"channel": "trade", "type": "update", "data": [{"timestamp": "2026-12-26T02:00:01.5Z", "price": 5, "qty": 1, "side": "sell"}]})) == [-1]
    assert feeds.kraken({"channel": "status", "type": "update", "data": []}) == [] and feeds._safely(feeds.binance, "not json", "x") == []


def test_option_trades_are_read_only_while_an_order_waits(monkeypatch):
    rows = [dict(timestamp=1798247160000000, price="107.5", size=12, buyer_role="maker")]
    asked, got, want = [], [], {"C-BTC-90000-271226"}
    monkeypatch.setattr(feeds, "get", lambda url, tries=4: asked.append(url) or {"result": list(rows)})

    async def run():
        t = asyncio.create_task(feeds.poll_option_trades(lambda: want, got.append, feeds.Status(), "x", .01))
        await asyncio.sleep(.1)
        rows.insert(0, dict(timestamp=1798247161000000, price="108", size=5, buyer_role="taker"))
        await asyncio.sleep(.1)
        want.clear()
        await asyncio.sleep(.05)
        n = len(asked)
        await asyncio.sleep(.05)
        t.cancel()
        return n

    n = asyncio.run(run())
    assert [(e.price, e.size, e.side) for e in got] == [(107.5, 12, -1), (108, 5, 1)] and len(asked) == n and asked[0] == "x/v2/trades/C-BTC-90000-271226"


def test_the_same_trade_is_never_counted_twice():
    a, b, c, d = (1, "5", 1, "taker"), (1, "5", 1, "taker"), (2, "6", 1, "maker"), (3, "6", 2, "maker")
    assert feeds.unseen([b, a], [b, a]) == [] and feeds.unseen([b, a], [d, c, b, a]) == [d, c] and feeds.unseen([c, b, a], [d, c]) == [d]
    assert feeds.unseen([a], [b, a]) == [] or feeds.unseen([a], [b, a]) == [b]
    assert feeds.unseen([a], [d, c]) == [d, c] and feeds.unseen([], [a]) == [a]


def test_option_names():
    c = parse_symbol("P-BTC-90000-271226")
    assert not c.call and c.strike == 90000 and c.expiry == T0 + 34 * 3600       # 5:30 PM India time on the 27th
    assert parse_symbol("BTCUSD") is None and parse_symbol("C-ETH-3000-271226") is None


# -- candles that are still forming -----------------------------------------------------------------
def test_live_candle_moves_and_finished_ones_never_change():
    f, seen = Frame(300), []
    for i in range(80 * 300):
        c = f.feed(T0 + i, *[1000 + i * .01] * 4)
        if c:
            seen.append((c.start, c.open, c.high, c.low, c.close))
    before = [(c.start, c.open, c.high, c.low, c.close) for c in f.done]
    assert f.trend(True) == f.trend(False) == 1
    f.feed(T0 + 80 * 300 - 1, *[900.0] * 4)
    assert f.run.low == 900 and f.trend(True) != 1 and f.trend(False) == 1        # live reacts at once, the finished view waits
    assert f.range(True) > f.range(False)
    f.feed(T0, *[5.0] * 4)                                                        # late data
    assert [(c.start, c.open, c.high, c.low, c.close) for c in f.done] == before == seen


# -- orders --------------------------------------------------------------------------------------------
def test_order_push_and_what_is_usual():
    f = Flow()
    for i in range(1200):
        f.add(Trade("binance", T0 + i, 100.0, 1.0, 1 if i % 2 else -1))
    assert f.usual(T0 + 600, 60) is None and f.usual(T0 + 1200, 60) == pytest.approx(6000, rel=.01)
    b = Board()
    for i in range(1200):
        for v in ("binance", "delta", "okx"):
            b.add(Trade(v, T0 + i, 100.0, 1.0, 1 if i % 2 or i >= 1140 else -1))
    now = T0 + 1199.5
    assert b.push(now, 60) == pytest.approx(1, abs=.12) and b.agree(now) == (3, 0, 3) and b.push(now, 60, ("kraken",)) is None
    assert b.burst(now) is None
    for i in range(30):
        b.add(Trade("delta", now + i, 100 + i, 20.0, 1))
    z = b.burst(now + 30)
    assert z.side == 1 and z.high >= 129 and z.times > 2.5


def test_running_total_equals_the_sum_of_what_is_kept():
    f, rng = Flow(), np.random.default_rng(1)
    for i in range(30_000):
        f.add(Trade("okx", T0 + i * .7, 100.0, float(rng.random()), int(rng.choice([-1, 1]))))
    assert f._all == pytest.approx(sum(b.bought + b.sold for b in f.b), rel=1e-6) and f.b[-1].start - f.b[0].start <= Flow.KEEP


# -- options ---------------------------------------------------------------------------------------------
def test_prices_volatility_and_fees():
    c, p = price(90000, 91000, .01, .5, True), price(90000, 91000, .01, .5, False)
    assert c - p == pytest.approx(90000 - 91000) and implied(c, 90000, 91000, .01, True) == pytest.approx(.5, abs=1e-6)
    assert fee(90000, 5000, *FEES) == pytest.approx(27 * LOT * 1.18) and fee(90000, 100, *FEES) == pytest.approx(3.5 * LOT * 1.18)


def quoted(iv, now, spot=90000.0, half=8.0, days=(1, 2, 3)):
    out = []
    for d in days:
        e = now // 86400 * 86400 + 43200 + d * 86400
        for k in range(87000, 93001, 500):
            for call in (True, False):
                p = price(spot, k, (e - now) / YEAR, iv, call)
                if p > half:
                    out.append(Contract(f"{'C' if call else 'P'}-BTC-{k}-{d}", call, k, e, p - half, 1e5, p + half, 1e5, now))
    return out


def test_a_fair_option_without_an_edge_loses_exactly_its_costs(monkeypatch):
    monkeypatch.setattr("btcopt.options.SPREAD", ((1.0, 1.0),))
    iv, hold = .5, 4 * 3600
    e = endings(T0, T0 + hold, 500, 1000, 90000 * iv * math.sqrt(hold / YEAR))
    for c in quoted(iv, T0):
        if abs(c.strike - 90000) <= 1000:
            v = worth(c, 90000, 1 if c.call else -1, e, T0, FEES)
            assert v.average == pytest.approx(-v.cost, rel=.12) and v.iv == pytest.approx(iv, abs=.001)


def test_endings_match_simulated_walks():
    rng, sd = np.random.default_rng(3), 600.0
    e = endings(0, 3600, 400, 800, sd, push_from(.55, 200))
    got = np.zeros(3)
    from btcopt.options import SPREAD
    for size, w in SPREAD:
        s = size * sd
        x = rng.normal(push_from(.55, 200) / 2 * s * s / 2000, s / math.sqrt(2000), (3000, 2000)).cumsum(1)
        up, dn = np.where((x >= 800).any(1), (x >= 800).argmax(1), 9999), np.where((x <= -400).any(1), (x <= -400).argmax(1), 9999)
        got += w * np.array([(dn < up).mean(), (up < dn).mean(), ((up == 9999) & (dn == 9999)).mean()])
    assert [e.share(k) for k in range(3)] == pytest.approx(got, abs=.03)


def test_the_chosen_contract_fits_the_money_and_the_side():
    e = endings(T0, T0 + 7200, 500, 1000, 600, push_from(.55, 200))
    v, lots = best_contract(quoted(.5, T0), 90000, -1, e, T0, 6.0, 235.0, FEES, .1, 3 * 3600)
    assert not v.contract.call and lots * v.loss <= 6.0 and lots * v.contract.ask * LOT <= .9 * 235
    old = quoted(.5, T0 - 60)
    assert best_contract(old, 90000, -1, e, T0, 6.0, 235.0, FEES, .1, 3 * 3600) is None       # quotes a minute old are not used


# -- forecast and odds ------------------------------------------------------------------------------------
def test_forecast_learns_the_speed_and_reacts_to_the_minute_still_forming():
    h = history(T0, 20 * 1440, 90000, np.random.default_rng(2), .5)
    v = VolForecast()
    v.fit(h)
    lately = math.sqrt(np.mean(np.diff(np.log(h.c[-600:])) ** 2) * 525_600)
    assert .7 * lately < v.yearly(T0) < 1.4 * lately and v.quality["forecast_error"] < 1.0
    assert v.speed(T0, h.c[-1] * 1.01) > 1.02 * v.speed(T0, h.c[-1])
    assert v.move(T0, T0 + 4 * 3600) == pytest.approx(2 * v.move(T0, T0 + 3600), rel=.4) and VolForecast().speed(T0) is None


def test_starting_odds_find_an_effect_only_where_there_is_one():
    rng = np.random.default_rng
    real, none = fit_start(history(T0, 25 * 1440, 9e4, rng(1), .5, .35)), fit_start(history(T0, 25 * 1440, 9e4, rng(1), .5, 0))
    assert real.w["exchanges"] > .15 and real.right > .54 and abs(none.w["exchanges"]) < .1 and none.right < .54
    o = LiveOdds.from_history(real)
    assert o.multiplier("exchanges") > 1.15 and o.multiplier("waiting") == 1


def test_live_odds_learn_from_outcomes_and_survive_a_restart():
    o, rng, p, now = LiveOdds(), np.random.default_rng(5), 90000.0, T0
    for _ in range(500):
        o.read({"exchanges": int(rng.choice([-1, 1])), "waiting": int(rng.choice([-1, 0, 1]))})
        o.follow(now, p, 100)
        side = o.bet[0][KEYS.index("exchanges")]
        now, p = now + 60, p + 100 * (side if rng.random() < .62 else -side)
        o.follow(now, p, 100)
    assert 1.35 < o.multiplier("exchanges") < 1.95 and .8 < o.multiplier("waiting") < 1.25 and o.score()["right"] > 280
    assert LiveOdds.load(json.loads(json.dumps(o.dump()))).score() == o.score()


# -- setups -----------------------------------------------------------------------------------------------
def moment(**k):
    d = dict(now=T0, price=90000.0, atr=100.0, trends=(1, 1, 0), vwap=89900.0, moved=1.5, bar=Candle(int(T0), 89950, 90010, 89940, 90000), swing_low=89700.0, swing_high=90300.0, push1=.3, push5=.3,
             evidence=dict(exchanges=1, futures=1, vwap=1, breadth=1), p_up=.54)
    return Moment(**{**d, **k})


def test_day_trend_and_order_flow_rules():
    s = day_trend(moment())
    assert s.side == 1 and s.stop == 89800 and s.target == 90600
    assert day_trend(moment(trends=(1, 1, -1))) is day_trend(moment(moved=.5)) is day_trend(moment(vwap=89990.0)) is None
    s = order_flow(moment())
    assert s.side == 1 and s.push > 0 and s.target - 90000 == pytest.approx(2 * (90000 - s.stop))
    assert order_flow(moment(p_up=.49)) is None and order_flow(moment(evidence=dict(exchanges=1, futures=-1, vwap=1, breadth=1, momentum=1, volume=1))) is None


def test_sweep_and_large_orders():
    down = moment(bar=Candle(int(T0), 89750, 89760, 89640, 89730), price=89730.0, push1=.4)
    s = sweep(down)
    assert s.side == 1 and s.stop < 89640 and sweep(moment(bar=down.bar, price=89730.0, push1=-.4)) is None
    z = [Zone(1, 89850, 89960, T0 - 60, 3.0)]
    s = block(moment(zones=z))
    assert s.side == 1 and s.stop < 89850 and block(moment(zones=z, price=89950.0)) is None and block(moment(zones=z, now=T0 + 4000)) is None
    w = Watcher()
    assert len([x for x in w.look(moment(zones=z)) if x.setup == "block"]) == 1
    assert not [x for x in w.look(moment(zones=z, now=T0 + 400)) if x.setup == "block"]       # one zone, one trade


# -- the desk ------------------------------------------------------------------------------------------------
def asking():
    """The old way: pay the asking price, whatever the costs."""
    return Settings(wait=0, max_cost=1e9, account="all")


def signal(side=1, risk=600.0):
    return Signal("order_flow", side, 90000 - side * risk, 90000 + side * 2 * risk, 7200, 0.0, "test")


def test_paper_fills_pay_the_ask_receive_the_bid_and_all_fees():
    d, cs = Desk(asking()), quoted(.5, T0)
    q = {c.symbol: c for c in cs}
    p = d.decide(signal(), "live", T0, 90000, 90000, .008, cs)
    assert p.risk <= 500 and not d.fill(T0 + .5, 90000, q)            # nothing fills before a second has passed
    assert d.fill(T0 + 1.1, 90000, q)[0][0] == "open"
    c = q[p.symbol]
    assert p.buy == c.ask
    d.on_price(T0 + 2, p.stop - 1)
    assert p.reason == "stop-loss" and d.fill(T0 + 3.1, 89300, q)[0][0] == "close"
    f = (min(.0003 * 90000, .035 * c.ask) + min(.0003 * 89300, .035 * c.bid)) * 1.18
    assert p.net == pytest.approx(((c.bid - c.ask) - f) * p.lots * LOT * 85) and p.net == pytest.approx(p.gross - p.costs) and d.cash == pytest.approx(20000 + p.net)


def test_stops_are_widened_until_costs_are_a_third_of_the_risk():
    d = Desk(asking())
    p = d.decide(signal(risk=60), "live", T0, 90000, 90000, .008, quoted(.5, T0))
    assert 90000 - p.stop > 180 and (p.target - 90000) == pytest.approx(2 * (90000 - p.stop)) and "widened" in p.note


def test_limits_stop_the_account_but_the_trades_are_still_followed():
    d, cs = Desk(asking()), quoted(.5, T0)
    d.day_net[int(T0 // 86400)] = -4000.0
    p = d.decide(signal(), "live", T0, 90000, 90000, .008, cs)
    assert not p.counts and "day's loss limit" in p.note
    assert d.decide(signal(), "live", T0, 90000, 90000, .008, cs) is None and d.decide(signal(), "closed", T0, 90000, 90000, .008, cs) is not None


def test_no_quote_means_no_fill():
    d, cs = Desk(asking()), quoted(.5, T0)
    p = d.decide(signal(), "live", T0, 90000, 90000, .008, cs)
    for c in cs:
        c.ts = T0 - 100
    q = {c.symbol: c for c in cs}
    assert not d.fill(T0 + 5, 90000, q) and d.fill(T0 + 16, 90000, q)[0][0] == "missed" and not p.counts and p.net == 0


def waiting_order(**k):
    d, cs = Desk(Settings(max_cost=1e9, account="all", **k)), quoted(.5, T0)
    q = {c.symbol: c for c in cs}
    p = d.decide(signal(), "live", T0, 90000, 90000, .008, cs)
    assert d.fill(T0 + 1.1, 90000, q)[0][0] == "waiting" and d.waiting == {p.symbol}
    return d, q, p, q[p.symbol]


def test_a_waiting_order_fills_only_when_someone_really_sells():
    d, q, p, c = waiting_order()
    assert c.bid < p.limit < c.ask and p.limit == pytest.approx(c.mid, abs=.1)
    c.ts = T0 + 30
    assert not d.fill(T0 + 30, 90000, q)                                   # time alone fills nothing
    d.on_trade(p.symbol, T0 + 31, p.limit + 1, 1e6, -1)                    # a sale above our price, a buyer in a hurry, an old sale: none of them reach us
    d.on_trade(p.symbol, T0 + 31, p.limit, 1e6, 1)
    d.on_trade(p.symbol, T0 + .5, p.limit, 1e6, -1)
    assert p.hit == 0 and not d.fill(T0 + 32, 90000, q)
    want = p.lots
    d.on_trade(p.symbol, T0 + 33, c.bid, want - 1, -1)
    assert not d.fill(T0 + 34, 90000, q)
    d.on_trade(p.symbol, T0 + 35, p.limit, 5, -1)
    assert d.fill(T0 + 36, 90000, q)[0][0] == "open" and p.lots == want and p.buy == p.limit < p.ask0 and not d.waiting


def test_a_waiting_order_fills_when_the_asking_price_comes_down_and_in_part():
    d, q, p, c = waiting_order()
    c.bid, c.ask, c.ask_size, c.ts = p.limit - 5, p.limit - .1, 4, T0 + 9
    assert d.fill(T0 + 10, 90000, q)[0][0] == "open" and p.lots == 4 and p.buy == p.limit and p.buy_mid < p.limit     # the market came to us, so the middle is already lower


def test_an_order_that_never_fills_is_no_trade_but_the_old_way_is_followed():
    d, q, p, c = waiting_order()
    c.ts = T0 + 62
    assert d.fill(T0 + 62, 90100, q)[0][0] == "missed" and not p.counts and p.net == 0
    m = d.live[0]
    assert m.mode == "missed" and m.of == p.id and m.buy == p.ask0 and not m.counts and m.entry_spot == 90000
    assert d.decide(signal(), "live", T0 + 700, 90000, 90000, .008, list(q.values())) is not None or "good enough" in d.why       # it does not block a new trade
    d.on_price(T0 + 63, m.target)
    d.fill(T0 + 64.1, m.target, q)
    assert m.reason == "target" and m.net != 0 and d.cash == 20000 and not d.results("live")


def test_a_trade_that_runs_away_is_not_chased():
    d, q, p, c = waiting_order()
    assert d.fill(T0 + 5, p.target + 1, q)[0][0] == "missed"
    d.on_price(T0 + 5.1, p.target + 1)
    assert d.live[0].reason == "target"


def test_a_trade_is_skipped_when_its_costs_are_too_large_for_its_target():
    d, cs = Desk(Settings()), quoted(.5, T0)
    assert d.decide(signal(risk=60), "live", T0, 90000, 90000, .008, cs) is None and "costs" in d.why
    s = d.live[0]
    assert s.mode == "skipped" and not s.counts and "widened" in s.note and d.skipped == {"live: " + d.why: 1}
    assert d.decide(signal(risk=60), "closed", T0, 90000, 90000, .008, cs) is None and len(d.live) == 1
    p = d.decide(signal(risk=600), "live", T0, 90000, 90000, .008, cs)
    assert p.mode == "live" and 90000 - p.stop == 600
    from btcopt.options import delta as slope
    c = next(c for c in cs if c.symbol == p.symbol)
    points = (c.ask - c.bid) / 2 + float(fee(90000, c.mid, *FEES) + fee(90000, c.bid, *FEES)) / LOT
    assert points / abs(slope(90000, c.strike, (c.expiry - T0) / YEAR, .5, c.call)) <= .2 * 1200 * 1.02


def test_leaving_early_is_compared_with_staying():
    d, cs = Desk(asking()), quoted(.5, T0)
    q = {c.symbol: c for c in cs}
    p = d.decide(signal(), "live", T0, 90000, 90000, .008, cs)
    d.fill(T0 + 1.1, 90000, q)
    d.turned(p, T0 + 20)
    d.fill(T0 + 21.1, 89950, q)
    h = d.live[0]
    assert p.reason == "the orders turned round" and h.mode == "held" and h.of == p.id and h.buy == p.buy and not h.counts
    cash = d.cash
    d.on_price(T0 + 30, h.stop - 1)
    d.fill(T0 + 31.1, h.stop - 1, q)
    assert h.reason == "stop-loss" and d.cash == cash and Desk.load is not None
    e = Desk(asking())
    e.load(json.loads(json.dumps(d.dump())))
    assert e.cash == cash and [x.mode for x in e.positions] == ["live", "held"]


# -- whole sessions --------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    return play(Settings(), 5, 1.2, 1, None, days=25)


def test_a_real_effect_is_found_live(real):
    s = report.summary(real, 5, T0, T0 + 18000)
    assert s["odds"]["checks"] > 20 and s["odds"]["right"] / s["odds"]["with_view"] > .6
    assert s["orders"]["next_five"]["t"] > 3 and s["covered"] > .99
    assert real.odds.multiplier("exchanges") > 1.1


def test_no_effect_is_invented():
    s = report.summary(play(Settings(), 5, 0.0, 2, None, days=25), 5, T0, T0 + 18000)
    assert abs(s["orders"]["next_minute"]["t"]) < 3.5 and abs(s["orders"]["next_five"]["t"]) < 3.5 and s["odds"]["said"] < .56


def test_live_acts_inside_the_candle_and_the_copy_only_at_its_end(real):
    live, closed = [p for p in real.desk.positions if p.mode == "live"], [p for p in real.desk.positions if p.mode == "closed"]
    assert live and closed and all(p.decided % 300 < 2 for p in closed) and sum(5 < p.decided % 300 < 295 for p in live) > .6 * len(live)
    assert all(not p.counts for p in closed) and all(p.exit_ts for p in real.desk.positions)


def test_report_adds_up_and_needs_nothing_from_outside(real, tmp_path):
    s = report.write(real, tmp_path, 5, T0, T0 + 18000, demo=True)
    page = (tmp_path / "report.html").read_text()
    assert "Live candle against finished candle" in page and "http" not in page and not re.search(r"\b(nan|inf|None)\b", page)
    back = json.loads((tmp_path / "report.json").read_text())
    assert back["account"]["net"] == pytest.approx(back["cash"] - back["capital"]) and s["live"]["trades"] == len([t for t in back["trades"] if t["mode"] == "live" and t["entry_ts"]])


def test_a_restart_keeps_trades_odds_and_results(real):
    d = json.loads(json.dumps(real.dump(), default=report._plain))
    en = Engine(Settings())
    en.load(d)
    assert en.desk.cash == pytest.approx(real.desk.cash) and len(en.minutes) == len(real.minutes) and en.odds.score() == real.odds.score()
    en.on(Quote(feeds.PERP, real.last + 100, 1, 1, 2, 1))
    assert en.gaps and en.gaps[-1] == (real.last, real.last + 100)


# -- a stand-in exchange on this computer ------------------------------------------------------------------------
def test_the_real_command_against_a_stand_in_exchange(tmp_path, monkeypatch):
    """Same addresses, same message forms, real sockets, all three markets, two computers one after the other. Runs for half a minute."""
    from functools import partial

    import websockets

    now, end = math.floor(time.time()), math.floor(time.time() / 60) * 60
    ms = {a.perp: Market(now, 3 + i, 1.0, spot, asset=a) for i, (a, spot) in enumerate(((BTC, 90_000.0), (GOLD, 3_600.0), (SILVER, 43.0)))}
    hs = {k: history(end, 46 * 1440, m.spot, m.rng, .45 if k == "BTCUSD" else .2, .2) for k, m in ms.items()}
    lots, listed, asked, lines = {a.perp: a.lot for a in ASSETS.values()}, {k: [] for k in ms}, [], []

    class Rest(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            u, q = self.path.split("?")[0], dict(x.split("=") for x in self.path.partition("?")[2].split("&") if x)
            if u == "/v2/history/candles":
                kind, _, s = q["symbol"].rpartition(":")
                h = hs[s]
                i = np.where((h.ts >= float(q["start"])) & (h.ts <= float(q["end"])))[0]
                r = {"result": [dict(time=int(h.ts[k]), close=10_000 + int(k) % 37, volume=None) if kind == "OI" else dict(time=int(h.ts[k]), open=h.o[k], high=h.h[k], low=h.l[k], close=h.c[k], volume=1000) for k in i[::-1]]}
            elif u == "/api/v3/klines":
                h = hs[{"BTCUSDT": "BTCUSD", "XAUTUSDT": "XAUTUSD"}[q["symbol"]]]
                i = np.where(h.ts * 1000 >= float(q["startTime"]))[0][:1000]
                r = [[int(h.ts[k] * 1000), str(h.o[k]), str(h.h[k]), str(h.l[k]), str(h.c[k]), "1", 0, str(h.value[k]), 5, "1", str(h.taker_buy[k]), "0"] for k in i]
            elif u == "/api/v5/market/history-candles":
                h = hs["SILVERUSD"]
                i = np.where(h.ts * 1000 < float(q["after"]))[0][-100:][::-1]
                r = {"data": [[str(int(h.ts[k] * 1000)), str(h.o[k]), str(h.h[k]), str(h.l[k]), str(h.c[k]), "1", "1", str(h.value[k]), "1"] for k in i]}
            elif u == "/api/v5/public/instruments":
                r = {"data": [dict(ctVal="0.001", ctMult="1")]}
            elif u.startswith("/v2/trades/"):
                s = u.rsplit("/", 1)[1]
                r = {"result": listed[s][::-1][:50] if s in listed else [dict(timestamp=int((time.time() - 40) * 1e6), price="0.1", size=3, buyer_role="maker")]}
            else:
                m = ms["BTCUSD"]
                r = {"result": [dict(symbol=c.symbol, spot_price=str(m.spot), mark_vol=".45", oi="10", tick_size="0.1", quotes=dict(best_bid=str(x.bid), bid_size="900", best_ask=str(x.ask), ask_size="900"))
                                for c in m.contracts() if (x := m.option_quote(c))]}
            b = json.dumps(r).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass

    rest = ThreadingHTTPServer(("127.0.0.1", 0), Rest)
    threading.Thread(target=rest.serve_forever, daemon=True).start()
    at = f"http://127.0.0.1:{rest.server_port}"

    async def book(ws, s, form):
        """A complete book, then changes. The first line on Delta loses one change after a while."""
        lines.append(s)
        n, lose = 100, form == "delta" and lines.count(s) == 1
        say = lambda fresh, b, a: json.dumps(dict(type="ob_updates", sy=s, action="snapshot" if fresh else "update", seq=n, ts=int((time.time() - 40) * 1e6), b=b, a=a, cs=1) if form == "delta" else  # noqa: E731
                                             dict(topic=f"orderbook.1000.{s}", type="snapshot" if fresh else "delta", ts=0, cts=int((time.time() - 40) * 1000), data=dict(s=s, u=n, seq=9, b=b, a=a)))
        p, t = next(m for k, m in ms.items() if s[:3] == k[:3] or s == "XAGUSDT" and k == "SILVERUSD").spot, 0.1 if s[:3] == "BTC" else 0.01
        await ws.send(json.dumps(dict(success=True, op="subscribe")))
        await ws.send(say(True, [[str(round(p - t * k, 2)), "5"] for k in range(1, 80)], [[str(round(p + t * k, 2)), "5"] for k in range(1, 80)]))
        while True:
            n += 2 if lose and n == 110 else 1
            await ws.send(say(False, [[str(round(p - t * 90, 2)), str(n)]], [[str(round(p + t * 80, 2)), "0"]]))
            await asyncio.sleep(.1)

    async def bybit(ws):
        await book(ws, json.loads(await ws.recv())["args"][0].split(".")[-1], "bybit")

    async def delta(ws):
        await ws.recv()
        ch = json.loads(await ws.recv())["payload"]["channels"]
        if ch[0]["name"] == "ob_updates":
            return await book(ws, ch[0]["symbols"][0], "delta")
        asked.append(ch)
        s, n = asked[-1][1]["symbols"][0], 0
        m, first = ms[s], len(asked) == 1
        while True:
            n += 1
            us = int((time.time() - 40) * 1e6)       # this computer's clock is 40 seconds ahead
            for e in m.second():
                if isinstance(e, Quote):
                    await ws.send(json.dumps(dict(type="ob_l1", sy=s, ts=us, bp=str(e.bid), bs=str(e.bid_size), ap=str(e.ask), **{"as": str(e.ask_size)})))
                elif e.venue == "delta":
                    listed[s].append(dict(timestamp=us, price=str(e.price), size=e.btc / lots[s], buyer_role="taker" if e.side > 0 else "maker"))       # the socket stays silent, as the real one does
            await ws.send(json.dumps(dict(type="ticker", sy=s, sp=str(m.spot), ts=us, d=[dict(s=s, oi=["10010"], q=[], qiv=[])])))
            await ws.send("this is not json")
            if n == 25 and first:
                return await ws.close()       # the line breaks once
            await asyncio.sleep(.2)

    async def binance(ws):
        while True:
            await ws.send(json.dumps(dict(stream="x", data=dict(e="aggTrade", p="3600", q="0.5", T=int((time.time() - 40) * 1000), m=False))))
            await asyncio.sleep(.1)

    async def main():
        async with websockets.serve(delta, "127.0.0.1", 0) as a, websockets.serve(binance, "127.0.0.1", 0) as b, websockets.serve(bybit, "127.0.0.1", 0) as c:
            url = lambda s: f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"  # noqa: E731
            for part in (12 / 3600, None):
                run = cli.Run(Settings(history_days=45), tmp_path / "live", 48 / 3600, "t", part, 1 / 60)
                run.rest = run.binance = run.okx = at
                run.socket, run.bybit = url(a), url(c)
                run.sources = {k: replace(x, sockets={"binance" if k != "SILVER" else "deribit": (url(b), [], feeds.binance if k != "SILVER" else partial(relabel, "deribit"), None)}, also=()) for k, x in run.sources.items()}
                await asyncio.to_thread(run.prepare)
                run.leave_at = time.time() + part * 3600 if part else run.leave_at
                began.append(run.began)
                s = await run.go(0)
                states.append(json.loads(run.state.read_text())["over"])
            return run, s

    began, states, sent = [], [], []
    monkeypatch.setattr(cli, "publish", lambda f, n=5: sent.append(f))
    run, s = asyncio.run(main())
    rest.shutdown()
    names = [x[1]["symbols"] for x in asked]
    assert {n[0] for n in names} == {"BTCUSD", "XAUTUSD", "SILVERUSD"} and {len(n) for n in names if n[0] == "BTCUSD"} <= {4, 5} and {len(n) for n in names if n[0] != "BTCUSD"} == {1}
    assert began[0] == began[1] and states == [False, True] and run.faults == 0 and run.shift == pytest.approx(40, abs=1) and sent == []
    for k, en in run.engines.items():
        assert en.start_odds.checks > 2000 and en.price and en.levels and en.levels[0] < en.levels[1] < en.levels[2] and s["markets"][k]["covered"] > .5, k
        assert len(listed[en.asset.perp]) > 40 and .8 * len(listed[en.asset.perp]) < en.board.flows["delta"].trades <= len(listed[en.asset.perp]), k
        assert all(len(e.book.bids) > 70 and e.mid and e.tick for e in en.eyes.values()) and lines.count(en.asset.perp) >= 3, k      # one more line because a change was missed
        assert len(en.oi) > 1000 and en.board.flows["binance" if k != "SILVER" else "deribit"].trades > 80, k
    assert len(run.engines["BTC"].chain) > 40 and set(run.engines["GOLD"].chain) == {"XAUTUSD long", "XAUTUSD short"}
    assert abs(run.engines["SILVER"].levels[1] / run.engines["SILVER"].price - 1) < .05
    page = (tmp_path / "live" / "report.html").read_text()
    assert "Skill or luck?" in page and not re.search(r"\b(nan|inf|None(?! ?finished|\.))\b", page) and "result of the live paper test" in (tmp_path / "live" / "README.md").read_text()


def relabel(venue, m):
    return [Trade(venue, e.ts, 43.0, e.btc, e.side) for e in feeds.binance(m)]


def test_there_is_no_way_to_place_an_order():
    code = "\n".join(p.read_text() for p in Path("src/btcopt").glob("*.py"))
    assert "/v2/orders" not in code and "api-key" not in code and "signature" not in code and 'method="POST"' not in code


def test_marks_update_the_index_and_unknown_settings_are_refused(tmp_path):
    en = Engine(Settings())
    en.on(Mark("C-BTC-90000-271226", T0, 90123.0, .5, 10))
    assert en.index == 90123.0 and en.chain["C-BTC-90000-271226"].iv == .5
    (tmp_path / "s.toml").write_text("capitl = 5")
    with pytest.raises(ValueError):
        Settings.load(tmp_path / "s.toml")
    assert Settings.load("config/settings.toml").capital == 50000


def test_one_test_is_handed_from_computer_to_computer(real, tmp_path, monkeypatch):
    git = lambda at, *a: subprocess.run(["git", *a], cwd=at, check=True, capture_output=True, text=True).stdout  # noqa: E731
    git(tmp_path, "init", "-q", "--bare", "hub")
    for k in ("one", "two"):
        git(tmp_path, "clone", "-q", "hub", k)
        git(tmp_path / k, "config", "user.name", "x")
        git(tmp_path / k, "config", "user.email", "x@x")
    monkeypatch.chdir(tmp_path / "one")
    assert not (cli.fetch("77", Path("data")) / "state.json").exists()           # nothing there yet: a new test
    run = cli.Run(Settings(), Path("data/77"), 12, "77")
    run.engine = run.engines["BTC"] = real
    s = cli.write_all(run.book, run.folder, 12, T0, T0 + 18000)
    run.save()
    run.files(s)
    assert cli.publish(run.folder) and "still running" in (run.folder / "README.md").read_text()
    monkeypatch.chdir(tmp_path / "two")
    f = cli.fetch("77", Path("data"))
    d = json.loads((f / "state.json").read_text())
    assert d["tag"] == "77" and not d["over"] and not (cli.fetch("78", Path("data")) / "state.json").exists()
    soon, late = Engine(Settings()), Engine(Settings())
    soon.load(d["engines"]["BTC"], real.last + 90)
    late.load(d["engines"]["BTC"], real.last + 3600)
    assert len(soon.board.ready(real.last + 1)) == len(real.board.ready(real.last + 1)) > 5 and soon.board.push(real.last, 300) == pytest.approx(real.board.push(real.last, 300), abs=.001)
    assert not late.board.ready(real.last + 1) and late.board.flows["delta"].trades == real.board.flows["delta"].trades
    git(tmp_path / "two", "remote", "set-url", "origin", str(tmp_path / "gone"))
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit):
        cli.fetch("79", Path("data"))                                           # no answer is not the same as "no test there"


def test_a_fault_in_one_second_does_not_end_the_test(tmp_path, monkeypatch):
    run = cli.Run(Settings(), tmp_path, 12)
    monkeypatch.setattr(run.engine, "step", lambda now: 1 / 0)
    for _ in range(50):
        run.step()
    with pytest.raises(ZeroDivisionError):
        run.step()
    assert "ZeroDivisionError" in run.engine.events[-1]["text"]


def test_a_test_that_ended_unwatched_is_closed_at_recorded_prices_and_never_at_zero(tmp_path, monkeypatch):
    cfg = Settings(data_dir=str(tmp_path), wait=0, account="all", markets="BTC")
    en, cs = Engine(cfg), quoted(.5, T0)
    en.chain, en.first, en.last, en.price = {c.symbol: c for c in cs}, T0, T0, 90000.0
    p = en.desk.decide(signal(), "live", T0, 90000, 90000, .008, cs)
    real_name = f"C-BTC-{int(next(c.strike for c in cs if c.symbol == p.symbol))}-271226"
    c = en.chain[p.symbol]
    en.desk.fill(T0 + 1.1, 90000, en.chain)
    p.symbol, en.last = real_name, T0 + 600
    run = cli.Run(cfg, tmp_path / "runs" / "1", 12, "9")
    run.engine = run.engines["BTC"] = en
    run.began = time.time() - 13 * 3600
    run.save()

    def again(answer):
        r = cli.Run(cfg, run.folder, 12, "9")
        r.engine.load(json.loads(run.state.read_text())["engines"]["BTC"], T0 + 4e4)
        monkeypatch.setattr(feeds, "price_at", answer)
        return r, r.end_late()

    state = run.state.read_text()
    r, s = again(lambda symbol, ts, rest: 90100.0 if symbol == feeds.PERP else c.mid + 50)
    q = r.engine.desk.positions[0]
    assert q.sell == pytest.approx(c.mid + 50 - (c.ask - c.mid)) and q.counts and q.exit_spot == 90100 and s["account"]["trades"] == 1 and "recorded" in q.note
    run.state.write_text(state)
    r, s = again(lambda symbol, ts, rest: None)
    q = r.engine.desk.positions[0]
    assert not q.counts and q.net == 0 and s["account"]["trades"] == 0 and r.engine.desk.cash == 20000


def test_the_last_part_stays_to_the_end():
    run = cli.Run(Settings(), Path("x"), 12, "t", part=12 - .005)
    assert 0 < run.ends - run.leave_at < 900


# -- the reels' ideas --------------------------------------------------------------------------------------------
def test_value_area_holds_seventy_percent_around_the_busiest_price():
    h, l = np.r_[np.full(300, 101.0), np.full(60, 110.0)], np.r_[np.full(300, 99.0), np.full(60, 90.0)]
    lo, poc, hi = ideas.value_area(h, l, np.ones(360))
    assert 98.9 <= lo < poc < hi <= 101.2 and 99 <= poc <= 101 and ideas.value_area(h[:10], l[:10], np.ones(10)) is None


def test_nine_in_a_row_and_the_golden_pocket():
    fall = [20.0] * 5 + [19.0 - .5 * i for i in range(9)]
    assert ideas.td_count(fall) == -9 and ideas.tired(fall) == 1 and ideas.tired([-x for x in fall]) == -1 and ideas.tired(fall[:-1]) == 0
    path = [100, 102, 104, 103, 101, 99, 97, 98, 101, 105, 109, 112, 111, 110, 109, 108]            # swing high 104, low 97, break of structure to 112
    c = [Candle(i * 300, p, p + .4, p - .4, p) for i, p in enumerate(path)]
    leg_low, leg_high = 96.6, 112.4
    inside, outside = leg_high - .63 * (leg_high - leg_low), leg_high - .3 * (leg_high - leg_low)
    side, edge, swing = ideas.pocket(c, inside, 1.0)
    assert side == 1 and swing == pytest.approx(leg_high) and edge < inside and ideas.pocket(c, outside, 1.0) is None
    m = [Candle(x.start, -x.open, -x.low, -x.high, -x.close) for x in c]
    assert ideas.pocket(m, -inside, 1.0)[0] == -1


def test_absorption_needs_selling_that_does_not_move_price():
    rng = np.random.default_rng(1)
    f = rng.normal(0, .5, 180)
    f[-15:] = -.6
    p = 100 + np.cumsum(.3 * f + rng.normal(0, .05, 180))
    rows = lambda x: [(60.0 * i, float(a), float(b)) for i, (a, b) in enumerate(zip(x, f))]  # noqa: E731
    flow, z = ideas.absorbed(rows(p), 1.0)
    held = p.copy()
    held[-15:] = p[-16]
    flow2, z2 = ideas.absorbed(rows(held), 1.0)
    assert flow == flow2 == pytest.approx(-9) and abs(z) < 2 and z2 > 3
    oi = [(60.0 * i, 1000 * math.exp(.0002 * float(x))) for i, x in enumerate(np.cumsum(rng.normal(0, 1, 600)))]
    assert abs(ideas.interest(oi, 599 * 60)) < 3.5 and ideas.interest(oi[:-1] + [(599 * 60.0, 1100.0)], 599 * 60) > 5


def test_open_interest_in_contracts_joins_a_history_in_ounces():
    e = Engine(Settings(), GOLD)
    e.interest_before([(T0 - 60 * i, 10_738.0) for i in range(120, 0, -1)])
    e.on(Mark("XAUTUSD", T0, 3628.0, None, 10_734_153.0))
    assert len(e.oi) == 121 and e.oi[-1][1] == pytest.approx(10_734.153)
    e.on(Mark("XAUTUSD", T0 + 40, 3628.0, None, 5.0))
    assert len(e.oi) == 1


def test_the_same_risk_twice_is_one_bigger_risk():
    assert ideas.fits([], 500, 1000) == 500 and ideas.fits([(500, 1), (500, 1)], 500, 1000) == 0 and ideas.fits([(700, .9)], 500, 1000) < 330 and ideas.fits([(-700, .9)], 500, 1000) == 500
    r = ideas.fits([(800, .8)], 500, 1000)
    assert math.sqrt(800 ** 2 + r * r + 2 * .8 * 800 * r) == pytest.approx(1000)
    book = Book(Settings(account="all"))
    g, s = book.engines["GOLD"], book.engines["SILVER"]
    now = T0
    for e, px in ((g, 3600.0), (s, 43.0)):
        e.on(Quote(e.asset.perp, now, px - .01, 1e6, px + .01, 1e6))
    a = g.desk.decide(Signal("locks", 1, 3570.0, 3660.0, 7200, 0.0, "x"), "live", now, 3600.0, 3600.0, .004, list(g.chain.values()))
    b = s.desk.decide(Signal("locks", 1, 42.4, 44.2, 7200, 0.0, "x"), "live", now, 43.0, 43.0, .008, list(s.chain.values()))
    assert a.counts and 400 < a.risk <= 500 and b.counts and math.sqrt(a.risk ** 2 + b.risk ** 2 + 1.6 * a.risk * b.risk) <= 1000


def test_a_short_future_gains_when_the_market_falls_and_pays_its_fees():
    e = Engine(Settings(account="all", wait=0), GOLD)
    q = lambda t, p: e.on(Quote("XAUTUSD", t, p - .1, 1e6, p + .1, 1e6))  # noqa: E731
    q(T0, 3600.0)
    p = e.desk.decide(Signal("locks", -1, 3630.0, 3540.0, 7200, 0.0, "x"), "live", T0, 3600.0, 3600.0, .004, list(e.chain.values()))
    e.desk.fill(T0 + 1.1, 3600.0, e.chain)
    assert p.symbol == "XAUTUSD short" and p.shown(p.buy) == pytest.approx(3599.9)
    q(T0 + 60, 3540.0)
    e.desk.fill(T0 + 62, 3540.0, e.chain)
    ounces = p.lots * .001
    fees = .0001 * 1.18 * (3600 + 3540) * ounces
    assert p.reason == "target" and p.shown(p.sell) == pytest.approx(3540.1) and p.net == pytest.approx((59.8 * ounces - fees) * 85, rel=1e-3) and 3600 * ounces <= 10 * 20000 / 85


def test_four_locks_need_a_place_orders_and_a_reason():
    ok = dict(levels=(89_990.0, 90_500.0, 91_000.0), marks=[(90_500.0, "x"), (91_000.0, "y")], lately=(89_800.0, 90_050.0), push1=.3, evidence=dict(exchanges=1, futures=1, breadth=1, frames=0), trends=(0, 0, 0), zones=[])
    s = locks(moment(**ok, absorbed=(-4.0, 1.6)))
    assert s.side == 1 and s.locks == 3 and "trapped" in s.why and s.stop < 89_800 and s.target == 90_500
    assert locks(moment(**ok)) is None                                                                       # place and orders alone are not enough
    assert locks(moment(**{**ok, "push1": -.3}, absorbed=(-4.0, 1.6))) is None and locks(moment(**{**ok, "lately": (89_990.0, 90_050.0), "levels": (89_000.0, 90_500.0, 91_000.0)}, absorbed=(-4.0, 1.6), tired=1)) is None
    assert locks(moment(**ok, absorbed=(-4.0, 1.6), tired=1)).locks == 4
    short = dict(levels=(89_000.0, 89_500.0, 90_010.0), lately=(89_950.0, 90_200.0), push1=-.3, p_up=.46, evidence=dict(exchanges=-1, futures=-1, breadth=-1, frames=-1), trends=(-1, -1, 0), vwap=90_100.0, zones=[])
    assert locks(moment(**short)).side == -1


def test_twins_see_skill_only_where_there_is_some_and_the_near_target_wins_nine_in_ten():
    rng = np.random.default_rng(4)

    def play_out(drift):
        done = []
        for n in range(250):
            side, p, ts = int(rng.choice([-1, 1])), 1000.0, 0.0
            open_ = ideas.tracks(n, "locks", side, ts, p, 10, 20, 1e9, 4, 0.6, 1e9)
            while open_:
                p, ts = p + rng.normal(0, 1.0) + side * drift, ts + 1
                left = [t for t in open_ if not t.follow(ts, p)]
                done += [t for t in open_ if t.end]
                open_ = left
        return _twins(done)

    luck, skill = play_out(0.0), play_out(0.06)
    assert abs(luck["t"]) < 2.5 and abs(luck["coin"]) < .12 and skill["t"] > 5 and skill["signal"] > .4 > abs(skill["coin"])
    assert .85 < luck["near"]["won"] / luck["near"]["n"] < .95 and luck["near"]["points"] < 0 and luck["near"]["need"] > .9


def test_three_markets_share_one_account(tmp_path):
    s = play_all(Settings(account="all"), 2.5, 1.0, 1, tmp_path, days=16)
    page, back = (tmp_path / "report.html").read_text(), json.loads((tmp_path / "report.json").read_text())
    assert s["cash"] - s["capital"] == pytest.approx(sum(t["net"] for t in s["trades"] if t["counts"])) and s["account"]["trades"] >= 5 and set(back["markets"]) == {"BTC", "GOLD", "SILVER"}
    assert {t["market"] for t in s["trades"] if t["counts"] and t["entry_ts"]} >= {"GOLD", "SILVER"} and not re.search(r"\b(nan|inf|None(?! ?finished|\.))\b", page) and "Shuffle" not in page
    assert "still running" in markdown_all(s, False)
    t = s["twins"]
    assert t["all"]["n"] == sum(x["n"] for x in t["market"].values()) == sum(x["n"] for x in t["setup"].values()) > 5


# -- order books, walls and the call against put check ---------------------------------------------------------------
def wall_eye(size=200.0):
    """Bids and asks of 5 at every dollar, and one large order to sell 40 to 45 above."""
    eye = Eye("bybit")
    asks = [(50_000.0 + k, 5.0) for k in range(1, 200)] + [(50_042.5, size)]
    eye.depth(Depth("bybit", T0, True, tuple((50_000.0 - k, 5.0) for k in range(1, 200)), tuple(asks)))
    eye.step(T0 + 1, 150.0, 1000.0)
    return eye


def to_the_wall(eye, t):
    """Everything under the wall is bought, so that price stands at it."""
    eye.depth(Depth("bybit", t, False, tuple((50_000.0 + k, 5.0) for k in range(0, 40)), tuple((50_000.0 + k, 0.0) for k in range(1, 40))))
    eye.step(t, 150.0, 1000.0)


def test_a_wall_that_takes_heavy_orders_and_stays_has_held():
    eye = wall_eye()
    w, = eye.walls
    assert (w.side, w.low, w.high) == (-1, 50_040.0, 50_044.5) and w.times == 9 and eye.count["seen"] == 0 and not w.met
    to_the_wall(eye, T0 + 30)
    assert w.met and not w.held
    for k in range(10):
        eye.trade(Trade("bybit", T0 + 31 + k, 50_042.5, 9.0, 1))
        eye.trade(Trade("bybit", T0 + 31 + k, 50_042.5, 50.0, -1))                  # sellers in a hurry do not eat a sell order
        eye.depth(Depth("bybit", T0 + 31 + k, False, (), ((50_042.5, 200.0 - 8 * (k + 1)),)))
        eye.step(T0 + 31 + k, 150.0, 1000.0)
    assert w.held and w.hit == 90 and not w.end and eye.count == dict(seen=1, away=0, met=1, held=1, pulled=0, eaten=0)


def test_a_wall_is_pulled_or_eaten_and_late_trades_still_explain_it():
    eye = wall_eye()
    w, = eye.walls
    to_the_wall(eye, T0 + 30)
    eye.depth(Depth("bybit", T0 + 40, False, (), ((50_042.5, 0.0),)))
    eye.step(T0 + 40, 150.0, 1000.0)
    assert not w.end                                                                 # the trades may still be on their way
    eye.step(T0 + 44, 150.0, 1000.0)
    assert w.end == "pulled" and not eye.walls and eye.count["pulled"] == 1
    eye = wall_eye()
    w, = eye.walls
    to_the_wall(eye, T0 + 30)
    eye.depth(Depth("bybit", T0 + 40, False, (), ((50_042.5, 0.0),)))
    eye.step(T0 + 40, 150.0, 1000.0)
    eye.trade(Trade("bybit", T0 + 39.5, 50_042.5, 190.0, 1))
    eye.step(T0 + 44, 150.0, 1000.0)
    assert w.end == "eaten" and eye.count["eaten"] == 1
    eye = wall_eye(size=14.0)
    assert not eye.walls                                                              # large, but not large enough


def test_a_missed_change_of_the_book_breaks_the_line():
    b = feeds.Books("delta", 0.001)
    m = dict(type="ob_updates", action="snapshot", seq=5, ts=int(T0 * 1e6), sy="BTCUSD", b=[["50000", "10"]], a=[["50001", "20"]])
    d, = b.delta(m)
    assert d.fresh and d.bids == ((50_000.0, 0.01),) and d.asks == ((50_001.0, 0.02),) and d.ts == pytest.approx(T0)
    assert not b.delta({**m, "action": "update", "seq": 6})[0].fresh
    with pytest.raises(feeds.Broken):
        b.delta({**m, "action": "update", "seq": 8})
    with pytest.raises(feeds.Broken):
        feeds._safely(b.delta, json.dumps({**m, "action": "update", "seq": 9}), "x")          # until a complete book comes, nothing is believed


def test_wall_test_needs_a_held_wall_at_a_price_that_matters():
    w = Wall("bybit", -1, 90_020.0, 90_029.5, T0 - 120, 80.0, 60.0, 9.0, met=T0 - 40, hit=40.0, held=T0 - 20)
    ok = dict(walls=[Seen(w, 90_020.0, 90_029.5, 5.4e6)], marks=[(90_025.0, "yesterday's most traded price"), (89_700.0, "today's value area low")], cost=20.0, now15=-.1)
    s = wall(moment(**ok))
    assert s.side == -1 and s.setup == "wall" and s.stop == pytest.approx(90_080) and s.target == 89_700 and "yesterday's most traded price" in s.why
    assert wall(moment(**{**ok, "marks": [(89_700.0, "x")]})) is None and wall(moment(**{**ok, "now15": .5})) is None
    assert wall(moment(**{**ok, "walls": [Seen(replace(w, held=0.0), 90_020.0, 90_029.5, 5.4e6)]})) is None
    assert wall(moment(**{**ok, "marks": [(90_025.0, "x")]})).target == pytest.approx(89_800)       # no level in reach: 2.5 times the risk
    assert wall(moment(**ok, reach=80.0)) is None                                                            # too far for three hours


def test_the_trade_ends_when_its_wall_is_pulled_and_staying_is_followed():
    d = Desk(replace(asking(), account="wall"))
    s = Signal("wall", 1, 89_400.0, 91_200.0, 7200, 0.0, "x")
    c = quoted(.45, T0)
    p = d.decide(s, "live", T0, 90_000.0, 90_000.0, 0.004, c)
    q = {x.symbol: x for x in c}
    d.fill(T0 + 1, 90_000.0, q)
    assert p.entry_ts and p.counts
    d.turned(p, T0 + 10, GONE["pulled"])
    d.fill(T0 + 12, 90_000.0, q)
    assert p.reason == "the wall was pulled" and p.net < 0 and [x.mode for x in d.live] == ["held"]


def test_calls_and_puts_must_agree():
    c = quoted(.45, T0)
    assert parity(c, T0)[0] == {} and parity(c, T0)[1]["rows"] > 10
    bad = next(x for x in c if x.call and x.strike == 90_000)
    bad.bid, bad.ask = bad.bid + 300, bad.ask + 300
    dear, seen = parity(c, T0)
    assert set(dear) == {bad.symbol} and dear[bad.symbol] == pytest.approx(300, abs=20) and seen["odd"] == 1
    e = endings(T0, T0 + 7200, 300, 600, 400)
    k = dict(chain=c, spot=90_000.0, side=1, e=e, now=T0, risk=6.0, capital=235.0, fees=(.0003, .035, .18), max_spread=.1, min_left=3600)
    assert best_contract(**k, avoid=dear)[0].contract.symbol != bad.symbol


def test_heavy_orders_that_do_not_move_price_are_stuck():
    still, fell = [(T0 + k, 90_000.0 - 3 * (k % 3)) for k in range(61)], [(T0 + k, 90_000.0 - k) for k in range(61)]
    s = stuck(still, T0 + 60, -1.2, 60, 100.0, (.4, .2))
    assert s.side == 1 and s.edge == 89_994
    assert stuck(fell, T0 + 60, -1.2, 60, 100.0, (.4, .2)) is None and stuck(still, T0 + 60, -.4, 60, 100.0, (.4, .2)) is None and stuck(still[-20:], T0 + 60, -1.2, 60, 100.0, (.4, .2)) is None
    ok = dict(stuck=Stuck(1, 89_990.0, T0 - 30, -1.2, 60), marks=[(89_985.0, "yesterday's value area low"), (90_180.0, "x")], now15=.2, cost=20.0)
    t = wall(moment(**ok))
    assert t.side == 1 and t.target == 90_180 and "sold into yesterday's value area low" in t.why and t.stop == pytest.approx(89_920)
    assert wall(moment(**{**ok, "now15": -.5})) is None and wall(moment(**{**ok, "marks": [(89_900.0, "x")]})) is None and wall(moment(**{**ok, "price": 90_080.0})) is None


# -- waiting, and momentum ----------------------------------------------------------------------------------------------
def going(state="sideways", side=0, **k):
    return Pace(**{**dict(state=state, side=side, low=89_600.0, high=90_400.0, straight=.05, quick=.2, net15=0.0, net5=0.0, out=0.0, since=0), **k})


def test_pace_tells_a_run_from_a_range():
    flat = [90_000.0 + 60 * (-1) ** k for k in range(61)]
    assert pace(flat, 89_900, 90_100, 100.0).state == "sideways" and pace(flat[:40], 89_900, 90_100, 100.0) is None
    q = pace(flat[:46] + [90_060.0 + 20 * k for k in range(1, 16)], 89_900, 90_100, 100.0)
    assert (q.state, q.side, q.since) == ("fast", 1, 13) and q.out == pytest.approx(2.6) and q.runs(1) and not q.runs(-1)
    q = pace([90_000.0 - 8 * k + 20 * (k % 2) for k in range(61)], 89_400, 90_400, 100.0)
    assert (q.state, q.side) == ("moving", -1)
    r = np.random.default_rng(5).normal(0, 15, (400, 60)).cumsum(1)
    n = [pace([90_000.0, *(90_000 + x)], 90_000 + x[:50].min(), 90_000 + x[:50].max(), 50.0).state for x in r]
    assert n.count("fast") + n.count("moving") < 100 and n.count("sideways") > 160                   # aimless prices are mostly seen as aimless


def test_the_trades_of_27_december_wait_in_a_range():
    """Bought at the top and sold at the bottom of a range, because large orders had traded there and the trend averages happened to agree."""
    z = Zone(1, 89_850.0, 89_985.0, T0 - 600, 5.8)
    m = moment(zones=[z], evidence=dict(exchanges=1, futures=1, vwap=1, breadth=1, frames=1), marks=[(90_250.0, "x")])
    assert locks(m).side == 1 and "large orders" in locks(m).why                                       # what the old rules did
    assert locks(replace(m, pace=going())) is None and locks(replace(m, pace=going("unclear"))) is None and locks(replace(m, pace=going("moving", -1))) is None
    assert locks(replace(m, pace=going("moving", 1))).side == 1


def test_in_a_range_only_from_the_edge_and_only_to_the_other_end():
    w = dict(stuck=Stuck(1, 89_990.0, T0 - 30, -1.2, 60), marks=[(89_985.0, "a"), (90_600.0, "far")], now15=.2, cost=20.0)
    assert wall(moment(**w)).target > 90_000
    assert wall(moment(**w, pace=going(low=89_600.0))) is None                                         # in the middle of the range
    s = wall(moment(**w, pace=going(low=89_950.0, high=90_350.0)))
    assert 90_000 < s.target <= 90_310                                                                 # not beyond the range
    assert wall(moment(**{**w, "cost": 80.0}, pace=going(low=89_950.0, high=90_350.0))) is None          # the range does not pay for the costs
    assert wall(moment(**w, pace=going("fast", -1, low=89_950.0))) is None                             # never against a run


def test_momentum_needs_a_run_that_holds_with_orders_behind_it():
    run = going("fast", 1, low=89_300.0, high=89_900.0, quick=.7, net15=2.0, out=1.0, since=4)
    s = momentum(moment(pace=run, cost=20.0))
    assert s.side == 1 and s.stop == pytest.approx(89_870) and s.target == pytest.approx(90_520) and "left the range" in s.why
    assert "last hour" in momentum(moment(pace=going("moving", 1, straight=.35, net15=.8, net5=.4), cost=20.0)).why
    no = lambda **k: momentum(moment(**{**dict(pace=run, cost=20.0), **k})) is None  # noqa: E731
    assert no(pace=None) and no(pace=going()) and no(pace=replace(run, since=1)) and no(pace=replace(run, out=1.9)) and no(push5=.05) and no(push1=-.2)
    assert no(pace=going("moving", 1, net15=.8, net5=-.1)) and no(evidence=dict(breadth=-1)) and no(bar=Candle(int(T0), 89_950, 90_400, 89_900, 90_000))     # a long wick against it


def test_profit_is_protected_and_staying_is_followed():
    d, c = Desk(asking()), quoted(.45, T0)
    s = Signal("momentum", 1, 89_800.0, 91_200.0, 7200, 0.0, "x")
    p = d.decide(s, "live", T0, 90_000.0, 90_000.0, 0.004, c)
    d.fill(T0 + 1, 90_000.0, {x.symbol: x for x in c})
    risk = abs(p.spot - p.stop)
    d.on_price(T0 + 60, 90_000 + 2.5 * risk)
    d.guard(p, T0 + 70, 90_000 + .5 * risk)
    assert not p.exit_due                                                                              # not far enough ahead to be protected
    d.on_price(T0 + 80, 90_000 + 3.2 * risk)
    d.guard(p, T0 + 90, 90_000 + 1.8 * risk)
    assert not p.exit_due
    d.guard(p, T0 + 95, 90_000 + 1.6 * risk)
    assert p.exit_due and p.reason == "profit protected" and [x.mode for x in d.live if x.id != p.id] == ["held"]


# -- the base: 1h and 4h trend, 15m setup, 5m entry, 1m for scalps ------------------------------------------------------------
def view(prices, seconds, atr=100.0, way=0, age=.5, last=None):
    """Candles that close at these prices; `last` is (open, high, low, close) of the forming one."""
    c = [Candle(int(T0) + seconds * k, o, max(o, p) + 5, min(o, p) - 5, p) for k, (o, p) in enumerate(zip([prices[0], *prices], prices))]
    c.append(Candle(int(T0) + seconds * len(prices), *(last or (prices[-1], prices[-1] + 5, prices[-1] - 5, prices[-1]))))
    return View(c, atr, way, c[-1].close - way * 60, c[-1].close - way * 160, seconds, age)


def climbing(**k):
    """1 hour and 15 minutes up; the 15-minute candle that is forming took out the last low and came back; price breaks the last 5-minute high."""
    up = [89_000.0 + 40 * n for n in range(26)]
    d = dict(tf={"4h": view(up, 14400, way=1), "1h": view([*up[:20], 91_200.0, 90_700.0, 90_300.0, 90_100.0], 3600, way=1), "15m": view([*up[:-1], 90_010.0], 900, 150.0, 1, last=(90_010, 90_030, 89_900, 90_000)),
                 "5m": view([89_990.0, 89_960.0, 89_940.0, 89_950.0], 300, last=(89_950, 90_002, 89_945, 90_000)), "1m": view([89_950.0, 89_960.0, 89_970.0, 89_975.0], 60, 40.0, last=(89_975, 90_001, 89_974, 90_000))}, now15=.2, cost=20.0)
    return moment(**{**d, **k})


def test_the_large_timeframes_say_trend_or_sideways():
    assert trend(climbing()).side == 1
    tf = climbing().tf
    assert trend(climbing(tf={**tf, "4h": replace(tf["4h"], trend=-1)})).side == 0 and trend(climbing(tf={**tf, "1h": replace(tf["1h"], trend=0)})).side == 0
    flat = trend(climbing(tf={**tf, "15m": view([90_000.0 + 60 * (-1) ** n for n in range(26)], 900, 150.0, 1)}))
    assert flat.side == 0 and "went nowhere" in flat.why


def test_a_15_minute_setup_waits_for_the_5_minute_entry():
    s, m = Steps(), climbing()
    wait = climbing(tf={**m.tf, "5m": view([89_990.0, 90_050.0, 90_060.0, 90_040.0], 300, last=(90_040, 90_042, 89_990, 90_000))})
    assert s.look(wait) == [] and s.setup.side == 1 and "15m sweep of the last low" in s.setup.why and "waiting for the 5m entry" in s.now
    x, = s.look(replace(m, now=T0 + 60))
    assert (x.setup, x.side, x.share) == ("swing", 1, 1.0) and x.stop < 89_895 and x.goals == tuple(sorted(x.goals)) and x.hold == 72 * 3600 and x.why.endswith("5m entry")
    assert min(x.goals) >= 2 * (90_000 - x.stop) and s.setup is None
    assert not confirmed(replace(m, push5=-.2), m.tf["5m"], 1) and not confirmed(m, m.tf["5m"], -1)


def test_without_a_5_minute_entry_it_steps_down_to_1_minute():
    s, m = Steps(), climbing()
    five = view([90_060.0, 90_055.0, 90_050.0, 90_040.0], 300, last=(90_040, 90_042, 89_960, 90_000))               # no break, but its own sweep of the last low
    five.c[-2] = replace(five.c[-2], low=89_990.0)
    m = climbing(tf={**m.tf, "5m": five}, marks=[(90_260.0, "yesterday's value area high")])
    assert s.look(m) == [] and s.look(replace(m, now=T0 + 600)) == [] and not s.setup.moved
    x, = s.look(replace(m, now=T0 + 901))
    assert (x.setup, x.share) == ("scalp", .5) and x.goals[0] == 260 and x.why.endswith("1m entry") and s.count["stepped down to 1m"] == 1
    assert s.look(replace(m, now=T0 + 3700)) == [] and (s.setup is None or s.setup.since > T0)                          # an old setup is dropped


def test_a_small_trade_against_a_run_that_is_far_ahead():
    s, m = Steps(), climbing()
    q = view([88_500.0 + 40 * n for n in range(26)], 900, 150.0, 1, last=(89_900, 90_060, 89_890, 90_000))
    five = view([89_900.0, 89_950.0, 90_000.0, 90_020.0], 300, last=(90_020, 90_060, 89_995, 90_000))                      # took out the last high and came back
    one = view([90_050.0, 90_040.0, 90_030.0, 90_020.0], 60, 40.0, last=(90_020, 90_021, 89_998, 90_000))
    m = climbing(tf={**m.tf, "15m": replace(q, fast=89_700.0), "5m": five, "1m": one}, push1=-.3, push5=.2, now15=-.2, evidence={})
    x = next(x for x in s.look(m) if x.setup == "pullback")
    assert (x.side, x.share) == (-1, .4) and x.stop > 90_060 and x.goals == (300.0,) and x.hold == 5400


def test_the_contract_is_chosen_by_delta_premium_and_the_time_to_the_target():
    d, c = Desk(asking()), quoted(.45, T0)
    d.cfg.wait = 60.0
    d.move = lambda a, b: .45 * math.sqrt((b - a) / YEAR)
    s = Signal("swing", 1, 89_700.0, 91_000.0, 72 * 3600, 0.0, "x", goals=(1_000.0, 1_600.0, 9_000.0))
    p = d.decide(s, "live", T0, 90_000.0, 90_000.0, .004, c)
    got = next(x for x in c if x.symbol == p.symbol)
    assert p.target - 90_000 in (1_000, 1_600) and p.until <= got.expiry - 3600 and "chance of the target" in p.note and "delta +0." in p.note and "premium $" in p.note
    assert d.decide(replace(s, setup="scalp", goals=(9_000.0,)), "live", T0, 90_000.0, 90_000.0, .004, c) is None and "too far" in d.why
    a, b = (Desk(asking()) for _ in range(2))
    a.move = b.move = d.move
    full, half = (k.decide(replace(s, share=w), "live", T0, 90_000.0, 90_000.0, .004, c) for k, w in ((a, 1.0), (b, .5)))
    assert half.risk <= .55 * full.risk


def test_steps_survive_a_hand_over():
    s = Steps(Setup(1, 5.0, ["x"], 7.0, 3.0, True), {"swing": 4.0}, {3.0: T0}, 6.0, {"pullbacks": 2})
    t = Steps.load(json.loads(json.dumps(s.dump())))
    assert t == s


def test_a_chart_pattern_never_starts_a_trade_but_may_support_one():
    """Reel "two quants": who is on the other side, and why must they trade?"""
    s, m = Steps(), climbing()
    calm = view([*[89_000.0 + 40 * n for n in range(25)], 90_010.0], 900, 150.0, 1, last=(90_010, 90_030, 89_990, 90_000))      # at its average, no sweep
    only = climbing(tf={**m.tf, "15m": replace(calm, fast=89_990.0, slow=89_800.0)})
    assert find(only, only.tf["15m"], 1, "15m")[1] == ["15m pullback to its average"]
    assert s.look(only) == s.look(replace(only, now=T0 + 1)) == [] and s.setup is None and s.count == {"chart pattern only": 1} and "no 15m setup" in s.now
    both = find(replace(m, tf={**m.tf, "15m": replace(m.tf["15m"], fast=89_990.0, slow=89_800.0)}), replace(m.tf["15m"], fast=89_990.0, slow=89_800.0), 1, "15m")[1]
    assert both == ["15m sweep of the last low", "15m pullback to its average"] and because("; ".join(both)) == ["sweep of the last"]


def test_the_old_ceiling_is_the_new_floor():
    """Reel "liquidity walls": a turning point of the 1-hour chart breaks, price leaves it, comes back and holds."""
    m, x = climbing(), 89_905.0
    hour = view([89_500.0, 89_700.0, x - 5, 89_700.0, 89_600.0, 89_650.0, 90_100.0], 3600, way=1)                               # its high at 89,905 is a turning point
    def go(closes, low=89_915.0):
        q = view(closes, 900, 150.0, 1, last=(89_960, 89_985, low, 89_980))
        q.c[:] = [replace(c, start=c.start + 4 * 3600) for c in q.c]                                                              # after that high was made
        return _returned(replace(m, price=89_980.0, tf={**m.tf, "1h": hour, "4h": view([89_000.0] * 9, 14400)}), q, 1)
    assert go([89_600.0, 89_800.0, 89_950.0, 90_120.0, 90_060.0, 89_960.0]) == (x - 45, "return to the broken 1h high")
    assert go([89_600.0, 89_800.0, 89_950.0, 90_000.0, 89_980.0, 89_960.0]) is None                                              # never really left it
    assert go([89_600.0, 89_800.0, 89_950.0, 90_120.0, 90_060.0, 89_960.0], 89_850.0) is None                                    # fell back through it
    assert go([89_600.0, 89_800.0, 89_850.0, 89_870.0, 89_880.0, 89_890.0]) is None                                              # not broken yet


def test_gold_and_silver_wait_for_new_york():
    at = lambda *a: metals_open(datetime(*a, tzinfo=timezone(timedelta(hours=5.5))).timestamp())  # noqa: E731
    assert not at(2026, 12, 27, 13) and not at(2026, 12, 28, 4, 29) and at(2026, 12, 28, 4, 31) and at(2026, 12, 29, 12)
    assert not at(2026, 12, 29, 4) and not at(2027, 1, 1, 12) and not at(2027, 1, 2, 12) and at(2027, 1, 4, 5)
