import asyncio
import json
import math
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from btcopt import cli, feeds, report
from btcopt.desk import Desk
from btcopt.engine import Engine
from btcopt.forecast import VolForecast, fit_start
from btcopt.market import Board, Candle, Flow, Frame, Mark, Quote, Trade, Zone
from btcopt.odds import KEYS, LiveOdds
from btcopt.options import LOT, YEAR, Contract, best_contract, endings, fee, implied, parse_symbol, price, push_from, worth
from btcopt.settings import Settings
from btcopt.setups import Moment, Signal, Watcher, block, day_trend, order_flow, sweep
from btcopt.sim import Market, history, play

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
    return Settings(wait=0, max_cost=1e9)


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
    d, cs = Desk(Settings(max_cost=1e9, **k)), quoted(.5, T0)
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
    """Same addresses, same message forms, real sockets. Runs for half a minute."""
    import websockets

    m, listed = Market(time.time(), 3, 1.0), []
    m.now = math.floor(time.time())
    h = history(math.floor(time.time() / 60) * 60, 46 * 1440, m.spot, m.rng, .45, .2)

    class Rest(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            u, q = self.path.split("?")[0], dict(x.split("=") for x in self.path.partition("?")[2].split("&") if x)
            if u == "/v2/history/candles":
                i = np.where((h.ts >= float(q["start"])) & (h.ts <= float(q["end"])))[0]
                r = {"result": [dict(time=int(h.ts[k]), open=h.o[k], high=h.h[k], low=h.l[k], close=h.c[k], volume=1000) for k in i[::-1]]}
            elif u == "/api/v3/klines":
                i = np.where(h.ts * 1000 >= float(q["startTime"]))[0][:1000]
                r = [[int(h.ts[k] * 1000), str(h.o[k]), str(h.h[k]), str(h.l[k]), str(h.c[k]), "1", 0, str(h.value[k]), 5, "1", str(h.taker_buy[k]), "0"] for k in i]
            elif u.startswith("/v2/trades/") and u != "/v2/trades/BTCUSD":
                r = {"result": [dict(timestamp=int((time.time() - 40) * 1e6), price="0.1", size=3, buyer_role="maker")]}
            elif u == "/v2/trades/BTCUSD":
                r = {"result": list(listed)[::-1][:50]}
            else:
                r = {"result": [dict(symbol=c.symbol, spot_price=str(m.spot), mark_vol=".45", oi="10", quotes=dict(best_bid=str(x.bid), bid_size="900", best_ask=str(x.ask), ask_size="900"))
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
    at, asked = f"http://127.0.0.1:{rest.server_port}", []

    async def delta(ws):
        asked.append(json.loads(await ws.recv()))
        asked.append(json.loads(await ws.recv()))
        n = 0
        while True:
            n += 1
            us = int((time.time() - 40) * 1e6)       # this computer's clock is 40 seconds ahead
            for e in m.second():
                if isinstance(e, Quote):
                    await ws.send(json.dumps(dict(type="ob_l1", sy="BTCUSD", ts=us, bp=str(e.bid), bs=str(e.bid_size), ap=str(e.ask), **{"as": str(e.ask_size)})))
                elif e.venue == "delta":
                    listed.append(dict(timestamp=us, price=str(e.price), size=e.btc / LOT, buyer_role="taker" if e.side > 0 else "maker"))       # the socket stays silent, as the real one does
            await ws.send(json.dumps(dict(type="ticker", sy="BTCUSD", sp=str(m.spot), ts=us, d=[])))
            await ws.send("this is not json")
            if n == 25 and len(asked) == 2:
                return await ws.close()       # the line breaks once
            await asyncio.sleep(.2)

    async def binance(ws):
        while True:
            await ws.send(json.dumps(dict(e="aggTrade", p=str(m.spot), q="0.5", T=int((time.time() - 40) * 1000), m=False)))
            await asyncio.sleep(.1)

    async def main():
        async with websockets.serve(delta, "127.0.0.1", 0) as a, websockets.serve(binance, "127.0.0.1", 0) as b:
            url = lambda s: f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"  # noqa: E731
            for part in (12 / 3600, None):                 # two computers, one after the other
                run = cli.Run(Settings(history_days=45), tmp_path / "live", 26 / 3600, "t", part, 1 / 60)
                run.rest = run.binance = at
                run.socket, run.trades = url(a), {"binance": (url(b), [], feeds.binance, None)}
                await asyncio.to_thread(run.prepare)
                run.leave_at = time.time() + part * 3600 if part else run.leave_at
                began.append(run.began)
                s = await run.go(0)
                states.append(json.loads(run.state.read_text())["over"])
            return run, s

    began, states, sent = [], [], []
    monkeypatch.setattr(cli, "publish", lambda f, n=5: sent.append((f / "README.md").read_text()))
    run, s = asyncio.run(main())
    rest.shutdown()
    assert asked[1]["payload"]["channels"][1]["name"] == "ob_l1" and asked[1]["payload"]["channels"][1]["symbols"][0] == "BTCUSD" and len(asked[1]["payload"]["channels"][1]["symbols"]) == 4
    assert run.status.count["delta"] > 60 and (run.status.drops.get("delta", 0) <= 1) and run.status.count["binance"] > 80
    assert run.shift == pytest.approx(40, abs=1) and "candle" not in run.status.state
    assert run.engine.start_odds.checks > 5000 and run.engine.price and len(run.engine.chain) > 40 and s["covered"] > .5
    assert began[0] == began[1] and states == [False, True] and run.faults == 0 and sent == [] and len(listed) > 40 and .85 * len(listed) < run.engine.board.flows["delta"].trades <= len(listed) and run.engine.board.flows["binance"].trades > run.status.count["binance"]
    assert (tmp_path / "live" / "report.html").exists() and json.loads(run.state.read_text())["over"] is True


def test_an_interrupted_test_goes_on_and_an_old_one_is_written_down(real, tmp_path, monkeypatch):
    monkeypatch.setattr(feeds, "price_at", lambda symbol, ts, rest: None)
    cfg = Settings(data_dir=str(tmp_path))
    run = cli.Run(cfg, tmp_path / "runs" / "1", 12)
    run.engine = real
    run.save()
    assert cli.pick(cfg, False) == run.folder                      # still inside its 12 hours
    run.began -= 13 * 3600
    run.save()
    new = cli.pick(cfg, False)
    assert new != run.folder and (run.folder / "report.html").exists() and json.loads(run.state.read_text())["over"]
    assert cli.pick(cfg, False) != run.folder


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
    assert Settings.load("config/settings.toml").capital == 20000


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
    run.engine = real
    s = report.write(real, run.folder, 12, T0, T0 + 18000)
    run.save()
    run.files(s)
    assert cli.publish(run.folder) and "still running" in (run.folder / "README.md").read_text()
    monkeypatch.chdir(tmp_path / "two")
    f = cli.fetch("77", Path("data"))
    d = json.loads((f / "state.json").read_text())
    assert d["tag"] == "77" and not d["over"] and not (cli.fetch("78", Path("data")) / "state.json").exists()
    soon, late = Engine(Settings()), Engine(Settings())
    soon.load(d["engine"], real.last + 90)
    late.load(d["engine"], real.last + 3600)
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
    cfg = Settings(data_dir=str(tmp_path), wait=0)
    en, cs = Engine(cfg), quoted(.5, T0)
    en.chain, en.first, en.last, en.price = {c.symbol: c for c in cs}, T0, T0, 90000.0
    p = en.desk.decide(signal(), "live", T0, 90000, 90000, .008, cs)
    real_name = f"C-BTC-{int(next(c.strike for c in cs if c.symbol == p.symbol))}-271226"
    c = en.chain[p.symbol]
    en.desk.fill(T0 + 1.1, 90000, en.chain)
    p.symbol, en.last = real_name, T0 + 600
    run = cli.Run(cfg, tmp_path / "runs" / "1", 12, "9")
    run.engine, run.began = en, time.time() - 13 * 3600
    run.save()

    def again(answer):
        r = cli.Run(cfg, run.folder, 12, "9")
        r.engine.load(json.loads(run.state.read_text())["engine"], T0 + 4e4)
        monkeypatch.setattr(feeds, "price_at", answer)
        return r, r.end_late()

    state = run.state.read_text()
    r, s = again(lambda symbol, ts, rest: 90100.0 if symbol == feeds.PERP else c.mid + 50)
    q = r.engine.desk.positions[0]
    assert q.sell == pytest.approx(c.mid + 50 - (c.ask - c.mid)) and q.counts and q.exit_spot == 90100 and s["live"]["trades"] == 1 and "recorded" in q.note
    run.state.write_text(state)
    r, s = again(lambda symbol, ts, rest: None)
    q = r.engine.desk.positions[0]
    assert not q.counts and q.net == 0 and s["account"]["trades"] == 0 and r.engine.desk.cash == 20000


def test_the_last_part_stays_to_the_end():
    run = cli.Run(Settings(), Path("x"), 12, "t", part=12 - .005)
    assert 0 < run.ends - run.leave_at < 900
