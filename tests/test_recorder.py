"""Does the recorder see what the videos describe, and does the score use only what came after?"""
import json
from pathlib import Path

import numpy as np
import pytest

from btcopt.market import Depth, Trade
from recorder import live, page, score, watch
from recorder.watch import COLS, Market

T0 = 1798480000.0


def book(mid, wall=None, size=0.0, base=0.05, n=60):
    """Waiting orders every 0.1 dollars on both sides, and one wall."""
    b = {round(mid - 0.05 - 0.1 * i, 2): base for i in range(n * 5)}
    a = {round(mid + 0.05 + 0.1 * i, 2): base for i in range(n * 5)}
    if wall and size:
        (b if wall < mid else a)[wall] = size
    return tuple(b.items()), tuple(a.items())


class Play:
    def __init__(self, mid=50000.0):
        self.m, self.t, self.mid = Market("BTC"), T0, mid
        self.old = {}
        self.show(*book(mid))

    def show(self, b, a, venue="bybit"):
        new = {(1, p): n for p, n in b} | {(-1, p): n for p, n in a}
        ch = {k: n for k, n in new.items() if self.old.get(k) != n} | {k: 0.0 for k in self.old if k not in new}
        d = Depth(venue, self.t, not self.old, tuple((p, n) for (s, p), n in ch.items() if s > 0), tuple((p, n) for (s, p), n in ch.items() if s < 0))
        self.old = new
        for line in ("deep", "fast"):
            self.m.on(d, line, int(self.t * 1e9))

    def trade(self, side, price, btc, us=None, venue="bybit"):
        self.m.on(Trade(venue, us / 1e6 if us else self.t, price, btc, side), "trade", int(self.t * 1e9))

    def run(self, seconds, quiet=True):
        for i in range(int(seconds * 10)):
            self.t = round(self.t + 0.1, 3)
            if quiet and i % 10 == 3:
                self.trade(1 if (i // 10) % 2 else -1, self.mid, 0.02)
            self.m.fast.ts = self.m.deep["bybit"].ts = self.t
            self.m.tick10(self.t)
            if i % 10 == 9:
                self.m.tick1(self.t)

    def kinds(self):
        return [(s["kind"], s["side"]) for s in self.m.signs]


@pytest.fixture
def warm():
    p = Play()
    for i in range(70):                               # price breathes a little, so that there is a usual move
        p.mid = 50000 + 2 * (i % 2)
        p.show(*book(p.mid))
        p.run(10)
    p.m.signs.clear()
    return p


def test_pieces_with_one_time_stamp_are_one_order(warm):
    for _ in range(5):
        warm.trade(-1, 50001, 2.0, us=1798480700_123456)
    warm.run(1)
    s = [s for s in warm.m.signs if s["kind"] == "order"]
    assert len(s) == 1 and s[0]["side"] == -1 and s[0]["dollars"] == 500010 and s[0]["ts"] == 1798480700.123456


def test_a_wall_that_fills_up_again(warm):
    w = 49990.0
    warm.show(*book(warm.mid, w, 40))
    warm.run(20)
    assert any(x.lasted and x.low <= w <= x.high for x in warm.m.walls["bybit"])
    warm.mid = 49990.05                                # price comes down to it
    for left in (40, 30, 40, 28, 40):
        warm.show(*book(warm.mid, w, left))
        warm.trade(-1, w, 12)
        warm.run(1)
    assert ("refill", 1) in warm.kinds() and ("eaten", -1) not in warm.kinds() and ("vanish", -1) not in warm.kinds()


def test_a_wall_that_is_eaten_and_then_turns_into_a_ceiling(warm):
    w = 49990.0
    warm.show(*book(warm.mid, w, 40))
    warm.run(20)
    warm.mid = 49990.05
    warm.show(*book(warm.mid, w, 40))
    for _ in range(4):
        warm.trade(-1, w, 10)
    warm.mid = 49980.0
    warm.show(*book(warm.mid))
    warm.run(6)
    assert ("eaten", -1) in warm.kinds() and ("refill", 1) not in warm.kinds()
    warm.mid = 49960.0
    warm.show(*book(warm.mid))
    warm.run(5)
    warm.mid = 49989.9
    warm.show(*book(warm.mid))
    warm.run(3)
    assert ("flip", -1) in warm.kinds()


def test_a_wall_that_was_never_real(warm):
    w = 50001.95 + 6
    warm.show(*book(50002, round(w, 2), 60))
    warm.run(20)
    warm.show(*book(50002))
    warm.run(6)
    assert ("vanish", 1) in warm.kinds() and ("eaten", 1) not in warm.kinds()


def test_an_order_that_follows_price_down(warm):
    for i in range(6):
        warm.show(*book(50002 - 12 * i, round(50030.05 - 12 * i, 2), 50))
        warm.run(4)
    assert ("walk", -1) in warm.kinds() and ("walk", 1) not in warm.kinds()


def test_sudden_orders_that_move_price_and_that_do_not(warm):
    for _ in range(3):
        warm.trade(1, warm.mid, 5)
    warm.run(6)
    assert ("absorbed", -1) in warm.kinds()
    warm.run(40)
    warm.m.signs.clear()
    for _ in range(3):
        warm.trade(1, warm.mid, 5)
    warm.run(1)
    warm.mid += 25
    warm.show(*book(warm.mid))
    warm.run(6)
    k = warm.kinds()
    assert ("burst", 1) in k and ("breakout", 1) not in k and ("edge", 1) in k                 # the hour needs half an hour of prices first
    b = next(s for s in warm.m.signs if s["kind"] == "edge")["before"]
    assert b["orders10"] > .9 and set(b) == {"orders10", "busy10", "orders60", "busy60", "book5", "book25", "wall_under", "wall_over", "recent"}


def test_nothing_counts_before_it_is_warm():
    p = Play()
    p.run(30)
    p.trade(1, 50000, 50)
    p.run(8)
    assert not p.m.signs


def test_the_score_uses_only_what_came_after(tmp_path):
    t = T0 + np.arange(9000)
    rng = np.random.default_rng(2)
    p = 50000 + np.cumsum(rng.normal(0, 1, len(t)))
    p[4001:] += np.linspace(0, 900, len(t) - 4001)
    x = np.zeros((len(t), len(COLS)))
    x[:, 0], x[:, 1] = t, p
    s = dict(ts=t[4000], at=t[4000], market="BTC", kind="order", side=1, price=1.0, mid=float(p[4000]), dollars=1, venue="", detail="")
    keep = live.Keep(tmp_path)
    for r in x:
        keep.row("BTC", list(r))
    keep.sign(s)
    keep.sign(dict(s, side=-1, kind="burst"))
    keep.save(t[-1])
    a, b = score.judge(tmp_path)
    assert a["first"] == 1 and b["first"] == -1 and a["moves"][3600] == pytest.approx(p[7600] - p[4000]) and b["moves"][60] == -a["moves"][60]
    y = x.copy()
    y[4001:, 1] = 1e6
    w, z = score.Path_(x), score.Path_(y)
    assert w.usual(t[4000], 900) == z.usual(t[4000], 900) > 0
    assert w.first(t[8999], 1, 5, 7200) is None and w.at(t[-1] + 60) is None              # not known yet is not a loss
    assert len(score.seconds(tmp_path, "BTC")) == 9000


def test_luck():
    assert score.luck([True] * 50 + [False] * 50, list(range(100)))[0] > .5
    assert score.luck([True] * 80 + [False] * 20, list(range(100)))[0] < .001
    assert score.luck([True] * 80, [1] * 80)[0] == 1.0                                     # eighty signs of the same ten minutes prove nothing


def test_carrying_on_after_a_hand_over(warm, tmp_path):
    keep = live.Keep(tmp_path)
    m = Market("BTC")
    for i in range(1800):
        r = [T0 + i, 50000.0 + i % 7, *[0.0] * (len(COLS) - 2)]
        r[COLS.index("bought")], r[COLS.index("cvd")] = 100.0, 5.0 * i
        keep.row("BTC", r)
    keep.save(T0 + 1800)
    live.warm(m, tmp_path, T0 + 1900)
    assert len(m.prices) == 1800 and m.half == pytest.approx(100 * len(m.total)) and m.cvd == 5.0 * 1799
    n = Market("BTC")
    live.warm(n, tmp_path, T0 + 9000)
    assert not n.prices                                                                     # too long ago to say what is usual now
    again = live.Keep(tmp_path)
    again.row("BTC", [T0 + 1800, 1.0, *[0.0] * (len(COLS) - 2)])
    again.save(T0 + 1801)
    assert len(score.seconds(tmp_path, "BTC")) == 1801


def test_time_stamps():
    m = Market("BTC")
    m.on(Trade("binance", 1798480000.123456, 50000, 1, 1), "trade", 1798480000_223456_789)
    m.on(Trade("okx", 1798480000.123, 50000, 1, 1), "trade", 1798480000_223000_000)
    assert m.raw[0][:2] == (1798480000223456789, 1798480000123456) and m.late["binance trades"][0] == pytest.approx(100000.8, abs=1) and m.unit == {"binance trades": True, "okx trades": False}
    assert "timeUnit=MICROSECOND" in live.lines("BTC")[0][1] and "timeUnit" not in live.lines("BTC")[1][1]
    d = live.top({"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 1798480000123, "data": {"b": [["1", "2"]], "a": [["3", "4"]], "u": 7}})[0]
    assert d == Depth("bybit", 1798480000.123, True, ((1.0, 2.0),), ((3.0, 4.0),)) and live.top({"topic": "orderbook.50.BTCUSDT"}) == []


def test_the_page(tmp_path):
    keep = live.Keep(tmp_path)
    for i in range(4000):
        keep.row("GOLD", [T0 + i, 3600 + np.sin(i / 50), *[0.0] * (len(COLS) - 2)])
    before = dict(orders10=.5, orders60=.1, busy10=4, busy60=1, book5=.4, book25=0, wall_under=0, wall_over=9, recent=["order"])
    for i in range(40):
        keep.sign(dict(ts=T0 + 2000 + i, at=T0 + 2000 + i, market="GOLD", kind="breakout", side=1, price=3600.0, mid=3600.0, dollars=0, venue="", detail="x", before=before if i % 2 else before | dict(orders10=0)))
    keep.save(T0 + 4000)
    (tmp_path / "lines.json").write_text(json.dumps(dict(at=T0 + 4000, began=T0, faults=0, speed={"GOLD okx trades": dict(unit="milliseconds", half=80.0, most=120.0, n=99)}, state={"a": "connected", "b": "reconnecting"}, count={}, drops={})))
    page.write(tmp_path)
    s = (tmp_path / "README.md").read_text()
    assert "Out of the range of the last hour" in s and "Lines not connected at the last look: b" in s and "| 80.0 |" in s


def test_it_cannot_touch_the_test():
    code = "".join(p.read_text() for p in (Path(__file__).parents[1] / "src/recorder").glob("*.py"))
    assert "week-1" not in code and "subprocess" not in code and "/orders" not in code and "api_key" not in code.lower() and watch.WARM == 600
