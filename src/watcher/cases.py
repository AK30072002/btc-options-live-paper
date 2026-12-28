"""Every signal and every trade as one case: why the system took this side, what spoke against it at that second, what happened then."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from btcopt.market import ASSETS, metals_open
from btcopt.setups import SETUPS
from btcopt.steps import REASONS

from .archive import SAID, Orders, rows
from .chart import Chart, pattern, shape

LATER = 4 * 3600.0                             # so long the price is watched after the end
BASE = ("swing", "scalp", "pullback")
H = 3600.0

# What each warning means. All limits were fixed on 28 December and stay as they are until the weekly report.
WARN = {
    "move4h": "Against the move of the last 4 hours", "move1h": "Against the move of the last hour", "orders": "More orders on the other side in the last 15 minutes",
    "candle": "The 15-minute candle pointed the other way", "late": "Late: price had already run this way for half an hour", "place": "Bought near the top or sold near the bottom of the last 6 hours",
    "average": "On the wrong side of the day's average price", "tight": "Stop closer than a normal 15-minute candle", "far": "Target further than price normally goes in that time",
    "way": "A turning point of the 4-hour chart in the way", "weak": "Only reason: the last candle's low or high was taken out", "sideways": "The system itself saw no trend",
    "quiet": "Quiet market", "again": "The same side had just lost", "costs": "Costs were a quarter of the stop or more", "news": "A headline in the hour before pointed the other way", "event": "A planned US number or speech within an hour",
}
END = {
    "right": "Right: target reached", "gain": "Closed with a gain before the target", "wrong": "Wrong direction", "shaken": "Right direction, but stopped out first",
    "turned": "In profit, then turned round", "nothing": "Too little movement, time ran out", "costs": "Right before costs, a loss after costs", "early": "Closed because the trend changed",
    "open": "Still open", "wait": "Lost; the cause is decided four hours after the end",
}
SEEN = [       # what the texts of the system mean; {a} is low or high, {b} those who were caught, {c} what they did
    (r"sweep of the last", "price went past the last candle's {a} and came back, so the stop-losses there were taken out"),
    (r"did not move price", "a lot was {c} and price still did not go {d}, so those traders are stuck"),
    (r"waiting order held", "a large waiting order took everything and did not give way"),
    (r"left its range", "price left its range and stayed outside"),
    (r"return to the broken (\S+) (\w+)", "price came back to a {0} {1} that it had broken before"),
    (r"pullback to 0\.618", "price had come back about 62% of the last move (chart pattern)"),
    (r"pullback to its average", "price had come back to its average (chart pattern)"),
    (r"holds at (.+)", "price held at {0} (level)"),
    (r"left a zone of large orders", "price left a zone where large orders had traded"),
    (r"nine candles", "nine candles in one direction, so the move looked tired (chart pattern)"),
    (r"ran ([\d.]+) ranges ahead", "price had run {0} candle lengths away from its average, so a small trade back to it"),
]


@dataclass(slots=True)
class Case:
    market: str
    setup: str
    side: int
    ts: float
    price: float
    stop: float                                # distances
    target: float
    until: float
    cost: float
    why: str = ""
    refused: str = ""
    end: float = 0.0
    move: float = 0.0
    flip: float | None = None                  # what the opposite trade made, after costs, in stop distances
    trade: dict | None = None                  # the paper trade, if there was one
    warn: dict[str, str] = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    result: str = "open"
    told: str = ""

    @property
    def account(self) -> bool:
        return bool(self.trade and self.trade["counts"])

    @property
    def base(self) -> bool:
        return self.setup in BASE

    @property
    def key(self) -> str:
        return f"{self.market}-{int(self.ts)}-{self.setup}"

    @property
    def r(self) -> float:
        """Result after costs for each unit lost at the stop."""
        return (self.move - self.cost) / (self.stop + self.cost) if self.end else 0.0


def reasons(why: str, side: int) -> list[str]:
    """The system's own reason, said in full."""
    w = dict(a="low" if side > 0 else "high", c="sold" if side > 0 else "bought", d="down" if side > 0 else "up")
    out = []
    for part in re.split(r"[;,] ", why):
        for rx, say in SEEN:
            m = re.search(rx, part)
            if m:
                tf = re.match(r"(?:15m: )?(\d+m) ", part)
                s = say.format(*m.groups(), **w)
                s = f"{tf[1]}: {s}" if tf else s
                if s not in out:
                    out.append(s)
                break
    return out


FIRST = {     # which warning explains an ending best, the strongest first
    "wrong": "move4h candle move1h orders weak sideways late event way place average again quiet tight far news", "wait": "move4h candle move1h orders weak sideways late event way place average again quiet tight far news",
    "shaken": "tight event late place quiet move1h candle orders weak news", "turned": "way far event move4h late place orders candle sideways weak quiet tight news",
    "nothing": "quiet far sideways weak way", "costs": "costs far quiet way sideways", "early": "move4h sideways move1h orders candle weak late way",
}


def cause(c: Case) -> list[str]:
    """The one or two warnings that fit the ending best. Likely, not proven: the table of all signals has to confirm it."""
    return [w for w in FIRST.get(c.result, "").split() if w in c.warn][:2]


def label(why: str) -> str:
    """What the system thought of the big picture."""
    m = re.match(r"(1h \w+, 4h \w+(?:, but the last 6 hours went nowhere)?)", why)
    return m[1] if m else ""


def collect(a: dict) -> list[Case]:
    out = []
    for k, m in a["markets"].items():
        said = {}
        for e in m["events"]:
            x = SAID.match(e["text"]) if e["kind"] == "signal" else None
            if x and x["mode"] == "live":
                said.setdefault((x["name"], 1 if x["way"] == "up" else -1), []).append((e["ts"], x["why"], x["no"] or ""))
        near = lambda key, ts: next((x for x in said.get(key, []) if abs(x[0] - ts) < 1.5), None)  # noqa: E731
        flips = {t["of"]: t for t in m["tracks"] if t["kind"] == "flip"}
        trades = [p for p in m["positions"].values() if p["mode"] in ("live", "missed") and p["entry_ts"]]
        taken = set()
        for t in m["tracks"]:
            if t["kind"] != "signal":
                continue
            c = Case(k, t["setup"], t["side"], t["ts"], t["price"], t["stop"], t["target"], t["until"], t["cost"], end=t["end"], move=t["move"])
            f = flips.get(t["of"])
            if f and f["end"]:
                c.flip = (f["move"] - f["cost"]) / (f["stop"] + f["cost"])
            c.trade = next((p for p in trades if p["mode"] == "live" and p["setup"] == c.setup and abs(p["decided"] - c.ts) < 1.5), None)
            if c.trade:
                taken.add(c.trade["id"])
            x = near((SETUPS[c.setup], c.side), c.ts)
            c.why, c.refused = (x[1], x[2]) if x else (c.trade["why"], "") if c.trade else ("", "")
            out.append(c)
        for p in trades:                                                        # a trade whose signal was not followed, because the last one still was
            if p["mode"] == "live" and p["counts"] and p["id"] not in taken:
                cost = next((c.cost for c in reversed(out) if c.market == k and c.ts <= p["decided"]), 0.0)
                out.append(Case(k, p["setup"], p["side"], p["decided"], p["spot"], p["side"] * (p["spot"] - p["stop"]), p["side"] * (p["target"] - p["spot"]), p["until"], cost, p["why"],
                                end=p["exit_ts"], move=p["side"] * (p["exit_spot"] - p["spot"]) if p["exit_ts"] else 0.0, trade=p))
    return sorted(out, key=lambda c: c.ts)


def _num(x: float, k: str) -> str:
    d = 0 if k == "BTC" else 2
    return f"${abs(x):,.{d}f}"


def look(c: Case, ch: Chart, od: Orders, news: list[dict]) -> None:
    """What could be seen at the second of the signal. Nothing later is used here."""
    s, t, p, f = c.side, c.ts, c.price, c.facts
    way, other = ("up", "fallen") if s > 0 else ("down", "risen")
    did = "bought" if s > 0 else "sold"
    f["moved"] = {k: ch.moved(t, p, n) for k, n in (("15m", 15), ("30m", 30), ("1h", 60), ("4h", 240), ("24h", 1440))}
    bars = {k: ch.frame(k, t, p) for k in ("5m", "15m", "1h", "4h")}
    size = {k: sum(b.size for b in x[-15:-1]) / max(1, len(x[-15:-1])) for k, x in bars.items()}
    f["candles"] = {k: (shape(x[-1], size[k]), pattern(x), "".join("▲" if b.side > 0 else "▼" if b.side < 0 else "–" for b in x[-4:-1])) for k, x in bars.items() if len(x) > 3}
    f["orders"] = {n: od.share(t, n) for n in (1, 5, 15, 60)}
    f["who"] = od.snaps.get(str(t), {}).get("who", {})
    six = ch.between(t - 6 * H, t - 60)
    lo, hi = (float(ch.l[six].min()), float(ch.h[six].max())) if six.stop > six.start else (p, p)
    f["place"] = (p - lo) / (hi - lo) if hi > lo else 0.5
    f["range"] = (lo, hi)
    f["average"] = od.average(t)

    for k, n, name in (("move4h", "4h", "4 hours"), ("move1h", "1h", "hour")):
        m, z = f["moved"][n]
        if s * z <= -1:
            c.warn[k] = f"price had {other} {_num(m, c.market)} in the last {name}, {abs(z):.1f} times the usual move"
    o = f["orders"][15]
    if o is not None and s * o <= -0.05:
        c.warn["orders"] = f"{abs(o):.0%} more was {'sold' if s > 0 else 'bought'} than {did} in the last 15 minutes"
    b = bars["15m"]
    b = b[-2] if len(b) > 1 and t - b[-1].start < 180 else b[-1]
    if b.side == -s and b.body >= 0.5:
        c.warn["candle"] = f"the 15-minute candle was {'red' if s > 0 else 'green'} with a body of {b.body:.0%}"
    m, z = f["moved"]["30m"]
    if s * z >= 1.5:
        c.warn["late"] = f"price had already gone {way} {_num(m, c.market)} in 30 minutes, {abs(z):.1f} times the usual move"
    at = f["place"] if s > 0 else 1 - f["place"]
    if at >= 0.75:
        c.warn["place"] = f"it {did} at {min(f['place'], 1):.0%} of the last 6 hours' range (0% is the low, 100% the high)" if 0 <= f["place"] <= 1 else f"it {did} beyond the {'high' if s > 0 else 'low'} of the last 6 hours"
    if f["average"] and s * (p - f["average"]) < -0.25 * size["15m"]:
        c.warn["average"] = f"price was {'below' if s > 0 else 'above'} the day's average of {f['average']:,.{0 if c.market == 'BTC' else 2}f}"
    if size["15m"] and c.stop < 0.8 * size["15m"]:
        c.warn["tight"] = f"the stop was {_num(c.stop, c.market)} away, a usual 15-minute candle is {_num(size['15m'], c.market)}"
    hold = min(c.until - t, 24 * H) / 60
    go = ch.usual(t, hold) * p
    if go and c.target > go:
        c.warn["far"] = f"the target was {_num(c.target, c.market)} away, price usually moves {_num(go, c.market)} in {hold / 60:.1f} hours"
    way_ = sorted((s * (x - p), x, n) for x, n in ch.turns(t, p) if n.startswith("4h") and 0.15 * c.stop < s * (x - p) < 0.5 * c.target)
    if way_:
        d, x, n = way_[0]
        c.warn["way"] = f"a {n} at {x:,.{0 if c.market == 'BTC' else 2}f}, only {_num(d, c.market)} ahead"
    if c.base:
        why = [r for r in REASONS if r in c.why]
        if c.why and why == ["sweep of the last"]:
            c.warn["weak"] = "no other clear reason was there. In a moving market almost every candle takes out the last one"
        x = label(c.why)
        if "1h sideways" in x or "nowhere" in x or ("1h up" in x and "4h down" in x) or ("1h down" in x and "4h up" in x):
            c.warn["sideways"] = f"its own view was: {x}"
    n = ch.end(t)
    if n > 300:
        h, l = ch.h[max(0, n - 1440):n], ch.l[max(0, n - 1440):n]  # noqa: E741
        q = [float(h[i:i + 60].max() - l[i:i + 60].min()) for i in range(0, len(h) - 59, 60)]
        last, mean = float(h[-60:].max() - l[-60:].min()), sum(q) / len(q)
        f["hour"] = (last, mean)
        if last < 0.6 * mean:
            c.warn["quiet"] = f"price moved only {_num(last, c.market)} in the last hour, usually {_num(mean, c.market)}"
    if c.stop and c.cost / c.stop >= 0.25:
        c.warn["costs"] = f"costs of {_num(c.cost, c.market)} against a stop of {_num(c.stop, c.market)}"
    for x in news:
        if c.market in x["markets"] and t - H <= x["ts"] <= (t + H if x["planned"] else t) and (x["planned"] or x["tone"].get(c.market, 0) == -s):
            c.warn["event" if x["planned"] else "news"] = x["title"] if x["planned"] else f"{x['source']}: {x['title']}"      # the latest one


def judge(c: Case, ch: Chart, now: float) -> None:
    """How it ended, and what price did in the four hours after it."""
    t = c.trade if c.account else None
    if t and not t["exit_ts"] or not t and not c.end:
        return
    end = t["exit_ts"] if t else c.end
    s, k = c.side, c.market
    best, worst = ch.reach(c.ts + 60, end, s, c.price)
    if t:
        best = max(best, t["best"])
    f = c.facts
    f["best"], f["worst"] = best, worst
    seen = min(now, end + LATER)
    known = now >= end + LATER
    good, bad = ch.reach(end + 60, seen, s, c.price) if seen > end + 60 else (0.0, 0.0)
    f["after"] = (good, bad, (seen - end) / H)
    net = t["net"] if t else c.r
    hit = t["reason"] if t else "stop-loss" if c.move <= -c.stop else "target" if c.move >= c.target else "time is up"
    if hit == "target" and net > 0:
        c.result = "right"
        c.told = f"Price reached the target {_num(c.target, k)} away."
    elif net > 0:
        c.result, c.told = "gain", "It was closed with a gain before the target."
    elif t and hit not in ("stop-loss", "target", "time is up"):
        go = ch.touch(end, seen, s, c.price, c.stop, c.target)
        c.result = "early"
        c.told = f"Closed because {hit}." + (f" At its best it was {_num(best, k)} in profit." if best > 0 else "") + {
            "target": f" Had it stayed, it would have reached the target {(go[1] - end) / 60:.0f} minutes later. The direction was right.", "stop": " Had it stayed, it would have hit the stop."}.get(go[0], "")
    elif (t and t["gross"] > 0) or (not t and c.move > 0):
        c.result, c.told = "costs", "Price went the right way, but not far enough to pay the costs."
    elif hit == "stop-loss":
        back = ch.touch(end, seen, s, c.price, 2 * c.stop, c.target)
        if back[0] == "target":
            c.result = "shaken"
            c.told = f"After the stop, price turned and reached the target anyway, {(back[1] - end) / 60:.0f} minutes later. The direction was right, the stop was hit first."
        elif best >= c.stop or best >= 0.5 * c.target:
            c.result, c.told = "turned", f"It was {_num(best, k)} in profit at its best, then price turned round and hit the stop {_num(c.stop, k)} away."
        elif known or back[0] == "stop":
            c.result = "wrong"
            c.told = f"Price went at most {_num(best, k)} the right way. After the stop it went on, up to {_num(bad, k)} against the trade." if bad > 1.2 * c.stop else \
                f"Price went at most {_num(best, k)} the right way, then to the stop. After that it stayed near the stop."
        else:
            c.result, c.told = "wait", f"Price went at most {_num(best, k)} the right way, then to the stop."
    else:
        c.result, c.told = "nothing", f"In the time allowed, price went at most {_num(best, k)} the right way and {_num(worst, k)} the wrong way."
    if c.flip is None:
        w, at, m = ch.touch(c.ts, min(now, c.until), -s, c.price, c.stop, c.target)
        if w != "time" or now >= c.until:
            c.flip = (m - c.cost) / (c.stop + c.cost)


def build(a: dict, news: list[dict], now: float) -> tuple[list[Case], dict[str, Chart], dict[str, Orders]]:
    charts = {k: Chart(rows(m), None if ASSETS[k].options else metals_open) for k, m in a["markets"].items()}
    orders = {k: Orders(m) for k, m in a["markets"].items()}
    cs = [c for c in collect(a) if len(charts[c.market].t)]
    for c in cs:
        look(c, charts[c.market], orders[c.market], news)
        judge(c, charts[c.market], now)
    for i, c in enumerate(cs):                                    # known at that second: which trades of this side had already lost
        for q in reversed(cs[:i]):
            end = q.trade["exit_ts"] if q.account else q.end
            if q.market == c.market and q.side == c.side and (q.account if c.base else q.setup == c.setup) and end and c.ts - 3 * H <= end <= c.ts:
                if (q.trade["net"] if q.account else q.r) < 0:
                    c.warn["again"] = f"the last {'buy' if c.side > 0 else 'sell'} trade had lost {(c.ts - end) / 60:.0f} minutes before"
                break
    return cs, charts, orders
