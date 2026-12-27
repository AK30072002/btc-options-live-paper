"""Bitcoin, gold and silver side by side: one paper account, one limit on the risk they share, one report."""
from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import numpy as np

from . import ideas
from .engine import Engine
from .market import ASSETS, with_binance_futures
from .report import CSS, _group, _h, _plain, _price_chart, _said, _table, _tone, ist, pc, rs, summary
from .settings import Settings
from .pace import say
from .setups import SETUPS
from .steps import REASONS, because
from .walls import TIMES

START_LINK = {frozenset(("GOLD", "SILVER")): 0.8}      # before there is enough live data; every other pair starts at 0.15


class Book:
    def __init__(self, cfg: Settings, markets: str | None = None):
        self.cfg = cfg
        self.engines = {k.strip(): Engine(cfg, with_binance_futures(ASSETS[k.strip()]) if cfg.binance_futures else ASSETS[k.strip()]) for k in (markets or cfg.markets).split(",")}
        desks = [e.desk for e in self.engines.values()]
        for k, e in self.engines.items():
            e.desk.together = desks
            e.desk.room = lambda side, want, k=k: self.room(k, side, want)

    def links(self) -> dict[tuple[str, str], float]:
        k = list(self.engines)
        return {(a, b): ideas.link(self.engines[a].minutes, self.engines[b].minutes, START_LINK.get(frozenset((a, b)), 0.15)) for i, a in enumerate(k) for b in k[i + 1:]}

    def room(self, key: str, side: int, want: float) -> float:
        """Rupees that this trade may risk, given what is open: gold and silver bought together are nearly one bet."""
        at = self.links()
        held = [(p.risk * p.side * side, 1.0 if k == key else at.get((k, key), at.get((key, k), 0.0))) for k, e in self.engines.items() for p in e.desk.live if p.counts]
        return ideas.fits(held, want, self.cfg.risk_together)

    @property
    def cash(self) -> float:
        return next(iter(self.engines.values())).desk.cash

    def dump(self) -> dict:
        return {k: e.dump() for k, e in self.engines.items()}

    def load(self, d: dict, resume: float | None = None) -> None:
        for k, e in self.engines.items():
            if k in d:
                e.load(d[k], resume)


# -- what it says -------------------------------------------------------------------------------------
def _twins(*markets: list) -> dict:
    """Signals against their coin-flip twins. The average of both sides is exactly what a coin flip would earn at those moments."""
    by, ts = {}, [t for m in markets for t in m]
    for n, m in enumerate(markets):                 # every market counts its signals from one
        for t in m:
            if t.end and t.kind != "near":
                by.setdefault((n, t.of), {})[t.kind] = t
    both = [(x["signal"].r, x["flip"].r) for x in by.values() if len(x) == 2]
    d = np.array([(a - b) / 2 for a, b in both])
    near = [t for t in ts if t.kind == "near" and t.end]
    hit, lost = [t for t in near if t.move >= t.target], [t for t in near if t.move <= -t.stop]
    return dict(n=len(both), signal=float(np.mean([a for a, _ in both])) if both else None, coin=float(np.mean([(a + b) / 2 for a, b in both])) if both else None,
                right=sum(a > b for a, b in both), t=float(d.mean() / d.std(ddof=1) * sqrt(len(d))) if len(d) > 4 and d.std() > 0 else None,
                near=dict(n=len(hit) + len(lost), won=len(hit), stop=len(lost), cut=len(near) - len(hit) - len(lost), points=sum(t.after for t in near),
                          need=float(np.mean([(t.stop + t.cost) / (t.stop + t.target) for t in near])) if near else None))


def summary_all(b: Book, hours: float, began: float, ended: float) -> dict:
    each = {k: summary(e, hours, began, ended) for k, e in b.engines.items()}
    acc = sorted((p for e in b.engines.values() for p in e.desk.done if p.counts and p.entry_ts), key=lambda p: p.exit_ts)
    net = [p.net for p in acc]
    every = [t for e in b.engines.values() for t in e.tracks]
    half = (began + ended) / 2
    seen = [t for t in every if t.end and t.kind == "signal"]
    s = dict(planned_hours=hours, began=began, ended=ended, capital=b.cfg.capital, cash=b.cash, account=_group(acc), markets=each, names={k: e.asset.name for k, e in b.engines.items()},
             twins=dict(all=_twins(*(e.tracks for e in b.engines.values())), market={k: _twins(e.tracks) for k, e in b.engines.items()}, setup={x: _twins(*([t for t in e.tracks if t.setup == x] for e in b.engines.values())) for x in SETUPS}),
             shuffled=ideas.shuffled(net), halves=[_half([t.r for t in seen if (t.ts < half) == first]) for first in (True, False)],
             links={f"{x}-{y}": v for (x, y), v in b.links().items()}, orders=sum(e.desk._in_account(p.setup) and p.mode == "live" and bool(p.placed) for e in b.engines.values() for p in e.desk.positions))
    s["walls"] = {k: {v: dict(e.count) for v, e in en.eyes.items()} for k, en in b.engines.items()}
    s["pairs"] = {k: en.pairs for k, en in b.engines.items() if en.asset.options}
    s["steps"] = {k: dict(count=en.steps.count, now=en.steps.now) for k, en in b.engines.items()}
    s["pace"] = {k: dict(minutes=en.paced, now=say(en.moment.pace) if en.moment else None) for k, en in b.engines.items()}
    old, new = ([p for en in b.engines.values() for p in q(en)] for q in (lambda en: en.desk.results("before"), lambda en: [p for p in en.desk.done if p.counts and p.entry_ts]))
    s["waiting"] = dict(before=_group(old), now=_group(new))
    s["reasons"] = {k: _group([p for p in acc if k in because(p.why)]) for k in REASONS}
    s["counted"] = [x for x in SETUPS if next(iter(b.engines.values())).desk._in_account(x)]
    s["verdict"] = verdict(s, b.cfg)
    s["trades"] = [dict(market=k) | {x: getattr(p, x) for x in p.__slots__} for k, e in b.engines.items() for p in e.desk.done]
    return s


def _num(x: float | None) -> str:
    return "–" if x is None else f"{x + 0.0:+.2f}".replace("-", "−")


def _half(r: list[float]) -> dict:
    return dict(n=len(r), average=float(np.mean(r)) if r else None)


def verdict(s: dict, cfg: Settings) -> list[str]:
    a, t = s["account"], s["twins"]["all"]
    n = lambda k, w: f"{k} {w}{'s' * (k != 1)}"  # noqa: E731
    out = [f"The paper account went from {rs(s['capital'], False)} to {rs(s['cash'], False)}: {rs(a['net'])} in {n(a['trades'], 'trade')}, {a['won']} won." if a["trades"]
           else "The paper account made no trades: no setup of the account found one worth its costs."]
    if a["trades"]:
        out.append(f"Before costs these trades made {rs(a['gross'])}. Costs took {rs(a['costs'], False)}.")
    if t["n"]:
        beat = f"{t['n']} signals of all setups were followed to their end. They made {t['signal']:+.2f} of a stop distance each, a coin flip at the same moments {t['coin']:+.2f}, before costs."
        out.append(beat + (" The difference could easily be luck." if t["t"] is None or abs(t["t"]) < 2 else " That is more than luck usually gives." if t["t"] > 0 else " The signals did worse than a coin flip."))
    m = t["near"]
    if m["n"]:
        out.append(f"The 90% version (near target, stop {ideas.NEAR:g} times as far) won {m['won']} of {m['n']} finished ({pc(m['won'] / m['n'])}). It needs {pc(m['need'])} to break even. With {rs(cfg.risk_per_trade, False)} at the stop and the {m['cut']} still open counted at the last price, it made {rs(m['points'] * cfg.risk_per_trade)}.")
    return out


# -- the page ------------------------------------------------------------------------------------------------
def page_all(b: Book, s: dict) -> str:
    a, tw, names = s["account"], s["twins"], s["names"]
    head = ["", "Trades", "Won", "Before costs", "Costs", "Result"]
    row = lambda n, g: [n, g["trades"], f"{g['won']} ({pc(g['won'] / g['trades'])})" if g["trades"] else "–", _tone(g["gross"]) if g["trades"] else "–", rs(g["costs"], False) if g["trades"] else "–", _tone(g["net"]) if g["trades"] else "–"]  # noqa: E731
    new = [r for x in s["counted"] for k, m in s["markets"].items() for r in (row(f"{SETUPS[x]}, {names[k]}", m["setups"][x]["live"]),)]
    olds = [row(f"{names[k]}: {SETUPS[x]}", m["setups"][x]["live"]) for x in SETUPS if x not in s["counted"] for k, m in s["markets"].items() if m["setups"][x]["live"]["trades"]]
    say = lambda n, t: [n, t["n"], _num(t["signal"]), _num(t["coin"]), f"{t['right']} of {t['n']}" if t["n"] else "–", "–" if t["t"] is None else f"{t['t']:+.1f}"]  # noqa: E731
    flips = [say("<b>All signals</b>", tw["all"])] + [say(names[k], t) for k, t in tw["market"].items()] + [say(SETUPS[x], t) for x, t in tw["setup"].items() if t["n"]]
    near = lambda n, t: [n, t["n"], f"{t['won']} ({pc(t['won'] / t['n'])})" if t["n"] else "–", pc(t["need"]), t["stop"], t["cut"], _tone(t["points"] * b.cfg.risk_per_trade) if t["n"] + t["cut"] else "–"]  # noqa: E731
    nears = [near("<b>All signals</b>", tw["all"]["near"])] + [near(names[k], t["near"]) for k, t in tw["market"].items()]
    sh, (h1, h2) = s["shuffled"], s["halves"]
    robust = [f"Order of the trades: the deepest fall was {rs(sh['happened'], False)}. In 1,000 other orders of the same trades it was usually {rs(sh['usual'], False)}, and {rs(sh['bad'], False)} or more in the worst 5%." if sh
              else "Order of the trades: fewer than 5 account trades, so there is nothing to shuffle."]
    if h1["n"] and h2["n"]:
        robust.append(f"First half against second half: signals made {h1['average']:+.2f} of a stop distance each ({h1['n']}) and then {h2['average']:+.2f} ({h2['n']}). A real edge shows in both.")
    robust.append("Nudged settings: not done with one session, because choosing settings on the same hours would only fit the past.")
    three = "".join(f"<li>{_h(names[k])}: {_h(x)}</li>" for k, m in s["markets"].items() for x in _said(m["changes"]))
    trades = [[ist(p.entry_ts, "%d %b %H:%M"), ist(p.exit_ts, "%d %b %H:%M"), names[k], f"{SETUPS[p.setup]}{'' if p.counts else ' <span class=dim>(followed)</span>'}", _h(p.symbol), p.lots, f"${p.shown(p.buy):,.2f}", f"${p.shown(p.sell):,.2f}", _h(p.reason),
               _h("; ".join(x for x in (p.why, p.note) if x)), _tone(p.net)] for k, e in b.engines.items() for p in sorted(e.desk.results("live"), key=lambda p: p.entry_ts) if e.desk._in_account(p.setup)]
    book = [[f"{names[k]}, {'Delta' if v == 'delta' else 'Bybit'}", *(f"{c[x]:,}" for x in ("seen", "away", "met", "held", "pulled", "eaten"))] for k, w in s["walls"].items() for v, c in w.items()]
    pairs = "".join(f"<li>{_h(names[k])}: {q['rows']:,} pairs of a call and a put were compared. {q['odd']:,} broke ranks by more than their own bid-ask gaps, the furthest by ${q['worst']:,.1f}. An option that looks too dear this way is not bought.</li>" for k, q in s["pairs"].items() if q["rows"])
    order, total = ("sideways", "unclear", "moving", "fast"), lambda q: sum(q["minutes"].get(x, 0) for x in ("sideways", "unclear", "moving", "fast")) or 1  # noqa: E731
    paces = [[_h(names[k]), *(f"{q['minutes'].get(x, 0)} min ({pc(q['minutes'].get(x, 0) / total(q))})" for x in order)] for k, q in s["pace"].items()]
    ways = ("chart pattern only", "15m setups", "confirmed on 5m", "stepped down to 1m", "confirmed on 1m", "pullbacks")
    begun = [[_h(k[0].upper() + k[1:]), _h(w), *(lambda g: [g['trades'], g['won'], _tone(g['net']) if g['trades'] else '–'])(s['reasons'][k])] for k, w in REASONS.items()]
    climb = [[_h(names[k]), *(q["count"].get(x, 0) for x in ways), sum(v for x, v in q["count"].items() if "no target" in x)] for k, q in s["steps"].items()]
    w0, w1 = s["waiting"]["before"], s["waiting"]["now"]
    charts = ""
    for k, e in b.engines.items():
        m, mv, d = s["markets"][k], s["markets"][k].get("movement") or {}, e.asset.digits
        facts = [f"Moved between ${mv['low']:,.{d}f} and ${mv['high']:,.{d}f}." if mv else "Not enough prices."]
        if e.levels:
            facts.append(f"Yesterday's value area: ${e.levels[0]:,.{d}f} to ${e.levels[2]:,.{d}f}, most traded at ${e.levels[1]:,.{d}f}.")
        facts.append(f"Live prices covered {pc(min(1, m['covered']))} of the time, with {m['gaps']} gaps. {sum(v['trades'] for v in m['venues'].values()):,} trades seen on {sum(v['trades'] > 0 for v in m['venues'].values())} exchanges.")
        charts += f"<h2>{_h(names[k])}</h2><section>{_price_chart(e)}</section><p class=dim>{_h(' '.join(facts))}</p>"
    skipped = "".join(f"<li>{_h(names[k])}: {_h(w.split(': ', 1)[1])}, {c} times</li>" for k, m in s["markets"].items() for w, c in m["skipped"].items() if w.startswith("live"))
    link = ", ".join(f"{names[x.split('-')[0]].lower()} and {names[x.split('-')[1]].lower()} {v:+.2f}" for x, v in s["links"].items())
    title = "Live paper test: " + ", ".join(names.values())
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style><main>
<h1>{title}</h1><p class=dim>{ist(s['began'])} to {ist(s['ended'])}, India time. Live prices, paper money only.</p>
<p class="big {'pos' if a['net'] > 0 else 'neg' if a['net'] < 0 else ''}">{rs(a['net'])}</p><ul>{''.join(f'<li>{_h(x)}</li>' for x in s['verdict'])}</ul>
<h2>The setups that count</h2><section>{_table(head, new, set(range(1, 6)))}</section>
<p class=dim>The 1-hour and 4-hour charts say trend or sideways, the 15 minutes give the setup, the 5 minutes the entry. Without a 5-minute entry it steps down to a 5-minute setup and a 1-minute entry. A small trade against a run is taken when the 5 minutes turn.</p>
<h2>How far did setups get?</h2><section>{_table(['', 'Passed over: only a chart pattern', '15m setups', 'Confirmed on 5m', 'Stepped down to 1m', 'Confirmed on 1m', 'Pullbacks', 'No target worth its costs'], climb, set(range(1, 8)))}</section>
<h2>What started the trades?</h2><section>{_table(['Reason', 'Who has to trade, and why', 'Trades', 'Won', 'Result'], begun, {2, 3, 4})}</section>
<p class=dim>A trade needs at least one of these. A trade with two reasons is in both rows. Pullbacks to 0.618 or to the average, nine candles in a row, levels and zones may support a trade but never start one.</p>
<h2>What the other names mean</h2>
<p class=dim>Four locks: a good place, orders on its side, and the other side trapped or time on its side. Wall test: heavy orders ran into a price that matters and price did not follow, because a large waiting order (seen or unseen) took them; the trade goes the other way.</p>
<p class=dim>Momentum: the last hour went one way more than chance usually does, or price has left the range of the last 90 minutes and stays outside, with orders on all exchanges behind it.</p>
<h2>Did it wait when price went nowhere?</h2><section>{_table(['', 'Sideways', 'No clear direction', 'Moving one way', 'Running'], paces, {1, 2, 3, 4})}
{_table(['At the same time', *head[1:]], [row('The account: 1h/4h trend, 15m setup, 5m entry', w1), row('Followed: four locks and wall test as they were this morning', w0)], set(range(1, 6)))}</section>
<p class=dim>In a sideways market the system waits, unless the range is wide enough to pay for a trade from its edge back inside.</p>
<h2>What happened to the walls</h2><section>{_table(['', 'Large orders that waited 15 s', 'Gone before price came', 'Price came to them', 'Held', 'Pulled', 'Eaten'], book, set(range(1, 7)))}</section>
<p class=dim>A wall is at least {TIMES:g} times what usually waits beside it. One that held can still be pulled or eaten later.</p>
{f'<h2>Do calls and puts agree?</h2><section><ul>{pairs}</ul></section>' if pairs else ''}
<h2>Skill or luck?</h2><section>{_table(['', 'Signals', 'Signal', 'Coin flip', 'Beat the other side', 'Score'], flips, set(range(1, 6)))}</section>
<p class=dim>In stop distances, before costs. The coin flip is the average of buying and selling at the same moment with the same exits. A score above 2 is rarely luck.</p>
<h2>The 90% version</h2><section>{_table(['', 'Finished', 'Won', 'Needed to break even', 'Hit the far stop', 'Open at the end', 'Result'], nears, set(range(1, 7)))}</section>
<p class=dim>The same signals with a near target and a stop {ideas.NEAR:g} times as far. It wins about 9 times in 10 even without any skill, and one loss takes back about nine wins. Not part of the account.</p>
<h2>Tests that try to break it</h2><section><ul>{''.join(f'<li>{_h(x)}</li>' for x in robust)}</ul></section>
<h2>All trades of these setups</h2><section>{_table(['In', 'Out', 'Market', 'Setup', 'Contract', 'Lots', 'Price in', 'Price out', 'Closed by', 'Why', 'Result'], trades, {5, 6, 7, 10}) if trades else '<p class=dim>None.</p>'}</section>
{f'<h2>Signals not taken</h2><section><ul>{skipped}</ul></section>' if skipped else ''}
<h2>The other setups, followed only</h2><section>{_table(head, olds, set(range(1, 6))) if olds else '<p class=dim>None finished.</p>'}</section>
{f'<h2>Did the three changes help?</h2><section><ul>{three}</ul></section>' if three else ''}
{charts}
<p class=dim>How closely the markets moved together: {_h(link)}. Risk in all open trades together is kept under {rs(b.cfg.risk_together, False)}, with markets that move together counted as one.</p>
<p class=dim>Bitcoin through Delta's options, gold and silver through Delta's perpetual futures (XAUTUSD and SILVERUSD, up to {b.cfg.leverage:g} rupees held for each rupee), with fees and {pc(b.cfg.gst)} GST. Funding payments of the futures are not included. One session cannot prove a system. This is not financial advice.</p></main></html>"""


def markdown_all(s: dict, over: bool) -> str:
    names = s["names"]
    one = lambda n, g: f"| {n} | {g['trades']} | {g['won']} | {rs(g['gross'])} | {rs(g['costs'], False)} | {rs(g['net'])} |"  # noqa: E731
    lines = [f"# {', '.join(names.values())}: {'result of the live paper test' if over else 'live paper test, still running'}", "", f"{ist(s['began'])} to {ist(s['ended'])}, India time. Paper money only.", ""]
    lines += [f"- {x}" for x in s["verdict"]] + ([] if over else [f"- {names[k]} now: {q['now']}." for k, q in s["steps"].items() if q["now"]]) + ["", "| Setup | Trades | Won | Before costs | Costs | Result |", "|---|---:|---:|---:|---:|---:|"] + [one(f"{SETUPS[x]}, {names[k]}", m["setups"][x]["live"]) for x in s["counted"] for k, m in s["markets"].items()]
    done = sorted((t for t in s["trades"] if t["counts"] and t["entry_ts"]), key=lambda t: -t["entry_ts"])
    if done:
        lines += ["", "| In | Out | Market | Contract | Closed by | Result |", "|---|---|---|---|---|---:|"] + [f"| {ist(t['entry_ts'], '%d %b %H:%M')} | {ist(t['exit_ts'], '%d %b %H:%M')} | {names[t['market']]} | {t['symbol']} | {t['reason']} | {rs(t['net'])} |" for t in done]
    return "\n".join([*lines, "", "`report.html` has the charts: download it and open it in a browser. One session cannot prove a system.", ""])


def write_all(b: Book, folder: Path, hours: float, began: float, ended: float) -> dict:
    s = summary_all(b, hours, began, ended)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.html").write_text(page_all(b, s), encoding="utf-8")
    (folder / "report.json").write_text(json.dumps(s, default=_plain, indent=1), encoding="utf-8")
    return s
