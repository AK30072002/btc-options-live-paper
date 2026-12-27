"""The report at the end of a run: what happened, what it cost, and whether live candles beat finished ones."""
from __future__ import annotations

import html
import json
from datetime import datetime, timedelta, timezone
from math import e, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .engine import Engine
from .options import LOT
from .setups import SETUPS

IST = timezone(timedelta(hours=5, minutes=30))


def ist(ts: float, form: str = "%d %b %H:%M") -> str:
    return datetime.fromtimestamp(ts, IST).strftime(form)


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    p, d = w / n, 1 + z * z / n
    m, h = p + z * z / 2 / n, z * sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return max(0.0, (m - h) / d), min(1.0, (m + h) / d)


def chance_real(x, tries: int = 1) -> float | None:
    """Chance that the true average is above zero, allowing for luck and for how many setups were tried (deflated Sharpe ratio)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 10 or x.std() == 0:
        return None
    s, z, q = float(x.mean() / x.std()), (x - x.mean()) / x.std(), NormalDist().inv_cdf
    skew, tails = float((z ** 3).mean()), float((z ** 4).mean())
    lucky = ((1 - 0.5772) * q(1 - 1 / tries) + 0.5772 * q(1 - 1 / (tries * e))) / sqrt(n) if tries > 1 else 0.0
    return NormalDist().cdf((s - lucky) * sqrt(n - 1) / sqrt(max(1e-9, 1 - skew * s + (tails - 1) / 4 * s * s)))


def _group(ps: list) -> dict:
    n, w = len(ps), sum(p.net > 0 for p in ps)
    return dict(trades=n, won=w, win_range=wilson(w, n), net=sum(p.net for p in ps), gross=sum(p.gross for p in ps), costs=sum(p.costs for p in ps), direction_right=sum(p.r > 0 for p in ps),
                average_move=float(np.mean([p.r for p in ps])) if ps else None, minutes=float(np.mean([(p.exit_ts - p.entry_ts) / 60 for p in ps])) if ps else None, real=chance_real([p.net for p in ps]))


def _link(x: np.ndarray, y: np.ndarray) -> dict | None:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30 or x.std() == 0 or y.std() == 0:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    z = r * sqrt(len(x) - 2) / sqrt(max(1e-9, 1 - r * r))
    big = np.abs(x) >= np.quantile(np.abs(x), 0.7)
    side = np.sign(x[big]) * np.sign(y[big])
    moved = side[side != 0]
    return dict(n=len(x), correlation=r, t=z, strong=int(len(moved)), strong_right=int((moved > 0).sum()))


def _changes(en: Engine) -> dict:
    """What the three rules added on 26 December did, each against the old way that was followed beside it."""
    d, inr = en.desk, en.cfg.inr_per_usd
    live = [p for p in d.positions if p.mode == "live" and p.placed]
    waited = [p for p in live if p.limit < p.ask0]
    filled = [p for p in waited if p.entry_ts]
    held = {p.of: p for p in d.done if p.mode == "held"}
    early = [p for p in d.results("live") if p.id in held]
    return dict(orders=len(live), waited=len(waited), filled=len(filled), not_filled=sum(bool(p.exit_ts) and not p.entry_ts for p in waited),
                seconds=float(np.mean([p.entry_ts - p.placed for p in filled])) if filled else None, saved=sum((p.ask0 - p.limit) * p.lots * LOT * inr for p in filled),
                missed=_group(d.results("missed")), skipped=_group(d.results("skipped")), early=_group(early), held=_group([held[p.id] for p in early]),
                before=_group(d.results("before")), now=_group([p for p in d.done if p.counts and p.entry_ts]))


def _said(c: dict) -> list[str]:
    n = lambda k, w: f"{k} {w}{'s' * (k != 1)}"  # noqa: E731
    out = []
    if c["waited"]:
        m = c["missed"]
        out.append(f"Waiting orders: {c['filled']} of {c['waited']} filled, {rs(c['saved'], False)} below the asking price in all. " +
                   (f"The {n(m['trades'], 'order')} that did not fill would have made {rs(m['net'])} at the asking price." if m["trades"] else "None was missed."))
    if c["skipped"]["trades"]:
        out.append(f"Skipped for their costs: {n(c['skipped']['trades'], 'trade')}, which would have made {rs(c['skipped']['net'])}.")
    if c["early"]["trades"]:
        out.append(f"Closed early (orders turned round, wall gone, or profit protected): {n(c['early']['trades'], 'trade')} for {rs(c['early']['net'])}. Held on, they would have made {rs(c['held']['net'])}.")
    return out


def summary(en: Engine, hours: float, began: float, ended: float) -> dict:
    d = en.desk
    live, closed, account = d.results("live"), d.results("closed"), [p for p in d.done if p.counts and p.entry_ts]
    lost = sum(b - a for a, b in en.gaps)
    m = np.array([[np.nan if v is None else float(v) for v in r] for r in en.minutes], float) if en.minutes else np.zeros((0, 10))
    out = dict(planned_hours=hours, began=began, ended=ended, prices_from=en.first, prices_to=en.last, covered=max(0.0, (en.last - en.first - lost) / (hours * 3600)) if en.first else 0.0,
               gaps=len(en.gaps), gap_seconds=lost, capital=en.cfg.capital, cash=d.cash, account=_group(account), live=_group(live), closed=_group(closed),
               setups={k: dict(live=_group(d.results("live", k)), closed=_group(d.results("closed", k)), benched=d.benched(k)) for k in SETUPS},
               still_there=dict(checked=sum(p.agreed is not None for p in live), yes=sum(bool(p.agreed) for p in live)), not_filled=sum(not p.entry_ts for p in d.done if p.mode == "live"), skipped=d.skipped, changes=_changes(en),
               odds=en.odds.score() | dict(table=en.odds.table()), start=dict(checks=en.start_odds.checks, right=en.start_odds.right), forecast=en.vol.quality,
               venues={en.names[k]: dict(trades=f.trades, bought=f.bought, sold=f.sold) for k, f in en.board.flows.items()},
               reasons={r: dict(trades=len(x), net=sum(p.net for p in x)) for r in sorted({p.reason for p in live}) if (x := [p for p in live if p.reason == r])},
               real=chance_real([p.net for p in live], len(SETUPS)))
    if len(m) > 40:
        t, px, p1, p5 = m[:, 0], m[:, 1], m[:, 2], m[:, 3]
        step = lambda k: np.where(np.r_[t[k:] - t[:-k], np.full(k, 1e9)] < 60 * k + 45, np.r_[px[k:] / px[:-k] - 1, np.full(k, np.nan)], np.nan)  # noqa: E731
        same = np.r_[np.nan, px[1:] / px[:-1] - 1]
        out["orders"] = dict(same_minute=_link(p1, same), next_minute=_link(p1, step(1)), next_five=_link(p5[::5], step(5)[::5]))
        r = np.diff(np.log(px))
        r = r[np.diff(t) < 90]
        out["movement"] = dict(real=float(sqrt(np.mean(r ** 2) * 525_600)), forecast=_mean(m[:, 6]), paid=_mean(m[:, 7]), low=float(px.min()), high=float(px.max()), first=float(px[0]), last=float(px[-1]))
    return out


def _mean(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else None


def rs(x: float | None, sign: bool = True) -> str:
    if x is None:
        return "–"
    s = f"{abs(x):,.0f}"
    return ("−" if x < 0 and s != "0" else "+" if sign and s != "0" else "") + "₹" + s


def pc(x: float | None, d: int = 0) -> str:
    return "–" if x is None else f"{100 * x:.{d}f}%"


def verdict(s: dict) -> list[str]:
    """Plain sentences that the numbers support, the most important first."""
    a, lv, cl = s["account"], s["live"], s["closed"]
    out = [f"The paper account went from {rs(s['capital'], False)} to {rs(s['cash'], False)}: {rs(a['net'])} in {a['trades']} trades, {a['won']} won." if a["trades"] else "The paper account made no trades."]
    if lv["trades"]:
        out.append(f"Before costs the live-candle trades made {rs(lv['gross'])}. The bid-ask gap, fees and GST took {rs(lv['costs'], False)}.")
    if lv["trades"] and cl["trades"]:
        x, y = lv["net"] / lv["trades"], cl["net"] / cl["trades"]
        out.append(f"Live candle: {rs(x)} a trade over {lv['trades']}. Finished candle: {rs(y)} a trade over {cl['trades']}.")
    k = s["still_there"]
    if k["checked"]:
        out.append(f"{k['yes']} of {k['checked']} live signals were still there when their 5-minute candle finished.")
    if lv["trades"]:
        r = s["real"]
        out.append(f"{lv['trades']} trade{'s' * (lv['trades'] != 1)} in one session " + (f"{'are' if lv['trades'] != 1 else 'is'} too few to tell skill from luck." if r is None else f"give a {'more than 99%' if r > 0.99 else pc(r)} chance that the setups really make money; 95% is the usual bar."))
    return out


# -- the page -------------------------------------------------------------------------------------------------
CSS = """:root{color-scheme:light;--bg:#f9f9f9;--panel:#fff;--ink:#191919;--dim:#666;--line:#e0e0e0;--grid:#e7e7e7;--a:#257de0;--b:#f47230;--good:#006c10;--bad:#c22f30}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#0b0b0b;--panel:#191919;--ink:#efefef;--dim:#9c9c9c;--line:#303030;--grid:#303030;--a:#338ced;--b:#e76624;--good:#53c556;--bad:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,"Segoe UI",Roboto,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:28px 18px 60px}h1{font-size:26px;letter-spacing:-.02em;margin:0 0 4px}h2{font-size:17px;margin:34px 0 8px}p{margin:6px 0;max-width:72ch}.dim{color:var(--dim)}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;overflow-x:auto}.big{font-size:34px;font-weight:680;letter-spacing:-.02em}.pos{color:var(--good)}.neg{color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:14px}th{font-weight:500;color:var(--dim);text-align:left}th,td{padding:7px 10px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}tr:last-child td{border:0}.n{text-align:right;white-space:nowrap}
svg{display:block;width:100%;height:auto}svg text{fill:var(--dim);font-size:12px}ul{padding-left:20px;margin:8px 0}li{margin:4px 0}"""


def _h(x) -> str:
    return html.escape(str(x))


def _table(head: list[str], rows: list[list], right: set[int]) -> str:
    cell = lambda t, i, x: f"<{t}{' class=n' if i in right else ''}>{x}</{t}>"  # noqa: E731
    return "<table><tr>" + "".join(cell("th", i, _h(h)) for i, h in enumerate(head)) + "</tr>" + "".join("<tr>" + "".join(cell("td", i, x) for i, x in enumerate(r)) + "</tr>" for r in rows) + "</table>"


def _tone(x: float | None) -> str:
    return f"<span class={'pos' if (x or 0) > 0 else 'neg' if (x or 0) < 0 else 'dim'}>{rs(x)}</span>"


def _axes(t0: float, t1: float, lo: float, hi: float, fmt, w: int = 1040, h: int = 300) -> tuple[str, object, object]:
    x = lambda t: 8 + (w - 90) * (t - t0) / max(t1 - t0, 1)  # noqa: E731
    y = lambda v: 12 + (h - 40) * (hi - v) / max(hi - lo, 1e-9)  # noqa: E731
    raw = (hi - lo) / 4 or 1
    mag = 10 ** np.floor(np.log10(raw))
    step = min((k * mag for k in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    g = "".join(f'<line x1=8 x2={w - 82} y1={y(v):.1f} y2={y(v):.1f} stroke="var(--grid)"/><text x={w - 76} y={y(v) + 4:.1f}>{fmt(v)}</text>' for v in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step))
    span = 3600 * max(1, round((t1 - t0) / 3600 / 8))
    a = np.ceil((t0 + 19800) / span) * span - 19800
    g += "".join(f'<text x={x(t):.1f} y={h - 6} text-anchor=middle>{ist(t, "%H:%M")}</text>' for t in np.arange(a, t1, span) if 24 < x(t) < w - 110)
    return g, x, y


def _price_chart(en: Engine) -> str:
    m = [(r[0], r[1]) for r in en.minutes if r[1]]
    if len(m) < 5:
        return "<p class=dim>Not enough prices for a chart.</p>"
    ps = [p for p in en.desk.done if p.mode == "live" and p.entry_ts]
    v = [b for _, b in m]
    pad = (max(v) - min(v)) * .06 or 1
    g, x, y = _axes(m[0][0], m[-1][0], min(v) - pad, max(v) + pad, lambda q: f"{q:,.{en.asset.digits}f}")
    line = " ".join(f"{x(t):.1f},{y(b):.1f}" for t, b in m)
    marks = "".join(f'<line x1={x(p.entry_ts):.1f} y1={y(p.entry_spot):.1f} x2={x(p.exit_ts):.1f} y2={y(p.exit_spot):.1f} stroke="var(--{"good" if p.net > 0 else "bad"})" stroke-width=2 />'
                    f'<path d="M{x(p.entry_ts):.1f} {y(p.entry_spot) - p.side * 6:.1f}l-5 {p.side * 10}h10z" fill="var(--{"good" if p.net > 0 else "bad"})" stroke="var(--panel)"><title>'
                    f'{_h(SETUPS[p.setup])} {"up" if p.side > 0 else "down"}, {ist(p.entry_ts)}: {rs(p.net)}</title></path>' for p in ps)
    return f'<svg viewBox="0 0 1040 300" role=img aria-label="Bitcoin price with live trades">{g}<polyline points="{line}" fill=none stroke="var(--dim)" stroke-width=1.5 />{marks}</svg><p class=dim>Triangles are entries, up or down. Green made money after costs, red lost.</p>'


def _money_chart(en: Engine) -> str:
    lines = []
    for mode in ("live", "closed"):
        ps, s, pts = sorted((p for p in en.desk.results(mode)), key=lambda p: p.exit_ts), 0.0, [(en.first, 0.0)]
        for p in ps:
            pts += [(p.exit_ts, s), (p.exit_ts, s + p.net)]
            s += p.net
        lines.append(pts + [(max(en.last, pts[-1][0]), s)])
    v = [b for q in lines for _, b in q]
    if max(v) == min(v):
        return "<p class=dim>No finished trades.</p>"
    pad = (max(v) - min(v)) * .08
    g, x, y = _axes(en.first, max(en.last, en.first + 1), min(v) - pad, max(v) + pad, lambda q: rs(q), h=260)
    out = "".join(f'<polyline points="{" ".join(f"{x(t):.1f},{y(b):.1f}" for t, b in q)}" fill=none stroke="var(--{c})" stroke-width=2 />' for q, c in zip(lines, "ab"))
    key = '<p><span style="color:var(--a)">■</span> Live candle &nbsp; <span style="color:var(--b)">■</span> Finished candle</p>'
    return f'{key}<svg viewBox="0 0 1040 260" role=img aria-label="Result after costs over time, live against finished candle">{g}<line x1=8 x2=958 y1={y(0):.1f} y2={y(0):.1f} stroke="var(--dim)"/>{out}</svg>'


def _orders(s: dict) -> str:
    rows, names = [], dict(same_minute="The same minute", next_minute="The next minute", next_five="The next 5 minutes")
    for k, n in names.items():
        x = (s.get("orders") or {}).get(k)
        if x:
            lo, hi = wilson(x["strong_right"], x["strong"])
            rows.append([n, x["n"], f"{x['correlation']:+.2f}", f"{x['strong_right']} of {x['strong']} ({pc(lo)} to {pc(hi)} likely)"])
    return _table(["Price in", "Checks", "Link (0 none, 1 perfect)", "Went with the orders, strongest 30%"], rows, {1, 2}) if rows else "<p class=dim>Not enough minutes to test.</p>"


def page(en: Engine, s: dict, demo: bool = False) -> str:
    a, lv, cl = s["account"], s["live"], s["closed"]
    v = verdict(s)
    won = lambda g: f"{g['won']} ({pc(g['won'] / g['trades'])})" if g["trades"] else "–"  # noqa: E731
    row = lambda n, g: [n, g["trades"], won(g), _tone(g["gross"]) if g["trades"] else "–", rs(g["costs"], False) if g["trades"] else "–", _tone(g["net"]) if g["trades"] else "–",  # noqa: E731
                        _tone(g["net"] / g["trades"]) if g["trades"] else "–", f"{g['direction_right']} of {g['trades']}" if g["trades"] else "–"]
    head = ["", "Trades", "Won", "Before costs", "Costs", "Result", "Per trade", "Bitcoin went our way"]
    setups = _table(["Setup", *head[1:]], [r for k, n in SETUPS.items() for r in (row(f"{n}, live", s["setups"][k]["live"]), row(f"<span class=dim>{n}, finished</span>", s["setups"][k]["closed"]))], set(range(1, 8)))
    trades = _table(["Bought", "Sold", "Setup", "Option", "Lots", "In", "Out", "Closed by", "Before costs", "Result"],
                    [[ist(p.entry_ts, "%H:%M"), ist(p.exit_ts, "%H:%M"), f"{SETUPS[p.setup]}{'' if p.counts else ' <span class=dim>(followed)</span>'}", _h(p.symbol), p.lots, f"${p.buy:,.1f}", f"${p.sell:,.1f}", _h(p.reason), _tone(p.gross), _tone(p.net)]
                     for p in sorted(en.desk.results("live"), key=lambda p: p.entry_ts)], {4, 5, 6, 8, 9}) if lv["trades"] else "<p class=dim>None.</p>"
    odds = _table(["Evidence", "Start", "Now", "Right so far"], [[_h(t["name"]), f"×{t['start']:.2f}", f"×{t['multiplier']:.2f}", f"{t['right']} of {t['seen']}"] for t in s["odds"]["table"]], {1, 2, 3})
    mv, o = s.get("movement") or {}, s["odds"]
    flows = _table(["Exchange", "Trades seen", "Bought", "Sold"], [[n, f"{x['trades']:,}", f"${x['bought'] / 1e6:,.1f} m", f"${x['sold'] / 1e6:,.1f} m"] for n, x in s["venues"].items()], {1, 2, 3})
    title = "Bitcoin options: live paper test" + (" (demo, made-up prices)" if demo else "")
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style><main>
<h1>{title}</h1><p class=dim>{ist(s['prices_from'] or s['began'])} to {ist(s['prices_to'] or s['ended'])}, India time. Live prices covered {pc(min(1, s['covered']))} of the {s['planned_hours']:g} hours planned, with {s['gaps']} gaps. Paper money only.</p>
<p class="big {'pos' if a['net'] > 0 else 'neg' if a['net'] < 0 else ''}">{rs(a['net'])}</p><ul>{''.join(f'<li>{_h(x)}</li>' for x in v)}</ul>
<h2>Live candle against finished candle</h2><section>{_money_chart(en)}{_table(head, [row('Live candle', lv), row('Finished candle', cl)], set(range(1, 8)))}</section>
<p class=dim>Same rules, same options, same risk of {rs(en.cfg.risk_per_trade, False)} a trade. Live acts every second on the candle still forming. Finished waits for the 5-minute close.</p>
<h2>Bitcoin and the live trades</h2><section>{_price_chart(en)}</section>
<h2>Each setup</h2><section>{setups}</section>
<h2>Did the three changes help?</h2><section>{f"<ul>{''.join(f'<li>{_h(x)}</li>' for x in _said(s['changes']))}</ul>" if _said(s['changes']) else '<p class=dim>Nothing to compare yet.</p>'}</section>
<p class=dim>The old way was followed on paper beside each change and is not part of the account. One session is not enough to choose by.</p>
<h2>Does price follow the orders?</h2><section>{_orders(s)}</section>
<p class=dim>Orders and price in the same minute always move together. Only the next minutes can be traded.</p>
<h2>Live odds</h2><section>{odds}</section><p>{o['checks']} checks finished: the side the odds favoured came first in {o['right']} of {o['with_view']}{f", when they claimed {pc(o['said'], 1)} on average" if o['said'] else ''}. {o['sideways']} more went nowhere in 25 minutes.</p>
<h2>Movement</h2><p>{f"Bitcoin moved between ${mv['low']:,.0f} and ${mv['high']:,.0f}. On a yearly scale it moved {pc(mv['real'], 1)}; the forecast said {pc(mv['forecast'], 1)}, and near-the-money options charged for {pc(mv['paid'], 1)}." if mv else 'Not enough data.'}</p>
<h2>All live trades</h2><section>{trades}</section>
<h2>Exchanges watched</h2><section>{flows}</section>
<p class=dim>{f'Bought with an order that waits up to {en.cfg.wait:g} seconds between bid and ask' if en.cfg.wait > 0 else 'Bought at the asking price'} and sold at the bid, from one second after each decision, with {pc(en.cfg.fee_rate, 2)} fee each way, capped at {pc(en.cfg.fee_cap, 1)} of the option price, and {pc(en.cfg.gst)} GST. Dollars become rupees at {en.cfg.inr_per_usd:g}. One session cannot prove a system. This is not financial advice.</p></main></html>"""


def write(en: Engine, folder: Path, hours: float, began: float, ended: float, demo: bool = False) -> dict:
    s = summary(en, hours, began, ended)
    s["verdict"] = verdict(s)
    s["trades"] = [{k: getattr(p, k) for k in p.__slots__} for p in en.desk.done]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.html").write_text(page(en, s, demo), encoding="utf-8")
    (folder / "report.json").write_text(json.dumps(s, default=_plain, indent=1), encoding="utf-8")
    return s


def markdown(s: dict, over: bool) -> str:
    """The short form, which GitHub shows on a phone."""
    a, one = s["live"], lambda n, g: f"| {n} | {g['trades']} | {g['won']} | {rs(g['gross'])} | {rs(g['costs'], False)} | {rs(g['net'])} |"
    when = f"{ist(s['prices_from'] or s['began'])} to {ist(s['prices_to'] or s['ended'])}, India time"
    lines = [f"# Bitcoin options: {'result of the live paper test' if over else 'live paper test, still running'}", "", f"{when}. Live prices covered {pc(min(1, s['covered']))} of {s['planned_hours']:g} hours, with {s['gaps']} gaps. Paper money only.", ""]
    lines += [f"- {x}" for x in s["verdict"]] + ["", "| | Trades | Won | Before costs | Costs | Result |", "|---|---:|---:|---:|---:|---:|", one("Live candle", a), one("Finished candle", s["closed"])]
    lines += [one(f"{n}, live", s["setups"][k]["live"]) for k, n in SETUPS.items()]
    done = [t for t in s["trades"] if t["mode"] == "live" and t["entry_ts"]]
    if done:
        lines += ["", "## Live trades", "", "| Bought | Sold | Setup | Option | Closed by | Result |", "|---|---|---|---|---|---:|"]
        lines += [f"| {ist(t['entry_ts'], '%H:%M')} | {ist(t['exit_ts'], '%H:%M')} | {SETUPS[t['setup']]} | {t['symbol']} | {t['reason']} | {rs(t['net'])} |" for t in sorted(done, key=lambda t: -t["entry_ts"])]
    if c := _said(s["changes"]):
        lines += ["", "## Did the three changes help?", ""] + [f"- {x}" for x in c]
    return "\n".join([*lines, "", "`report.html` has the charts: download it and open it in a browser. One session cannot prove a system.", ""])


def _plain(x):
    return x.item() if hasattr(x, "item") else str(x)


