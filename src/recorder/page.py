"""The page on GitHub: what was seen, what price did next, and how fast the data is."""
from __future__ import annotations

import json
import time
from pathlib import Path

from btcopt.market import ASSETS
from btcopt.report import ist

from . import score

COST = {"BTC": 48.0, "GOLD": 0.86, "SILVER": 0.02}           # there and back, as measured in the running test until 28 December
SAYS = {
    "order": ("One single large order", "goes on that way"), "burst": ("Sudden orders one way, price goes along", "goes on that way"), "absorbed": ("Sudden orders one way, price does not move", "turns round"),
    "refill": ("Wall fills up again", "bounces off the wall"), "eaten": ("Wall is eaten", "runs on through it"), "vanish": ("Wall is taken away", "goes through that place"), "flip": ("Back at a wall that was eaten", "turns round there"),
    "magnet": ("Large wall ahead", "goes to the wall"), "walk": ("Large order keeps moving after price", "is pushed on"), "swing": ("Waiting orders change sides", "goes with the heavier side"), "thin": ("One side of the book empties", "goes to the empty side"),
    "diverge": ("New high or low with fewer orders behind it", "turns round"), "breakout": ("Out of the range of the last hour", "goes on"), "edge": ("Out of the range of the last 15 minutes", "goes on"),
}
FEW = 30


def grid(head: list[str], rows: list[list], left: int = 1) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" if i < left else "---:" for i in range(len(head))) + "|", *("| " + " | ".join(str(x) for x in r) + " |" for r in rows)]) + "\n"


def pc(x: float | None) -> str:
    return "" if x is None else f"{x:.0%}"


def verdict(share: float | None, groups: int, luck: float) -> str:
    if share is None or groups < FEW:
        return "too few yet"
    if luck > 0.05:
        return "like a coin"
    return ("works" if share > 0.5 else "the opposite happens") + (", quite clear" if luck < 0.003 else ", needs more")


def write(folder: Path) -> None:
    rs = score.judge(folder)
    line = json.loads((folder / "lines.json").read_text())
    first = min((r["at"] for r in rs), default=line["began"])
    out = ["# What the order book does before price turns or breaks out", "",
           f"Recorded live, {ist(first)} to {ist(line['at'])}, India time, beside the one-week test and without touching it. No trades are made here.", "",
           "Each sign comes from the reference videos, together with what they say price does next. The rules were fixed on 28 December 2026, before anything was measured. 50% is a coin flip.", ""]
    for k, a in ASSETS.items():
        v = [r for r in rs if r["market"] == k]
        d = 0 if k == "BTC" else 3 if k == "SILVER" else 2
        rows = [[SAYS[r["kind"]][0], SAYS[r["kind"]][1], r["n"], pc(r["way60"]), pc(r["way300"]), pc(r["way900"]), pc(r["first"]), "" if r["move900"] is None else f"{r['move900']:+,.{d}f}", verdict(r["first"], r["groups"], r["luck"])]
                for r in score.table(v, SAYS)]
        out += [f"## {a.name}", "", grid(["Sign", "The videos say price", "Seen", "Right after 1 min", "5 min", "15 min", "First larger move", "Average after 15 min, $", "So far"], rows, 2) if rows else "Nothing yet. The first ten minutes only measure what is usual.\n",
                f"A trade costs about ${COST[k]:,.{d}f} there and back, so the average has to be larger than that.", ""]
    out += ["*First larger move*: did price first go a usual 15-minute move the way the videos say, or as far the other way? For the large wall ahead: did it reach the wall before it went as far away from it? Signs within the same ten minutes count as one.", ""]
    for kind, name in (("breakout", "the last hour"), ("edge", "the last 15 minutes")):
        n = [r for r in rs if r["kind"] == kind and r["first"]]
        rows = [[r["name"], r["n"], pc(r["on"]), r["n0"], pc(r["off"]), "too few yet" if min(r["n"], r["n0"]) < FEW else "like a coin" if r["luck"] > 0.05 else "quite clear" if r["luck"] < 0.003 else "needs more"] for r in score.compare(rs, kind)]
        out += [f"## Leaving the range of {name}: goes on, or turns round?", "", f"{len(n)} finished, all markets together. {pc(sum(r['first'] > 0 for r in n) / len(n)) if n else 'None'} went on." if n else "None finished yet.", "",
                grid(["What the seconds before looked like", "Times", "Went on", "Without it", "Went on", "So far"], rows) if rows else ""]
    out += ["## How fast the data is", "", "The time between the exchange's own clock and the arrival here, on a computer in the USA. The arrival is noted in nanoseconds. A few milliseconds of this can be a difference between the clocks.", ""]
    rows = [[n, x["unit"], f"{x['half']:,.1f}", f"{x['most']:,.1f}"] for n, x in sorted(line["speed"].items(), key=lambda x: (x[0].split()[0], x[1]["half"]))]
    out += [grid(["Line", "The exchange's clock shows", "Usual delay, milliseconds", "Slowest tenth, milliseconds"], rows, 2), "Delta sends its trades only as a list that has to be asked for, so they come seconds late. Its order book comes at once.", ""]
    last = [r for r in rs if r["kind"] != "edge"][-20:][::-1]
    if last:
        out += ["## The latest signs", "", grid(["Time", "Market", "Sign", "Price", "What was seen"], [[ist(r["at"], "%d %b %H:%M:%S"), ASSETS[r["market"]].name, SAYS[r["kind"]][0], f"{r['price']:,.{ASSETS[r['market']].digits}f}", r["detail"] + (f", ${r['dollars']:,.0f}" if r["dollars"] else "")] for r in last], 5)]
    down = {k: v for k, v in line["state"].items() if v != "connected"}
    out += ["## The record", "", "- `seconds/`: one row a second for each market, with the waiting orders at four distances, orders, the largest order and refills", "- `signs/`: every sign with its details",
            "- `raw/`: every trade and every change of the best price from 10 seconds before to 20 seconds after some of the signs, with the exchange's time in microseconds and the arrival in nanoseconds", "- `lines.json`: state of the connections",
            "", f"Lines not connected at the last look: {', '.join(down) if down else 'none'}. Faults: {line['faults']}. Written {ist(time.time())}.", ""]
    (folder / "README.md").write_text("\n".join(out))
