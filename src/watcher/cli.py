"""watch: reads the published state of the test, the public candles and the news, and writes the notes."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import archive, cases, news, notes


def main() -> None:
    p = argparse.ArgumentParser(prog="watch", description=__doc__)
    p.add_argument("--state", nargs="*", type=Path, default=[], help="state.json files of the test, oldest first")
    p.add_argument("--readme", type=Path, help="the report page that belongs to the last state")
    p.add_argument("--out", type=Path, required=True, help="folder for the notes; what is there is carried on")
    p.add_argument("--offline", action="store_true", help="no candles and no news from outside")
    x = p.parse_args()
    now, at, wrong = time.time(), x.out / "data" / "archive.json.gz", []
    a = archive.load(at)
    for i, f in enumerate(x.state):
        archive.add_state(a, json.loads(f.read_text()), x.readme.read_text() if x.readme and i == len(x.state) - 1 else "")
    if not a["test"]:
        raise SystemExit("There is nothing to read yet.")
    if not x.offline:
        wrong = archive.add_candles(a, now) + news.add(a, now)
    seen = min(now, a["seen"])                                    # nothing is judged beyond what the test has told
    cs, charts, orders = cases.build(a, news.everything(a), now if not x.offline else seen)
    notes.write(a, cs, charts, orders, x.out, now, wrong)
    archive.save(a, at)
    own = [c for c in cs if c.account]
    print(f"{len(cs)} signals, {len(own)} paper trades, {len(a['news'])} headlines, {len(a['calendar'])} planned events. Not read: {'; '.join(wrong) or 'nothing'}.")
    if a["over"] and now > a["seen"] + cases.LATER + 3600:
        print("done=yes")


if __name__ == "__main__":
    main()
