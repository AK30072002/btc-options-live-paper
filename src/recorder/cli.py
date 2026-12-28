"""record run | record page"""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from . import live, page


def main() -> int:
    p = argparse.ArgumentParser(prog="record", description=__doc__)
    p.add_argument("what", choices=("run", "page"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=19500)
    p.add_argument("--every", type=float, default=300)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.what == "page":
        page.write(a.out)
        return 0
    return 0 if asyncio.run(live.record(a.out, a.seconds, a.every)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
