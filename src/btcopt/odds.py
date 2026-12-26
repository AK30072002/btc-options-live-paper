"""Live odds: start at 50:50, let each piece of evidence shift them, and correct every multiplier after each live outcome."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import exp

import numpy as np

from .forecast import Start

NAMES = {"momentum": "Momentum", "vwap": "VWAP side", "volume": "Volume behind it", "exchanges": "Orders on all exchanges", "futures": "Orders in futures",
         "waiting": "Waiting orders", "breadth": "Exchanges agreeing", "frames": "5m, 15m, 1h trend"}
KEYS = tuple(NAMES)


@dataclass(slots=True)
class LiveOdds:
    w: np.ndarray = field(default_factory=lambda: np.zeros(len(KEYS)))
    info: np.ndarray = field(default_factory=lambda: np.eye(len(KEYS)) / 0.2 ** 2)
    start: list[float] = field(default_factory=lambda: [0.0] * len(KEYS))
    now: dict[str, int] = field(default_factory=lambda: dict.fromkeys(KEYS, 0))
    p: float = 0.5
    bet: tuple | None = None                     # evidence, chance said, price, barrier, time limit
    results: list[tuple[float, float, int]] = field(default_factory=list)      # time, chance of up that was said, went up
    seen: dict[str, list[int]] = field(default_factory=lambda: {k: [0, 0] for k in KEYS})
    sideways: int = 0

    @classmethod
    def from_history(cls, s: Start) -> "LiveOdds":
        o = cls()
        for i, k in enumerate(KEYS):
            if k in s.w:
                o.w[i], o.info[i, i] = s.w[k], 1 / s.sd[k] ** 2
        o.start = o.w.tolist()
        return o

    def chance(self, evidence: dict[str, int]) -> float:
        return 1 / (1 + exp(-float(np.dot(self.w, [evidence.get(k, 0) for k in KEYS]))))

    def read(self, evidence: dict[str, int]) -> float:
        self.now = {k: evidence.get(k, 0) for k in KEYS}
        self.p = self.chance(self.now)
        return self.p

    def multiplier(self, k: str) -> float:
        return exp(float(self.w[KEYS.index(k)]))

    def follow(self, now: float, price: float, barrier: float) -> None:
        """One bet at a time: does price go one average range up, or down, first? 25 minutes at most."""
        if self.bet:
            x, p, at, size, until = self.bet
            up = price >= at + size
            if up or price <= at - size:
                self._learn(np.array(x, float), float(up))
                self.results.append((now, p, int(up)))
                for i, k in enumerate(KEYS):
                    if x[i]:
                        self.seen[k][0] += 1
                        self.seen[k][1] += (x[i] > 0) == up
                self.bet = None
            elif now >= until:
                self.sideways += 1
                self.bet = None
        if self.bet is None and barrier > 0 and any(self.now.values()):
            self.bet = (list(self.now.values()), self.p, price, barrier, now + 1500)

    def _learn(self, x: np.ndarray, y: float) -> None:
        p = 1 / (1 + exp(-float(np.dot(self.w, x))))
        self.info = self.info + p * (1 - p) * np.outer(x, x)
        self.w = self.w + np.linalg.solve(self.info, x * (y - p))

    def drop(self) -> None:
        self.bet = None

    def score(self) -> dict:
        r = [(p, y) for _, p, y in self.results if abs(p - 0.5) > 1e-9]
        return dict(checks=len(self.results), sideways=self.sideways, right=sum((p > 0.5) == bool(y) for p, y in r), with_view=len(r),
                    said=float(np.mean([max(p, 1 - p) for p, _ in r])) if r else None)

    def table(self) -> list[dict]:
        return [dict(key=k, name=NAMES[k], says=self.now[k], multiplier=self.multiplier(k), start=exp(self.start[i]), seen=self.seen[k][0], right=self.seen[k][1])
                for i, k in enumerate(KEYS)]

    def dump(self) -> dict:
        return dict(w=self.w.tolist(), info=self.info.tolist(), start=self.start, results=self.results, seen=self.seen, sideways=self.sideways)

    @classmethod
    def load(cls, d: dict) -> "LiveOdds":
        return cls(np.array(d["w"]), np.array(d["info"]), d["start"], results=[tuple(r) for r in d["results"]], seen=d["seen"], sideways=d["sideways"])
