"""Three questions about every price (reel "the volume profile is not enough"): where did much trade, who was in a hurry there, and how long did price stay?

Much volume alone is not support. If sellers were in a hurry there and price left quickly, buyers have nothing to defend. Only where much traded,
buyers led and price stayed long did buyers commit themselves. The orders of all exchanges count, each at the price that Delta showed at that moment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SHARE, LEAD, TIME = 0.07, 0.10, 0.07         # of the day's dollars; net buying in what traded there; of the day's minutes


@dataclass(frozen=True, slots=True)
class Crowd:
    """A stretch of prices where one side committed itself."""

    side: int                 # +1 buyers, -1 sellers
    low: float
    high: float
    share: float
    lead: float
    minutes: float


@dataclass(slots=True)
class Profile:
    """One day, in steps of a thousandth of the price."""

    step: float = 0.0
    rows: dict[int, list[float]] = field(default_factory=dict)      # step number -> dollars bought, dollars sold, minutes

    def _row(self, price: float) -> list[float]:
        self.step = self.step or price / 1000
        return self.rows.setdefault(int(price // self.step), [0.0, 0.0, 0.0])

    def trade(self, price: float, dollars: float, side: int) -> None:
        self._row(price)[0 if side > 0 else 1] += dollars

    def minute(self, high: float, low: float) -> None:
        self._row(low)
        for k in range(int(low // self.step), int(high // self.step) + 1):
            self.rows.setdefault(k, [0.0, 0.0, 0.0])[2] += 1

    def candle(self, high: float, low: float, bought: float, sold: float) -> None:
        """A minute from the history, spread evenly over its prices."""
        self.minute(high, low)
        ks = range(int(low // self.step), int(high // self.step) + 1)
        for k in ks:
            self.rows[k][0] += bought / len(ks)
            self.rows[k][1] += sold / len(ks)

    def crowds(self) -> list[Crowd]:
        """Neighbouring steps in which the same side led are one stretch."""
        all_in, time = sum(b + s for b, s, _ in self.rows.values()), sum(t for *_, t in self.rows.values())
        if not all_in or time < 120:
            return []
        out, run = [], []

        def close() -> None:
            if run:
                b, s, t = (sum(self.rows[k][i] for k in run) for i in range(3))
                if (b + s) / all_in >= SHARE and abs(b - s) / (b + s) >= LEAD and t / time >= TIME:
                    out.append(Crowd(1 if b > s else -1, run[0] * self.step, (run[-1] + 1) * self.step, (b + s) / all_in, (b - s) / (b + s), t))
            run.clear()
        way = 0
        for k in sorted(self.rows):
            b, s, _ = self.rows[k]
            w = 0 if b + s < 0.015 * all_in else 1 if b - s >= LEAD / 2 * (b + s) else -1 if s - b >= LEAD / 2 * (b + s) else 0
            if w != way or (run and k != run[-1] + 1):
                close()
            way = w
            if w:
                run.append(k)
        close()
        return out

    def dump(self) -> dict:
        return dict(step=self.step, rows=sorted([k, *v] for k, v in self.rows.items()))

    @classmethod
    def load(cls, d: dict) -> "Profile":
        return cls(d["step"], {int(k): v for k, *v in d["rows"]})
