"""Is price going somewhere, or only up and down? Asked every second, on the candle still forming, before any trade.

fast        it has left the range of the last hour and a half and keeps going      trade with it
moving      the last hour went one way more than chance usually does                trade with it
sideways    it is inside its range and gets nowhere                                 wait, or trade back from an edge if the range is wide enough
unclear     none of these                                                           wait

From the references: video 17 trades a zone of large orders only in what already runs. Video 12: heavy orders alone are not
a signal, a strong move through the level is. Video 18: a wick through a high is only a clue. Video 8: fast moves start where a level breaks.
"""
from __future__ import annotations

from dataclasses import dataclass

STRAIGHT = 0.30      # net move over ground covered in 60 minutes. Aimless steps give 0.13 on average and pass 0.30 about one time in 16
NOWHERE = 0.20
QUICK = 0.50         # the same over 15 minutes. Aimless steps give 0.26 on average
WITH = ("fast", "moving")


@dataclass(frozen=True, slots=True)
class Pace:
    state: str
    side: int            # +1 or -1 if it goes somewhere, else 0
    low: float           # the range of the 90 minutes before the last ten
    high: float
    straight: float      # 60 minutes
    quick: float         # 15 minutes
    net15: float         # in average 5-minute ranges
    net5: float
    out: float           # how far outside the range, in average 5-minute ranges; 0 inside
    since: int = 0       # minutes in a row outside, this one included

    def runs(self, side: int) -> bool:
        return self.state in WITH and self.side == side

    def edge(self, price: float, side: int) -> bool:
        """Is price at the edge that a trade back into the range would start from?"""
        w = self.high - self.low
        return w > 0 and (price - self.low if side > 0 else self.high - price) <= 0.25 * w

    def room(self, price: float, side: int) -> float:
        """How far a trade can go before it meets the other end of the range."""
        return max(0.0, (self.high - price if side > 0 else price - self.low) - 0.1 * (self.high - self.low))


def _straight(p: list[float]) -> float:
    ground = sum(abs(b - a) for a, b in zip(p, p[1:]))
    return abs(p[-1] - p[0]) / ground if ground else 0.0


def pace(closes: list[float], low: float, high: float, atr: float) -> Pace | None:
    """closes: one a minute, the last one is the price now. low and high: the range before the last ten minutes."""
    if len(closes) < 61 or atr <= 0 or high <= low:
        return None
    p = closes[-1]
    hour, quarter = closes[-61:], closes[-16:]
    s60, s15, n15, n5 = _straight(hour), _straight(quarter), (p - quarter[0]) / atr, (p - closes[-6]) / atr
    out = (p - high) / atr if p > high else (p - low) / atr if p < low else 0.0
    way = 1 if out > 0 else -1
    if abs(out) >= 0.25 and s15 >= QUICK and n15 * way >= 1.2:
        state, side = "fast", way
    elif s60 >= STRAIGHT and (hour[-1] - hour[0]) * n15 >= 0:
        state, side = "moving", 1 if hour[-1] > hour[0] else -1
    elif s60 < NOWHERE and abs(out) < 0.25:
        state, side = "sideways", 0
    else:
        state, side = "unclear", 0
    since = 0
    for c in reversed(closes):
        if (c - high if way > 0 else low - c) <= 0:
            break
        since += 1
    return Pace(state, side, low, high, s60, s15, n15, n5, out, since)


SAYS = {"fast": "running {}", "moving": "moving {}", "sideways": "sideways, waiting", "unclear": "no clear direction, waiting"}


def say(p: Pace | None) -> str:
    return "not enough prices yet" if p is None else SAYS[p.state].format("up" if p.side > 0 else "down")
