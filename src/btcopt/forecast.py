"""What recent weeks of Bitcoin say about the size of the next moves and about each piece of evidence.

Used once at the start, to set honest starting values. The test itself is on live prices only.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import log, sqrt

import numpy as np

from .market import Frame

MINUTES = 525_600
SPANS = (5, 30, 180, 1440, 7200)       # minutes of recent movement that the forecast mixes


@dataclass(slots=True)
class History:
    """1-minute candles, oldest first. taker_buy is in dollars, or None where the exchange does not say who was in a hurry."""

    ts: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray  # noqa: E741
    c: np.ndarray
    value: np.ndarray                  # dollars traded
    taker_buy: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.ts)


def curve_of_day(ts: np.ndarray, sq: np.ndarray) -> np.ndarray:
    """How lively each quarter of an hour of the day (UTC) is, against the average."""
    slot = (ts % 86400 // 900).astype(int)
    cap = np.minimum(sq, 60 * np.median(sq[sq > 0]) if (sq > 0).any() else 1.0)
    x = np.array([cap[slot == k].mean() if (slot == k).any() else np.nan for k in range(96)])
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    p = np.concatenate([x[-3:], x, x[:3]])
    x = np.convolve(p, np.ones(7) / 7, "valid")
    return x / x.mean()


class VolForecast:
    """Variance per average minute expected over the next two hours or so."""

    def __init__(self) -> None:
        self.curve = np.ones(96)
        self.w = np.array([0.05, 0.2, 0.3, 0.3, 0.15, 0.0])      # replaced by fit()
        self.sq: deque[float] = deque(maxlen=SPANS[-1])
        self.last: float | None = None
        self.quality: dict = {}

    @staticmethod
    def _features(sq: np.ndarray, at: np.ndarray) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(sq)])
        return np.stack([np.log(np.maximum((cs[at + 1] - cs[np.maximum(at + 1 - n, 0)]) / np.minimum(n, at + 1), 1e-13)) for n in SPANS] + [np.ones(len(at))], 1)

    def fit(self, h: History) -> None:
        r = np.diff(np.log(h.c), prepend=log(h.o[0])) ** 2
        self.curve = curve_of_day(h.ts, r)
        cv = self.curve[(h.ts % 86400 // 900).astype(int)]
        sq = r / cv
        n = len(sq)
        self.sq.extend(sq[-SPANS[-1]:].tolist())
        self.last = float(h.c[-1])
        at = np.arange(SPANS[-1], n - 120, 15)
        if len(at) < 200:
            return
        cs, cc = np.concatenate([[0.0], np.cumsum(r)]), np.concatenate([[0.0], np.cumsum(cv)])
        y = (cs[at + 121] - cs[at + 1]) / (cc[at + 121] - cc[at + 1])
        ok = y > 0
        x, y = self._features(sq, at)[ok], y[ok]
        cut = len(y) * 2 // 3

        def solve(a, b):
            w = np.linalg.lstsq(a, np.log(b), rcond=None)[0]
            w[-1] += log(float(np.mean(b / np.exp(a @ w))))
            return w

        test = solve(x[:cut], y[:cut])
        plain = np.exp(x[:, 1]) * np.mean(y[:cut] / np.exp(x[:cut, 1]))      # the last half hour alone
        err = lambda f: float(np.mean(y[cut:] / f[cut:] - np.log(y[cut:] / f[cut:]) - 1))  # noqa: E731
        self.quality = dict(forecast_error=err(np.exp(x @ test)), last_half_hour_error=err(plain), checked_on=int(len(y) - cut))
        self.w = solve(x, y)

    def minute(self, ts: float, close: float) -> None:
        """A finished minute."""
        if self.last:
            self.sq.append(log(close / self.last) ** 2 / self.curve[int(ts % 86400 // 900)])
        self.last = close

    def speed(self, now: float, live_price: float | None = None) -> float | None:
        if len(self.sq) < 60:
            return None
        s = np.fromiter(self.sq, float)
        if live_price and self.last:
            s = np.append(s, log(live_price / self.last) ** 2 / self.curve[int(now % 86400 // 900)])   # the minute still forming
        return float(np.exp(self._features(s, np.array([len(s) - 1])) @ self.w)[0])

    def move(self, now: float, until: float, live_price: float | None = None) -> float | None:
        """One standard deviation between now and `until`, as a share of the price."""
        v = self.speed(now, live_price)
        if v is None:
            return None
        t = np.arange(now, until, 60.0)
        return sqrt(v * float(self.curve[(t % 86400 // 900).astype(int)].sum()))

    def yearly(self, now: float, live_price: float | None = None) -> float | None:
        v = self.speed(now, live_price)
        return None if v is None else sqrt(v * MINUTES)


@dataclass(slots=True)
class Start:
    """Starting odds measured on recent weeks: weight and certainty of each piece of evidence."""

    w: dict[str, float] = field(default_factory=dict)
    sd: dict[str, float] = field(default_factory=dict)
    checks: int = 0
    right: float | None = None          # share right on the last third, when the first two thirds set the odds


def sign(x: float | None, need: float) -> int:
    return 0 if x is None or x != x else 1 if x >= need else -1 if x <= -need else 0


def frames_say(trends: tuple[int, ...]) -> int:
    return 1 if trends.count(1) >= 2 and -1 not in trends else -1 if trends.count(-1) >= 2 and 1 not in trends else 0


def readings(h: History) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The evidence at the end of each minute, with candles still forming, exactly as live."""
    n = len(h)
    fr = {s: Frame(s) for s in (300, 900, 3600)}
    out = {k: np.zeros(n, int) for k in ("momentum", "vwap", "volume", "exchanges", "frames")}
    atr = np.zeros(n)
    usual = np.convolve(h.value, np.ones(120) / 120)[:n]
    v5 = np.convolve(h.value, np.ones(5))[:n]
    net = np.convolve(2 * h.taker_buy - h.value, np.ones(5))[:n] if h.taker_buy is not None else None
    pv = vv = 0.0
    day = None
    for i in range(n):
        t = float(h.ts[i])
        for f in fr.values():
            f.feed(t, h.o[i], h.h[i], h.l[i], h.c[i])
        a = atr[i] = fr[300].range(True)
        if t // 86400 != day:
            day, pv, vv = t // 86400, 0.0, 0.0
        pv, vv = pv + (h.h[i] + h.l[i] + h.c[i]) / 3 * h.value[i], vv + h.value[i]
        if i < 120 or not a or not usual[i]:
            continue
        m = out["momentum"][i] = sign((h.c[i] - h.c[i - 5]) / a, 0.4)
        out["vwap"][i] = sign((h.c[i] - pv / vv) / a, 0.15) if vv else 0
        out["volume"][i] = m if v5[i] / 5 / usual[i] >= 1.3 else 0
        out["frames"][i] = frames_say(tuple(f.trend(True) for f in fr.values()))
        if net is not None:
            out["exchanges"][i] = sign(net[i] / 5 / usual[i], 0.10)
    return out, atr


def first_touch(h: History, atr: np.ndarray, limit: int = 25) -> np.ndarray:
    """1 if price went one average range up first, 0 if down first, -1 if neither within the limit or unclear."""
    n = len(h)
    y = np.full(n, -1)
    open_ = atr > 0
    for k in range(1, limit + 1):
        hi, lo = np.full(n, -np.inf), np.full(n, np.inf)
        hi[:-k], lo[:-k] = h.h[k:], h.l[k:]
        up, dn = open_ & (hi >= h.c + atr), open_ & (lo <= h.c - atr)
        y[up & ~dn], y[dn & ~up] = 1, 0
        open_ &= ~(up | dn)
    return y


def fit_start(h: History, prior_sd: float = 0.2, change: float = 0.05) -> Start:
    """Logistic regression of what came first on the evidence. `change` is how far markets may have moved on since."""
    e, atr = readings(h)
    y = first_touch(h, atr)
    keys = [k for k in e if np.any(e[k])]
    at = np.arange(3000, len(h) - 26, 5)
    at = at[y[at] >= 0]
    if len(at) < 500 or not keys:
        return Start()
    x, t = np.stack([e[k][at] for k in keys], 1).astype(float), y[at].astype(float)

    def fit(x, t):
        w, pen = np.zeros(x.shape[1]), np.eye(x.shape[1]) / prior_sd ** 2
        for _ in range(12):
            p = 1 / (1 + np.exp(-x @ w))
            hess = (x * (p * (1 - p))[:, None]).T @ x + pen
            w = w + np.linalg.solve(hess, x.T @ (t - p) - pen @ w)
        return w, np.linalg.inv(hess)

    cut = len(at) * 2 // 3
    w1, _ = fit(x[:cut], t[:cut])
    z = x[cut + 6:] @ w1                      # a gap of half an hour, so that no outcome is shared
    some = np.abs(z) > 1e-6
    right = float(np.mean((z[some] > 0) == (t[cut + 6:][some] > 0.5))) if some.sum() > 50 else None
    w, cov = fit(x, t)
    sd = np.sqrt(3 * np.diag(cov) + change ** 2)      # checks 5 minutes apart overlap, so each counts as a third
    return Start(dict(zip(keys, w.tolist())), dict(zip(keys, sd.tolist())), len(at), right)
