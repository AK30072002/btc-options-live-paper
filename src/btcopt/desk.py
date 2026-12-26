"""Paper trades at real quotes: bought at the asking price, sold at the bid, one second after the decision, with fees and GST."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .options import LOT, Contract, Value, best_contract, endings, fee
from .settings import Settings
from .setups import Signal


@dataclass(slots=True)
class Position:
    id: int
    mode: str                    # live or closed
    setup: str
    side: int
    why: str
    decided: float
    spot: float                  # Bitcoin when decided
    stop: float
    target: float
    until: float
    symbol: str
    lots: int
    counts: bool                 # part of the paper account; the rest is only followed
    average: float               # rupees expected on average when decided
    win: float
    risk: float                  # rupees at the stop
    iv: float
    note: str = ""
    entry_ts: float = 0.0        # 0 until filled
    entry_spot: float = 0.0
    buy: float = 0.0
    exit_due: float = 0.0        # 0 until an exit is decided
    exit_ts: float = 0.0
    exit_spot: float = 0.0
    sell: float = 0.0
    reason: str = ""
    gross: float = 0.0           # rupees, at the middle of the quotes
    costs: float = 0.0           # rupees: bid-ask gap, fees and GST
    net: float = 0.0
    r: float = 0.0               # Bitcoin's move in our favour, in stop distances
    best: float = 0.0
    worst: float = 0.0
    buy_mid: float = 0.0
    agreed: bool | None = None   # did the finished candle still show the same signal?

    @property
    def open(self) -> bool:
        return not self.exit_ts


class Desk:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.fees = (cfg.fee_rate, cfg.fee_cap, cfg.gst)
        self.positions: list[Position] = []
        self.skipped: dict[str, int] = {}
        self.day_net: dict[int, float] = {}
        self._id = 0

    # -- readings ----------------------------------------------------------------------------------
    @property
    def done(self) -> list[Position]:
        return [p for p in self.positions if not p.open]

    @property
    def live(self) -> list[Position]:
        return [p for p in self.positions if p.open]

    @property
    def cash(self) -> float:
        return self.cfg.capital + sum(p.net for p in self.done if p.counts)

    def results(self, mode: str, setup: str | None = None) -> list[Position]:
        return [p for p in self.done if p.mode == mode and (setup is None or p.setup == setup) and p.entry_ts]

    def benched(self, setup: str) -> bool:
        r = [p.net for p in self.results("live", setup)][-self.cfg.bench_after:]
        return len(r) >= self.cfg.bench_after and sum(r) <= 0

    def skip(self, why: str) -> None:
        self.skipped[why] = self.skipped.get(why, 0) + 1

    # -- decisions -----------------------------------------------------------------------------------
    def decide(self, s: Signal, mode: str, now: float, price: float, index: float, sd_share: float, chain: list[Contract]) -> Position | None:
        """price is the future the signal was seen on, index is what the options settle on. Distances carry over one to one."""
        if any(p.open and p.mode == mode and p.setup == s.setup for p in self.positions):
            self.skip(f"{mode}: this setup already has an open trade")
            return None
        got = self._choose(s, now, price, index, sd_share, chain)
        if got is None:
            self.skip(f"{mode}: no option with a good enough quote")
            return None
        v, lots, stop, target, wide = got
        inr = self.cfg.inr_per_usd
        counts = mode == "live"
        note = "stop and target widened to keep costs in proportion" if wide > 1 else ""
        if counts and self.day_net.get(int(now // 86400), 0.0) <= -self.cfg.day_loss:
            counts, note = False, "followed only: the day's loss limit was reached"
        elif counts and self.benched(s.setup):
            counts, note = False, "followed only: this setup lost over its latest results"
        self._id += 1
        p = Position(self._id, mode, s.setup, s.side, s.why, now, price, price - s.side * stop, price + s.side * target, now + s.hold * (2 if wide > 1.5 else 1), v.contract.symbol,
                     lots, counts, round(v.average * lots * inr, 2), v.win, round(v.loss * lots * inr, 2), v.iv, note)
        self.positions.append(p)
        return p

    def _choose(self, s: Signal, now: float, price: float, index: float, sd_share: float, chain: list[Contract]) -> tuple[Value, int, float, float, float] | None:
        stop, target = s.side * (price - s.stop), s.side * (s.target - price)
        limits = dict(risk=self.cfg.risk_per_trade / self.cfg.inr_per_usd, capital=self.cash / self.cfg.inr_per_usd, fees=self.fees, max_spread=self.cfg.max_spread,
                      min_left=self.cfg.min_hours_left * 3600)
        wide, best = 1.0, None
        for _ in range(3):
            hold = s.hold * (2 if wide > 1.5 else 1)
            sd = sd_share * index * np.sqrt(hold / 7200)
            e = endings(now, now + hold, stop * wide, target * wide, sd, s.push, 3600.0 if s.setup != "day_trend" else 1e9)
            best = best_contract(chain, index, s.side, e, now, **limits)
            if best is None:
                return None
            v = best[0]
            # Costs in Bitcoin points. A stop nearer than three times that would lose to costs alone.
            need = 3 * v.cost / LOT / abs(v.delta) / stop
            if need <= wide * 1.02:
                break
            wide = min(need, 6.0)
        return best[0], best[1], stop * wide, target * wide, wide

    # -- every price ------------------------------------------------------------------------------------
    def on_price(self, now: float, price: float) -> None:
        for p in self.positions:
            if not p.open or not p.entry_ts:
                continue
            m = p.side * (price - p.entry_spot)
            p.best, p.worst = max(p.best, m), min(p.worst, m)
            if p.exit_due:
                continue
            if p.side * (price - p.stop) <= 0:
                self.leave(p, now, "stop-loss")
            elif p.side * (price - p.target) >= 0:
                self.leave(p, now, "target")
            elif now >= p.until:
                self.leave(p, now, "time is up")

    def leave(self, p: Position, now: float, why: str) -> None:
        if not p.exit_due:
            p.exit_due, p.reason = now + self.cfg.fill_delay, why

    def fill(self, now: float, price: float, quotes: dict[str, Contract]) -> list[tuple[str, Position]]:
        """Fills whatever is due, at the quotes standing now."""
        out = []
        for p in self.positions:
            c = quotes.get(p.symbol)
            if not p.open:
                continue
            if not p.entry_ts and now >= p.decided + self.cfg.fill_delay:
                fresh = c and 0 < c.bid < c.ask and now - c.ts < 30 and c.ask_size >= 1
                if not fresh and now < p.decided + 15:
                    continue
                if not fresh:
                    p.exit_ts, p.reason, p.counts = now, "not filled: no fresh quote", False
                    out.append(("missed", p))
                    continue
                p.lots = max(1, min(p.lots, int(c.ask_size)))
                p.entry_ts, p.entry_spot, p.buy, p.buy_mid = now, price, c.ask, c.mid
                out.append(("open", p))
            elif p.entry_ts and p.exit_due and now >= p.exit_due:
                fresh = c and c.bid > 0 and now - c.ts < 60
                if not fresh and now < p.exit_due + 120:
                    continue
                self._close(p, now, price, c)
                out.append(("close", p))
        return out

    def _close(self, p: Position, now: float, price: float, c: Contract | None) -> None:
        bid, mid = (c.bid, c.mid) if c and c.bid > 0 else (0.0, 0.0)
        if c and bid and c.bid_size < p.lots:          # the rest sells one gap lower
            bid = max(0.0, bid - (c.ask - c.bid) * (1 - c.bid_size / p.lots))
        n, inr = p.lots * LOT, self.cfg.inr_per_usd
        fees = (float(fee(p.entry_spot, p.buy, *self.fees)) + float(fee(price, bid, *self.fees))) * p.lots
        p.exit_ts, p.exit_spot, p.sell = now, price, bid
        p.gross = (mid - p.buy_mid) * n * inr
        p.net = ((bid - p.buy) * n - fees) * inr
        p.costs = p.gross - p.net
        p.r = p.side * (price - p.entry_spot) / abs(p.spot - p.stop)
        if p.counts:
            d = int(now // 86400)
            self.day_net[d] = self.day_net.get(d, 0.0) + p.net

    def marked(self, p: Position, price: float, c: Contract | None) -> float:
        """What closing now would give, in rupees."""
        if not p.entry_ts or c is None or c.bid <= 0:
            return 0.0
        fees = (float(fee(p.entry_spot, p.buy, *self.fees)) + float(fee(price, c.bid, *self.fees))) * p.lots
        return ((c.bid - p.buy) * p.lots * LOT - fees) * self.cfg.inr_per_usd

    # -- restart -------------------------------------------------------------------------------------------
    def dump(self) -> dict:
        return dict(positions=[asdict(p) for p in self.positions], skipped=self.skipped, day_net={str(k): v for k, v in self.day_net.items()}, id=self._id)

    def load(self, d: dict) -> None:
        self.positions = [Position(**p) for p in d["positions"]]
        self.skipped, self.day_net, self._id = d["skipped"], {int(k): v for k, v in d["day_net"].items()}, d["id"]
