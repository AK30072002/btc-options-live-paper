"""Paper trades at real quotes, with fees and GST.

Buying: one second after the decision an order waits between bid and ask. It fills only if the asking price comes down to it, or if
sellers really trade at that price or lower. Otherwise there is no trade. Selling: at the bid, one second after the decision.

The old way of doing things is followed beside it, without touching the account:
missed    the order did not fill; bought at the asking price instead
skipped   the costs were too large; bought all the same
held      closed early; kept to the stop, the target or the time limit
before    four locks and the wall test as they were before 27 December, when they did not ask whether price goes anywhere
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import numpy as np

from .market import BTC, Asset
from .options import DEAR, LOT, Contract, Value, best_contract, endings, fee, wait_price
from .settings import Settings
from .setups import Signal

BESIDE = ("missed", "skipped", "held", "before")
TURNED = "the orders turned round"
KEPT = "profit protected"
GONE = {"pulled": "the wall was pulled", "eaten": "the wall was eaten"}


@dataclass(slots=True)
class Position:
    id: int
    mode: str                    # live or closed, or one of BESIDE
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
    placed: float = 0.0          # when the buy order went in, and at what price it waits
    limit: float = 0.0
    ask0: float = 0.0            # the asking price, the middle and Bitcoin at that moment
    mid0: float = 0.0
    spot0: float = 0.0
    hit: float = 0.0             # contracts that sellers traded at our price or lower since then
    of: int = 0                  # the trade that this one is compared with
    lot: float = LOT
    flip: float = 0.0            # for a short future: prices are kept as flip minus price
    locks: int = 0               # how many of the four locks were open

    @property
    def open(self) -> bool:
        return not self.exit_ts

    def shown(self, x: float) -> float:
        """A price as the exchange quotes it."""
        return self.flip - x if self.flip and x else x


class Desk:
    def __init__(self, cfg: Settings, asset: Asset = BTC):
        self.cfg, self.asset = cfg, asset
        self.fees = (cfg.fee_rate, cfg.fee_cap, cfg.gst) if asset.options else (asset.rate, 1e9, cfg.gst)
        self.together: list[Desk] = [self]                 # the desks that share one account
        self.room: Callable[[int, float], float] | None = None      # side and rupees wanted: how many may be risked
        self.cost_points = 0.0                             # what the latest contract would cost, there and back, in price
        self.move: Callable[[float, float], float | None] | None = None      # usual movement between two times, as a share of the price
        self.avoid: dict[str, float] = {}                  # options whose price breaks ranks with the others
        self.positions: list[Position] = []
        self.skipped: dict[str, int] = {}
        self.day_net: dict[int, float] = {}
        self._id = 0
        self.why = ""                      # why the latest signal was not taken

    # -- readings ----------------------------------------------------------------------------------
    @property
    def done(self) -> list[Position]:
        return [p for p in self.positions if not p.open]

    @property
    def live(self) -> list[Position]:
        return [p for p in self.positions if p.open]

    @property
    def waiting(self) -> set[str]:
        """Options with an order of ours between bid and ask."""
        return {p.symbol for p in self.positions if p.open and p.placed and not p.entry_ts}

    @property
    def cash(self) -> float:
        return self.cfg.capital + sum(p.net for d in self.together for p in d.done if p.counts)

    def lost_today(self, now: float) -> bool:
        return sum(d.day_net.get(int(now // 86400), 0.0) for d in self.together) <= -self.cfg.day_loss

    def results(self, mode: str, setup: str | None = None) -> list[Position]:
        return [p for p in self.done if p.mode == mode and (setup is None or p.setup == setup) and p.entry_ts]

    def benched(self, setup: str) -> bool:
        r = [p.net for p in self.results("live", setup)][-self.cfg.bench_after:]
        return len(r) >= self.cfg.bench_after and sum(r) <= 0

    def skip(self, mode: str, why: str) -> None:
        self.why = why
        self.skipped[f"{mode}: {why}"] = self.skipped.get(f"{mode}: {why}", 0) + 1

    # -- decisions -----------------------------------------------------------------------------------
    def decide(self, s: Signal, mode: str, now: float, price: float, index: float, sd_share: float, chain: list[Contract]) -> Position | None:
        """price is the future the signal was seen on, index is what the options settle on. Distances carry over one to one."""
        busy = lambda k: any(p.open and p.mode == k and p.setup == s.setup for p in self.positions)  # noqa: E731
        if busy(mode):
            self.skip(mode, "this setup already has an open trade")
            return None
        got = self._choose(s, now, price, index, sd_share, chain)
        if got is None or isinstance(got, str):
            self.skip(mode, got or "no option with a good enough quote")
            if got and mode == "live" and not busy("skipped"):
                old = self._choose(s, now, price, index, sd_share, chain, old=True)
                if old and not isinstance(old, str):
                    self._add(s, "skipped", now, price, old)
            return None
        if mode == "live" and self.room and self._in_account(s.setup):
            v, lots, *rest = got
            risk = v.loss * lots * self.cfg.inr_per_usd
            lots = int(lots * self.room(s.side, risk) / risk)
            if lots < 1 or v.loss * lots * self.cfg.inr_per_usd < 0.2 * min(risk, self.cfg.risk_per_trade):
                self.skip(mode, "enough of the same risk is open already")
                return None
            got = (v, lots, *rest)
        return self._add(s, mode, now, price, got)

    def before(self, s: Signal, now: float, price: float, index: float, sd_share: float, chain: list[Contract]) -> None:
        """Follows what the rules did before they learned to wait."""
        if not any(p.open and p.mode == "before" and p.setup == s.setup for p in self.positions):
            got = self._choose(s, now, price, index, sd_share, chain)
            if got and not isinstance(got, str):
                self._add(s, "before", now, price, got)

    def guard(self, p: Position, now: float, price: float) -> None:
        """Keeps part of a large gain: once a trade was three stop distances ahead it may give back one and a half. Protecting it earlier, or leaving when
        momentum fades, cut the winners short on 12 years of NIFTY minutes."""
        risk = abs(p.spot - p.stop)
        if p.best >= 3 * risk and p.side * (price - p.entry_spot) <= p.best - 1.5 * risk:
            self.turned(p, now, KEPT)

    def _in_account(self, setup: str) -> bool:
        return self.cfg.account == "all" or setup in self.cfg.account.split(",")

    def _add(self, s: Signal, mode: str, now: float, price: float, got: tuple[Value, int, float, float, float]) -> Position:
        v, lots, stop, target, wide, *plan = got
        inr = self.cfg.inr_per_usd
        counts = mode == "live" and self._in_account(s.setup)
        note = "stop and target widened to keep costs in proportion" if wide > 1 else ""
        if mode == "live" and not counts:
            note = "; ".join(x for x in ("followed only: not one of the account's setups", note) if x)
        if counts and self.lost_today(now):
            counts, note = False, "followed only: the day's loss limit was reached"
        elif counts and self.benched(s.setup):
            counts, note = False, "followed only: this setup lost over its latest results"
        hold = s.hold * (2 if wide > 1.5 else 1)
        if plan:                                      # the time limit and the chance that came with the contract
            hold, note = plan[0], "; ".join(x for x in (note, plan[1]) if x)
        self._id += 1
        p = Position(self._id, mode, s.setup, s.side, s.why, now, price, price - s.side * stop, price + s.side * target, now + hold, v.contract.symbol,
                     lots, counts, round(v.average * lots * inr, 2), v.win, round(v.loss * lots * inr, 2), v.iv, note, lot=v.contract.lot, flip=v.contract.flip,
                     locks=s.locks)
        self.positions.append(p)
        return p

    def _choose(self, s: Signal, now: float, price: float, index: float, sd_share: float, chain: list[Contract], old: bool = False) -> tuple[Value, int, float, float, float] | str | None:
        stop, target = s.side * (price - s.stop), s.side * (s.target - price)
        limits = dict(risk=self.cfg.risk_per_trade * s.share / self.cfg.inr_per_usd, capital=self.cash / self.cfg.inr_per_usd, fees=self.fees, max_spread=self.cfg.max_spread,
                      min_left=self.cfg.min_hours_left * 3600, leverage=self.cfg.leverage, avoid=self.avoid)
        if not old:            # against the setup's own target: moving the target away does not make it easier to reach
            limits |= dict(most_cost=self.cfg.max_cost * target, wait=self.cfg.wait > 0)
        if s.goals and self.move:
            return self._plan(s, now, index, stop, chain, limits, old)
        wide, best = 1.0, None
        for _ in range(3):
            hold = s.hold * (2 if wide > 1.5 else 1)
            sd = sd_share * index * np.sqrt(hold / 7200)
            e = endings(now, now + hold, stop * wide, target * wide, sd, s.push, 3600.0 if s.setup != "day_trend" else 1e9)
            best = best_contract(chain, index, s.side, e, now, **limits)
            if best is None or best == DEAR:
                return best
            v = best[0]
            # Costs in Bitcoin points. A stop nearer than three times that would lose to costs alone.
            self.cost_points = v.cost / v.contract.lot / abs(v.delta)
            need = 3 * self.cost_points / stop
            if need <= wide * 1.02:
                break
            wide = min(need, 6.0)
        return best[0], best[1], stop * wide, target * wide, wide

    def _plan(self, s: Signal, now: float, index: float, stop: float, chain: list[Contract], limits: dict, old: bool) -> tuple | str | None:
        """Which option, and which of the possible targets? Every expiry is asked whether price is likely to get there before the option ends, what the
        option costs and how much of the move it takes along (delta). The target that comes out of this stays fixed. Bitcoin options are closed an hour before they end."""
        best, dear, far = None, False, False
        for end in sorted({c.expiry for c in chain}):
            hold = min(s.hold, end - 3600 - now)
            if hold < min(s.hold, 2 * 3600):
                continue
            sd, some = self.move(now, now + hold), [c for c in chain if c.expiry == end]
            for goal in s.goals:
                e = endings(now, now + hold, stop, goal, (sd or 0.0) * index, s.push, 6 * 3600.0)
                chance = e.share(1)
                if not sd or chance < 0.2:
                    far = True
                    continue
                if not old:
                    limits["most_cost"] = self.cfg.max_cost * goal
                got = best_contract(some, index, s.side, e, now, **limits)
                if got is None or got == DEAR:
                    dear |= got == DEAR
                    continue
                v, lots = got
                self.cost_points = v.cost / v.contract.lot / abs(v.delta)
                if best is None or v.average / v.loss > best[0]:
                    say = f"{chance:.0%} chance of the target within {hold / 3600:.0f} h" + ("" if v.contract.linear else f", before the option ends; delta {v.delta:+.2f}, premium ${v.contract.mid:,.1f}")
                    best = (v.average / v.loss, (v, lots, stop, goal, 1.0, hold, say))
        return best[1] if best else DEAR if dear else "the target is too far to be reached before the option ends" if far else None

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
        for p in list(self.positions):
            c = quotes.get(p.symbol)
            if not p.open:
                continue
            if p.placed and not p.entry_ts:
                self._wait(p, now, price, c, out)
            elif not p.entry_ts and now >= p.decided + self.cfg.fill_delay:
                fresh = c and 0 < c.bid < c.ask and now - c.ts < 30 and c.ask_size >= 1
                if not fresh and now < p.decided + 15:
                    continue
                if not fresh:
                    p.exit_ts, p.reason, p.counts = now, "not filled: no fresh quote", False
                    out.append(("missed", p))
                    continue
                p.lots = max(1, min(p.lots, int(c.ask_size)))
                p.placed, p.ask0, p.mid0, p.spot0 = now, c.ask, c.mid, price
                p.limit = wait_price(c) if self.cfg.wait > 0 and p.mode in ("live", "closed", "before") else c.ask
                if p.limit >= c.ask:
                    p.entry_ts, p.entry_spot, p.buy, p.buy_mid = now, price, c.ask, c.mid
                    out.append(("open", p))
                else:
                    out.append(("waiting", p))
            elif p.entry_ts and p.exit_due and now >= p.exit_due:
                fresh = c and c.bid > 0 and now - c.ts < 60
                if not fresh and now < p.exit_due + 120:
                    continue
                self._close(p, now, price, c)
                out.append(("close", p))
        return out

    def _wait(self, p: Position, now: float, price: float, c: Contract | None, out: list) -> None:
        """Nothing is assumed: the order fills when the asking price reaches it or when sellers have traded enough at its price or lower."""
        new = c is not None and 0 < c.bid < c.ask and c.ts > p.placed
        touched = new and c.ask <= p.limit
        over = now >= p.placed + self.cfg.wait or p.side * (price - p.stop) <= 0 or p.side * (price - p.target) >= 0
        got = p.hit + (c.ask_size if touched else 0)
        if got >= p.lots or (got >= 1 and (touched or over)):
            p.lots = min(p.lots, int(got))
            p.entry_ts, p.entry_spot, p.buy, p.buy_mid = now, price, p.limit, c.mid if new else p.mid0
            out.append(("open", p))
        elif over:
            p.exit_ts, p.reason, p.counts = now, "not filled: nobody sold at our price", False
            out.append(("missed", p))
            if p.mode == "live":
                self._beside(p, "missed", entry_ts=p.placed, entry_spot=p.spot0, buy=p.ask0, buy_mid=p.mid0, exit_ts=0.0)

    def on_trade(self, symbol: str, ts: float, price: float, size: float, side: int) -> None:
        """Someone sold this option at the market. Our order was the best one waiting, so at our price or lower it would have been met first."""
        for p in self.positions:
            if p.open and p.symbol == symbol and p.placed and not p.entry_ts and side < 0 and ts >= p.placed and price <= p.limit:
                p.hit += size

    def _beside(self, p: Position, mode: str, **changes) -> None:
        self._id += 1
        self.positions.append(replace(p, id=self._id, mode=mode, of=p.id, counts=False, reason="", note="", agreed=None, **changes))

    def turned(self, p: Position, now: float, why: str = TURNED) -> None:
        """Leaves early, and follows on what staying would have given."""
        if p.mode == "live":
            self._beside(p, "held")
        self.leave(p, now, why)

    def cancel(self, p: Position, now: float, why: str) -> None:
        """Takes back an order that is still waiting."""
        p.exit_ts, p.reason, p.counts = now, f"not filled: {why}", False

    def _close(self, p: Position, now: float, price: float, c: Contract | None) -> None:
        bid, mid = (c.bid, c.mid) if c and c.bid > 0 else (0.0, 0.0)
        if c and bid and c.bid_size < p.lots:          # the rest sells one gap lower
            bid = max(0.0, bid - (c.ask - c.bid) * (1 - c.bid_size / p.lots))
        n, inr = p.lots * p.lot, self.cfg.inr_per_usd
        fees = (float(fee(p.entry_spot, p.buy, *self.fees, p.lot)) + float(fee(price, bid, *self.fees, p.lot))) * p.lots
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
        fees = (float(fee(p.entry_spot, p.buy, *self.fees, p.lot)) + float(fee(price, c.bid, *self.fees, p.lot))) * p.lots
        return ((c.bid - p.buy) * p.lots * p.lot - fees) * self.cfg.inr_per_usd

    # -- restart -------------------------------------------------------------------------------------------
    def dump(self) -> dict:
        return dict(positions=[asdict(p) for p in self.positions], skipped=self.skipped, day_net={str(k): v for k, v in self.day_net.items()}, id=self._id)

    def load(self, d: dict) -> None:
        self.positions = [Position(**p) for p in d["positions"]]
        self.skipped, self.day_net, self._id = d["skipped"], {int(k): v for k, v in d["day_net"].items()}, d["id"]
