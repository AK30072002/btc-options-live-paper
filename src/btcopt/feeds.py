"""Public live data. No login, no keys. Every parser takes one raw message and returns what it says."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial

import numpy as np

from .forecast import History
from .market import BTC, Asset, Depth, Mark, OptionTrade, Quote, Trade
from .options import LOT, Contract, parse_symbol

log = logging.getLogger("btcopt")
REST = "https://api.india.delta.exchange"
SOCKET = "wss://public-socket.india.delta.exchange"
PERP = "BTCUSD"
BINANCE = "https://data-api.binance.vision"
OKX = "https://www.okx.com"
Event = Trade | Quote | Mark | Depth


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _when(x) -> float:
    """Exchanges count time in seconds, milliseconds or microseconds, or write it out."""
    if isinstance(x, str) and not x.replace(".", "").isdigit():
        return datetime.fromisoformat(x.replace("Z", "+00:00")).timestamp()
    v = float(x)
    while v > 1e11:
        v /= 1000
    return v


def delta(m: dict, perp: str = PERP, lot: float = LOT) -> list[Event]:
    k = m.get("type", "")
    if k in ("trades", "all_trades"):
        role = m.get("r") or m.get("buyer_role")
        if (m.get("sy") or m.get("symbol")) != perp or role not in ("t", "m", "taker", "maker"):
            return []
        return [Trade("delta", _when(m.get("t") or m.get("timestamp")), _f(m.get("p") or m.get("price")), _f(m.get("s") or m.get("size")) * lot, 1 if role[0] == "t" else -1)]
    if k in ("ob_l1", "l1_orderbook"):
        return [Quote(m.get("sy") or m.get("symbol"), _when(m.get("ts") or m.get("timestamp")), _f(m.get("bp") or m.get("best_bid")), _f(m.get("bs") or m.get("bid_qty")),
                      _f(m.get("ap") or m.get("best_ask")), _f(m.get("as") or m.get("ask_qty")))]
    if k in ("ticker", "v2/ticker"):
        ts, spot = _when(m.get("ts") or m.get("timestamp")), _f(m.get("sp") or m.get("spot_price"))
        if k == "v2/ticker":
            return _old_ticker(m, ts, spot)
        out: list[Event] = []
        for d in m.get("d") or []:
            s, q, iv, oi = d.get("s"), d.get("q") or [], d.get("qiv") or [], d.get("oi") or [None]
            out.append(Mark(s, ts, spot, _f(iv[2]) or None if len(iv) > 2 else None, _f(oi[0])))
            if len(q) >= 4:
                out.append(Quote(s, ts, _f(q[2]), _f(q[3]), _f(q[0]), _f(q[1])))
        return out
    return []


def _old_ticker(m: dict, ts: float, spot: float) -> list[Event]:
    """The form that the REST address still uses."""
    q, s = m.get("quotes") or {}, m.get("symbol")
    return [Mark(s, ts, spot, _f(q.get("mark_iv") or m.get("mark_vol")) or None, _f(m.get("oi_contracts") or m.get("oi"))),
            Quote(s, ts, _f(q.get("best_bid")), _f(q.get("bid_size")), _f(q.get("best_ask")), _f(q.get("ask_size")))]


def binance(m: dict, venue: str = "binance") -> list[Event]:
    m = m.get("data", m)                     # several markets on one line come wrapped
    if m.get("e") != "aggTrade":
        return []
    return [Trade(venue, _when(m["T"]), _f(m["p"]), _f(m["q"]), -1 if m["m"] else 1)]      # m: the buyer was waiting, so the seller was in a hurry


def bybit(m: dict) -> list[Event]:
    if not str(m.get("topic", "")).startswith("publicTrade"):
        return []
    return [Trade("bybit", _when(d["T"]), _f(d["p"]), _f(d["v"]), 1 if d["S"] == "Buy" else -1) for d in m["data"]]


def okx(m: dict, size: float = 0.01) -> list[Event]:
    if (m.get("arg") or {}).get("channel") != "trades" or "data" not in m:
        return []
    return [Trade("okx", _when(d["ts"]), _f(d["px"]), _f(d["sz"]) * size, 1 if d["side"] == "buy" else -1) for d in m["data"]]      # one contract is 0.01 Bitcoin


def deribit(m: dict, dollars: bool = True) -> list[Event]:
    if m.get("method") != "subscription":
        return []
    return [Trade("deribit", _when(d["timestamp"]), _f(d["price"]), _f(d["amount"]) / (_f(d["price"]) if dollars else 1), 1 if d["direction"] == "buy" else -1) for d in m["params"]["data"]]


def coinbase(m: dict) -> list[Event]:
    if m.get("type") != "match":
        return []
    return [Trade("coinbase", _when(m["time"]), _f(m["price"]), _f(m["size"]), -1 if m["side"] == "buy" else 1)]       # side is the waiting order


def kraken(m: dict) -> list[Event]:
    if m.get("channel") != "trade" or m.get("type") != "update":
        return []
    return [Trade("kraken", _when(d["timestamp"]), _f(d["price"]), _f(d["qty"]), 1 if d["side"] == "buy" else -1) for d in m["data"]]


class Broken(ConnectionError):
    """A change of the order book was missed, so the line is opened again for a complete one."""


class Books:
    """Reads the order books of one line. Every change carries a number; a missing number means that the book can no longer be trusted."""

    def __init__(self, venue: str, lot: float = 1.0):
        self.venue, self.lot, self.at = venue, lot, None

    def _next(self, n: int, fresh: bool) -> None:
        if not fresh and (self.at is None or n != self.at + 1):
            old, self.at = self.at, None
            raise Broken(f"order book: change {n} after {old}")
        self.at = n

    def _rows(self, x) -> tuple[tuple[float, float], ...]:
        return tuple((_f(r[0]), _f(r[1]) * self.lot) for r in x or [])

    def delta(self, m: dict) -> list[Event]:
        if m.get("type") != "ob_updates":
            return []
        if m.get("action") == "error":
            raise Broken(f"order book: {str(m.get('msg'))[:60]}")
        fresh = m.get("action") == "snapshot"
        self._next(int(m["seq"]), fresh)
        return [Depth(self.venue, _when(m["ts"]), fresh, self._rows(m.get("b")), self._rows(m.get("a")))]

    def bybit(self, m: dict) -> list[Event]:
        if not str(m.get("topic", "")).startswith("orderbook."):
            return []
        d, fresh = m["data"], m["type"] == "snapshot"
        self._next(int(d["u"]), fresh)
        return [Depth(self.venue, _when(m.get("cts") or m["ts"]), fresh, self._rows(d.get("b")), self._rows(d.get("a")))]


TRADES = {
    "binance": ("wss://data-stream.binance.vision/ws/btcusdt@aggTrade", [], binance, None),
    "bybit": ("wss://stream.bybit.com/v5/public/linear", [{"op": "subscribe", "args": ["publicTrade.BTCUSDT"]}], bybit, {"op": "ping"}),
    "okx": ("wss://ws.okx.com:8443/ws/v5/public", [{"op": "subscribe", "args": [{"channel": "trades", "instId": "BTC-USDT-SWAP"}]}], okx, "ping"),
    "deribit": ("wss://www.deribit.com/ws/api/v2", [{"jsonrpc": "2.0", "id": 1, "method": "public/subscribe", "params": {"channels": ["trades.BTC-PERPETUAL.100ms"]}}], deribit, None),
    "coinbase": ("wss://ws-feed.exchange.coinbase.com", [{"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["matches"]}], coinbase, None),
    "kraken": ("wss://ws.kraken.com/v2", [{"method": "subscribe", "params": {"channel": "trade", "symbol": ["BTC/USD"], "snapshot": False}}], kraken, {"method": "ping"}),
}


# The address for trades since Binance split its futures lines into public, market and private.
BINANCE_FUTURES = ("wss://fstream.binance.com/market/ws/btcusdt@aggTrade", [], partial(binance, venue="binancef"), None)


# -- gold and silver ----------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Sources:
    """Where one market's prices come from: sockets, further contracts on Delta, and candles for the start."""

    sockets: dict[str, tuple] = field(default_factory=dict)
    also: tuple[tuple[str, str, float], ...] = ()              # name, symbol and ounces per contract
    binance: str = ""                                          # candles that say who was in a hurry
    okx: str = ""                                              # candles for a market that trades little on Delta
    okx_size: float = 0.01


def _several(name: str, what: str) -> dict:
    return {"op": "subscribe", "args": [f"{name}.{what}"]}


def sources(asset: Asset) -> Sources:
    if asset.key == "GOLD":
        return Sources({
            "binance": ("wss://data-stream.binance.vision/stream?streams=xautusdt@aggTrade/paxgusdt@aggTrade", [], binance, None),
            "bybit": ("wss://stream.bybit.com/v5/public/linear", [_several("publicTrade", s) for s in ("XAUTUSDT", "XAUUSDT", "PAXGUSDT")], bybit, {"op": "ping"}),
            "okx": ("wss://ws.okx.com:8443/ws/v5/public", [{"op": "subscribe", "args": [{"channel": "trades", "instId": "XAU-USDT-SWAP"}]}], okx, "ping"),
            "deribit": ("wss://www.deribit.com/ws/api/v2", [{"jsonrpc": "2.0", "id": 1, "method": "public/subscribe", "params": {"channels": ["trades.GOLD_USDC-PERPETUAL.100ms", "trades.PAXG_USDC-PERPETUAL.100ms"]}}],
                        partial(deribit, dollars=False), None),
            "coinbase": ("wss://ws-feed.exchange.coinbase.com", [{"type": "subscribe", "product_ids": ["PAXG-USD"], "channels": ["matches", "heartbeat"]}], coinbase, None),
            "kraken": ("wss://ws.kraken.com/v2", [{"method": "subscribe", "params": {"channel": "trade", "symbol": ["XAUT/USD", "PAXG/USD"], "snapshot": False}}], kraken, {"method": "ping"}),
        }, (("paxg", "PAXGUSD", 0.001),), "XAUTUSDT", "", 0.001)
    if asset.key == "SILVER":
        return Sources({
            "bybit": ("wss://stream.bybit.com/v5/public/linear", [_several("publicTrade", "XAGUSDT")], bybit, {"op": "ping"}),
            "okx": ("wss://ws.okx.com:8443/ws/v5/public", [{"op": "subscribe", "args": [{"channel": "trades", "instId": "XAG-USDT-SWAP"}]}], okx, "ping"),
            "deribit": ("wss://www.deribit.com/ws/api/v2", [{"jsonrpc": "2.0", "id": 1, "method": "public/subscribe", "params": {"channels": ["trades.SILVER_USDC-PERPETUAL.100ms"]}}],
                        partial(deribit, dollars=False), None),
        }, (("slvon", "SLVONUSD", 0.1),), "", "XAG-USDT-SWAP", 0.01)
    more = {"binancef": BINANCE_FUTURES} if "binancef" in dict(asset.venues) else {}
    return Sources({**TRADES, **more}, binance="BTCUSDT")


def okx_size(inst: str, rest: str = OKX) -> float:
    """How many ounces one OKX contract stands for."""
    r = get(f"{rest}/api/v5/public/instruments?instType=SWAP&instId={inst}", 2)["data"][0]
    return _f(r["ctVal"]) * (_f(r.get("ctMult")) or 1)


# -- requests ------------------------------------------------------------------------------------
def get(url: str, tries: int = 4) -> dict | list:
    for n in range(tries):
        try:
            r = urllib.request.Request(url, headers={"User-Agent": "btc-options-live-paper", "Accept": "application/json"})
            with urllib.request.urlopen(r, timeout=20) as f:
                return json.loads(f.read())
        except Exception as x:  # noqa: BLE001
            if n == tries - 1:
                raise ConnectionError(f"{url.split('?')[0]}: {x}") from x
            time.sleep(1.5 * 2 ** n)
    raise AssertionError


def chain(rest: str = REST) -> tuple[list[Contract], list[Event]]:
    """Every Bitcoin option that trades now, with its quotes."""
    rows = get(f"{rest}/v2/tickers?contract_types=call_options,put_options&underlying_asset_symbols=BTC")["result"]
    out, ev = [], []
    for r in rows:
        c = parse_symbol(r["symbol"])
        if c:
            c.tick = _f(r.get("tick_size")) or c.tick
            out.append(c)
            ev += _old_ticker(r, time.time(), _f(r.get("spot_price")))
    return out, ev


def candles(end: float, minutes: int, rest: str = REST, asset: Asset = BTC) -> History:
    """1-minute candles of the Delta perpetual, oldest first."""
    got: dict[int, tuple] = {}
    end = int(end)
    a = end - minutes * 60
    while a < end:
        b = min(end, a + 1900 * 60)
        for r in get(f"{rest}/v2/history/candles?resolution=1m&symbol={asset.perp}&start={a}&end={b}")["result"] or []:
            got[int(r["time"])] = tuple(_f(r[k]) for k in ("open", "high", "low", "close", "volume"))
        a = b
    return _history(got, lambda v: (v[4] * asset.lot * v[3], None))


def price_at(symbol: str, ts: float, rest: str = REST) -> float | None:
    """What Delta recorded for this symbol in the minute of `ts`. MARK: gives the exchange's own valuation of an option."""
    rows = get(f"{rest}/v2/history/candles?resolution=1m&symbol={symbol}&start={int(ts) - 600}&end={int(ts)}")["result"] or []
    rows = [r for r in rows if int(r["time"]) <= ts]
    return _f(max(rows, key=lambda r: int(r["time"]))["close"]) if rows else None


def binance_candles(end: float, minutes: int, rest: str = BINANCE, symbol: str = "BTCUSDT") -> History:
    """1-minute candles of Binance, which also say how much of the trade was buyers in a hurry."""
    got: dict[int, tuple] = {}
    a, end = int(end - minutes * 60) * 1000, int(end) * 1000
    while a < end:
        rows = get(f"{rest}/api/v3/klines?symbol={symbol}&interval=1m&limit=1000&startTime={a}")
        if not rows:
            break
        for r in rows:
            got[int(r[0]) // 1000] = (_f(r[1]), _f(r[2]), _f(r[3]), _f(r[4]), _f(r[7]), _f(r[10]))
        a = int(rows[-1][0]) + 60_000
    return _history(got, lambda v: (v[4], v[5]))


def okx_candles(end: float, minutes: int, inst: str, rest: str = OKX) -> History:
    """1-minute candles of OKX, 100 at a time."""
    got: dict[int, tuple] = {}
    at, first = int(end) * 1000, int(end - minutes * 60)
    while at // 1000 > first:
        rows = get(f"{rest}/api/v5/market/history-candles?instId={inst}&bar=1m&limit=100&after={at}")["data"]
        if not rows:
            break
        for r in rows:
            got[int(r[0]) // 1000] = (_f(r[1]), _f(r[2]), _f(r[3]), _f(r[4]), _f(r[7]))
        at = int(rows[-1][0])
        time.sleep(0.05)
    return _history(got, lambda v: (v[4], None))


def interest_before(asset: Asset, end: float, rest: str = REST) -> list[tuple[float, float]]:
    """Open interest minute by minute over the last day."""
    rows = get(f"{rest}/v2/history/candles?resolution=1m&symbol=OI:{asset.perp}&start={int(end) - 86400}&end={int(end)}")["result"] or []
    return sorted((float(r["time"]), _f(r["close"])) for r in rows if _f(r["close"]) > 0)


def _history(got: dict[int, tuple], money: Callable) -> History:
    now = time.time()
    t = sorted(k for k in got if k + 60 <= now)          # the candle still forming comes from the live feed
    v = [got[k] for k in t]
    m = [money(x) for x in v]
    buy = None if not m or m[0][1] is None else np.array([x[1] for x in m])
    return History(np.array(t, float), *(np.array([x[i] for x in v], float) for i in range(4)), np.array([x[0] for x in m], float), buy)


# -- sockets ---------------------------------------------------------------------------------------
class Status:
    def __init__(self) -> None:
        self.state: dict[str, str] = {}
        self.count: dict[str, int] = {}
        self.last: dict[str, float] = {}
        self.drops: dict[str, int] = {}


async def listen(name: str, url: str, hello: list, parse: Callable[[dict], list[Event]], ping, out: Callable[[Event], None], st: Status,
                 resubscribe: asyncio.Event | None = None, make_hello: Callable[[], list] | None = None, quiet: float = 60) -> None:
    """Keeps one connection alive for ever. A quiet or broken line is dropped and opened again."""
    import websockets

    wait = 1.0
    while True:
        try:
            async with websockets.connect(url, open_timeout=20, max_size=2 ** 24, ping_interval=20, ping_timeout=20) as w:
                for h in (make_hello() if make_hello else hello):
                    await w.send(json.dumps(h))
                st.state[name], asked, heard = "connected", time.time(), time.time()
                while True:
                    if resubscribe is not None and resubscribe.is_set():
                        resubscribe.clear()
                        for h in make_hello():
                            await w.send(json.dumps(h))
                    if ping and time.time() - asked > 20:
                        asked = time.time()
                        await w.send(ping if isinstance(ping, str) else json.dumps(ping))
                    try:
                        raw = await asyncio.wait_for(w.recv(), 15)
                    except TimeoutError:
                        if time.time() - heard > quiet:
                            raise
                        continue                 # a quiet market; the line itself is checked by the pings below it
                    heard = time.time()
                    st.last[name] = time.time()
                    if raw == "pong":
                        continue
                    for e in _safely(parse, raw, name):
                        st.count[name] = st.count.get(name, 0) + 1
                        wait = 1.0
                        out(e)
        except asyncio.CancelledError:
            raise
        except Exception as x:  # noqa: BLE001
            st.state[name] = f"reconnecting: {type(x).__name__} {str(x)[:80]}"
            st.drops[name] = st.drops.get(name, 0) + 1
            log.warning("%s: %s", name, st.state[name])
            await asyncio.sleep(wait)
            wait = min(60.0, wait * 2)


def unseen(old: list[tuple], new: list[tuple]) -> list[tuple]:
    """Both lists are newest first. What is in the new one before the part that both share."""
    for k in range(len(new)):
        n = min(len(new) - k, len(old))
        if n and new[k:k + n] == old[:n]:
            return new[:k]
    return new


async def poll_trades(out: Callable[[Event], None], st: Status, rest: str = REST, every: float = 1.5, symbol: str = PERP, lot: float = LOT, venue: str = "delta") -> None:
    """Delta accepts a subscription to its trades but (seen on 26 December 2026) sends none, so its list of the latest 50 is read again and again."""
    old: list[tuple] | None = None
    while True:
        try:
            rows = (await asyncio.to_thread(get, f"{rest}/v2/trades/{symbol}", 1))["result"]
            new = [(r["timestamp"], r["price"], r["size"], r["buyer_role"]) for r in rows]
            if old is not None:
                for t, p, s, role in reversed(unseen(old, new)):
                    out(Trade(venue, _when(t), _f(p), _f(s) * lot, 1 if role == "taker" else -1))
            old, st.state[f"{symbol} trades"] = new or old, "connected"
            await asyncio.sleep(every)
        except (ConnectionError, KeyError, TypeError, ValueError) as x:
            st.state[f"{symbol} trades"] = f"trying again: {str(x)[:80]}"
            log.warning("%s trades: %s", symbol, x)
            await asyncio.sleep(5)


async def poll_binance_futures(out: Callable[[Event], None], st: Status, rest: str = "https://fapi.binance.com", every: float = 1.5, look: Callable[[str], list] | None = None) -> None:
    """The second way in, used only while the live stream does not connect (seen on 28 December 2026: the stream timed out, the normal address answered).
    Every trade has a number, so none is missed and none comes twice. Where Binance refuses a place, that is final."""
    look, last, name = look or partial(get, tries=1), None, "binancef trades"
    while True:
        if st.state.get("binancef") == "connected":
            last, st.state[name] = None, "not needed, the stream works"
            await asyncio.sleep(5)
            continue
        try:
            rows = await asyncio.to_thread(look, f"{rest}/fapi/v1/aggTrades?symbol=BTCUSDT&limit={1000 if last else 1}" + (f"&fromId={last + 1}" if last else ""))
            for r in rows if last else []:
                st.count["binancef"] = st.count.get("binancef", 0) + 1
                out(Trade("binancef", _when(r["T"]), _f(r["p"]), _f(r["q"]), -1 if r["m"] else 1))
            last, st.state[name], st.last["binancef"] = int(rows[-1]["a"]) if rows else last, "connected", time.time()
            if len(rows) < 1000:
                await asyncio.sleep(every)
        except (ConnectionError, KeyError, TypeError, ValueError) as x:
            say = str(x)
            st.state[name] = "Binance does not serve this place" if " 451" in say or " 403" in say else f"trying again: {say[:80]}"
            log.warning("Binance Futures: %s", st.state[name])
            if " 451" in say or " 403" in say:
                return
            await asyncio.sleep(120 if " 429" in say or " 418" in say else 5)


async def poll_option_trades(symbols: Callable[[], set[str]], out: Callable[[Event], None], st: Status, rest: str = REST, every: float = 1.5) -> None:
    """The latest trades of the options that an order of ours is waiting on."""
    seen: dict[str, list[tuple]] = {}
    while True:
        want = symbols()
        seen = {s: v for s, v in seen.items() if s in want}
        for s in sorted(want):
            try:
                rows = (await asyncio.to_thread(get, f"{rest}/v2/trades/{s}", 1))["result"] or []
                new = [(r["timestamp"], r["price"], r["size"], r["buyer_role"]) for r in rows]
                for t, p, n, role in reversed(unseen(seen.get(s, []), new)):
                    out(OptionTrade(s, _when(t), _f(p), _f(n), 1 if role == "taker" else -1))
                seen[s], st.state["option trades"] = new or seen.get(s, []), "connected"
            except (ConnectionError, KeyError, TypeError, ValueError) as x:
                st.state["option trades"] = f"trying again: {str(x)[:80]}"
                log.warning("option trades: %s", x)
        await asyncio.sleep(every)


def _safely(parse: Callable, raw, name: str) -> list[Event]:
    try:
        m = json.loads(raw)
        return parse(m) if isinstance(m, dict) else []
    except Broken:
        raise
    except Exception as x:  # noqa: BLE001  one odd message must not stop a 12-hour run
        log.warning("%s: message skipped: %r", name, x)
        return []


BYBIT = "wss://stream.bybit.com/v5/public/linear"
DEEP = {"BTC": "BTCUSDT", "GOLD": "XAUTUSDT", "SILVER": "XAGUSDT"}       # Bybit has the deepest book that all three markets share


def book_lines(a: Asset, socket: str = SOCKET, bybit: str = BYBIT) -> list[tuple]:
    """Name, address, first message, reader and ping of the order books of one market."""
    return [("delta book", socket, [{"type": "enable_heartbeat"}, {"type": "subscribe", "payload": {"channels": [{"name": "ob_updates", "symbols": [a.perp]}]}}], Books("delta", a.lot).delta, None),
            ("bybit book", bybit, [_several("orderbook.1000", DEEP[a.key])], Books("bybit").bybit, {"op": "ping"})]


def delta_hello(expiries: list[str], perp: str = PERP) -> list[dict]:
    names = [perp] + [f"BTC-{e}" for e in expiries]
    return [{"type": "enable_heartbeat"},
            {"type": "subscribe", "payload": {"channels": [{"name": "trades", "symbols": [perp]}, {"name": "ob_l1", "symbols": names}, {"name": "ticker", "symbols": names}]}}]
