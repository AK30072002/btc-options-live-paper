"""Public 1-minute candles of 25 to 27 December from several exchanges, and how much Bitcoin trades where. Read only."""
import gzip, json, time, urllib.request
A, Z = 1798156800, int(time.time()) // 60 * 60            # 25 Dec 00:00 UTC, now


def get(url, body=None):
    for n in range(4):
        try:
            r = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"User-Agent": "study", "Content-Type": "application/json", "Accept": "application/json"})
            return json.loads(urllib.request.urlopen(r, timeout=20).read())
        except urllib.error.HTTPError as x:
            if x.code in (401, 403, 451) or n == 3:
                raise RuntimeError(f"HTTP {x.code}")
        except Exception as x:
            if n == 3:
                raise RuntimeError(type(x).__name__)
        time.sleep(1.5 * 2 ** n)


def steps(size):
    a = A
    while a < Z:
        yield a, min(a + size * 60, Z)
        a += size * 60


def delta():
    for a, b in steps(1900):
        for r in get(f"https://api.india.delta.exchange/v2/history/candles?resolution=1m&symbol=BTCUSD&start={a}&end={b}")["result"] or []:
            yield r["time"], r["open"], r["high"], r["low"], r["close"], float(r["volume"]) * .001 * float(r["close"])


def binance():
    for a, b in steps(1000):
        for r in get(f"https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=1000&startTime={a * 1000}&endTime={b * 1000 - 1}"):
            yield r[0] // 1000, r[1], r[2], r[3], r[4], r[7]


def okx():
    t = Z * 1000
    while t > A * 1000:
        d = get(f"https://www.okx.com/api/v5/market/history-candles?instId=BTC-USDT-SWAP&bar=1m&limit=100&after={t}")["data"]
        if not d:
            break
        for r in d:
            yield int(r[0]) // 1000, r[1], r[2], r[3], r[4], r[7]
        t = int(d[-1][0])
        time.sleep(.12)


def bybit():
    for a, b in steps(1000):
        for r in get(f"https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=1&limit=1000&start={a * 1000}&end={b * 1000 - 1}")["result"]["list"]:
            yield int(r[0]) // 1000, r[1], r[2], r[3], r[4], r[6]


def deribit():
    for a, b in steps(1000):
        d = get(f"https://www.deribit.com/api/v2/public/get_tradingview_chart_data?instrument_name=BTC-PERPETUAL&resolution=1&start_timestamp={a * 1000}&end_timestamp={b * 1000 - 1}")["result"]
        yield from ((t // 1000, *x) for t, *x in zip(d["ticks"], d["open"], d["high"], d["low"], d["close"], d["cost"]))


def coinbase():
    for a, b in steps(300):
        for r in get(f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=60&start={a}&end={b - 60}"):
            yield r[0], r[3], r[2], r[1], r[4], r[5] * r[4]
        time.sleep(.15)


def hyperliquid():
    for r in get("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "1m", "startTime": A * 1000, "endTime": Z * 1000}}):
        yield r["t"] // 1000, r["o"], r["h"], r["l"], r["c"], float(r["v"]) * float(r["c"])


out = {}
for f in (delta, binance, okx, bybit, deribit, coinbase, hyperliquid):
    try:
        rows = {int(r[0]): [round(float(x), 2) for x in r[1:]] for r in f()}
        out[f.__name__] = [[t, *rows[t]] for t in sorted(rows) if A <= t < Z]
        print(f"{f.__name__:12} {len(out[f.__name__])} candles", flush=True)
    except Exception as x:
        print(f"{f.__name__:12} not available: {x}", flush=True)
for name, url in (("futures", "https://api.coingecko.com/api/v3/derivatives"), ("spot", "https://api.coingecko.com/api/v3/coins/bitcoin/tickers?order=volume_desc")):
    try:
        d = get(url)
        out[name] = [[x["market"], x["symbol"], x["contract_type"], x["volume_24h"]] for x in d if x["index_id"] == "BTC"] if name == "futures" else [[x["market"]["name"], x["base"], x["target"], x["converted_volume"]["usd"]] for x in d["tickers"]]
        print(name, len(out[name]), "markets", flush=True)
    except Exception as x:
        print(name, "not available:", x, flush=True)
gzip.open("data.json.gz", "wt").write(json.dumps(out))
