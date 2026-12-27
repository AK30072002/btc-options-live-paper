"""Hourly candles of a year (Bitcoin, gold) and 1-minute candles of 27 December with buyers and sellers, from Binance's public data site."""
import gzip, json, time, urllib.request
H = "https://data-api.binance.vision/api/v3/klines"


def rows(sym, step, a, z):
    size = {"1h": 3600, "1m": 60}[step]
    while a < z:
        d = json.loads(urllib.request.urlopen(urllib.request.Request(f"{H}?symbol={sym}&interval={step}&limit=1000&startTime={a * 1000}&endTime={z * 1000 - 1}", headers={"User-Agent": "study"}), timeout=20).read())
        if not d:
            return
        for r in d:
            yield [r[0] // 1000, *(float(r[k]) for k in (1, 2, 3, 4, 7, 10))]
        a = d[-1][0] // 1000 + size


Z = int(time.time()) // 3600 * 3600
out = {"btc_h": list(rows("BTCUSDT", "1h", Z - 365 * 86400, Z)), "gold_h": list(rows("PAXGUSDT", "1h", Z - 365 * 86400, Z)), "btc_m": list(rows("BTCUSDT", "1m", 1798329600, Z))}
print({k: len(v) for k, v in out.items()})
gzip.open("hours.json.gz", "wt").write(json.dumps(out))
