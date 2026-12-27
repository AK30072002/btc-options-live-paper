"""Which official public Binance addresses answer from here? Status only. A refusal is taken as it is."""
import json, urllib.request, urllib.error
for name, url in (("spot data site, REST", "https://data-api.binance.vision/api/v3/time"), ("futures REST", "https://fapi.binance.com/fapi/v1/time"),
                  ("coin futures REST", "https://dapi.binance.com/dapi/v1/time"),
                  ("daily files, futures 1m candles of 26 Dec", "https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-12-26.zip"),
                  ("daily files, futures trades of 26 Dec", "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-12-26.zip"),
                  ("where this computer stands", "https://www.cloudflare.com/cdn-cgi/trace")):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "study"}), timeout=20)
        b = r.read(3000)
        print(f"{name:45} {r.status} {r.headers.get('Content-Length') or len(b)} bytes", [x for x in b.decode('latin1').split() if x.startswith('loc=')])
    except urllib.error.HTTPError as x:
        print(f"{name:45} {x.code} {x.read(260).decode('utf8', 'replace')!r}")
    except Exception as x:
        print(f"{name:45} {type(x).__name__} {x}")
try:
    from websockets.sync.client import connect
    for name, url in (("spot stream", "wss://data-stream.binance.vision/ws/btcusdt@aggTrade"), ("futures stream", "wss://fstream.binance.com/ws/btcusdt@aggTrade")):
        try:
            with connect(url, open_timeout=15) as ws:
                print(f"{name:45} connected, first trade: {ws.recv(timeout=15)[:90]}")
        except Exception as x:
            print(f"{name:45} {type(x).__name__} {str(x)[:160]}")
except ImportError as x:
    print(x)
