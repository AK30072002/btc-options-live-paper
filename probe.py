import json, time, urllib.request
U = ["https://cointelegraph.com/rss/tag/bitcoin", "https://www.coindesk.com/arc/outboundfeeds/rss/", "https://decrypt.co/feed", "https://news.bitcoin.com/feed/", "https://www.theblock.co/rss.xml",
     "https://www.fxstreet.com/rss/news", "https://www.fxstreet.com/rss/commodities", "https://www.investing.com/rss/news_11.rss", "https://www.investing.com/rss/news_95.rss", "https://www.kitco.com/rss/news.xml",
     "https://feeds.content.dowjones.io/public/rss/mw_topstories", "https://www.cnbc.com/id/20910258/device/rss/rss.html", "https://www.federalreserve.gov/feeds/press_all.xml", "https://feeds.bbci.co.uk/news/business/rss.xml",
     "https://feeds.bbci.co.uk/news/world/rss.xml", "https://www.forexlive.com/feed/news", "https://investinglive.com/feed/news/", "https://www.mining.com/feed/", "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
     "https://data-api.binance.vision/api/v3/klines?symbol=XAUTUSDT&interval=1m&limit=2", "https://www.okx.com/api/v5/market/history-candles?instId=XAG-USDT-SWAP&bar=1m&limit=2",
     "https://api.india.delta.exchange/v2/history/candles?resolution=1m&symbol=XAUTUSD&start=%d&end=%d" % (time.time() - 300, time.time())]
for u in U:
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (compatible; btc-options-live-paper watcher)"}), timeout=20)
        b = r.read()
        import re
        t = [x.strip()[:110] for x in re.findall(rb"<title>(.*?)</title>", b, re.S)[:4]] if b[:200].lstrip().startswith(b"<") else b[:700]
        d = re.findall(rb"<pubDate>(.*?)</pubDate>", b)
        print("OK", u, r.status, len(b), len(d), d[:1], d[-1:], t)
    except Exception as x:
        print("NO", u, x)
