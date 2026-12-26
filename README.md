# Bitcoin options: live-candle paper test

Watches Bitcoin live, decides **inside the candle that is still forming**, and paper-trades the option chain of Delta Exchange India with ₹20,000 of paper money. It uses public prices only: no login, no API key, and no code that can place an order.

It is separate from the NIFTY 50 system.

## Run the 12-hour test

Needs Python 3.11 or newer.

```bash
git clone https://github.com/AK30072002/btc-options-live-paper.git
cd btc-options-live-paper
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/btc check                    # half a minute: is every price feed arriving?
.venv/bin/btc run --hours 12 --push    # the test
```

On Windows, use `.venv\Scripts\` in place of `.venv/bin/`.

- Live page while it runs: <http://127.0.0.1:8060>
- Leave the lid open and the charger in. On Linux and macOS the test keeps the computer awake by itself.
- If it stops, start the same command again. It carries on with the same test, and the missing time is shown in the report as a gap.
- The report is saved in `data/runs/<start time>/report.html`. With `--push` it also goes to the `results` branch here.

## Or on GitHub's computers

For power cuts: open **Actions**, then **Live paper test**, then **Run workflow**. It first checks for a minute that the exchanges answer, then runs in three parts of four hours that hand everything over to each other, with a break of a minute or two between them. The branch `results` shows how it is going, renewed every 15 minutes, and the final report.

It uses about 12 hours of the account's included GitHub time. It is meant for single tests like this one, not for running all year.

`btc demo` shows the same thing on made-up prices, in about a minute.

## What it does each second

1. Reads Bitcoin's live price on Delta, and every trade on Delta, Binance, Bybit, OKX, Deribit, Coinbase and Kraken.
2. Updates the candles of 1, 5 and 15 minutes, 1 hour and 4 hours, including the one still forming.
3. Works out the order push: dollars bought in a hurry minus dollars sold in a hurry, against the usual trade.
4. Works out the live odds of the next move from eight pieces of evidence. The weights start from 45 days of history and change with every live result.
5. Asks four setups: day trend, order flow, large orders, and failed breakout.
6. For a signal, prices the options and takes the one with the best average result for its risk. A trade whose costs are too large for its target is skipped.
7. One second later, puts a paper order between bid and ask and waits up to 60 seconds. It counts as bought only if the asking price comes down to it or sellers really trade at that price. If not, there is no trade.

The same rules also run on finished 5-minute candles, without touching the account, so that the report can compare the two.

## Costs and limits

| | |
|---|---|
| Buys at | an order between bid and ask that waits up to 60 seconds |
| Sells at | the live bid |
| Costs | at most 20% of the setup's own target, there and back; otherwise no trade |
| Fee | 0.03% of the Bitcoin value each way, at most 3.5% of the option price, plus 18% GST |
| Rupees per dollar | 85, Delta India's fixed rate |
| Risk per trade | ₹500 |
| Day's loss limit | ₹4,000; later trades are only followed |
| Stop | at least three times the costs away |

Change them in `config/settings.toml`.

## Is a new rule better than the old one?

Three things are followed on paper beside the account, and the report compares them:

- orders that did not fill, as if they had paid the asking price
- trades skipped for their costs, as if they had been taken
- order-flow trades closed early because the orders turned round, as if they had been kept

## What one session can and cannot show

Twelve hours give a few dozen trades. That is enough to see whether everything works live, what the costs are, and whether live candles did better than finished ones that day. It is not enough to prove a win rate. On made-up prices with nothing to find, four rehearsals with the first rules lost between ₹476 and ₹3,858, mostly to costs.

This is a test system, not financial advice.

## For changes

`pip install -e ".[dev]"`, then `pytest`. One test runs the real command against a stand-in exchange on your own computer.
