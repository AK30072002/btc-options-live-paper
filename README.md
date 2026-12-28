# Bitcoin, gold and silver: live-candle paper test

Watches three markets live, decides **inside the candle that is still forming**, and paper-trades one account of ₹50,000. Bitcoin is traded through the option chain of Delta Exchange India, gold and silver through its perpetual futures (`XAUTUSD`, `SILVERUSD`). It uses public prices only: no login, no API key, and no code that can place an order.

It is separate from the NIFTY 50 system.

## Run a live test

Needs Python 3.11 or newer.

```bash
git clone https://github.com/AK30072002/btc-options-live-paper.git
cd btc-options-live-paper
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/btc check                    # half a minute: is every price feed arriving?
.venv/bin/btc run --hours 6 --push     # the test
```

On Windows, use `.venv\Scripts\` in place of `.venv/bin/`.

- Live page of the Bitcoin part while it runs: <http://127.0.0.1:8060>
- Leave the lid open and the charger in. On Linux and macOS the test keeps the computer awake by itself.
- If it stops, start the same command again. It carries on with the same test, and the missing time is shown in the report as a gap.
- The report is saved in `data/runs/<start time>/report.html`. With `--push` it also goes to the `results` branch here.

## Or on GitHub's computers

For power cuts: open **Actions**, then **Live paper test**, then **Run workflow**. It first checks for a minute that the exchanges answer, then runs in parts of four hours that hand everything over to each other, with a break of a minute or two between them. The branch `results` shows how it is going, renewed every 15 minutes, and the final report.

It uses as many hours of the account's included GitHub time as the test lasts. It is meant for single tests like this one, not for running all year.

### In this version, not in the one-week test

- **Where, who, how long.** Every price is asked three questions: did much trade there, was one side in a hurry, did price stay? The orders of all exchanges count. Where buyers led and price stayed, a pullback has support. Where the other side led, a level with much volume no longer counts as support.
- **The sweep of a level that many see.** A floor touched at least twice, taken out, regained, and the small high before the fall broken. The simple sweep of the last candle still counts too.
- **Binance Futures**, the largest Bitcoin market, with `binance_futures = true`. Binance refuses computers in some countries, among them the USA, where GitHub's stand. Switch it on only on a computer in a country that Binance serves, such as India.

None of this has been tested on the live market yet.

On Windows in India: download this branch as a ZIP file, unpack it, install Python from python.org and open `windows-check.bat`. It tries every price feed for half a minute, Binance Futures included, and starts no test. The settings for it are in `config/india.toml`.

### The one-week test

**One-week live paper test** runs for 168 hours in parts of four hours. Each part starts the next one from the same version of the code, so the rules cannot change on the way. It can move between GitHub's computers and your own server: cancel the part that runs, then start the workflow again with the same name of the test and the other place. The account carries on where it was, and the break is shown as a gap.

Gold and silver open no new trades while their main market in New York is closed (in winter from Saturday 3:30 AM to Monday 4:30 AM in India, and 3:30 to 4:30 AM each day). Funding payments of their futures are not counted.

`btc demo` shows the same thing on made-up prices, in about a minute.

## What it does each second

1. Reads the live price of each market on Delta, and every trade on up to eight exchanges.
2. Updates the candles of 1, 5 and 15 minutes, 1 hour and 4 hours, including the one still forming.
3. Works out the order push: dollars bought in a hurry minus dollars sold in a hurry, against the usual trade.
4. Works out the live odds of the next move from eight pieces of evidence. The weights start from 45 days of history and change with every live result.
5. Follows the complete order books of Delta and Bybit, and what happens to large waiting orders.
6. Asks whether price goes anywhere. If not, it waits.
7. Climbs down the timeframes for the account: 1-hour and 4-hour trend, 15-minute setup, 5-minute entry, or 1 minute for scalps. Follows seven older setups beside it: four locks, the wall test, momentum, day trend, order flow, large orders, and failed breakout.
8. For a signal, checks that calls and puts agree on the price, prices the options and takes the one with the best average result for its risk. A trade whose costs are too large for its target is skipped.
9. One second later, puts a paper order between bid and ask and waits up to 60 seconds. It counts as bought only if the asking price comes down to it or sellers really trade at that price. If not, there is no trade.

The same rules also run on finished 5-minute candles, without touching the account, so that the report can compare the two.

## Costs and limits

| | |
|---|---|
| Buys at | an order between bid and ask that waits up to 60 seconds |
| Sells at | the live bid |
| Costs | at most 20% of the setup's own target, there and back; otherwise no trade |
| Fee, Bitcoin options | 0.03% of the Bitcoin value each way, at most 3.5% of the option price, plus 18% GST |
| Fee, gold and silver | 0.01% each way, plus 18% GST |
| Rupees per dollar | 85, Delta India's fixed rate |
| Risk per trade | ₹1,250 (2.5%), and ₹2,500 in all open trades together |
| Day's loss limit | ₹10,000; later trades are only followed |
| Stop | at least three times the costs away |

Change them in `config/settings.toml`.

## The base: every trade climbs down the timeframes

All on candles that are still forming. Only these three count in the account.

| Step | Timeframe | Question |
|---|---|---|
| Trend | 1 hour and 4 hours | Up, down or sideways? With a trend only trades that go with it. Sideways only from the edge of the range back inside |
| Setup | 15 minutes | Is there a setup with a clear reason? A sweep, heavy orders that do not move price, a held wall, a range that breaks, or the return to a broken high or low of the 1- or 4-hour chart. Sideways two ideas must agree |
| Entry | 5 minutes | Does price break the previous 5-minute candle our way, with orders behind it? |

**The reason comes first.** Test 500 random ideas and a few will look brilliant by luck. So a trade needs somebody on the other side who has to trade: stop-losses that were forced out, traders who pushed and are stuck, a wrong side that must get out. Chart patterns (0.618 pullback, pullback to the average, nine candles in a row, levels, zones) may support a setup but never start one. The report shows which reason started each trade and how many setups were passed over.

- **15m setup, 5m entry** risks ₹1,250. The target is a level of the 1- or 4-hour chart and may be up to three days away. For every expiry the system works out the chance of getting there before the option ends, the premium and the delta, and takes the best pair of contract and target. Below a 20% chance there is no trade. The target then stays fixed. The option is sold an hour before it ends at the latest.
- **5m setup, 1m entry** risks ₹625. It steps in when the 5 minutes have not confirmed for a quarter of an hour.
- **Small trade in a pullback** risks ₹500. While the 15 minutes run far ahead of their average and the 5 minutes sweep the last high or low and turn, it goes against them back to the average. The main trade stays open.

A swing trade is closed early when both the 15-minute and the 1-hour trend turn against it. The setups below are followed beside the account.

## First question: does price go anywhere?

| Pace | How it is measured, on the live price | What happens |
|---|---|---|
| Moving | at least 30% of the ground covered in the last hour was real progress; chance gives 13% | trades with the move |
| Running | price left the range of the last 90 minutes, stays outside and keeps going | trades with the move |
| Sideways or unclear | inside the range, getting nowhere | waits. Only a trade from the edge of the range back inside is allowed, and only if the range pays for it |

Why: in the live tests of 26 and 27 December Bitcoin was sideways most of the time. 31 trades were taken then, 8 won, and together they lost ₹4,312. The references had said so: large orders are traded in what already runs (video 17), heavy orders alone are not a signal (video 12), and a wick through a level is only a clue (video 18).

The two older setups of the account also run in their earlier form, without waiting, on paper beside it. The report shows both.

## Momentum

With a move that is moving or running, when net orders of one and five minutes on all exchanges are behind it. The stop is at least one average 5-minute range away, the target four stops away or as far as three hours usually reach. It is not closed when momentum fades: on 12 years of NIFTY minutes that took most of the gain away. Once a trade is three stop distances ahead, it may give back one and a half.

## Followed: four locks

Built from eight reels and our own live order flow.

| Lock | Open when |
|---|---|
| Place | price is back inside yesterday's value area, or in the 0.618 pocket with a fair value gap, or it left a zone of large orders, or a breakout has failed |
| Orders | net orders of the last minute on all exchanges, and the live odds, are on our side |
| Trapped | the other side pushed for 15 minutes and price did not follow as usual, or open interest jumped while it did |
| Time | nine candles in a row say that the last move is tired, or the trend agrees |

Place and orders must both be open, and at least one of the other two. Gold and silver move together, so their risk is counted as one.

## Followed: the wall test

Built from three more reels: the liquidity heatmap, "a level, heavy orders into it, price doesn't move", and put-call parity.

1. Price is at a level that matters: yesterday's or today's value area, the last hour's high or low, an older zone of large orders, or one of the three largest option strikes.
2. Heavy orders run into it: at least 0.6 times what usually trades in that minute or two, all one way.
3. Price does not follow. Either a visible wall took the orders and still stands, or somebody took them unseen.
4. The pushing stops, and the trade goes the other way. The stop is behind the level, the target at the next level.
5. If the wall is pulled or eaten while price is still near, the trade is closed, or the order taken back. Staying is followed on paper beside it.

A wall is at least four times what usually waits beside it, and it must have been there for 15 seconds. In a recording of 27 December most large orders on both exchanges vanished within a minute, untouched, so size alone means little.

An option is not bought if it breaks ranks with the others: call minus put plus strike must be the same for every strike.

## Targets

The target must be worth the trip, at least five times the costs, and within reach, at most 1.2 times what the forecast expects of three hours. The trades of 26 December aimed twice as far.

Every signal is also followed three more ways: as a **coin flip** at the same moment, with a **near target** that wins about nine times in ten, and on **finished candles**. The report compares them.

## Is a new rule better than the old one?

Three things are followed on paper beside the account, and the report compares them:

- orders that did not fill, as if they had paid the asking price
- trades skipped for their costs, as if they had been taken
- trades closed early because the orders turned round or the wall was gone, as if they had been kept

## What one session can and cannot show

Twelve hours give a few dozen trades. That is enough to see whether everything works live, what the costs are, and whether live candles did better than finished ones that day. It is not enough to prove a win rate. On made-up prices with nothing to find, four rehearsals of 15 hours with the present rules lost between ₹86 and ₹4,029, mostly to costs. The two setups that now wait made 34 trades there instead of 122, and lost ₹3,034 instead of ₹11,195.

This is a test system, not financial advice.

## For changes

`pip install -e ".[dev]"`, then `pytest`. One test runs the real command against a stand-in exchange on your own computer.
