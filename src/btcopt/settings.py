"""Everything that can be changed. Paper money only: this program has no way to place an order."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(slots=True)
class Settings:
    capital: float = 20_000.0          # rupees, paper money
    risk_per_trade: float = 500.0      # rupees lost if the stop is hit
    risk_together: float = 1_000.0     # rupees at risk in all open trades, counting markets that move together as one
    leverage: float = 10.0             # gold and silver futures: value held for each rupee of the account, at most
    account: str = "swing,scalp,pullback"     # the setups whose trades count in the paper account, or "all"; the others are followed
    day_loss: float = 4_000.0          # rupees; no new trades after this
    inr_per_usd: float = 85.0          # Delta Exchange India converts at a fixed rate
    fee_rate: float = 0.0003           # of the Bitcoin value of the contract, each way
    fee_cap: float = 0.035             # but never more than this share of the option price
    gst: float = 0.18                  # on the fee
    fill_delay: float = 1.0            # seconds between a decision and the paper fill
    wait: float = 60.0                 # seconds an order waits between bid and ask; 0 pays the asking price at once
    max_cost: float = 0.20             # skip a trade whose costs are more than this share of the setup's own target
    early_exit: bool = True            # leave an order-flow trade when the orders turn round
    max_spread: float = 0.10           # bid-ask gap as a share of the option price
    min_hours_left: float = 3.0        # never buy an option that expires sooner
    expiries: int = 4                  # how many of the nearest expiries to choose from
    bench_after: int = 30              # a setup that lost over this many results is only watched
    history_days: int = 45             # 1-minute candles used to set the starting odds and the volatility forecast
    data_dir: str = "data"
    markets: str = "BTC,GOLD,SILVER"
    binance_futures: bool = False      # only on a computer in a country that Binance serves, such as India; never through a detour

    @classmethod
    def load(cls, path: str | Path | None) -> "Settings":
        if not path or not Path(path).exists():
            return cls()
        got = tomllib.loads(Path(path).read_text())
        unknown = set(got) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        return cls(**got)
