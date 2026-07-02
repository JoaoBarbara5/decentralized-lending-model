"""
Filter and enrich the reconstructed hourly Morpho market grids.

For every market in data/decoded_data/market_metadata.csv, this script:

1. Removes the sub-$100k bootstrap period by starting at the first hour where
   supplied liquidity reached $100,000. Once activated, later declines below
   $100,000 are retained; this is not a repeated liquidity censor.
2. Removes any remaining utilization-bootstrap period. The first retained hour must
   begin a 168-hour window whose utilization is economically active and stable:
   current U in [0.20, 0.98], median U in [0.60, 0.98], standard deviation no
   greater than 0.15, and no more than 5% of observations near U=0 or U=1.
3. Rejects a market if the retained period contains a degenerate U≈0 or U≈1
   run lasting at least seven days.
4. Restricts the timeline to the common availability window of the hourly
   market grid, decoded events, BTC/USDT proxy prices, Morpho oracle prices,
   and Ethereum gas prices.
5. Aligns the four hourly sources and writes the curated 14-column market
   series used by the original study.

All paths are resolved from this file's location. The script therefore works
from any current working directory and does not depend on where a virtual
environment is installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "data"
DECODED_DIR = DATA_DIR / "decoded_data"
GRID_DIR = DATA_DIR / "market_hourly_grid"
OUTPUT_DIR = DATA_DIR / "market_hourly_filtered"

METADATA_PATH = DECODED_DIR / "market_metadata.csv"
EVENT_DIR = DECODED_DIR / "decoded_markets"
ORACLE_DIR = DECODED_DIR / "oracle_hourly"
BTC_PRICE_PATH = DECODED_DIR / "collateral_price" / "BTC_USDT_price_series.parquet"
GAS_PATH = DECODED_DIR / "gas_prices" / "gas_prices_eth_gwei.csv"


def find_stabilization_cutoff_forward(
    data: pd.DataFrame,
    window_h: int = 168,
    min_median_u: float = 0.60,
    max_median_u: float = 0.98,
    max_degenerate_share: float = 0.05,
    max_std_u: float = 0.15,
    min_current_u: float = 0.20,
    max_current_u: float = 0.98,
    eps: float = 1e-6,
) -> pd.Timestamp:
    """Return the first hour beginning a qualifying stable 168-hour window."""
    x = data[["hour", "U"]].copy().sort_values("hour").reset_index(drop=True)
    u = x["U"].to_numpy()

    for i in range(max(0, len(x) - window_h + 1)):
        window = u[i : i + window_h]
        if (
            min_current_u <= u[i] <= max_current_u
            and min_median_u <= np.nanmedian(window) <= max_median_u
            and np.mean((window <= eps) | (window >= 1 - eps))
            <= max_degenerate_share
            and np.nanstd(window) <= max_std_u
        ):
            return x.loc[i, "hour"]

    return x["hour"].min()


def has_stale_run(
    data: pd.DataFrame,
    u_col: str = "U",
    eps: float = 1e-12,
    min_hours: int = 24 * 7,
) -> bool:
    """Whether U remains approximately zero or one for at least min_hours."""
    x = data[[u_col]].dropna()
    if x.empty:
        return True

    stale = (x[u_col] <= eps) | (x[u_col] >= 1 - eps)
    if not stale.any():
        return False

    run_id = stale.ne(stale.shift(fill_value=False)).cumsum()
    return int(stale.groupby(run_id).sum().max()) >= min_hours


def load_gas() -> pd.DataFrame:
    gas = pd.read_csv(GAS_PATH)
    gas["hour"] = pd.to_datetime(gas["hour"], utc=True)
    gas["hour_ts"] = (gas["hour"].astype("int64") // 10**9).astype("int64")
    return gas.sort_values("hour_ts").reset_index(drop=True)


def build_market(
    market_id: str,
    first_100k_timestamp: int,
    btc_price: pd.DataFrame,
    gas: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    market = pd.read_parquet(GRID_DIR / f"{market_id}.parquet")
    market["hour"] = pd.to_datetime(market["hour"], utc=True)
    market = market.sort_values("hour").reset_index(drop=True)

    rows_before = len(market)
    market = market[market["hour_ts"] >= first_100k_timestamp].copy().reset_index(drop=True)
    stabilization_cutoff = find_stabilization_cutoff_forward(market)
    market = market[market["hour"] >= stabilization_cutoff].copy().reset_index(drop=True)
    if has_stale_run(market):
        raise ValueError(f"{market_id}: retained period contains a >=7-day degenerate U run")

    events = pd.read_parquet(
        EVENT_DIR / f"{market_id}.parquet",
        columns=["timestamp_unix"],
    )
    oracle = pd.read_parquet(ORACLE_DIR / f"{market_id}.parquet").sort_values("hour_ts")
    price = btc_price.copy()

    common_end = min(
        market["hour_ts"].max(),
        events["timestamp_unix"].max(),
        price["hour_ts"].max(),
        oracle["hour_ts"].max(),
        gas["hour_ts"].max(),
    )
    common_start = max(
        market["hour_ts"].min(),
        events["timestamp_unix"].min(),
        price["hour_ts"].min(),
        oracle["hour_ts"].min(),
        gas["hour_ts"].min(),
    )

    market = market[market["hour_ts"].between(common_start, common_end)].copy()
    price = price[price["hour_ts"].between(common_start, common_end)].copy()
    oracle = oracle[oracle["hour_ts"].between(common_start, common_end)].copy()
    gas_market = gas[gas["hour_ts"].between(common_start, common_end)].copy()

    market = market.rename(
        columns={
            "totalBorrowAssets": "borrow",
            "totalSupplyAssets_synth": "supply",
            "totalCollateral": "collateral",
            "R0": "rt",
        }
    )[["hour", "hour_ts", "market_id", "borrow", "supply", "collateral", "rt"]]

    price = price.rename(
        columns={
            "price_close": "collateral_proxy_usd",
            "realized_var": "collateral_proxy_rv",
            "price_stale": "collateral_proxy_stale",
        }
    )
    if "collateral_proxy_stale" not in price:
        price["collateral_proxy_stale"] = False
    price = price[
        ["hour_ts", "collateral_proxy_usd", "collateral_proxy_rv", "collateral_proxy_stale"]
    ]

    oracle = oracle.rename(
        columns={
            "oracle_price_scaled": "oracle_usd",
            "has_oracle_price": "oracle_stale",
        }
    )
    oracle["oracle_stale"] = ~oracle["oracle_stale"]
    oracle = oracle[["hour_ts", "oracle_usd", "oracle_stale"]]

    gas_market = gas_market.rename(
        columns={
            "base_fee_gwei_avg": "gas_gwei_avg",
            "base_fee_gwei_p90": "gas_gwei_p90",
        }
    )[["hour_ts", "gas_gwei_avg", "gas_gwei_p90"]]

    # Every source is an uninterrupted hourly series after the common-window
    # restriction. Inner joins make the alignment explicit and reproducible.
    result = (
        market.merge(oracle, on="hour_ts", how="inner")
        .merge(price, on="hour_ts", how="inner")
        .merge(gas_market, on="hour_ts", how="inner")
        .sort_values("hour_ts")
        .reset_index(drop=True)
    )

    expected_columns = [
        "hour", "hour_ts", "market_id", "borrow", "supply", "collateral", "rt",
        "oracle_usd", "oracle_stale", "collateral_proxy_usd",
        "collateral_proxy_rv", "collateral_proxy_stale",
        "gas_gwei_avg", "gas_gwei_p90",
    ]
    result = result[expected_columns]

    if result.isna().any().any():
        missing = result.columns[result.isna().any()].tolist()
        raise ValueError(f"{market_id}: NaNs remain in {missing}")

    audit = {
        "market_id": market_id,
        "rows_before_filter": rows_before,
        "first_100k_cutoff": pd.to_datetime(first_100k_timestamp, unit="s", utc=True),
        "stabilization_cutoff": stabilization_cutoff,
        "common_start": pd.to_datetime(result["hour_ts"].min(), unit="s", utc=True),
        "common_end": pd.to_datetime(result["hour_ts"].max(), unit="s", utc=True),
        "rows_after_filter": len(result),
    }
    return result, audit


def main() -> None:
    metadata = pd.read_csv(METADATA_PATH)
    btc_price = pd.read_parquet(BTC_PRICE_PATH).sort_values("hour_ts").reset_index(drop=True)
    gas = load_gas()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audits = []
    for row in metadata.itertuples(index=False):
        market_id = row.market_id
        result, audit = build_market(
            market_id,
            int(row.first_100k_timestamp),
            btc_price,
            gas,
        )
        result.to_parquet(OUTPUT_DIR / f"{market_id}.parquet", index=False)
        audits.append(audit)
        print(
            f"{market_id[:10]}: {audit['rows_before_filter']:,} -> "
            f"{audit['rows_after_filter']:,} rows; "
            f"start={audit['common_start']:%Y-%m-%d %H:%M}"
        )

    pd.DataFrame(audits).to_csv(OUTPUT_DIR / "filter_audit.csv", index=False)
    print(f"\nWrote {len(audits)} filtered markets to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
