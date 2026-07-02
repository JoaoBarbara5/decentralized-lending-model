"""
Build the curated per-transaction market-event artifacts.

The complete decoded event stream is sorted in on-chain order. Pre-event borrow
and supply balances are obtained by shifting the post-event running balances by
one row before filtering event types. This is accrual-aware because Morpho emits
AccrueInterest immediately before loan-side flow events.

Retained event types:
    Borrow, Supply, Repay, Withdraw, Liquidate

Event amount:
    Liquidate -> repaidAssets_market
    all others -> assets_market

Only events inside the corresponding filtered hourly-market window are kept.
The output preserves the exact transaction timestamp in `hour_ts`. Its modeling
hour is the containing/floor hour:

    floor_hour = floor(hour_ts / 3600) * 3600

Keeping the original timestamp permits deterministic aggregation while
preserving transaction order and intrahour timing.

All paths are resolved relative to the repository root, independent of the
current working directory and virtual-environment location.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "data"
DECODED_MARKETS_DIR = DATA_DIR / "decoded_data" / "decoded_markets"
FILTERED_MARKETS_DIR = DATA_DIR / "market_hourly_filtered"
MARKET_GRID_DIR = DATA_DIR / "market_hourly_grid"
OUTPUT_DIR = DATA_DIR / "market_events_hourly"
ORACLE_DIR = DATA_DIR / "decoded_data" / "oracle_hourly"
BTC_PRICE_PATH = DATA_DIR / "decoded_data" / "collateral_price" / "BTC_USDT_price_series.parquet"
GAS_PATH = DATA_DIR / "decoded_data" / "gas_prices" / "gas_prices_eth_gwei.csv"

FLOW_EVENTS = ("Supply", "Borrow", "Liquidate", "Withdraw", "Repay")
OUTPUT_COLUMNS = (
    "hour_ts",
    "market_id",
    "event",
    "loan_movement",
    "borrow_before",
    "supply_before",
)


def build_market_events(
    market_id: str,
    btc_min: float,
    btc_max: float,
    gas_min: float,
    gas_max: float,
) -> pd.DataFrame:
    """Build one market's filtered, accrual-aware transaction event table."""
    decoded_path = DECODED_MARKETS_DIR / f"{market_id}.parquet"
    filtered_path = FILTERED_MARKETS_DIR / f"{market_id}.parquet"
    if not decoded_path.exists():
        raise FileNotFoundError(decoded_path)
    if not filtered_path.exists():
        raise FileNotFoundError(filtered_path)

    events = pd.read_parquet(decoded_path)
    filtered_market = pd.read_parquet(filtered_path, columns=["hour_ts"])
    market_grid = pd.read_parquet(
        MARKET_GRID_DIR / f"{market_id}.parquet",
        columns=["hour_ts"],
    )
    oracle = pd.read_parquet(
        ORACLE_DIR / f"{market_id}.parquet",
        columns=["hour_ts"],
    )

    # Sort the full stream before shifting. The immediately preceding row is
    # normally the AccrueInterest event carrying the accrued pre-flow balances.
    events = events.sort_values(["block_number", "log_index"]).reset_index(drop=True)
    events["borrow_before"] = events["totalBorrowAssets"].shift(1)
    events["supply_before"] = events["totalSupplyAssets"].shift(1)

    events = events[events["event_name"].isin(FLOW_EVENTS)].copy()

    start_ts = max(
        float(filtered_market["hour_ts"].min()),
        float(events["timestamp_unix"].min()),
        btc_min,
        float(oracle["hour_ts"].min()),
        gas_min,
    )
    end_ts = min(
        float(market_grid["hour_ts"].max()),
        float(events["timestamp_unix"].max()),
        btc_max,
        float(oracle["hour_ts"].max()),
        gas_max,
    )
    events = events[
        (events["timestamp_unix"] >= start_ts)
        & (events["timestamp_unix"] <= end_ts)
    ].copy()

    events["loan_movement"] = pd.to_numeric(
        np.where(
            events["event_name"].eq("Liquidate"),
            events["repaidAssets_market"],
            events["assets_market"],
        ),
        errors="coerce",
    )

    events = events.rename(
        columns={
            "timestamp_unix": "hour_ts",
            "event_name": "event",
        }
    )
    return events[list(OUTPUT_COLUMNS)].reset_index(drop=True)


def main() -> None:
    market_ids = sorted(path.stem for path in FILTERED_MARKETS_DIR.glob("0x*.parquet"))
    if not market_ids:
        raise FileNotFoundError(f"No filtered markets found in {FILTERED_MARKETS_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    btc = pd.read_parquet(BTC_PRICE_PATH, columns=["hour_ts"])
    gas = pd.read_csv(GAS_PATH, usecols=["hour"])
    gas_ts = pd.to_datetime(gas["hour"], utc=True).astype("int64") / 10**9
    btc_min, btc_max = float(btc["hour_ts"].min()), float(btc["hour_ts"].max())
    gas_min, gas_max = float(gas_ts.min()), float(gas_ts.max())
    audit_rows = []

    for market_id in market_ids:
        events = build_market_events(market_id, btc_min, btc_max, gas_min, gas_max)
        events.to_parquet(OUTPUT_DIR / f"{market_id}.parquet", index=False)

        counts = events["event"].value_counts()
        audit_rows.append(
            {
                "market_id": market_id,
                "rows": len(events),
                "first_event_ts": events["hour_ts"].min(),
                "last_event_ts": events["hour_ts"].max(),
                **{f"n_{event.lower()}": int(counts.get(event, 0)) for event in FLOW_EVENTS},
            }
        )
        print(
            f"{market_id[:10]}: {len(events):,} events "
            f"({', '.join(f'{event}={int(counts.get(event, 0)):,}' for event in FLOW_EVENTS)})"
        )

    pd.DataFrame(audit_rows).to_csv(OUTPUT_DIR / "event_audit.csv", index=False)
    print(f"\nWrote {len(market_ids)} event artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
