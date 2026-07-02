"""
Create a descriptive market-selection table for the seven BTC-backed markets.

The output is deliberately descriptive rather than inferential. It summarizes:

- market configuration and observation coverage;
- typical supplied and borrowed liquidity;
- utilization level and dispersion;
- transaction counts and active-hour shares;
- the largest flow relative to its contemporaneous pre-event balance;
- completeness of the oracle, collateral-price and gas inputs.

Output:
    scripts/data_analysis/btc_market_selection_summary.csv

All paths are resolved from the repository root, independent of the current
working directory and virtual-environment location.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "data"

METADATA_PATH = DATA_DIR / "decoded_data" / "market_metadata.csv"
MARKET_DIR = DATA_DIR / "market_hourly_filtered"
EVENT_DIR = DATA_DIR / "market_events_hourly"
OUTPUT_PATH = SCRIPT_DIR / "btc_market_selection_summary.csv"

BORROW_EVENTS = {"Borrow", "Repay", "Liquidate"}
SUPPLY_EVENTS = {"Supply", "Withdraw"}


def percentage(numerator: float, denominator: float) -> float:
    return 100.0 * numerator / denominator if denominator else np.nan


def summarize_market(meta: pd.Series) -> dict:
    market_id = meta["market_id"]
    hourly = pd.read_parquet(MARKET_DIR / f"{market_id}.parquet")
    events = pd.read_parquet(EVENT_DIR / f"{market_id}.parquet")

    hourly = hourly.sort_values("hour_ts").reset_index(drop=True)
    events = events.sort_values("hour_ts").reset_index(drop=True)

    loan_scale = 10.0 ** int(meta["loan_decimals"])
    supply_usd = hourly["supply"].astype(float) / loan_scale
    borrow_usd = hourly["borrow"].astype(float) / loan_scale
    utilization = borrow_usd / supply_usd

    # Events retain their exact timestamps. Floor them to the containing model
    # hour for activity-share calculations.
    event_hours = (events["hour_ts"].astype(float) // 3600 * 3600).astype("int64")
    borrow_mask = events["event"].isin(BORROW_EVENTS)
    supply_mask = events["event"].isin(SUPPLY_EVENTS)

    borrow_active_hours = event_hours[borrow_mask].nunique()
    supply_active_hours = event_hours[supply_mask].nunique()

    # Relative event size uses the matching pre-event balance. It is unit-free,
    # so no decimal conversion is required.
    pre_balance = np.where(
        borrow_mask,
        events["borrow_before"].astype(float),
        events["supply_before"].astype(float),
    )
    event_ratio = events["loan_movement"].astype(float).to_numpy() / pre_balance
    valid_ratio = np.isfinite(event_ratio) & (pre_balance > 0)
    borrow_ratio = event_ratio[valid_ratio & borrow_mask.to_numpy()]
    supply_ratio = event_ratio[valid_ratio & supply_mask.to_numpy()]

    counts = events["event"].value_counts()
    n_hours = len(hourly)

    return {
        "market_id": market_id,
        "market": meta["market_name"],
        "primary_study_market": bool(meta["primary_study_market"]),
        "loan_asset": meta["loan_symbol"],
        "collateral_asset": meta["collateral_symbol"],
        "lltv_pct": 100.0 * float(meta["lltv"]),
        "target_utilization_pct": 100.0 * float(meta["irm_target_utilization"]),
        "observation_start_utc": pd.to_datetime(
            hourly["hour_ts"].min(), unit="s", utc=True
        ).strftime("%Y-%m-%d %H:%M"),
        "observation_end_utc": pd.to_datetime(
            hourly["hour_ts"].max(), unit="s", utc=True
        ).strftime("%Y-%m-%d %H:%M"),
        "observation_days": (hourly["hour_ts"].max() - hourly["hour_ts"].min()) / 86400,
        "hourly_observations": n_hours,
        "median_supply_usd": float(supply_usd.median()),
        "median_borrow_usd": float(borrow_usd.median()),
        "median_available_liquidity_usd": float((supply_usd - borrow_usd).median()),
        "median_utilization_pct": 100.0 * float(utilization.median()),
        "utilization_iqr_pp": 100.0
        * float(utilization.quantile(0.75) - utilization.quantile(0.25)),
        "borrow_events": int(counts.get("Borrow", 0)),
        "repay_events": int(counts.get("Repay", 0)),
        "liquidation_events": int(counts.get("Liquidate", 0)),
        "repay_plus_liquidation_events": int(
            counts.get("Repay", 0) + counts.get("Liquidate", 0)
        ),
        "supply_events": int(counts.get("Supply", 0)),
        "withdraw_events": int(counts.get("Withdraw", 0)),
        "total_flow_events": len(events),
        "borrow_side_active_hours_pct": percentage(borrow_active_hours, n_hours),
        "supply_side_active_hours_pct": percentage(supply_active_hours, n_hours),
        "largest_borrow_side_event_pct_pre_balance": (
            100.0 * float(np.max(borrow_ratio)) if len(borrow_ratio) else np.nan
        ),
        "largest_supply_side_event_pct_pre_balance": (
            100.0 * float(np.max(supply_ratio)) if len(supply_ratio) else np.nan
        ),
        "oracle_coverage_pct": 100.0 * float(hourly["oracle_usd"].notna().mean()),
        "collateral_price_coverage_pct": 100.0
        * float(hourly["collateral_proxy_usd"].notna().mean()),
        "gas_coverage_pct": 100.0
        * float(
            hourly[["gas_gwei_avg", "gas_gwei_p90"]].notna().all(axis=1).mean()
        ),
    }


def main() -> None:
    metadata = pd.read_csv(METADATA_PATH)
    summaries = [summarize_market(row) for _, row in metadata.iterrows()]
    result = pd.DataFrame(summaries)

    # Primary markets first, then descending typical supplied liquidity.
    result = result.sort_values(
        ["primary_study_market", "median_supply_usd"],
        ascending=[False, False],
    ).reset_index(drop=True)
    result.to_csv(OUTPUT_PATH, index=False)

    display_columns = [
        "market",
        "primary_study_market",
        "hourly_observations",
        "median_supply_usd",
        "median_borrow_usd",
        "median_utilization_pct",
        "borrow_events",
        "repay_plus_liquidation_events",
        "supply_events",
        "withdraw_events",
    ]
    print(result[display_columns].to_string(index=False))
    print(f"\nWrote {len(result)} markets to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
