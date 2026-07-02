#!/usr/bin/env python3
"""Build train-only event-level borrow log-increment dataset.

Each row is one borrow-side event assigned to its containing/floor hourly grid
timestamp:

    model_hour = floor(event_timestamp / 3600) * 3600

Channels:
  - B+ : Borrow events, positive log increment.
  - B- : Repay and Liquidate events, negative log increment.

The log increment excludes deterministic accrual because it is computed from
the event's pre-flow `borrow_before` balance and the transaction movement only:

    B+ delta = log((borrow_before + amount) / borrow_before)
    B- delta = log((borrow_before - amount) / borrow_before)

Only events assigned to the train hourly grid are retained. Test/validation are
not read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[2]
DATA_DIR = PROJECT_DIR / "data"
METADATA_PATH = DATA_DIR / "decoded_data" / "market_metadata.csv"
import os
SPLIT = os.environ.get("SPLIT", "train")
FEATURE_DIR = DATA_DIR / "combined_features" / SPLIT
EVENT_DIR = DATA_DIR / "market_events_hourly"
OUTPUT_PATH = SCRIPT_DIR / f"borrow_log_increments_{SPLIT}.csv"

POSITIVE_EVENTS = {"Borrow"}
NEGATIVE_EVENTS = {"Repay", "Liquidate"}


def load_primary_markets() -> pd.DataFrame:
    metadata = pd.read_csv(METADATA_PATH)
    metadata["market_id"] = metadata["market_id"].str.lower()
    primary = metadata[metadata["primary_study_market"]].copy()
    return primary.sort_values(
        ["loan_symbol", "collateral_symbol", "feature_rows"],
        ascending=[True, True, False],
    )


def train_hours(market_id: str) -> pd.Index:
    path = FEATURE_DIR / f"{market_id}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, usecols=["hour"])
    return pd.Index(df["hour"].astype(float), name="model_hour")


def build_market_rows(market: pd.Series) -> pd.DataFrame:
    market_id = str(market["market_id"]).lower()
    event_path = EVENT_DIR / f"{market_id}.parquet"
    if not event_path.exists():
        raise FileNotFoundError(event_path)

    hours = train_hours(market_id)
    events = pd.read_parquet(event_path)
    events["market_id"] = events["market_id"].str.lower()
    events = events[
        (events["market_id"] == market_id)
        & (events["event"].isin(POSITIVE_EVENTS | NEGATIVE_EVENTS))
    ].copy()

    events["event_timestamp"] = events["hour_ts"].astype(float)
    events["model_hour"] = np.floor(events["event_timestamp"] / 3600.0) * 3600.0
    events = events[events["model_hour"].isin(hours)].copy()

    before = events["borrow_before"].astype(float)
    amount = events["loan_movement"].astype(float)

    positive = events["event"].isin(POSITIVE_EVENTS)
    negative = events["event"].isin(NEGATIVE_EVENTS)

    events["channel"] = np.where(positive, "B+", "B-")
    events["borrow_after_ex_accrual"] = np.nan
    events.loc[positive, "borrow_after_ex_accrual"] = before[positive] + amount[positive]
    events.loc[negative, "borrow_after_ex_accrual"] = before[negative] - amount[negative]

    valid = (before > 0.0) & (events["borrow_after_ex_accrual"] > 0.0)
    events = events[valid].copy()
    before = events["borrow_before"].astype(float)
    after = events["borrow_after_ex_accrual"].astype(float)
    events["log_increment"] = np.log(after / before)

    events["model_datetime_utc"] = pd.to_datetime(events["model_hour"], unit="s", utc=True)
    events["event_datetime_utc"] = pd.to_datetime(events["event_timestamp"], unit="s", utc=True)
    events["market"] = market["market_name"]

    return events[
        [
            "model_hour",
            "model_datetime_utc",
            "event_timestamp",
            "event_datetime_utc",
            "market_id",
            "market",
            "channel",
            "event",
            "log_increment",
            "loan_movement",
            "borrow_before",
            "borrow_after_ex_accrual",
        ]
    ].sort_values(["model_hour", "event_timestamp", "market_id", "event"]).reset_index(drop=True)


def main() -> None:
    markets = load_primary_markets()
    rows = [build_market_rows(market) for _, market in markets.iterrows()]
    result = pd.concat(rows, ignore_index=True)
    result = result.sort_values(["model_hour", "event_timestamp", "market_id"]).reset_index(drop=True)
    result.to_csv(OUTPUT_PATH, index=False)

    summary = (
        result.groupby(["market", "channel", "event"])
        .agg(
            n_events=("log_increment", "size"),
            min_hour=("model_datetime_utc", "min"),
            max_hour=("model_datetime_utc", "max"),
            sum_log_increment=("log_increment", "sum"),
        )
        .reset_index()
    )

    print(f"Borrow event log-increments, {SPLIT} only:")
    print(summary.to_string(index=False))
    print(f"\nWrote {len(result):,} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
