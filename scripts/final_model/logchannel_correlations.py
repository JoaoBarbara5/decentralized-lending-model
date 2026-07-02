#!/usr/bin/env python3
"""Within-signal log-channel correlations for the final model.

Train-only diagnostic justifying the net-vs-channel decision.

For each primary market and each signal:
  - B: Borrow increases, Repay/Liquidate decreases.
  - S: Supply increases, Withdraw decreases.

Each event is converted into an ex-accrual log increment using the event's
pre-event balance:

    delta = log(X_after / X_before)

The signed positive/negative log channels are then aggregated on the hourly
train grid:

    L_plus_t  = sum(delta > 0) delta
    L_minus_t = sum(delta < 0) delta
    net_t     = L_plus_t + L_minus_t

The output reports contemporaneous Pearson and Spearman correlations between
L_plus_t and L_minus_t, both over all train hours and over active hours only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "data"
METADATA_PATH = DATA_DIR / "decoded_data" / "market_metadata.csv"
FEATURE_DIR = DATA_DIR / "combined_features" / "train"
EVENT_DIR = DATA_DIR / "market_events_hourly"
OUTPUT_PATH = SCRIPT_DIR / "logchannel_correlations.csv"

BORROW_INCREASE_EVENTS = {"Borrow"}
BORROW_DECREASE_EVENTS = {"Repay", "Liquidate"}
SUPPLY_INCREASE_EVENTS = {"Supply"}
SUPPLY_DECREASE_EVENTS = {"Withdraw"}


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
    return pd.Index(df["hour"].astype(float), name="hour_ts")


def load_events(market_id: str) -> pd.DataFrame:
    path = EVENT_DIR / f"{market_id}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    events = pd.read_parquet(path)
    events["market_id"] = events["market_id"].str.lower()
    events = events[events["market_id"] == market_id].copy()
    events["hour_ts"] = events["hour_ts"].astype(float)
    return events


def event_log_delta(events: pd.DataFrame, signal: str) -> pd.DataFrame:
    work = events.copy()
    work["delta"] = np.nan

    if signal == "B":
        before_col = "borrow_before"
        inc_events = BORROW_INCREASE_EVENTS
        dec_events = BORROW_DECREASE_EVENTS
    elif signal == "S":
        before_col = "supply_before"
        inc_events = SUPPLY_INCREASE_EVENTS
        dec_events = SUPPLY_DECREASE_EVENTS
    else:
        raise ValueError(f"Unknown signal: {signal}")

    before = work[before_col].astype(float)
    movement = work["loan_movement"].astype(float)

    inc_mask = work["event"].isin(inc_events)
    dec_mask = work["event"].isin(dec_events)

    after_inc = before + movement
    after_dec = before - movement

    valid_inc = inc_mask & (before > 0.0) & (after_inc > 0.0)
    valid_dec = dec_mask & (before > 0.0) & (after_dec > 0.0)

    work.loc[valid_inc, "delta"] = np.log(after_inc[valid_inc] / before[valid_inc])
    work.loc[valid_dec, "delta"] = np.log(after_dec[valid_dec] / before[valid_dec])

    return work.dropna(subset=["delta"])[["hour_ts", "event", "delta"]]


def hourly_channels(events: pd.DataFrame, hours: pd.Index, signal: str) -> pd.DataFrame:
    marks = event_log_delta(events, signal)
    # The event artifact preserves exact transaction timestamps in `hour_ts`.
    # The modeling hour, by convention in build_market_events.py, is the
    # containing/floor hour.
    marks["model_hour"] = np.floor(marks["hour_ts"].astype(float) / 3600.0) * 3600.0
    marks = marks[marks["model_hour"].isin(hours)].copy()

    marks["L_plus_event"] = marks["delta"].where(marks["delta"] > 0.0, 0.0)
    marks["L_minus_event"] = marks["delta"].where(marks["delta"] < 0.0, 0.0)

    grouped = marks.groupby("model_hour").agg(
        L_plus=("L_plus_event", "sum"),
        L_minus=("L_minus_event", "sum"),
        n_events=("delta", "size"),
        n_plus=("L_plus_event", lambda s: int((s > 0.0).sum())),
        n_minus=("L_minus_event", lambda s: int((s < 0.0).sum())),
    )

    channels = pd.DataFrame(index=hours)
    channels = channels.join(grouped, how="left")
    for col in ["L_plus", "L_minus", "n_events", "n_plus", "n_minus"]:
        channels[col] = channels[col].fillna(0.0)
    channels["net"] = channels["L_plus"] + channels["L_minus"]
    return channels.reset_index()


def corr_pair(df: pd.DataFrame) -> tuple[float, float]:
    if len(df) < 3 or df["L_plus"].nunique() < 2 or df["L_minus"].nunique() < 2:
        return np.nan, np.nan
    pearson = float(df["L_plus"].corr(df["L_minus"], method="pearson"))
    spearman = float(df["L_plus"].corr(df["L_minus"], method="spearman"))
    return pearson, spearman


def compute_market_signal(market: pd.Series, signal: str) -> dict[str, object]:
    market_id = str(market["market_id"]).lower()
    hours = train_hours(market_id)
    events = load_events(market_id)
    channels = hourly_channels(events, hours, signal)

    all_pearson, all_spearman = corr_pair(channels)
    active = channels[channels["n_events"] > 0].copy()
    active_pearson, active_spearman = corr_pair(active)

    return {
        "market_id": market_id,
        "market": market["market_name"],
        "signal": signal,
        "n_hours": int(len(channels)),
        "n_active_hours": int(len(active)),
        "active_hour_fraction": float(len(active) / len(channels)) if len(channels) else np.nan,
        "n_events": int(channels["n_events"].sum()),
        "n_positive_events": int(channels["n_plus"].sum()),
        "n_negative_events": int(channels["n_minus"].sum()),
        "pearson": all_pearson,
        "spearman": all_spearman,
        "pearson_active": active_pearson,
        "spearman_active": active_spearman,
        "sum_L_plus": float(channels["L_plus"].sum()),
        "sum_L_minus": float(channels["L_minus"].sum()),
        "sum_net": float(channels["net"].sum()),
    }


def main() -> None:
    markets = load_primary_markets()
    rows = []
    for _, market in markets.iterrows():
        for signal in ["B", "S"]:
            rows.append(compute_market_signal(market, signal))

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_PATH, index=False)

    display_cols = [
        "market",
        "signal",
        "n_hours",
        "n_active_hours",
        "pearson",
        "spearman",
        "pearson_active",
        "spearman_active",
    ]
    print("Within-signal signed log-channel correlations, TRAIN only:")
    print(result[display_cols].to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print(f"\nWrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
