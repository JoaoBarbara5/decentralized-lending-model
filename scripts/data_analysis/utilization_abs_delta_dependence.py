#!/usr/bin/env python3
"""Dependence diagnostics for raw absolute utilization changes.

This script compares serial dependence in raw |Delta U| at hourly and daily
resolution.  It is intended for the data-section argument that hourly market
states contain short-horizon activity clustering which daily aggregation hides.

For each market, it computes:
  - |Delta U| on the hourly train grid;
  - |Delta U| after resampling U to end-of-day levels;
  - Ljung--Box statistics and p-values at matched calendar horizons;
  - ACF values for appendix plots.

Outputs are written next to this script:
  - utilization_abs_delta_ljung_box.csv
  - utilization_abs_delta_acf.csv
  - utilization_abs_delta_acf_primary_markets.png
  - utilization_abs_delta_acf_primary_markets.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
FEATURE_DIR = PROJECT_DIR / "data" / "borrow_features" / "train"
METADATA_PATH = PROJECT_DIR / "data" / "decoded_data" / "market_metadata.csv"

OUTPUT_LB = SCRIPT_DIR / "utilization_abs_delta_ljung_box.csv"
OUTPUT_ACF = SCRIPT_DIR / "utilization_abs_delta_acf.csv"
OUTPUT_PNG = SCRIPT_DIR / "utilization_abs_delta_acf_primary_markets.png"
OUTPUT_PDF = SCRIPT_DIR / "utilization_abs_delta_acf_primary_markets.pdf"

HOURLY_ACF_LAGS = 48
DAILY_ACF_LAGS = 14

# Matched calendar horizons for Ljung--Box:
# - 24h: hourly lag 24 versus daily lag 1;
# - 7d: hourly lag 168 versus daily lag 7.
LB_SPECS = [
    {"resolution": "hourly", "increment_hours": 1, "lag_count": 24, "calendar_horizon_hours": 24},
    {"resolution": "daily", "increment_hours": 24, "lag_count": 1, "calendar_horizon_hours": 24},
    {"resolution": "hourly", "increment_hours": 1, "lag_count": 168, "calendar_horizon_hours": 168},
    {"resolution": "daily", "increment_hours": 24, "lag_count": 7, "calendar_horizon_hours": 168},
]


def load_metadata() -> pd.DataFrame:
    metadata = pd.read_csv(METADATA_PATH)
    metadata["market_id"] = metadata["market_id"].str.lower()
    return metadata


def load_train_utilization(market_id: str) -> pd.DataFrame:
    path = FEATURE_DIR / f"{market_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing train feature file: {path}")

    df = pd.read_csv(path, usecols=["datetime", "U"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=False)
    df = df.sort_values("datetime").dropna(subset=["datetime", "U"]).reset_index(drop=True)

    gaps = df["datetime"].diff().dropna()
    if not (gaps == pd.Timedelta(hours=1)).all():
        bad = gaps[gaps != pd.Timedelta(hours=1)].head()
        raise ValueError(
            f"Expected regular hourly grid for {market_id}; first irregular gaps: {bad}"
        )

    return df


def absolute_deltas(df: pd.DataFrame) -> dict[str, pd.Series]:
    hourly_u = df.set_index("datetime")["U"].astype(float)
    hourly_abs_du = hourly_u.diff().abs().dropna()

    daily_u = hourly_u.resample("1D").last().dropna()
    daily_abs_du = daily_u.diff().abs().dropna()

    return {"hourly": hourly_abs_du, "daily": daily_abs_du}


def clean_series(series: pd.Series) -> np.ndarray:
    values = series.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        raise ValueError("series too short after cleaning")
    return values


def compute_ljung_box_rows(metadata: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    sort_cols = ["primary_study_market", "loan_symbol", "collateral_symbol", "feature_rows"]
    for _, meta in metadata.sort_values(sort_cols, ascending=[False, True, True, False]).iterrows():
        market_id = str(meta["market_id"]).lower()
        market = str(meta["market_name"])
        primary = bool(meta["primary_study_market"])
        deltas = absolute_deltas(load_train_utilization(market_id))

        for spec in LB_SPECS:
            values = clean_series(deltas[str(spec["resolution"])])
            lag_count = int(spec["lag_count"])
            if lag_count >= len(values):
                continue

            lb = acorr_ljungbox(values, lags=[lag_count], return_df=True)
            rows.append(
                {
                    "market_id": market_id,
                    "market": market,
                    "primary_study_market": primary,
                    "resolution": spec["resolution"],
                    "increment_hours": spec["increment_hours"],
                    "lb_lag_count": lag_count,
                    "calendar_horizon_hours": spec["calendar_horizon_hours"],
                    "n_abs_delta": len(values),
                    "mean_abs_delta_u": float(np.mean(values)),
                    "median_abs_delta_u": float(np.median(values)),
                    "lb_statistic": float(lb["lb_stat"].iloc[0]),
                    "p_value": float(lb["lb_pvalue"].iloc[0]),
                }
            )

    return pd.DataFrame(rows)


def compute_acf_rows(metadata: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    sort_cols = ["primary_study_market", "loan_symbol", "collateral_symbol", "feature_rows"]
    for _, meta in metadata.sort_values(sort_cols, ascending=[False, True, True, False]).iterrows():
        market_id = str(meta["market_id"]).lower()
        market = str(meta["market_name"])
        primary = bool(meta["primary_study_market"])
        deltas = absolute_deltas(load_train_utilization(market_id))

        for resolution, max_lag, increment_hours in [
            ("hourly", HOURLY_ACF_LAGS, 1),
            ("daily", DAILY_ACF_LAGS, 24),
        ]:
            values = clean_series(deltas[resolution])
            max_lag = min(max_lag, len(values) - 2)
            acf_values = acf(values, nlags=max_lag, fft=True, missing="none")
            conf_band = 1.96 / np.sqrt(len(values))

            for lag_count in range(1, max_lag + 1):
                rows.append(
                    {
                        "market_id": market_id,
                        "market": market,
                        "primary_study_market": primary,
                        "resolution": resolution,
                        "increment_hours": increment_hours,
                        "lag_count": lag_count,
                        "lag_hours": lag_count * increment_hours,
                        "lag_days": lag_count * increment_hours / 24.0,
                        "n_abs_delta": len(values),
                        "acf": float(acf_values[lag_count]),
                        "approx_95pct_null_band_abs": float(conf_band),
                    }
                )

    return pd.DataFrame(rows)


def write_primary_acf_plot(acf_rows: pd.DataFrame) -> None:
    primary = acf_rows[acf_rows["primary_study_market"]].copy()
    markets = list(primary["market_id"].drop_duplicates())
    if not markets:
        raise ValueError("No primary markets available for plotting")

    fig, axes = plt.subplots(
        1,
        len(markets),
        figsize=(5.0 * len(markets), 3.8),
        sharey=True,
        constrained_layout=True,
    )
    if len(markets) == 1:
        axes = [axes]

    for ax, market_id in zip(axes, markets):
        panel = primary[primary["market_id"] == market_id]
        label = str(panel["market"].iloc[0])

        hourly = panel[panel["resolution"] == "hourly"].sort_values("lag_days")
        daily = panel[panel["resolution"] == "daily"].sort_values("lag_days")

        ax.plot(
            hourly["lag_days"],
            hourly["acf"],
            color="#1f77b4",
            lw=1.8,
            label="Hourly |ΔU|",
        )
        ax.scatter(
            daily["lag_days"],
            daily["acf"],
            color="#d62728",
            s=24,
            label="Daily |ΔU|",
            zorder=3,
        )
        ax.axhline(0.0, color="black", lw=0.8)
        ax.axvline(1.0, color="0.45", lw=0.9, ls=":")
        ax.set_title(label)
        ax.set_xlabel("Lag in calendar days")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("ACF of raw |ΔU|")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.savefig(OUTPUT_PNG, dpi=220)
    fig.savefig(OUTPUT_PDF)
    plt.close(fig)


def main() -> None:
    metadata = load_metadata()

    lb_rows = compute_ljung_box_rows(metadata)
    acf_rows = compute_acf_rows(metadata)

    lb_rows.to_csv(OUTPUT_LB, index=False)
    acf_rows.to_csv(OUTPUT_ACF, index=False)
    write_primary_acf_plot(acf_rows)

    display = lb_rows[
        (lb_rows["primary_study_market"])
        & (lb_rows["calendar_horizon_hours"] == 24)
    ].sort_values(["market", "resolution"])
    print("Ljung--Box on raw |Delta U|, 24h calendar horizon:")
    print(
        display[
            [
                "market",
                "resolution",
                "lb_lag_count",
                "n_abs_delta",
                "lb_statistic",
                "p_value",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.4g}")
    )
    print(f"\nWrote {len(lb_rows)} Ljung--Box rows to {OUTPUT_LB}")
    print(f"Wrote {len(acf_rows)} ACF rows to {OUTPUT_ACF}")
    print(f"Wrote figure to {OUTPUT_PNG} and {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
