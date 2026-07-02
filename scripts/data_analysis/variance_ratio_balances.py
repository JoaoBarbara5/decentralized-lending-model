#!/usr/bin/env python3
"""Variance-ratio diagnostics for primitive lending-market balances.

This mirrors the raw-utilization variance-ratio test, but applies it to the
two primitive raw balance states:

  - B: borrowed balance, reconstructed as exp(logB)
  - S: supplied balance, reconstructed as exp(logS)

The test is intentionally run on raw levels here, so increments are absolute
balance changes rather than proportional changes.

Outputs are written next to this script once copied into scripts/data_analysis/:
  - variance_ratio_balances.csv
  - variance_ratio_balances_k24.csv
  - variance_ratio_balances_primary_markets.png
  - variance_ratio_balances_primary_markets.pdf
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
FEATURE_DIR = PROJECT_DIR / "data" / "borrow_features" / "train"
METADATA_PATH = PROJECT_DIR / "data" / "decoded_data" / "market_metadata.csv"

SOURCE_COLUMNS = ["logB", "logS"]
SERIES = {
    "B": "Borrow balance, raw B",
    "S": "Supply balance, raw S",
}

OUTPUT_FULL = SCRIPT_DIR / "variance_ratio_balances.csv"
OUTPUT_K24 = SCRIPT_DIR / "variance_ratio_balances_k24.csv"
OUTPUT_PNG = SCRIPT_DIR / "variance_ratio_balances_primary_markets.png"
OUTPUT_PDF = SCRIPT_DIR / "variance_ratio_balances_primary_markets.pdf"

K_MIN = 2
K_MAX = 48
CONFIDENCE = 0.95


@dataclass(frozen=True)
class VarianceRatioResult:
    market_id: str
    market: str
    primary_study_market: bool
    series: str
    series_label: str
    k: int
    n_levels: int
    n_hourly_increments: int
    var_1h: float
    var_kh: float
    variance_ratio: float
    robust_se: float
    z_robust: float
    p_value_robust: float
    ci95_lower: float
    ci95_upper: float


def normal_pvalue(z: float) -> float:
    normal = NormalDist()
    return 2.0 * (1.0 - normal.cdf(abs(z)))


def load_metadata() -> pd.DataFrame:
    metadata = pd.read_csv(METADATA_PATH)
    metadata["market_id"] = metadata["market_id"].str.lower()
    return metadata


def load_train_balances(market_id: str) -> pd.DataFrame:
    path = FEATURE_DIR / f"{market_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing train feature file: {path}")

    df = pd.read_csv(path, usecols=["datetime", *SOURCE_COLUMNS])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=False)
    df = df.sort_values("datetime").dropna(subset=SOURCE_COLUMNS).reset_index(drop=True)

    if len(df) < K_MAX + 2:
        raise ValueError(f"Not enough observations for {market_id}: {len(df)}")

    gaps = df["datetime"].diff().dropna()
    if not (gaps == pd.Timedelta(hours=1)).all():
        bad = gaps[gaps != pd.Timedelta(hours=1)].head()
        raise ValueError(
            f"Expected regular hourly grid for {market_id}; first irregular gaps: {bad}"
        )

    df["B"] = np.exp(df["logB"].astype(float))
    df["S"] = np.exp(df["logS"].astype(float))
    return df


def lo_mackinlay_variance_ratio(
    x: np.ndarray, k: int
) -> tuple[float, float, float, float, float, float]:
    """Return VR(k), robust SE, robust z, p-value, Var(1h), Var(kh)."""
    if k < 2:
        raise ValueError("k must be at least 2")
    if len(x) <= k + 1:
        raise ValueError("series too short for requested k")

    d1 = np.diff(x.astype(float))
    d1 = d1[np.isfinite(d1)]
    d1_dm = d1 - d1.mean()

    dk = x[k:] - x[:-k]
    dk = dk[np.isfinite(dk)]
    dk_dm = dk - dk.mean()

    var_1h = float(np.var(d1_dm, ddof=1))
    var_kh = float(np.var(dk_dm, ddof=1))
    if var_1h <= 0:
        raise ValueError("one-hour increment variance is zero")

    vr = var_kh / (k * var_1h)

    denom = float(np.sum(d1_dm**2) ** 2)
    if denom <= 0:
        raise ValueError("cannot compute robust variance with zero denominator")

    phi_star = 0.0
    for j in range(1, k):
        squared_product_sum = float(np.sum((d1_dm[j:] ** 2) * (d1_dm[:-j] ** 2)))
        # This delta(j) is O(1/n), so the robust null band shrinks with sample size.
        delta_j = squared_product_sum / denom
        weight = (2.0 * (k - j) / k) ** 2
        phi_star += weight * delta_j

    robust_se = float(np.sqrt(phi_star))
    z_robust = float((vr - 1.0) / robust_se) if robust_se > 0 else np.nan
    p_value = normal_pvalue(z_robust) if np.isfinite(z_robust) else np.nan

    return vr, robust_se, z_robust, p_value, var_1h, var_kh


def compute_results() -> pd.DataFrame:
    metadata = load_metadata()
    results: list[VarianceRatioResult] = []
    zcrit = NormalDist().inv_cdf(0.5 + CONFIDENCE / 2.0)

    sort_cols = ["primary_study_market", "loan_symbol", "collateral_symbol", "feature_rows"]
    for _, meta in metadata.sort_values(sort_cols, ascending=[False, True, True, False]).iterrows():
        market_id = str(meta["market_id"]).lower()
        market = str(meta["market_name"])
        primary = bool(meta["primary_study_market"])
        df = load_train_balances(market_id)

        for series, series_label in SERIES.items():
            x = df[series].astype(float).to_numpy()
            for k in range(K_MIN, K_MAX + 1):
                vr, se, z, p, var_1h, var_kh = lo_mackinlay_variance_ratio(x, k)
                results.append(
                    VarianceRatioResult(
                        market_id=market_id,
                        market=market,
                        primary_study_market=primary,
                        series=series,
                        series_label=series_label,
                        k=k,
                        n_levels=len(x),
                        n_hourly_increments=len(x) - 1,
                        var_1h=var_1h,
                        var_kh=var_kh,
                        variance_ratio=vr,
                        robust_se=se,
                        z_robust=z,
                        p_value_robust=p,
                        ci95_lower=1.0 - zcrit * se,
                        ci95_upper=1.0 + zcrit * se,
                    )
                )

    return pd.DataFrame([r.__dict__ for r in results])


def write_primary_market_plot(results: pd.DataFrame) -> None:
    primary = results[results["primary_study_market"]].copy()
    markets = list(primary["market_id"].drop_duplicates())
    if not markets:
        raise ValueError("No primary markets available for plotting")

    series_order = list(SERIES.keys())
    fig, axes = plt.subplots(
        len(series_order),
        len(markets),
        figsize=(5.0 * len(markets), 3.6 * len(series_order)),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )

    if len(markets) == 1:
        axes = np.asarray(axes).reshape(len(series_order), 1)

    for row_idx, series in enumerate(series_order):
        for col_idx, market_id in enumerate(markets):
            ax = axes[row_idx, col_idx]
            panel = primary[
                (primary["market_id"] == market_id) & (primary["series"] == series)
            ].sort_values("k")
            market_label = str(panel["market"].iloc[0])
            series_label = str(panel["series_label"].iloc[0])

            ax.plot(panel["k"], panel["variance_ratio"], color="#1f77b4", lw=2.0, label="VR(k)")
            ax.fill_between(
                panel["k"].to_numpy(),
                panel["ci95_lower"].to_numpy(),
                panel["ci95_upper"].to_numpy(),
                color="0.75",
                alpha=0.45,
                label="95% null band",
            )
            ax.axhline(1.0, color="black", lw=1.0, ls="--")
            if (panel["k"] == 24).any():
                vr24 = float(panel.loc[panel["k"] == 24, "variance_ratio"].iloc[0])
                ax.axvline(24, color="#d62728", lw=1.0, ls=":")
                ax.scatter([24], [vr24], color="#d62728", zorder=4, s=28)
                ax.text(
                    24.6,
                    vr24,
                    f"24h={vr24:.2f}",
                    color="#d62728",
                    fontsize=9,
                    va="center",
                )

            if row_idx == 0:
                ax.set_title(market_label)
            if col_idx == 0:
                ax.set_ylabel(f"VR on {series_label}")
            if row_idx == len(series_order) - 1:
                ax.set_xlabel("Horizon k (hours)")
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=2,
        frameon=False,
    )
    fig.savefig(OUTPUT_PNG, dpi=220, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results = compute_results()
    results.to_csv(OUTPUT_FULL, index=False)

    k24 = results[results["k"] == 24].sort_values(
        ["primary_study_market", "market", "series"], ascending=[False, True, True]
    )
    k24.to_csv(OUTPUT_K24, index=False)

    write_primary_market_plot(results)

    display_cols = [
        "market",
        "primary_study_market",
        "series",
        "k",
        "variance_ratio",
        "z_robust",
        "p_value_robust",
    ]
    print("Variance-ratio k=24 summary for primitive balances:")
    print(k24[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nWrote {len(results)} rows to {OUTPUT_FULL}")
    print(f"Wrote {len(k24)} rows to {OUTPUT_K24}")
    print(f"Wrote figure to {OUTPUT_PNG} and {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
