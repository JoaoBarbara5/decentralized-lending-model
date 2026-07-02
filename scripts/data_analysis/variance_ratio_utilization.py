#!/usr/bin/env python3
"""Variance-ratio diagnostics for hourly utilization.

This script tests whether the hourly utilization process contains serial
dependence that is lost when aggregating to daily horizons.  It uses the
Lo--MacKinlay variance ratio on raw utilization U:

    VR(k) = Var(U_t - U_{t-k}) / (k * Var(U_t - U_{t-1}))

using overlapping k-hour increments and heteroskedasticity-robust
Lo--MacKinlay standard errors.  The intended thesis use is the k=24
daily-vs-hourly comparison, while the full k=2..48 curve shows how the
effect changes with horizon.

Outputs are written next to this script once copied into
scripts/data_analysis/:
  - variance_ratio_utilization.csv
  - variance_ratio_utilization_k24.csv
  - variance_ratio_utilization_primary_markets.png
  - variance_ratio_utilization_primary_markets.pdf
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

OUTPUT_FULL = SCRIPT_DIR / "variance_ratio_utilization.csv"
OUTPUT_K24 = SCRIPT_DIR / "variance_ratio_utilization_k24.csv"
OUTPUT_PNG = SCRIPT_DIR / "variance_ratio_utilization_primary_markets.png"
OUTPUT_PDF = SCRIPT_DIR / "variance_ratio_utilization_primary_markets.pdf"

K_MIN = 2
K_MAX = 48
CONFIDENCE = 0.95


@dataclass(frozen=True)
class VarianceRatioResult:
    market_id: str
    market: str
    primary_study_market: bool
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


def _normal_pvalue(z: float) -> float:
    normal = NormalDist()
    return 2.0 * (1.0 - normal.cdf(abs(z)))


def _load_metadata() -> pd.DataFrame:
    metadata = pd.read_csv(METADATA_PATH)
    metadata["market_id"] = metadata["market_id"].str.lower()
    return metadata


def _load_train_utilization(market_id: str) -> pd.DataFrame:
    path = FEATURE_DIR / f"{market_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing train feature file: {path}")

    df = pd.read_csv(path, usecols=["datetime", "U"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=False)
    df = df.sort_values("datetime").dropna(subset=["U"]).reset_index(drop=True)

    if len(df) < K_MAX + 2:
        raise ValueError(f"Not enough observations for {market_id}: {len(df)}")

    gaps = df["datetime"].diff().dropna()
    if not (gaps == pd.Timedelta(hours=1)).all():
        bad = gaps[gaps != pd.Timedelta(hours=1)].head()
        raise ValueError(
            f"Expected regular hourly grid for {market_id}; first irregular gaps: {bad}"
        )

    return df


def lo_mackinlay_variance_ratio(x: np.ndarray, k: int) -> tuple[float, float, float, float, float, float]:
    """Return VR(k), robust SE, robust z, p-value, Var(1h), Var(kh).

    The variance ratio follows the thesis definition requested by the user:
    pooled demeaned hourly increments and pooled demeaned overlapping k-hour
    increments.

    The robust standard error uses the heteroskedasticity-robust
    Lo--MacKinlay variance estimator:

        phi*(k) = sum_j [2(k-j)/k]^2 delta(j)

    where delta(j) is computed from products of squared demeaned one-period
    increments.  The delta(j) term is O(1/n); this is what makes the null
    band shrink with sample size.
    """
    if k < 2:
        raise ValueError("k must be at least 2")
    if len(x) <= k + 1:
        raise ValueError("series too short for requested k")

    d1 = np.diff(x.astype(float))
    d1 = d1[np.isfinite(d1)]
    d1_dm = d1 - d1.mean()
    n = len(d1_dm)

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
        delta_j = squared_product_sum / denom
        weight = (2.0 * (k - j) / k) ** 2
        phi_star += weight * delta_j

    robust_se = float(np.sqrt(phi_star))
    z_robust = float((vr - 1.0) / robust_se) if robust_se > 0 else np.nan
    p_value = _normal_pvalue(z_robust) if np.isfinite(z_robust) else np.nan

    return vr, robust_se, z_robust, p_value, var_1h, var_kh


def compute_results() -> pd.DataFrame:
    metadata = _load_metadata()
    results: list[VarianceRatioResult] = []
    zcrit = NormalDist().inv_cdf(0.5 + CONFIDENCE / 2.0)

    sort_cols = ["primary_study_market", "loan_symbol", "collateral_symbol", "feature_rows"]
    for _, meta in metadata.sort_values(sort_cols, ascending=[False, True, True, False]).iterrows():
        market_id = str(meta["market_id"]).lower()
        market = str(meta["market_name"])
        primary = bool(meta["primary_study_market"])
        df = _load_train_utilization(market_id)
        x = df["U"].astype(float).to_numpy()

        for k in range(K_MIN, K_MAX + 1):
            vr, se, z, p, var_1h, var_kh = lo_mackinlay_variance_ratio(x, k)
            results.append(
                VarianceRatioResult(
                    market_id=market_id,
                    market=market,
                    primary_study_market=primary,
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
        panel = primary[primary["market_id"] == market_id].sort_values("k")
        label = str(panel["market"].iloc[0])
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
            ax.scatter([24], [vr24], color="#d62728", zorder=4, s=30)
            ax.text(
                24.6,
                vr24,
                f"24h={vr24:.2f}",
                color="#d62728",
                fontsize=9,
                va="center",
            )

        ax.set_title(label)
        ax.set_xlabel("Horizon k (hours)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Variance ratio on raw U")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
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
        ["primary_study_market", "market"], ascending=[False, True]
    )
    k24.to_csv(OUTPUT_K24, index=False)

    write_primary_market_plot(results)

    display_cols = [
        "market",
        "primary_study_market",
        "k",
        "variance_ratio",
        "z_robust",
        "p_value_robust",
    ]
    print("Variance-ratio k=24 summary:")
    print(k24[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nWrote {len(results)} rows to {OUTPUT_FULL}")
    print(f"Wrote {len(k24)} rows to {OUTPUT_K24}")
    print(f"Wrote figure to {OUTPUT_PNG} and {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
