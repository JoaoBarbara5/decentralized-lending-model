"""Poisson pooling tests for borrow-tail count base rates.

This script evaluates the final C3 tail-count specification:

    N_tail[m,c,t] ~ Poisson(lambda_c * c_tail[m,c,t])

where lambda_c is a pooled channel-level base rate and c_tail is the
market-specific 4-week realized/predicted re-anchor used in run_grid.py.

For each channel c in {B+, B-}, it runs two nested LR tests:

1. Static exposure test:
   H0: common Poisson rate across markets
   H1: market-specific Poisson rates

2. Re-anchored exposure test:
   same hypotheses, but exposure is sum_t c_tail[m,c,t] instead of raw hours.

Tail events are the deployed q=0.97 tail events already present in the train
feature panels as tail_cnt_Bp and tail_cnt_Bm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
INPUT = HERE / "borrow_log_increments_train.csv"
OUT_DIR = HERE / "borrow_tail_count_pooling_lrt_out"
OUT_DIR.mkdir(exist_ok=True)

Q = 0.97
MARKETS = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
CHANNELS = ["B+", "B-"]
SECONDS_PER_HOUR = 3600
CT_TAIL = 672
CT_MIN_PERIODS = 48
WINDOW_GRID = {"1w": 168, "2w": 336, "4w": 672, "8w": 1344}
REPO_ROOT = HERE.parents[2]
TRAIN_FEATURE_DIR = REPO_ROOT / "data" / "borrow_features" / "train"
MARKET_IDS = {
    "CBBTC/USDC": "0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64",
    "WBTC/USDT": "0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99",
    "WBTC/USDC": "0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49",
}


def poisson_loglik(k: np.ndarray, exposure: np.ndarray, rate: np.ndarray) -> float:
    """Poisson log-likelihood excluding -log(k!), irrelevant for LR."""
    mu = exposure * rate
    if np.any(mu <= 0):
        return -np.inf
    return float(np.sum(k * np.log(mu) - mu))


def market_exposures_hours(df: pd.DataFrame) -> dict[str, int]:
    """Read exact train exposure hours from the train feature panels."""
    out = {}
    for market in MARKETS:
        path = TRAIN_FEATURE_DIR / f"{MARKET_IDS[market]}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        out[market] = int(len(pd.read_csv(path)))
    return out


def train_panel(market: str) -> pd.DataFrame:
    path = TRAIN_FEATURE_DIR / f"{MARKET_IDS[market]}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def event_tail_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """Threshold/event-share metadata from event log increments, for reporting."""
    rows = []
    for channel in CHANNELS:
        for market in MARKETS:
            x = df.loc[
                (df["channel"] == channel) & (df["market"] == market),
                "log_increment",
            ].abs().to_numpy()
            u = float(np.quantile(x, Q))
            rows.append(
                {
                    "channel": channel,
                    "market": market,
                    "n_events": len(x),
                    "threshold_q": Q,
                    "u_log": u,
                    "u_pct": float(np.expm1(u) * 100.0),
                    "tail_share_events": float(np.mean(x > u)),
                }
            )
    return pd.DataFrame(rows)


def build_tail_counts(df: pd.DataFrame, exposures: dict[str, int]) -> pd.DataFrame:
    meta = event_tail_thresholds(df)
    rows = []
    for channel, col in [("B+", "tail_cnt_Bp"), ("B-", "tail_cnt_Bm")]:
        for market in MARKETS:
            panel = train_panel(market)
            n_tail = int(panel[col].sum())
            exposure_h = int(exposures[market])
            m = meta[(meta["channel"] == channel) & (meta["market"] == market)].iloc[0].to_dict()
            rows.append(
                {
                    **m,
                    "n_tail": n_tail,
                    "exposure_hours": exposure_h,
                    "rate_per_hour": n_tail / exposure_h,
                    "rate_per_24h": 24.0 * n_tail / exposure_h,
                }
            )
    return pd.DataFrame(rows)


def add_reanchored_exposure(counts: pd.DataFrame, window: int = CT_TAIL, label: str = "4w") -> pd.DataFrame:
    """Add exposure sum_t c_t for a trailing re-anchor window.

    Mirrors run_grid.ct_series for the C3 constant-tail case:
      lam_t = pooled_rate_c
      c_t = rolling_sum(count, window, min_periods=48).shift(1)
            / rolling_sum(lam, window, min_periods=48).shift(1)
      c_t is fillna(1) and clipped to [0.1, 10].
    """
    out = counts.copy()
    out["corrected_exposure"] = np.nan
    out["mean_c_4w"] = np.nan

    for channel, col in [("B+", "tail_cnt_Bp"), ("B-", "tail_cnt_Bm")]:
        d = out[out["channel"] == channel]
        pooled_rate = d["n_tail"].sum() / d["exposure_hours"].sum()
        for market in MARKETS:
            panel = train_panel(market)
            cnt = panel[col].astype(float)
            lam = pd.Series(np.full(len(cnt), pooled_rate))
            so = cnt.rolling(window, min_periods=CT_MIN_PERIODS).sum().shift(1)
            sp = lam.rolling(window, min_periods=CT_MIN_PERIODS).sum().shift(1)
            c = (so / (sp + 1e-9)).fillna(1.0).clip(0.1, 10.0)
            idx = (out["channel"] == channel) & (out["market"] == market)
            out.loc[idx, "corrected_exposure"] = float(c.sum())
            out.loc[idx, "mean_c_4w"] = float(c.mean())

    out["corrected_rate_per_unit_exposure"] = out["n_tail"] / out["corrected_exposure"]
    out["corrected_rate_per_24h_at_c1"] = 24.0 * out["corrected_rate_per_unit_exposure"]
    return out


def lr_test(counts: pd.DataFrame, exposure_col: str, label: str) -> pd.DataFrame:
    rows = []
    for channel in CHANNELS:
        d = counts[counts["channel"] == channel].copy()
        k = d["n_tail"].to_numpy(float)
        exposure = d[exposure_col].to_numpy(float)

        pooled_rate = k.sum() / exposure.sum()
        ll_h0 = poisson_loglik(k, exposure, np.full_like(k, pooled_rate))

        market_rates = k / exposure
        ll_h1 = poisson_loglik(k, exposure, market_rates)

        lr = 2.0 * (ll_h1 - ll_h0)
        df = len(k) - 1
        p = float(chi2.sf(lr, df))
        rows.append(
            {
                "test": label,
                "channel": channel,
                "exposure_col": exposure_col,
                "H0": "common Poisson rate across markets",
                "H1": "market-specific Poisson rates",
                "pooled_rate_per_exposure": pooled_rate,
                "pooled_rate_per_24h_at_exposure1": pooled_rate * 24.0,
                "ll_H0": ll_h0,
                "ll_H1": ll_h1,
                "LR_stat": lr,
                "df": df,
                "p_value": p,
                "decision_5pct": "reject H0" if p < 0.05 else "fail to reject H0",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(INPUT)
    exposures = market_exposures_hours(df)
    base_counts = build_tail_counts(df, exposures)

    counts_4w = add_reanchored_exposure(base_counts, window=WINDOW_GRID["4w"], label="4w")

    test_frames = [lr_test(counts_4w, "exposure_hours", "static_hours")]
    sweep_rows = []
    for label, window in WINDOW_GRID.items():
        c = add_reanchored_exposure(base_counts, window=window, label=label)
        t = lr_test(c, "corrected_exposure", f"{label}_reanchored")
        t["window_label"] = label
        t["window_hours"] = window
        test_frames.append(t)
        sweep_rows.append(c.assign(window_label=label, window_hours=window))

    tests = pd.concat(test_frames, ignore_index=True)
    sweep_counts = pd.concat(sweep_rows, ignore_index=True)

    counts_4w.to_csv(OUT_DIR / "borrow_tail_count_rates_by_market.csv", index=False)
    tests.to_csv(OUT_DIR / "borrow_tail_count_pooling_lrt.csv", index=False)
    sweep_counts.to_csv(OUT_DIR / "borrow_tail_count_reanchor_window_sweep_by_market.csv", index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print("Per-market tail count rates and 4-week corrected exposures")
    cols = [
        "channel", "market", "n_tail", "exposure_hours", "rate_per_hour",
        "rate_per_24h", "mean_c_4w", "corrected_exposure",
        "corrected_rate_per_unit_exposure", "corrected_rate_per_24h_at_c1",
    ]
    print(counts_4w[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nPoisson pooling likelihood-ratio tests")
    print(tests.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nWindow-sweep p-values")
    print(tests[["test", "channel", "LR_stat", "df", "p_value", "decision_5pct"]].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"\nWrote artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
