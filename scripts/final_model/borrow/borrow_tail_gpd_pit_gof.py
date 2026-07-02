"""Goodness-of-fit test for deployed borrow-tail GPD marks.

This validates the tail mark model in isolation:
  - train exceedances only
  - deployed q=0.97 thresholds per market/channel
  - deployed pooled xi per channel and market-specific beta
  - PIT transform under fitted GPD
  - pooled Anderson-Darling test for Uniform(0,1) with Monte Carlo p-value
  - GPD QQ panel for visual inspection
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps


HERE = Path(__file__).resolve().parent
INPUT = HERE / "borrow_log_increments_train.csv"
OUT_DIR = HERE / "borrow_tail_gpd_gof_out"
OUT_DIR.mkdir(exist_ok=True)

Q = 0.97
N_MC = 200_000
SEED = 20260625

PARAMS = {
    "B+": {
        "xi": 0.330319,
        "beta": {
            "CBBTC/USDC": 0.0755393,
            "WBTC/USDT": 0.0279810,
            "WBTC/USDC": 0.0209879,
        },
    },
    "B-": {
        "xi": 0.173022,
        "beta": {
            "CBBTC/USDC": 0.0782588,
            "WBTC/USDT": 0.0300684,
            "WBTC/USDC": 0.0302444,
        },
    },
}

MARKETS = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
CHANNELS = ["B+", "B-"]


def ad_uniform_stat(p: np.ndarray) -> float:
    p = np.sort(np.asarray(p, dtype=float))
    n = len(p)
    eps = np.finfo(float).eps
    p = np.clip(p, eps, 1.0 - eps)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(p) + np.log(1.0 - p[::-1]))))


def mc_ad_pvalue(a2_obs: float, n: int, n_mc: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    sims = rng.uniform(size=(n_mc, n))
    sims.sort(axis=1)
    eps = np.finfo(float).eps
    sims = np.clip(sims, eps, 1.0 - eps)
    i = np.arange(1, n + 1)
    a2 = -n - np.mean((2 * i - 1) * (np.log(sims) + np.log(1.0 - sims[:, ::-1])), axis=1)
    p = float((np.sum(a2 >= a2_obs) + 1) / (n_mc + 1))
    return p, float(np.quantile(a2, 0.95)), float(np.quantile(a2, 0.99))


def main() -> None:
    df = pd.read_csv(INPUT)

    rows = []
    pit_parts = []
    qq_data = {}

    for channel in CHANNELS:
        qq_data[channel] = {}
        for market in MARKETS:
            x = df.loc[
                (df["channel"] == channel) & (df["market"] == market),
                "log_increment",
            ].abs().to_numpy()
            u = float(np.quantile(x, Q))
            excess = x[x > u] - u
            xi = PARAMS[channel]["xi"]
            beta = PARAMS[channel]["beta"][market]
            pit = sps.genpareto.cdf(excess, xi, loc=0.0, scale=beta)
            pit = np.clip(pit, np.finfo(float).eps, 1 - np.finfo(float).eps)
            pit_parts.append(pit)
            qq_data[channel][market] = (excess, xi, beta)

            rows.append(
                {
                    "channel": channel,
                    "market": market,
                    "n_events": len(x),
                    "threshold_q": Q,
                    "u_log": u,
                    "u_pct": (np.expm1(u) * 100.0),
                    "n_exceed": len(excess),
                    "tail_share": len(excess) / len(x),
                    "xi": xi,
                    "beta": beta,
                    "pit_mean": float(np.mean(pit)),
                    "pit_std": float(np.std(pit, ddof=1)),
                }
            )

    summary = pd.DataFrame(rows)
    all_pit = np.concatenate(pit_parts)
    a2_obs = ad_uniform_stat(all_pit)
    p_mc, cv95, cv99 = mc_ad_pvalue(a2_obs, len(all_pit), N_MC, SEED)

    ad_summary = pd.DataFrame(
        [
            {
                "n_pooled_exceedances": len(all_pit),
                "ad_stat": a2_obs,
                "mc_p_value": p_mc,
                "mc_reps": N_MC,
                "mc_cv_95": cv95,
                "mc_cv_99": cv99,
                "pit_mean": float(np.mean(all_pit)),
                "pit_std": float(np.std(all_pit, ddof=1)),
            }
        ]
    )

    summary.to_csv(OUT_DIR / "borrow_tail_gpd_pit_by_group.csv", index=False)
    ad_summary.to_csv(OUT_DIR / "borrow_tail_gpd_ad_summary.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=False, sharey=False)
    for r, channel in enumerate(CHANNELS):
        for c, market in enumerate(MARKETS):
            ax = axes[r, c]
            excess, xi, beta = qq_data[channel][market]
            y = np.sort(excess)
            pp = (np.arange(1, len(y) + 1) - 0.5) / len(y)
            q_theory = sps.genpareto.ppf(pp, xi, loc=0.0, scale=beta)
            ax.scatter(q_theory, y, s=14, alpha=0.75)
            lim = max(float(np.nanmax(q_theory)), float(np.nanmax(y))) * 1.05
            ax.plot([0, lim], [0, lim], color="black", linewidth=1)
            ax.set_title(f"{market} {channel} (n={len(y)})")
            ax.set_xlabel("Fitted GPD quantile")
            ax.set_ylabel("Observed excess")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "borrow_tail_gpd_qq_panel.png", dpi=200)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    p_sorted = np.sort(all_pit)
    pp = (np.arange(1, len(p_sorted) + 1) - 0.5) / len(p_sorted)
    ax.scatter(pp, p_sorted, s=12, alpha=0.75)
    ax.plot([0, 1], [0, 1], color="black", linewidth=1)
    ax.set_xlabel("Uniform theoretical quantile")
    ax.set_ylabel("PIT quantile")
    ax.set_title(f"Pooled PIT QQ, AD p={p_mc:.3f}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "borrow_tail_pooled_pit_qq.png", dpi=200)

    # Empirical tail CDF points against the deployed GPD CDF curve.
    # This is the direct visual check that each market/channel's tail marks follow
    # the fitted GPD used in the simulator.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=False, sharey=True)
    for r, channel in enumerate(CHANNELS):
        for c, market in enumerate(MARKETS):
            ax = axes[r, c]
            excess, xi, beta = qq_data[channel][market]
            y = np.sort(excess)
            ecdf = (np.arange(1, len(y) + 1) - 0.5) / len(y)
            x_max = float(y.max() * 1.05) if len(y) else 1.0
            x_grid = np.linspace(0.0, x_max, 400)
            fitted_cdf = sps.genpareto.cdf(x_grid, xi, loc=0.0, scale=beta)
            ax.scatter(y, ecdf, s=16, alpha=0.75, label="Observed tail points")
            ax.plot(x_grid, fitted_cdf, color="black", linewidth=1.5, label="Fitted GPD CDF")
            ax.set_title(f"{market} {channel} (n={len(y)})")
            ax.set_xlabel("Excess over threshold")
            ax.set_ylabel("CDF")
            ax.set_ylim(-0.02, 1.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT_DIR / "borrow_tail_gpd_cdf_panel.png", dpi=200)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    print("Per-group tail/PIT summary")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nPooled Anderson-Darling uniformity test")
    print(ad_summary.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"\nWrote artifacts to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
