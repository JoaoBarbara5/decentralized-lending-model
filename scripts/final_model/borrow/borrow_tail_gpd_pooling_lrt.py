#!/usr/bin/env python3
"""Nested GPD likelihood-ratio tests for pooling borrow-tail shape.

Input:
    borrow_log_increments_train.csv

For each borrow channel B+ and B-:
  1. Estimate the market-specific 97% threshold from all absolute borrow
     event log-increments in that market.
  2. Keep channel-specific tail excesses |delta| - u_m above that threshold.
  3. Fit three nested GPD models:

        A: common xi, common beta
        B: common xi, per-market beta
        C: per-market xi, per-market beta

  4. Run LR(A vs B) to test common beta, and LR(B vs C) to test common xi
     conditional on per-market beta.

This is train-only and uses only event-level borrow log marks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, genpareto


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_PATH = SCRIPT_DIR / "borrow_log_increments_train.csv"
OUTPUT_TESTS = SCRIPT_DIR / "borrow_tail_gpd_pooling_lrt.csv"
OUTPUT_PARAMS = SCRIPT_DIR / "borrow_tail_gpd_pooling_params.csv"
OUTPUT_EXCEEDANCES = SCRIPT_DIR / "borrow_tail_gpd_exceedance_counts.csv"

TAIL_Q = 0.970
CHANNELS = ["B+", "B-"]
XI_BOUNDS = (-0.95, 5.0)
MIN_SCALE = 1e-12


@dataclass(frozen=True)
class FitResult:
    model: str
    channel: str
    success: bool
    loglik: float
    n_params: int
    xi_by_market: dict[str, float]
    beta_by_market: dict[str, float]
    message: str


def gpd_logpdf_sum(y: np.ndarray, xi: float, beta: float) -> float:
    """Sum log-density for GPD excesses with loc fixed at zero."""
    if beta <= 0.0 or not np.isfinite(beta) or not np.isfinite(xi):
        return -np.inf
    y = np.asarray(y, dtype=float)
    if len(y) == 0 or np.any(y < 0.0):
        return -np.inf

    if abs(xi) < 1e-8:
        return float(np.sum(-np.log(beta) - y / beta))

    support = 1.0 + xi * y / beta
    if np.any(support <= 0.0):
        return -np.inf
    return float(np.sum(-np.log(beta) - (1.0 / xi + 1.0) * np.log(support)))


def total_loglik(excesses: dict[str, np.ndarray], xi_by_market: dict[str, float], beta_by_market: dict[str, float]) -> float:
    ll = 0.0
    for market, y in excesses.items():
        part = gpd_logpdf_sum(y, xi_by_market[market], beta_by_market[market])
        if not np.isfinite(part):
            return -np.inf
        ll += part
    return float(ll)


def initial_per_market_fits(excesses: dict[str, np.ndarray]) -> tuple[dict[str, float], dict[str, float]]:
    xi = {}
    beta = {}
    for market, y in excesses.items():
        c, _, scale = genpareto.fit(y, floc=0.0)
        xi[market] = float(np.clip(c, *XI_BOUNDS))
        beta[market] = float(max(scale, MIN_SCALE))
    return xi, beta


def fit_model_a(channel: str, excesses: dict[str, np.ndarray], init_xi: dict[str, float], init_beta: dict[str, float]) -> FitResult:
    markets = list(excesses)
    xi0 = float(np.median(list(init_xi.values())))
    beta0 = float(np.median(list(init_beta.values())))

    starts = [
        np.array([xi0, np.log(beta0)]),
        np.array([0.0, np.log(beta0)]),
        np.array([0.25, np.log(beta0)]),
        np.array([0.5, np.log(beta0)]),
    ]

    def objective(theta: np.ndarray) -> float:
        xi = float(theta[0])
        beta = float(np.exp(theta[1]))
        xi_map = {m: xi for m in markets}
        beta_map = {m: beta for m in markets}
        ll = total_loglik(excesses, xi_map, beta_map)
        return -ll if np.isfinite(ll) else 1e100

    best = None
    for start in starts:
        res = minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=[XI_BOUNDS, (np.log(MIN_SCALE), None)],
        )
        if best is None or res.fun < best.fun:
            best = res

    assert best is not None
    xi = float(best.x[0])
    beta = float(np.exp(best.x[1]))
    xi_map = {m: xi for m in markets}
    beta_map = {m: beta for m in markets}
    return FitResult("A_common_xi_common_beta", channel, bool(best.success), -float(best.fun), 2, xi_map, beta_map, str(best.message))


def fit_model_b(channel: str, excesses: dict[str, np.ndarray], init_xi: dict[str, float], init_beta: dict[str, float]) -> FitResult:
    markets = list(excesses)
    xi0 = float(np.median(list(init_xi.values())))
    log_beta0 = np.array([np.log(init_beta[m]) for m in markets])

    starts = []
    for xi_start in [xi0, 0.0, 0.25, 0.5]:
        starts.append(np.concatenate([[xi_start], log_beta0]))

    def unpack(theta: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        xi = float(theta[0])
        xi_map = {m: xi for m in markets}
        beta_map = {m: float(np.exp(theta[i + 1])) for i, m in enumerate(markets)}
        return xi_map, beta_map

    def objective(theta: np.ndarray) -> float:
        xi_map, beta_map = unpack(theta)
        ll = total_loglik(excesses, xi_map, beta_map)
        return -ll if np.isfinite(ll) else 1e100

    bounds = [XI_BOUNDS] + [(np.log(MIN_SCALE), None)] * len(markets)
    best = None
    for start in starts:
        res = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res

    assert best is not None
    xi_map, beta_map = unpack(best.x)
    return FitResult("B_common_xi_market_beta", channel, bool(best.success), -float(best.fun), 1 + len(markets), xi_map, beta_map, str(best.message))


def fit_model_c(channel: str, excesses: dict[str, np.ndarray], init_xi: dict[str, float], init_beta: dict[str, float]) -> FitResult:
    markets = list(excesses)
    start = []
    for market in markets:
        start.extend([init_xi[market], np.log(init_beta[market])])
    start = np.asarray(start)

    def unpack(theta: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        xi_map = {}
        beta_map = {}
        for i, market in enumerate(markets):
            xi_map[market] = float(theta[2 * i])
            beta_map[market] = float(np.exp(theta[2 * i + 1]))
        return xi_map, beta_map

    def objective(theta: np.ndarray) -> float:
        xi_map, beta_map = unpack(theta)
        ll = total_loglik(excesses, xi_map, beta_map)
        return -ll if np.isfinite(ll) else 1e100

    bounds = []
    for _ in markets:
        bounds.extend([XI_BOUNDS, (np.log(MIN_SCALE), None)])
    res = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
    xi_map, beta_map = unpack(res.x)
    return FitResult("C_market_xi_market_beta", channel, bool(res.success), -float(res.fun), 2 * len(markets), xi_map, beta_map, str(res.message))


def build_excesses(df: pd.DataFrame, channel: str) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    thresholds = (
        df.assign(abs_log_increment=df["log_increment"].abs())
        .groupby("market")["abs_log_increment"]
        .quantile(TAIL_Q)
        .to_dict()
    )

    excesses: dict[str, np.ndarray] = {}
    rows = []
    for market, market_df in df.groupby("market", sort=True):
        u = float(thresholds[market])
        channel_df = market_df[market_df["channel"] == channel].copy()
        magnitudes = channel_df["log_increment"].abs().to_numpy()
        y = magnitudes[magnitudes > u] - u
        y = y[np.isfinite(y)]
        if len(y) < 10:
            raise ValueError(f"Too few exceedances for {market} {channel}: {len(y)}")
        excesses[market] = y
        rows.append(
            {
                "channel": channel,
                "market": market,
                "threshold_q": TAIL_Q,
                "threshold_abs_log_increment": u,
                "n_channel_events": len(channel_df),
                "n_exceedances": len(y),
                "mean_excess": float(np.mean(y)),
                "max_excess": float(np.max(y)),
            }
        )
    return excesses, pd.DataFrame(rows)


def fit_sequence(channel: str, excesses: dict[str, np.ndarray]) -> tuple[list[FitResult], pd.DataFrame]:
    init_xi, init_beta = initial_per_market_fits(excesses)
    fit_a = fit_model_a(channel, excesses, init_xi, init_beta)
    fit_b = fit_model_b(channel, excesses, init_xi, init_beta)
    fit_c = fit_model_c(channel, excesses, init_xi, init_beta)

    m = len(excesses)
    lr_ab = 2.0 * (fit_b.loglik - fit_a.loglik)
    lr_bc = 2.0 * (fit_c.loglik - fit_b.loglik)
    df_lr = m - 1
    tests = pd.DataFrame(
        [
            {
                "channel": channel,
                "comparison": "A_vs_B_common_beta",
                "null_model": fit_a.model,
                "alternative_model": fit_b.model,
                "lr_stat": lr_ab,
                "df": df_lr,
                "p_value": float(chi2.sf(lr_ab, df_lr)),
                "interpretation": "reject => beta must be per-market",
            },
            {
                "channel": channel,
                "comparison": "B_vs_C_common_xi_given_market_beta",
                "null_model": fit_b.model,
                "alternative_model": fit_c.model,
                "lr_stat": lr_bc,
                "df": df_lr,
                "p_value": float(chi2.sf(lr_bc, df_lr)),
                "interpretation": "fail to reject => xi can be pooled",
            },
        ]
    )
    return [fit_a, fit_b, fit_c], tests


def fit_results_to_params(fits: list[FitResult]) -> pd.DataFrame:
    rows = []
    for fit in fits:
        for market in fit.xi_by_market:
            rows.append(
                {
                    "channel": fit.channel,
                    "model": fit.model,
                    "market": market,
                    "success": fit.success,
                    "loglik": fit.loglik,
                    "n_params": fit.n_params,
                    "xi": fit.xi_by_market[market],
                    "beta": fit.beta_by_market[market],
                    "message": fit.message,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)
    all_tests = []
    all_params = []
    all_counts = []

    for channel in CHANNELS:
        excesses, counts = build_excesses(df, channel)
        fits, tests = fit_sequence(channel, excesses)
        all_counts.append(counts)
        all_tests.append(tests)
        all_params.append(fit_results_to_params(fits))

    tests = pd.concat(all_tests, ignore_index=True)
    params = pd.concat(all_params, ignore_index=True)
    counts = pd.concat(all_counts, ignore_index=True)

    tests.to_csv(OUTPUT_TESTS, index=False)
    params.to_csv(OUTPUT_PARAMS, index=False)
    counts.to_csv(OUTPUT_EXCEEDANCES, index=False)

    print("Borrow-tail GPD nested likelihood-ratio tests:")
    print(tests.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print("\nFitted parameter summary:")
    print(params[["channel", "model", "market", "loglik", "xi", "beta", "success"]].to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print(f"\nWrote {OUTPUT_TESTS}")
    print(f"Wrote {OUTPUT_PARAMS}")
    print(f"Wrote {OUTPUT_EXCEEDANCES}")


if __name__ == "__main__":
    main()
