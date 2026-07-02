#!/usr/bin/env python3
"""Body-only residual diagnostics for a Gaussian drift+diffusion log-flow benchmark.

Purpose
-------
Refit the Gaussian drift+diffusion benchmark after removing EVT tail
movements from hourly log-balance flows in the three primary Morpho Blue
markets.  This is pure residual analysis:

  - compute body/tail thresholds on train only;
  - remove tail observations from both train and validation;
  - fit drift and volatility only on body train;
  - evaluate standardized residuals only on body validation;
  - never read the test split;
  - no path generation and no forecasting simulation.

Target signals
--------------
For each market:

  y_B,t = logB_t - logB_{t-1}
  y_S,t = logS_t - logS_{t-1}

Model
-----
1. Drift: OLS y on a curated non-event feature set.
2. Conditional volatility: Gaussian NLL on the drift residuals with
   log sigma_t^2 = g(features), using:
      - linear g;
      - small NumPy MLP g with hidden layers [32, 16].

Outputs are written to ./out/body_diffusion relative to this script.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, probplot, rankdata
from statsmodels.stats.diagnostic import acorr_ljungbox


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "data"
FEATURE_DIR = DATA_DIR / "combined_features"
METADATA_PATH = DATA_DIR / "decoded_data" / "market_metadata.csv"
OUT_DIR = SCRIPT_DIR / "out" / "body_diffusion"

TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validate"
VALIDATION_WARMUP_HOURS = 24

BODY_QUANTILES = {
    "logB": 0.970,
    "logS": 0.975,
}

SIGNALS = {
    "logB": "ΔlogB",
    "logS": "ΔlogS",
}

BASE_FEATURES = [
    # State / controller
    "U",
    "ln_rt",
    "dist_kink",
    "avail_liq",
    "borrow_apr",
    "supply_apy",
    # Collateral
    "coll_ret_24h",
    "btc_vol_24h_log",
    "abs_ret_24h",
    "dd_7d",
    # Cost / oracle
    "gas_avg_log",
    "oracle_div",
    # Cross-market
    "xmkt_U_dev",
    "xmkt_apr_dev",
    "xmkt_supply_apy_dev",
    # Temporal
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

AAVE_INCENTIVE_FEATURES = [
    "aave_apy",
    "spread",
    "d_spread_24h",
    "incentive_apr",
]

EXCLUDE_PREFIXES = (
    "selfx_",
    "cnt_",
    "body_cnt_",
    "tail_cnt_",
    "own_act_",
)

EXCLUDE_EXACT = {
    "dlogS_7d",
    "dlogS_30d",
}

VOL_MODELS = ("linear", "nn")
N_EPOCHS = 500
LEARNING_RATE = 1e-3
EPS = 1e-12


@dataclass
class PreparedSplit:
    x: np.ndarray
    y: np.ndarray
    feature_names: list[str]


@dataclass
class DriftFit:
    beta: np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray
    feature_names: list[str]


@dataclass
class VolFit:
    model_name: str
    predict_logvar: Callable[[np.ndarray], np.ndarray]


def load_primary_markets() -> pd.DataFrame:
    metadata = pd.read_csv(METADATA_PATH)
    metadata["market_id"] = metadata["market_id"].str.lower()
    primary = metadata[metadata["primary_study_market"]].copy()
    primary = primary.sort_values(["loan_symbol", "collateral_symbol", "feature_rows"], ascending=[True, True, False])
    return primary


def load_feature_file(split: str, market_id: str) -> pd.DataFrame:
    if split == "test":
        raise RuntimeError("This script must not read the test split.")
    path = FEATURE_DIR / split / f"{market_id}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=False)
    return df.sort_values("datetime").reset_index(drop=True)


def selected_features(columns: list[str]) -> list[str]:
    requested = BASE_FEATURES + AAVE_INCENTIVE_FEATURES
    selected = []
    for col in requested:
        if col not in columns:
            continue
        if col in EXCLUDE_EXACT or col.startswith(EXCLUDE_PREFIXES):
            continue
        selected.append(col)
    return selected


def enforce_numeric_features(df_train: pd.DataFrame, feature_names: list[str]) -> list[str]:
    """Drop selected features that are absent or non-numeric in this market.

    Some Aave/incentive descriptors are categorical in the raw feature table
    (e.g. a loan-asset label).  This benchmark intentionally stays simple:
    no one-hot encoding, no feature engineering, no tuning.
    """
    numeric = []
    for col in feature_names:
        if col not in df_train.columns:
            continue
        converted = pd.to_numeric(df_train[col], errors="coerce")
        if converted.notna().mean() > 0.95:
            numeric.append(col)
    return numeric


def train_body_threshold(df_train: pd.DataFrame, signal: str) -> float:
    """Train-only absolute increment threshold for the body/tail split."""
    q = BODY_QUANTILES[signal]
    increments = df_train[signal].astype(float).diff().abs().dropna().to_numpy()
    increments = increments[np.isfinite(increments)]
    if len(increments) < 100:
        raise ValueError(f"Too few increments to estimate body threshold for {signal}")
    return float(np.quantile(increments, q))


def prepare_split(
    df: pd.DataFrame,
    signal: str,
    feature_names: list[str],
    body_threshold: float,
    validation: bool = False,
) -> PreparedSplit:
    work = df[["datetime", signal, *feature_names]].copy()
    work["y"] = work[signal].astype(float).diff()
    # Condition on the PRE-increment state: y_t = X_t - X_{t-1} is paired with the
    # feature vector observed at t-1 (lag the features by one hour). Pairing y_t with
    # features at t would use end-of-interval state to "predict" the move that produced
    # it (look-ahead). Lagging matches Bertucci's regression of the increment on the
    # prior state.
    work[feature_names] = work[feature_names].shift(1)
    work["abs_y"] = work["y"].abs()
    work = work.dropna(subset=["y", "abs_y", *feature_names]).reset_index(drop=True)

    if validation:
        work = work.iloc[VALIDATION_WARMUP_HOURS:].reset_index(drop=True)

    work = work[work["abs_y"] <= body_threshold].reset_index(drop=True)

    x = work[feature_names].astype(float).to_numpy()
    y = work["y"].astype(float).to_numpy()

    finite = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x = x[finite]
    y = y[finite]

    if len(y) < 100:
        raise ValueError(f"Too few usable rows for {signal}: {len(y)}")

    return PreparedSplit(x=x, y=y, feature_names=feature_names)


def standardize_train_validation(
    x_train: np.ndarray, x_val: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0, ddof=0)
    std = np.where(std < EPS, 1.0, std)
    return (x_train - mean) / std, (x_val - mean) / std, mean, std


def add_intercept(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x])


def fit_drift(train: PreparedSplit, val: PreparedSplit) -> tuple[DriftFit, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """OLS drift fit y = X beta + residual."""
    x_train_std, x_val_std, mean, std = standardize_train_validation(train.x, val.x)
    x_train_ols = add_intercept(x_train_std)
    beta, *_ = np.linalg.lstsq(x_train_ols, train.y, rcond=None)

    mu_train = add_intercept(x_train_std) @ beta
    mu_val = add_intercept(x_val_std) @ beta
    r_train = train.y - mu_train
    r_val = val.y - mu_val

    fit = DriftFit(beta=beta, x_mean=mean, x_std=std, feature_names=train.feature_names)
    return fit, x_train_std, x_val_std, r_train, r_val


def gaussian_nll_from_logvar(residual: np.ndarray, logvar: np.ndarray) -> float:
    logvar = np.clip(logvar, -30.0, 30.0)
    return float(np.mean(0.5 * (logvar + residual**2 * np.exp(-logvar))))


def fit_linear_vol(x_train: np.ndarray, residual_train: np.ndarray, seed: int) -> VolFit:
    """Fit log sigma^2 = linear(features) by Gaussian NLL with Adam."""
    rng = np.random.default_rng(seed)
    x = add_intercept(x_train)
    r2 = residual_train**2
    w = np.zeros(x.shape[1])
    w[0] = np.log(np.var(residual_train, ddof=1) + EPS)
    w[1:] = rng.normal(0.0, 1e-4, size=x.shape[1] - 1)

    m = np.zeros_like(w)
    v = np.zeros_like(w)
    beta1, beta2 = 0.9, 0.999

    for epoch in range(1, N_EPOCHS + 1):
        logvar = np.clip(x @ w, -30.0, 30.0)
        invvar = np.exp(-logvar)
        grad_logvar = 0.5 * (1.0 - r2 * invvar) / len(r2)
        grad = x.T @ grad_logvar

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad**2)
        m_hat = m / (1.0 - beta1**epoch)
        v_hat = v / (1.0 - beta2**epoch)
        w -= LEARNING_RATE * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict_logvar(x_new: np.ndarray) -> np.ndarray:
        return np.clip(add_intercept(x_new) @ w, -30.0, 30.0)

    return VolFit(model_name="linear", predict_logvar=predict_logvar)


def fit_nn_vol(x_train: np.ndarray, residual_train: np.ndarray, seed: int) -> VolFit:
    """Fit log sigma^2 = MLP(features) by Gaussian NLL with full-batch Adam."""
    rng = np.random.default_rng(seed)
    n, d = x_train.shape
    h1, h2 = 32, 16
    r2 = residual_train**2
    base_logvar = np.log(np.var(residual_train, ddof=1) + EPS)

    w1 = rng.normal(0.0, np.sqrt(2.0 / max(d, 1)), size=(d, h1))
    b1 = np.zeros(h1)
    w2 = rng.normal(0.0, np.sqrt(2.0 / h1), size=(h1, h2))
    b2 = np.zeros(h2)
    w3 = rng.normal(0.0, 1e-3, size=(h2, 1))
    b3 = np.array([base_logvar])

    params = [w1, b1, w2, b2, w3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2 = 0.9, 0.999

    for epoch in range(1, N_EPOCHS + 1):
        z1 = x_train @ w1 + b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ w2 + b2
        a2 = np.maximum(z2, 0.0)
        raw_logvar = (a2 @ w3 + b3).ravel()
        logvar = np.clip(raw_logvar, -30.0, 30.0)
        invvar = np.exp(-logvar)
        grad_logvar = (0.5 * (1.0 - r2 * invvar) / n)[:, None]
        # Stop gradient through clipped saturated regions for stability.
        grad_logvar[(raw_logvar <= -30.0) | (raw_logvar >= 30.0)] = 0.0

        gw3 = a2.T @ grad_logvar
        gb3 = grad_logvar.sum(axis=0)
        ga2 = grad_logvar @ w3.T
        gz2 = ga2 * (z2 > 0.0)
        gw2 = a1.T @ gz2
        gb2 = gz2.sum(axis=0)
        ga1 = gz2 @ w2.T
        gz1 = ga1 * (z1 > 0.0)
        gw1 = x_train.T @ gz1
        gb1 = gz1.sum(axis=0)

        grads = [gw1, gb1, gw2, gb2, gw3, gb3]
        for i, (param, grad) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad
            v[i] = beta2 * v[i] + (1.0 - beta2) * (grad**2)
            m_hat = m[i] / (1.0 - beta1**epoch)
            v_hat = v[i] / (1.0 - beta2**epoch)
            param -= LEARNING_RATE * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict_logvar(x_new: np.ndarray) -> np.ndarray:
        a1_new = np.maximum(x_new @ w1 + b1, 0.0)
        a2_new = np.maximum(a1_new @ w2 + b2, 0.0)
        return np.clip((a2_new @ w3 + b3).ravel(), -30.0, 30.0)

    return VolFit(model_name="nn", predict_logvar=predict_logvar)


def standardize_residuals(vol_fit: VolFit, x_val: np.ndarray, residual_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logvar = vol_fit.predict_logvar(x_val)
    sigma = np.sqrt(np.exp(logvar))
    z = residual_val / np.maximum(sigma, EPS)
    return z[np.isfinite(z)], sigma[np.isfinite(z)]


def residual_diagnostics(z: np.ndarray) -> dict[str, float]:
    # LB on z^2 is the conventional ARCH/clustering test, but heavy tails make it
    # powerless here (a few outliers dominate sum(z^2), collapsing the sample
    # autocorrelations toward zero). We therefore also report an outlier-robust,
    # RANK-based LB on z^2, plus the top-5 share of sum(z^2) documenting the
    # outlier dominance that breaks the conventional test.
    z2 = z**2
    lb_z2 = acorr_ljungbox(z2, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
    lb_rank_z2 = acorr_ljungbox(rankdata(z2), lags=[10], return_df=True)["lb_pvalue"].iloc[0]
    top5_share = float(np.sort(z2)[::-1][:5].sum() / z2.sum())
    return {
        "n_validation": int(len(z)),
        "z_mean": float(np.mean(z)),
        "z_std": float(np.std(z, ddof=1)),
        "excess_kurtosis": float(kurtosis(z, fisher=True, bias=False)),
        "ljung_box_10_p_value_z2": float(lb_z2),
        "ljung_box_10_p_value_rank_z2": float(lb_rank_z2),
        "top5_share_sum_z2": top5_share,
    }


def vol_summary(sigma: np.ndarray) -> dict[str, float]:
    min_sigma = float(np.min(sigma))
    median_sigma = float(np.median(sigma))
    max_sigma = float(np.max(sigma))
    return {
        "sigma_min_validation": min_sigma,
        "sigma_median_validation": median_sigma,
        "sigma_max_validation": max_sigma,
        "sigma_max_min_ratio_validation": float(max_sigma / max(min_sigma, EPS)),
    }


def plot_figures(z_store: dict[tuple[str, str, str], np.ndarray], markets: pd.DataFrame) -> None:
    market_rows = list(markets.itertuples(index=False))

    for vol_model in VOL_MODELS:
        for signal, signal_label in SIGNALS.items():
            fig, axes = plt.subplots(
                2,
                len(market_rows),
                figsize=(5.0 * len(market_rows), 6.8),
                constrained_layout=True,
            )

            for col, market in enumerate(market_rows):
                z = z_store[(market.market_id, signal, vol_model)]
                market_name = market.market_name

                ax_hist = axes[0, col]
                lo, hi = np.percentile(z, [0.5, 99.5])
                x_grid = np.linspace(min(lo, -5), max(hi, 5), 500)
                ax_hist.hist(z, bins=80, density=True, alpha=0.65, color="#1f77b4")
                ax_hist.plot(x_grid, norm.pdf(x_grid), color="#d62728", lw=2.0, label="N(0,1)")
                ax_hist.set_title(market_name)
                ax_hist.set_xlabel("standardized residual z")
                if col == 0:
                    ax_hist.set_ylabel("density")
                ax_hist.grid(True, alpha=0.25)

                ax_qq = axes[1, col]
                osm, osr = probplot(z, dist="norm", fit=False)
                ax_qq.scatter(osm, osr, s=8, alpha=0.55, color="#1f77b4")
                q_min = min(np.min(osm), np.min(osr))
                q_max = max(np.max(osm), np.max(osr))
                ax_qq.plot([q_min, q_max], [q_min, q_max], color="#d62728", lw=1.5)
                ax_qq.set_xlabel("Normal theoretical quantile")
                if col == 0:
                    ax_qq.set_ylabel("Empirical z quantile")
                ax_qq.grid(True, alpha=0.25)

            axes[0, 0].legend(frameon=False, loc="upper right")
            fig.suptitle(f"{vol_model} volatility model — {signal_label}", y=1.02)
            output = OUT_DIR / f"{vol_model}_vol__{signal}.png"
            fig.savefig(output, dpi=220, bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    markets = load_primary_markets()

    diagnostics_rows: list[dict[str, object]] = []
    vol_rows: list[dict[str, object]] = []
    z_store: dict[tuple[str, str, str], np.ndarray] = {}

    for market_index, market in enumerate(markets.itertuples(index=False)):
        market_id = market.market_id
        market_name = market.market_name
        train_df = load_feature_file(TRAIN_SPLIT, market_id)
        val_df = load_feature_file(VALIDATION_SPLIT, market_id)
        features = enforce_numeric_features(
            train_df, selected_features(list(train_df.columns))
        )
        if not features:
            raise ValueError(f"No usable features selected for {market_name}")

        for signal_index, signal in enumerate(SIGNALS):
            body_threshold = train_body_threshold(train_df, signal)
            train = prepare_split(train_df, signal, features, body_threshold, validation=False)
            val = prepare_split(val_df, signal, features, body_threshold, validation=True)
            _, x_train_std, x_val_std, r_train, r_val = fit_drift(train, val)

            vol_fits = [
                fit_linear_vol(x_train_std, r_train, seed=1000 + market_index * 10 + signal_index),
                fit_nn_vol(x_train_std, r_train, seed=2000 + market_index * 10 + signal_index),
            ]

            for vol_fit in vol_fits:
                z, sigma = standardize_residuals(vol_fit, x_val_std, r_val)
                z_store[(market_id, signal, vol_fit.model_name)] = z

                base = {
                    "market_id": market_id,
                    "market": market_name,
                    "signal": signal,
                    "vol_model": vol_fit.model_name,
                    "n_features": len(features),
                    "body_quantile": BODY_QUANTILES[signal],
                    "body_abs_increment_threshold": body_threshold,
                    "n_body_train": len(train.y),
                    "n_body_validation": len(val.y),
                    "features": "|".join(features),
                }
                diagnostics_rows.append({**base, **residual_diagnostics(z)})
                vol_rows.append({**base, **vol_summary(sigma)})

    diagnostics = pd.DataFrame(diagnostics_rows)
    vol_table = pd.DataFrame(vol_rows)
    threshold_table = (
        diagnostics[["market_id", "market", "signal", "body_quantile", "body_abs_increment_threshold", "n_body_train", "n_body_validation"]]
        .drop_duplicates()
        .sort_values(["market", "signal"])
    )
    threshold_path = OUT_DIR / "body_thresholds.csv"
    threshold_table.to_csv(threshold_path, index=False)
    diagnostics_path = OUT_DIR / "residual_diagnostics.csv"
    vol_path = OUT_DIR / "vol_summary.csv"
    diagnostics.to_csv(diagnostics_path, index=False)
    vol_table.to_csv(vol_path, index=False)

    plot_figures(z_store, markets)

    print("Body thresholds:")
    print(threshold_table.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nVolatility summary:")
    print(vol_table.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nResidual diagnostics:")
    print(diagnostics.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nWrote {threshold_path}")
    print(f"Wrote {vol_path}")
    print(f"Wrote {diagnostics_path}")
    for vol_model in VOL_MODELS:
        for signal in SIGNALS:
            print(f"Wrote {OUT_DIR / f'{vol_model}_vol__{signal}.png'}")


if __name__ == "__main__":
    main()
