#!/usr/bin/env python3
"""Validation-only ARIMA/ARIMAX order selection for 24-hour point forecasts.

The target is the hourly log change of B, S, or U.  Each candidate is fitted
once on training data, causally updated (without coefficient refitting) as
validation observations arrive, and ranked by terminal 24-hour validation MAE.
RMSE breaks ties.  No test observations are used for order selection.
"""
from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FORECASTING = HERE.parent
REPO = HERE.parents[3]
DATA = REPO / "data" / "combined_features"
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
H = 24

# Modest predeclared grid. Long daily lags are paired only with q <= 1.
ORDERS = [
    (p, 0, q)
    for p in (0, 1, 2, 3, 6)
    for q in (0, 1, 2, 3)
    if p + q <= 6 and not (p == 0 and q == 0)
] + [(12, 0, 0), (12, 0, 1), (24, 0, 0), (24, 0, 1)]

FEATURES = [
    "coll_ret_1h", "coll_ret_4h", "coll_ret_24h", "abs_ret_24h", "dd_7d",
    "btc_vol_24h_log", "oracle_div", "gas_avg_log", "gas_stress",
    "aave_apy", "incentive_apr", "proto_logTVL", "proto_act_168h",
    "log_age", "n_peers", "xmkt_U_dev", "xmkt_apr_dev",
    "U", "ln_rt", "spread", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
TIME_FEATURES = {"hour_sin", "hour_cos", "dow_sin", "dow_cos"}
ZERO_FUTURE_FEATURES = {"coll_ret_1h", "coll_ret_4h", "coll_ret_24h"}
MARKETS = [
    (
        "CBBTC/USDC",
        "0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64",
    ),
    (
        "WBTC/USDT",
        "0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99",
    ),
    (
        "WBTC/USDC",
        "0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49",
    ),
]


def load_panel(market_id: str):
    pieces = []
    spans = {}
    start = 0
    for split in ("train", "validate", "test"):
        frame = pd.read_csv(DATA / split / f"{market_id}.csv")
        pieces.append(frame)
        spans[split] = slice(start, start + len(frame))
        start += len(frame)
    return pd.concat(pieces, ignore_index=True), spans


def prepare_exog(frame: pd.DataFrame, train_end: int):
    raw = frame[FEATURES].apply(pd.to_numeric, errors="coerce").copy()
    medians = raw.iloc[:train_end].median()
    raw = raw.ffill().fillna(medians).fillna(0.0)
    means = raw.iloc[:train_end].mean()
    scales = raw.iloc[:train_end].std(ddof=0).replace(0.0, 1.0)
    standardized = ((raw - means) / scales).to_numpy(float)
    zero = {
        name: float((0.0 - means[name]) / scales[name])
        for name in ZERO_FUTURE_FEATURES
    }
    return standardized, zero


def future_exog(exog: np.ndarray, zero: dict[str, float], origin: int):
    future = np.repeat(exog[[origin]], H, axis=0)
    for column, name in enumerate(FEATURES):
        if name in TIME_FEATURES:
            future[:, column] = exog[origin + 1:origin + H + 1, column]
        elif name in ZERO_FUTURE_FEATURES:
            future[:, column] = zero[name]
    return future


def fit_candidate(
    levels: np.ndarray,
    exog: np.ndarray,
    zero: dict[str, float],
    train_end: int,
    origins: list[int],
    order: tuple[int, int, int],
    use_exog: bool,
) -> dict:
    changes = np.diff(levels)
    # changes[j] is the movement from level j to level j+1.
    train_y = changes[:train_end - 1]
    train_x = exog[1:train_end] if use_exog else None
    model = SARIMAX(
        train_y,
        exog=train_x,
        order=order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=True,
    )
    result = model.fit(disp=False, maxiter=75)
    converged = bool(result.mle_retvals.get("converged", True))
    next_change = train_end - 1
    errors = []
    for origin in origins:
        # Reveal all changes ending at or before this forecast origin.
        if origin > next_change:
            observed_y = changes[next_change:origin]
            observed_x = exog[next_change + 1:origin + 1] if use_exog else None
            result = result.append(observed_y, exog=observed_x, refit=False)
            next_change = origin
        forecast_x = future_exog(exog, zero, origin) if use_exog else None
        predicted_changes = np.asarray(
            result.get_forecast(steps=H, exog=forecast_x).predicted_mean,
            dtype=float,
        )
        predicted_terminal = float(levels[origin] + predicted_changes.sum())
        errors.append(predicted_terminal - float(levels[origin + H]))
    errors = np.asarray(errors)
    return {
        "n_origins": len(errors),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mean_error": float(np.mean(errors)),
        "converged": converged,
    }


def evaluate_order(args):
    (
        market, series, model_name, order, target, exog, zero,
        train_end, origins, use_exog,
    ) = args
    base = {
        "market": market, "series": series, "model": model_name,
        "p": order[0], "d": order[1], "q": order[2],
    }
    try:
        base.update(
            fit_candidate(
                target, exog, zero, train_end, origins, order, use_exog,
            )
        )
        base["successful"] = True
        base["error"] = ""
    except Exception as exc:
        base.update({
            "n_origins": 0, "mae": np.inf, "rmse": np.inf,
            "mean_error": np.nan, "converged": False,
            "successful": False, "error": str(exc)[:300],
        })
    return base


def main() -> None:
    rows = []
    for market, mid in MARKETS:
        frame, spans = load_panel(mid)
        train_end = spans["train"].stop
        validation_start = spans["validate"].start
        validation_end = spans["validate"].stop
        origins = list(range(validation_start, validation_end - H, H))
        exog, zero = prepare_exog(frame, train_end)
        levels = {
            "B": frame["logB"].to_numpy(float),
            "S": frame["logS"].to_numpy(float),
            "U": (
                frame["logB"].to_numpy(float) - frame["logS"].to_numpy(float)
            ),
        }
        print(f"[{market}] {len(origins)} validation origins", flush=True)
        for series, target in levels.items():
            for model_name, use_exog in (("ARIMA", False), ("ARIMAX", True)):
                tasks = [
                    (
                        market, series, model_name, order, target, exog, zero,
                        train_end, origins, use_exog,
                    )
                    for order in ORDERS
                ]
                with ProcessPoolExecutor(max_workers=6) as pool:
                    rows.extend(pool.map(evaluate_order, tasks))
                candidates = pd.DataFrame(rows)
                current = candidates[
                    (candidates["market"] == market)
                    & (candidates["series"] == series)
                    & (candidates["model"] == model_name)
                    & candidates["successful"]
                    & candidates["converged"]
                ].sort_values(["mae", "rmse", "p", "q"])
                if current.empty:
                    raise RuntimeError(f"No successful {model_name} for {market} {series}")
                best = current.iloc[0]
                print(
                    f"  {series} {model_name}: "
                    f"({int(best.p)},0,{int(best.q)}) "
                    f"MAE={best.mae:.6f}",
                    flush=True,
                )

    grid = pd.DataFrame(rows)
    selected = (
        grid[grid["successful"] & grid["converged"]]
        .sort_values(["market", "series", "model", "mae", "rmse", "p", "q"])
        .groupby(["market", "series", "model"], as_index=False)
        .first()
    )
    grid.to_csv(OUT / "validation_grid.csv", index=False)
    selected.to_csv(OUT / "selected_orders.csv", index=False)
    config = {
        "horizon_hours": H,
        "target": "hourly log changes; terminal 24-hour log level scored",
        "selection": "minimum validation MAE, RMSE tie-breaker",
        "orders": ORDERS,
        "features": FEATURES,
        "future_covariates": {
            "calendar": "advanced deterministically",
            "return_features": "set to zero",
            "all_other_features": "frozen at forecast origin",
        },
        "test_used": False,
    }
    (OUT / "selection_config.json").write_text(json.dumps(config, indent=2))
    print(f"\nWrote {OUT / 'selected_orders.csv'}", flush=True)


if __name__ == "__main__":
    main()
