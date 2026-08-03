#!/usr/bin/env python3
"""Minimal matched forecasting comparison: final simulator versus ARIMAX.

Design
------
* Separate forecasts for log B, log S, and log U.
* Non-overlapping 24-hour validation/test origins.
* Final rolling-recalibrated simulator with frozen covariates, K=150.
* ARIMAX uses the simulator's shared origin-available external/state feature
  family and the same future convention:
    - calendar variables advance;
    - signed return covariates are set to zero;
    - all other covariates are frozen at their origin values.
* ARIMAX order is selected on validation from a small predeclared grid and
  fixed before test. Coefficients are then fitted on train+validation; observed
  values update the state between test origins without coefficient refitting.
* Terminal log-level forecasts are scored using MAE, RMSE, CRPS, 90% coverage,
  and 90% interval width.

Dependencies are installed through the repository requirements file.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
MODEL_CAL = FINAL / "model_calibration"
RISK = FINAL / "risk_diagnostics"
sys.path.insert(0, str(MODEL_CAL))
sys.path.insert(0, str(RISK))

import calibrated_joint_sim as sim  # noqa: E402
import risk_signal_tests_bsu as final_helpers  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = HERE / "out_simulator_vs_arimax"
OUT.mkdir(exist_ok=True)

H = 24
K = 150
SEED = 20260724
ORDER_GRID = [(0, 1, 0), (1, 1, 0), (2, 1, 0), (1, 1, 1)]

# Shared features already used inside the final simulator. Dynamic participant
# history features are omitted because their future values require separately
# simulating the participant process; current market-state features are retained
# and frozen at the origin in the ARIMAX forecast.
FEATURES = [
    "coll_ret_1h", "coll_ret_4h", "coll_ret_24h", "abs_ret_24h", "dd_7d",
    "btc_vol_24h_log", "oracle_div", "gas_avg_log", "gas_stress",
    "aave_apy", "incentive_apr", "proto_logTVL", "proto_act_168h",
    "log_age", "n_peers", "xmkt_U_dev", "xmkt_apr_dev",
    "U", "ln_rt", "spread",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
TIME_FEATURES = {"hour_sin", "hour_cos", "dow_sin", "dow_cos"}
ZERO_FUTURE_FEATURES = {"coll_ret_1h", "coll_ret_4h", "coll_ret_24h"}


def prepare_exog(frame: pd.DataFrame, train_end: int) -> np.ndarray:
    x = frame[FEATURES].apply(pd.to_numeric, errors="coerce").copy()
    # Train-only medians avoid using validation/test distributional information.
    medians = x.iloc[:train_end].median()
    x = x.ffill().fillna(medians).fillna(0.0)
    mean = x.iloc[:train_end].mean()
    scale = x.iloc[:train_end].std(ddof=0).replace(0.0, 1.0)
    return ((x - mean) / scale).to_numpy(float)


def frozen_future_exog(exog: np.ndarray, origin: int) -> np.ndarray:
    future = np.repeat(exog[[origin]], H, axis=0)
    for j, feature in enumerate(FEATURES):
        if feature in TIME_FEATURES:
            future[:, j] = exog[origin + 1:origin + H + 1, j]
        elif feature in ZERO_FUTURE_FEATURES:
            # Zero in raw space corresponds to the standardized raw-zero value,
            # not necessarily standardized zero. Recover it from the actual
            # origin/future matrix is impossible here, so this is overwritten by
            # prepare_frozen_exog using stored standardized raw-zero constants.
            pass
    return future


def prepare_frozen_exog(
    frame: pd.DataFrame,
    train_end: int,
) -> tuple[np.ndarray, dict[str, float]]:
    raw = frame[FEATURES].apply(pd.to_numeric, errors="coerce").copy()
    medians = raw.iloc[:train_end].median()
    raw = raw.ffill().fillna(medians).fillna(0.0)
    mean = raw.iloc[:train_end].mean()
    scale = raw.iloc[:train_end].std(ddof=0).replace(0.0, 1.0)
    standardized = ((raw - mean) / scale).to_numpy(float)
    standardized_zero = {
        feature: float((0.0 - mean[feature]) / scale[feature])
        for feature in ZERO_FUTURE_FEATURES
    }
    return standardized, standardized_zero


def future_exog(
    exog: np.ndarray,
    standardized_zero: dict[str, float],
    origin: int,
) -> np.ndarray:
    future = np.repeat(exog[[origin]], H, axis=0)
    for j, feature in enumerate(FEATURES):
        if feature in TIME_FEATURES:
            future[:, j] = exog[origin + 1:origin + H + 1, j]
        elif feature in ZERO_FUTURE_FEATURES:
            future[:, j] = standardized_zero[feature]
    return future


def fit_arimax(y: np.ndarray, exog: np.ndarray, order: tuple[int, int, int]):
    model = SARIMAX(
        y,
        exog=exog,
        order=order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=True,
    )
    return model.fit(disp=False, maxiter=150)


def rolling_arimax_forecasts(
    y: np.ndarray,
    exog: np.ndarray,
    standardized_zero: dict[str, float],
    fit_end: int,
    origins: list[int],
    order: tuple[int, int, int],
) -> pd.DataFrame:
    """Fit through fit_end-1, then causally filter observations before forecasts."""
    result = fit_arimax(y[:fit_end], exog[:fit_end], order)
    state_end = fit_end
    rows = []
    for origin in origins:
        if origin >= state_end:
            result = result.append(
                y[state_end:origin + 1],
                exog=exog[state_end:origin + 1],
                refit=False,
            )
            state_end = origin + 1
        forecast = result.get_forecast(
            steps=H,
            exog=future_exog(exog, standardized_zero, origin),
        )
        mean = float(np.asarray(forecast.predicted_mean)[-1])
        variance = float(np.asarray(forecast.var_pred_mean)[-1])
        sigma = float(np.sqrt(max(variance, 1e-12)))
        rows.append({
            "origin": origin,
            "observed": float(y[origin + H]),
            "mean": mean,
            "median": mean,
            "sigma": sigma,
            "q05": mean - 1.6448536269514722 * sigma,
            "q95": mean + 1.6448536269514722 * sigma,
        })
    return pd.DataFrame(rows)


def select_order(
    y: np.ndarray,
    exog: np.ndarray,
    standardized_zero: dict[str, float],
    train_end: int,
    validation_origins: list[int],
) -> tuple[tuple[int, int, int], pd.DataFrame]:
    rows = []
    for order in ORDER_GRID:
        try:
            forecasts = rolling_arimax_forecasts(
                y, exog, standardized_zero, train_end, validation_origins, order
            )
            mae = float(np.mean(np.abs(forecasts["median"] - forecasts["observed"])))
            rows.append({"order": str(order), "mae": mae, "successful": True})
        except Exception as exc:
            rows.append({
                "order": str(order),
                "mae": float("inf"),
                "successful": False,
                "error": str(exc)[:240],
            })
    table = pd.DataFrame(rows)
    successful = table[table["successful"]]
    if successful.empty:
        raise RuntimeError(f"All ARIMAX orders failed:\n{table}")
    selected_text = successful.sort_values("mae").iloc[0]["order"]
    selected = next(order for order in ORDER_GRID if str(order) == selected_text)
    return selected, table


def empirical_crps(samples: np.ndarray, observation: float) -> float:
    samples = np.sort(np.asarray(samples, float))
    n = len(samples)
    first = float(np.mean(np.abs(samples - observation)))
    coefficients = 2 * np.arange(1, n + 1) - n - 1
    pairwise_half = float(np.sum(coefficients * samples) / (n * n))
    return first - pairwise_half


def gaussian_crps(mean: float, sigma: float, observation: float) -> float:
    if sigma <= 1e-12:
        return abs(mean - observation)
    z = (observation - mean) / sigma
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return float(sigma * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi)))


def simulator_forecasts(
    market: str,
    tag: str,
    mid: str,
    calibration,
    cfull: pd.DataFrame,
    sfull: pd.DataFrame,
    train_boundary: int,
    origins: list[int],
    market_index: int,
) -> pd.DataFrame:
    supply_trajectory = final_helpers.load_trajectory(tag, borrow=False)
    borrow_trajectory = final_helpers.load_trajectory(tag, borrow=True)
    groups: dict[tuple[float, float, float, float], list[int]] = {}
    config_rows = {}
    for origin in origins:
        srow = final_helpers.selected_row(supply_trajectory, origin)
        brow = final_helpers.selected_row(borrow_trajectory, origin)
        key = (
            float(srow["sel_s"]), float(srow["sel_rho"]),
            float(brow["sel_bAct"]), float(brow["sel_bDrift"]),
        )
        groups.setdefault(key, []).append(origin)
        config_rows[key] = (srow, brow)

    rows = []
    for group_index, (key, group_origins) in enumerate(groups.items()):
        srow, brow = config_rows[key]
        path_cal = final_helpers.make_path_cal(srow, brow)
        sink: list[dict] = []
        sim.simulate_one_market(
            mid,
            split="test",
            seed=SEED + market_index * 10000 + group_index,
            cal=calibration,
            path_cal=path_cal,
            panel_splits=["train", "validate", "test"],
            train_boundary=train_boundary,
            origins_override=group_origins,
            freeze_exog=True,
            path_sink=sink,
        )
        for origin, paths in zip(group_origins, sink):
            simulated_b = paths["logB"].copy()
            simulated_s = paths["logS"].copy()
            shift_b, shift_s = final_helpers.terminal_shifts(
                path_cal, origin, simulated_b, simulated_s, cfull, sfull
            )
            simulated_b[:, -1] += shift_b
            simulated_s[:, -1] += shift_s
            samples = {
                "B": simulated_b[:, -1],
                "S": simulated_s[:, -1],
                "U": simulated_b[:, -1] - simulated_s[:, -1],
            }
            observed = {
                "B": float(cfull.loc[origin + H, "logB"]),
                "S": float(cfull.loc[origin + H, "logS"]),
                "U": float(cfull.loc[origin + H, "logB"] - cfull.loc[origin + H, "logS"]),
            }
            for series in ["B", "S", "U"]:
                q05, median, q95 = np.quantile(samples[series], [0.05, 0.50, 0.95])
                rows.append({
                    "market": market,
                    "series": series,
                    "model": "simulator",
                    "origin": origin,
                    "observed": observed[series],
                    "median": float(median),
                    "q05": float(q05),
                    "q95": float(q95),
                    "crps": empirical_crps(samples[series], observed[series]),
                })
    return pd.DataFrame(rows)


def add_forecast_scores(frame: pd.DataFrame) -> pd.DataFrame:
    scored = frame.copy()
    scored["error"] = scored["median"] - scored["observed"]
    scored["absolute_error"] = np.abs(scored["error"])
    scored["squared_error"] = scored["error"] ** 2
    scored["covered90"] = (
        (scored["observed"] >= scored["q05"])
        & (scored["observed"] <= scored["q95"])
    ).astype(float)
    scored["width90"] = scored["q95"] - scored["q05"]
    return scored


def summarise(scored: pd.DataFrame) -> pd.DataFrame:
    return (
        scored.groupby(["model", "market", "series"], as_index=False)
        .agg(
            n=("origin", "size"),
            mae=("absolute_error", "mean"),
            rmse=("squared_error", lambda x: float(np.sqrt(np.mean(x)))),
            crps=("crps", "mean"),
            coverage90=("covered90", "mean"),
            width90=("width90", "mean"),
        )
    )


def main() -> None:
    final_helpers.apply_final_component_config()
    sim.K = K
    calibration = sim.fit_calibration_once()
    all_forecasts = []
    selection_tables = []

    for market_index, (market, tag) in enumerate(final_helpers.MARKETS):
        mid = sim.MARKETS[sim.ORDER.index(market)]
        cfull, cspans = sim.concat_splits("combined_features", mid, ["train", "validate", "test"])
        sfull, _ = sim.concat_splits("supply_features", mid, ["train", "validate", "test"])
        _, bspans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
        train_end = bspans["train"].stop
        validation_start = cspans["validate"].start
        validation_end = cspans["validate"].stop
        test_start = cspans["test"].start
        test_end = cspans["test"].stop
        validation_origins = list(range(validation_start, validation_end - H, H))
        test_origins = list(range(test_start, test_end - H, H))
        exog, standardized_zero = prepare_frozen_exog(cfull, train_end)
        targets = {
            "B": cfull["logB"].to_numpy(float),
            "S": cfull["logS"].to_numpy(float),
            "U": cfull["logB"].to_numpy(float) - cfull["logS"].to_numpy(float),
        }

        print(
            f"[{market}] validation origins={len(validation_origins)}, "
            f"test origins={len(test_origins)}",
            flush=True,
        )
        for series, target in targets.items():
            order, selection = select_order(
                target, exog, standardized_zero, train_end, validation_origins
            )
            selection["market"] = market
            selection["series"] = series
            selection_tables.append(selection)
            print(f"  {series}: selected ARIMAX{order}", flush=True)

            forecasts = rolling_arimax_forecasts(
                target, exog, standardized_zero, test_start, test_origins, order
            )
            forecasts["market"] = market
            forecasts["series"] = series
            forecasts["model"] = f"ARIMAX{order}"
            forecasts["crps"] = [
                gaussian_crps(row["mean"], row["sigma"], row["observed"])
                for _, row in forecasts.iterrows()
            ]
            all_forecasts.append(
                forecasts[[
                    "market", "series", "model", "origin", "observed",
                    "median", "q05", "q95", "crps",
                ]]
            )

        print("  running final frozen-covariate simulator", flush=True)
        all_forecasts.append(
            simulator_forecasts(
                market, tag, mid, calibration, cfull, sfull,
                train_end, test_origins, market_index,
            )
        )

    forecasts = add_forecast_scores(pd.concat(all_forecasts, ignore_index=True))
    metrics = summarise(forecasts)
    selections = pd.concat(selection_tables, ignore_index=True)
    forecasts.to_csv(OUT / "origin_forecasts.csv", index=False)
    metrics.to_csv(OUT / "forecast_metrics.csv", index=False)
    selections.to_csv(OUT / "arimax_validation_order_selection.csv", index=False)

    print("\nTEST METRICS (log space)", flush=True)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.5f}"), flush=True)
    print(f"\nWrote outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
