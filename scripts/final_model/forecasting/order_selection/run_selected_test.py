#!/usr/bin/env python3
"""Test-set point forecasting experiment with validation-selected orders.

ARIMA and ARIMAX orders are read from ``out/selected_orders.csv``. Each model
is refitted once on train+validation, causally updated between non-overlapping
24-hour test origins without coefficient refitting, and compared with
persistence and the final frozen-covariate simulator median.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

import select_arima_arimax as selection

HERE = Path(__file__).resolve().parent
OUT = HERE / "out_test"
OUT.mkdir(exist_ok=True)
SELECTED = HERE / "out" / "selected_orders.csv"
SIMULATOR_FORECASTS = (
    HERE.parent / "out_simulator_vs_arimax" / "origin_forecasts.csv"
)
H = 24
FINAL_REFIT_FALLBACKS = {
    # The validation winner (3,0,2) does not converge after refitting on
    # train+validation. This is the next-lowest-validation-MAE converged order.
    ("WBTC/USDC", "U", "ARIMA"): (6, 0, 0),
}


def forecast_selected(
    levels: np.ndarray,
    exog: np.ndarray,
    zero: dict[str, float],
    fit_end: int,
    origins: list[int],
    order: tuple[int, int, int],
    use_exog: bool,
) -> pd.DataFrame:
    changes = np.diff(levels)
    fit_y = changes[:fit_end - 1]
    fit_x = exog[1:fit_end] if use_exog else None
    result = SARIMAX(
        fit_y,
        exog=fit_x,
        order=order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=True,
    ).fit(disp=False, maxiter=300)
    if not bool(result.mle_retvals.get("converged", True)):
        raise RuntimeError(f"Final fit did not converge for order {order}")

    next_change = fit_end - 1
    rows = []
    for origin in origins:
        if origin > next_change:
            observed_y = changes[next_change:origin]
            observed_x = exog[next_change + 1:origin + 1] if use_exog else None
            result = result.append(observed_y, exog=observed_x, refit=False)
            next_change = origin
        forecast_x = (
            selection.future_exog(exog, zero, origin) if use_exog else None
        )
        predicted_changes = np.asarray(
            result.get_forecast(steps=H, exog=forecast_x).predicted_mean,
            dtype=float,
        )
        rows.append({
            "origin": origin,
            "origin_level": float(levels[origin]),
            "observed": float(levels[origin + H]),
            "forecast": float(levels[origin] + predicted_changes.sum()),
        })
    return pd.DataFrame(rows)


def score(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["realized_change"] = result["observed"] - result["origin_level"]
    result["forecast_change"] = result["forecast"] - result["origin_level"]
    result["error"] = result["forecast"] - result["observed"]
    result["absolute_error"] = result["error"].abs()
    result["squared_error"] = result["error"] ** 2
    result["direction_correct"] = (
        np.sign(result["forecast_change"]) == np.sign(result["realized_change"])
    ).astype(float)
    result.loc[result["forecast_change"] == 0.0, "direction_correct"] = np.nan
    return result


def summarize(frame: pd.DataFrame, grouping: list[str]) -> pd.DataFrame:
    return (
        frame.groupby(grouping, as_index=False)
        .agg(
            n=("origin", "size"),
            mae=("absolute_error", "mean"),
            rmse=("squared_error", lambda x: float(np.sqrt(np.mean(x)))),
            direction_accuracy=("direction_correct", "mean"),
            mean_error=("error", "mean"),
        )
    )


def main() -> None:
    selected = pd.read_csv(SELECTED)
    all_rows = []

    for market, mid in selection.MARKETS:
        frame, spans = selection.load_panel(mid)
        train_end = spans["train"].stop
        test_start = spans["test"].start
        test_end = spans["test"].stop
        origins = list(range(test_start, test_end - H, H))
        exog, zero = selection.prepare_exog(frame, train_end)
        levels = {
            "B": frame["logB"].to_numpy(float),
            "S": frame["logS"].to_numpy(float),
            "U": frame["logB"].to_numpy(float) - frame["logS"].to_numpy(float),
        }
        print(f"[{market}] {len(origins)} test origins", flush=True)
        for series, target in levels.items():
            for model_name, use_exog in (("ARIMA", False), ("ARIMAX", True)):
                chosen = selected[
                    (selected["market"] == market)
                    & (selected["series"] == series)
                    & (selected["model"] == model_name)
                ].iloc[0]
                order = (int(chosen.p), int(chosen.d), int(chosen.q))
                order = FINAL_REFIT_FALLBACKS.get(
                    (market, series, model_name), order
                )
                forecasts = forecast_selected(
                    target, exog, zero, test_start, origins, order, use_exog
                )
                forecasts["market"] = market
                forecasts["series"] = series
                forecasts["model"] = model_name
                forecasts["order"] = str(order)
                all_rows.append(forecasts)
                print(f"  {series} {model_name}{order}", flush=True)

            persistence = pd.DataFrame({
                "origin": origins,
                "origin_level": target[origins],
                "observed": target[np.asarray(origins) + H],
                "forecast": target[origins],
                "market": market,
                "series": series,
                "model": "Persistence",
                "order": "",
            })
            all_rows.append(persistence)

    # Reuse the already generated final simulator medians. Validate that their
    # origins and realized targets exactly agree with the benchmark panel.
    prior = pd.read_csv(SIMULATOR_FORECASTS)
    prior = prior[prior["model"] == "simulator"].copy()
    simulator_rows = []
    for market, mid in selection.MARKETS:
        frame, _ = selection.load_panel(mid)
        levels = {
            "B": frame["logB"].to_numpy(float),
            "S": frame["logS"].to_numpy(float),
            "U": frame["logB"].to_numpy(float) - frame["logS"].to_numpy(float),
        }
        for series, target in levels.items():
            part = prior[
                (prior["market"] == market) & (prior["series"] == series)
            ].copy()
            idx = part["origin"].to_numpy(int)
            if not np.allclose(part["observed"], target[idx + H]):
                raise RuntimeError(f"Simulator target mismatch: {market} {series}")
            part["origin_level"] = target[idx]
            part["forecast"] = part["median"]
            part["model"] = "Simulator"
            part["order"] = ""
            simulator_rows.append(
                part[[
                    "origin", "origin_level", "observed", "forecast",
                    "market", "series", "model", "order",
                ]]
            )
    all_rows.extend(simulator_rows)
    scored = score(pd.concat(all_rows, ignore_index=True))

    # Stress is defined retrospectively and separately within each
    # market--series pair using the largest 5% absolute realized movements.
    stressed_parts = []
    for (_market, _series), part in scored.groupby(["market", "series"]):
        distinct = part[["origin", "realized_change"]].drop_duplicates("origin")
        n_stress = max(1, math.ceil(0.05 * len(distinct)))
        stress_origins = (
            distinct.assign(magnitude=distinct["realized_change"].abs())
            .nlargest(n_stress, "magnitude", keep="first")["origin"]
        )
        stressed_parts.append(part[part["origin"].isin(stress_origins)])
    stressed = pd.concat(stressed_parts, ignore_index=True)

    scored.to_csv(OUT / "origin_forecasts.csv", index=False)
    summarize(scored, ["market", "series", "model"]).to_csv(
        OUT / "full_metrics_by_market.csv", index=False
    )
    summarize(scored, ["series", "model"]).to_csv(
        OUT / "full_metrics_aggregated.csv", index=False
    )
    stressed.to_csv(OUT / "stress_origin_forecasts.csv", index=False)
    summarize(stressed, ["market", "series", "model"]).to_csv(
        OUT / "stress_metrics_by_market.csv", index=False
    )
    summarize(stressed, ["series", "model"]).to_csv(
        OUT / "stress_metrics_aggregated.csv", index=False
    )
    print(f"\nWrote test results to {OUT}", flush=True)


if __name__ == "__main__":
    main()
