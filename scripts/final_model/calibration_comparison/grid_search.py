#!/usr/bin/env python3
"""Reproducible grid definitions used by the final calibration comparison.

This script records and can rerun either historical two-stage grid:
  supply: activity clustering x churn;
  borrow: activity clustering x drift re-anchor.

It is not invoked by run_comparison.py, preventing test-time reselection.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402
from run_comparison import (  # noqa: E402
    COMMON_CALIBRATION,
    MARKET_ORDER,
    STATIC_SELECTED,
    apply_final_component_configuration,
)

SUPPLY_GRID = {
    "activity_s": [0.0, 0.4, 0.8, 1.2],
    "churn_rho": [0.0, -0.2, -0.4, -0.6],
}
BORROW_GRID = {
    "borrow_activity_s": [0.0, 0.4, 0.8, 1.2],
    "borrow_drift_strength": [0.0, 1.0],
}


def score(detail: pd.DataFrame, component: str) -> tuple[float, bool]:
    chosen = ["B", "S"] if component == "supply" else ["B"]
    score_value, feasible = 0.0, True
    for series in chosen:
        g = detail[detail["series"] == series]
        coverage = float(g["origin_cov90"].mean())
        pit_p = float(kstest(g["origin_pit"], "uniform").pvalue)
        score_value += float(g["origin_crps"].mean())
        feasible &= 0.87 <= coverage <= 0.93 and pit_p >= 0.05
    return score_value + (0.0 if feasible else 10.0), feasible


def candidates(component: str, market: str):
    if component == "supply":
        for activity, churn in itertools.product(
            SUPPLY_GRID["activity_s"], SUPPLY_GRID["churn_rho"]
        ):
            yield sim.PathCalibration(
                activity_s=activity,
                churn_rho=churn,
                borrow_activity_s=0.0,
                borrow_drift_strength=0.0,
                **COMMON_CALIBRATION,
            )
    else:
        fixed = STATIC_SELECTED[market]
        for activity, drift in itertools.product(
            BORROW_GRID["borrow_activity_s"],
            BORROW_GRID["borrow_drift_strength"],
        ):
            yield sim.PathCalibration(
                activity_s=fixed["activity_s"],
                churn_rho=fixed["churn_rho"],
                borrow_activity_s=activity,
                borrow_drift_strength=drift,
                **COMMON_CALIBRATION,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--component", choices=["supply", "borrow"], required=True)
    parser.add_argument("--market", choices=MARKET_ORDER, required=True)
    parser.add_argument("--paths", type=int, default=50)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--out", type=Path, default=HERE / "grid_out")
    args = parser.parse_args()

    apply_final_component_configuration(args.paths)
    cal = sim.fit_calibration_once()
    mid = sim.MARKETS[sim.ORDER.index(args.market)]
    rows = []
    for candidate in candidates(args.component, args.market):
        detail = sim.simulate_one_market(
            mid, "validate", args.seed, cal, stride=args.stride, path_cal=candidate
        )
        value, feasible = score(detail, args.component)
        rows.append({**candidate.__dict__, "score": value, "feasible": feasible})
    result = pd.DataFrame(rows).sort_values("score")
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        args.out / f"{args.market.replace('/', '_')}_{args.component}_validation_grid.csv",
        index=False,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
