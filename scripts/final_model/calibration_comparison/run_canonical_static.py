#!/usr/bin/env python3
"""Canonical component-study baseline and six-application static calibration.

Component laws/windows are fixed at the isolated-study selections documented in
the methodology. The original four path corrections are fixed at their
validation-selected values. The two later borrow corrections are selected on
validation, then the complete static configuration is evaluated unchanged on
validation and test.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_canonical"
MARKETS = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
ORIGINAL_FOUR = {
    "CBBTC/USDC": dict(activity_s=0.4, churn_rho=-0.2),
    "WBTC/USDT": dict(activity_s=1.2, churn_rho=0.0),
    "WBTC/USDC": dict(activity_s=1.2, churn_rho=-0.2),
}
COMMON = dict(
    drift_strength=1.0,
    drift_window=168,
    drift_clip=0.08,
    bs_coupling=True,
    bs_window=720,
    dev_coupling_formula=False,
    constant_supply_direction=False,
    borrow_drift_window=168,
    borrow_drift_clip=0.08,
)
BORROW_ACTIVITY_GRID = [0.0, 0.4, 0.8, 1.2]
BORROW_DRIFT_GRID = [0.0, 1.0]


def apply_component_study_configuration(paths: int) -> None:
    sim.H = 24
    sim.K = int(paths)
    sim.BORROW_CT_BODY_W = 672
    sim.BORROW_CT_TAIL_W = 672
    sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010
    sim.BORROW_TAIL_ALPHA = 0.10
    sim.BORROW_R_BM = 1.0
    sim.BORROW_USE_TAIL_GLM = False
    sim.SUPPLY_SCALE_W_BY_MARKET = {
        "CBBTC/USDC": 168,
        "WBTC/USDT": 336,
        "WBTC/USDC": 168,
    }
    sim.INCLUDE_SUPPLY_ACCRUAL = True


def pc(market: str, borrow_activity: float, borrow_drift: float):
    return sim.PathCalibration(
        **ORIGINAL_FOUR[market],
        **COMMON,
        borrow_activity_s=float(borrow_activity),
        borrow_drift_strength=float(borrow_drift),
    )


def metric_table(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (market, series), g in detail.groupby(["market", "series"], sort=False):
        rows.append({
            "market": market,
            "series": series,
            "n": len(g),
            "crps": g["origin_crps"].mean(),
            "cov90": g["origin_cov90"].mean(),
            "ci90_half_width": g["origin_ci90_half_width"].mean(),
            "median_bias_pct": g["origin_bias_pct"].mean(),
            "pit_ks_p": kstest(g["origin_pit"], "uniform").pvalue,
        })
    order_m = {m: i for i, m in enumerate(MARKETS)}
    order_s = {"B": 0, "S": 1, "U": 2}
    ans = pd.DataFrame(rows)
    ans["_m"] = ans.market.map(order_m)
    ans["_s"] = ans.series.map(order_s)
    return ans.sort_values(["_m", "_s"]).drop(columns=["_m", "_s"])


def joint_score(detail: pd.DataFrame) -> tuple:
    """Require joint B/S/U calibration, then minimize mean distributional score."""
    diagnostics = {}
    for series in ["B", "S", "U"]:
        g = detail[detail.series == series]
        diagnostics[series] = {
            "crps": float(g.origin_crps.mean()),
            "cov90": float(g.origin_cov90.mean()),
            "pit": float(kstest(g.origin_pit, "uniform").pvalue),
        }
    feasible = all(
        0.85 <= v["cov90"] <= 0.97 and v["pit"] >= 0.05
        for v in diagnostics.values()
    )
    mean_crps = float(np.mean([v["crps"] for v in diagnostics.values()]))
    coverage_error = float(np.mean([abs(v["cov90"] - 0.90) for v in diagnostics.values()]))
    return (0 if feasible else 1, mean_crps, coverage_error), feasible, diagnostics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-paths", type=int, default=50)
    ap.add_argument("--evaluation-paths", type=int, default=150)
    ap.add_argument("--seed", type=int, default=130123)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    apply_component_study_configuration(args.evaluation_paths)
    cal = sim.fit_calibration_once()

    selected = {}
    grid_rows = []
    if args.smoke:
        activity_grid, drift_grid = [0.0, 0.8], [0.0, 1.0]
        n_origins = 5
    else:
        activity_grid, drift_grid = BORROW_ACTIVITY_GRID, BORROW_DRIFT_GRID
        n_origins = None

    for mi, market in enumerate(MARKETS):
        mid = sim.MARKETS[sim.ORDER.index(market)]
        candidates = []
        for activity in activity_grid:
            for drift in drift_grid:
                sim.K = args.selection_paths
                detail = sim.simulate_one_market(
                    mid, "validate", args.seed + mi * 1000, cal,
                    n_origins=n_origins, stride=24,
                    path_cal=pc(market, activity, drift),
                )
                score, feasible, diagnostics = joint_score(detail)
                row = {
                    "market": market,
                    "borrow_activity_s": activity,
                    "borrow_drift_strength": drift,
                    "feasible": feasible,
                    "mean_crps": score[1],
                    "mean_coverage_error": score[2],
                }
                for series, values in diagnostics.items():
                    for metric, value in values.items():
                        row[f"{series}_{metric}"] = value
                grid_rows.append(row)
                candidates.append((score, activity, drift))
        winner = min(candidates)
        selected[market] = {
            "borrow_activity_s": winner[1],
            "borrow_drift_strength": winner[2],
        }
        print(f"[{market}] selected {selected[market]}", flush=True)

    pd.DataFrame(grid_rows).to_csv(OUT / "borrow_static_validation_grid.csv", index=False)

    for split in ["validate", "test"]:
        for label in ["none", "static"]:
            parts = []
            for mi, market in enumerate(MARKETS):
                mid = sim.MARKETS[sim.ORDER.index(market)]
                path_cal = (
                    sim.PathCalibration()
                    if label == "none"
                    else pc(market, **{
                        "borrow_activity": selected[market]["borrow_activity_s"],
                        "borrow_drift": selected[market]["borrow_drift_strength"],
                    })
                )
                sim.K = args.evaluation_paths
                parts.append(sim.simulate_one_market(
                    mid, split, args.seed + mi * 1000, cal,
                    n_origins=n_origins, stride=24, path_cal=path_cal,
                ))
            detail = pd.concat(parts, ignore_index=True)
            detail.to_csv(OUT / f"{label}_{split}_origin_detail.csv", index=False)
            table = metric_table(detail)
            table.to_csv(OUT / f"{label}_{split}_metrics.csv", index=False)
            print(f"\n{label.upper()} {split.upper()}\n{table.to_string(index=False)}", flush=True)

    manifest = {
        "selection_split": "validate",
        "evaluation_splits": ["validate", "test"],
        "origin_stride": 24,
        "selection_paths": args.selection_paths,
        "evaluation_paths": args.evaluation_paths,
        "seed": args.seed,
        "original_four": ORIGINAL_FOUR,
        "selected_borrow_corrections": selected,
        "static_path_configs": {
            m: asdict(pc(
                m,
                selected[m]["borrow_activity_s"],
                selected[m]["borrow_drift_strength"],
            ))
            for m in MARKETS
        },
        "component_study_configuration": {
            "borrow_body_count_window": 672,
            "borrow_tail_count_window": 672,
            "borrow_body_mark_window": 336,
            "borrow_nb_dispersion": 1.0,
            "borrow_tail_glm": False,
            "supply_scale_windows": sim.SUPPLY_SCALE_W_BY_MARKET,
            "supply_direction_window": sim.SUPPLY_DIRECTION_W,
            "supply_body_mark_window": sim.SUPPLY_BODY_MARK_W,
            "supply_accrual": True,
        },
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
