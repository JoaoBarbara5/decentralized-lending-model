#!/usr/bin/env python3
"""Final test evaluation for the 4-parameter path-level calibration.

This reproduces the mechanics of path_level_calibrator.py without a grid:
component laws are fixed at the locally calibrated specification, and only the
selected four path-level parameters are applied per market. For the final test
run, train and validation are combined for fitting by making the logical train
split equal train+validate; the test split remains untouched and is used only for
evaluation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

import calibrated_joint_sim as sim
from path_level_calibrator import metric_table

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SCRIPT_DIR / "final_4param_test_eval_out"

SELECTED_PATH = {
    "CBBTC/USDC": dict(activity_s=0.4, churn_rho=-0.2, drift_strength=1.0, bs_coupling=True),
    "WBTC/USDC": dict(activity_s=1.2, churn_rho=-0.2, drift_strength=1.0, bs_coupling=True),
    "WBTC/USDT": dict(activity_s=1.2, churn_rho=0.0, drift_strength=1.0, bs_coupling=True),
}


def reset_component_constants() -> None:
    """Exact component-level constants used by the 4-parameter path grid."""
    sim.SUPPLY_ACTIVE_EPS = 1e-4
    sim.H = 24
    sim.BORROW_CT_BODY_W = 672
    sim.BORROW_CT_TAIL_W = 672
    sim.BORROW_BODY_MARK_W = 336
    sim.SUPPLY_SCALE_W = 168
    sim.SUPPLY_SCALE_W_BY_MARKET = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}
    sim.SUPPLY_DIRECTION_W = 72
    sim.SUPPLY_BODY_MARK_W = 72
    sim.SUPPLY_TAIL_Q = 0.975
    sim.BORROW_BODY_ALPHA = 0.01
    sim.BORROW_TAIL_ALPHA = 0.10
    sim.BORROW_R_BM = 1.0
    sim.BORROW_USE_TAIL_GLM = False
    sim.INCLUDE_SUPPLY_ACCRUAL = True
    sim.BORROW_EVENTS_CACHE = None


def patch_train_as_trainval() -> None:
    """Make read_split(..., 'train', ...) return train+validate.

    This lets existing fit_calibration_once() and simulate_one_market('test') use
    train+validation as the historical/fitting interval without modifying the
    simulator implementation. The test split is never included in fitting.
    """
    original_read_split = sim.read_split

    def read_split_trainval(kind: str, split: str, mid: str) -> pd.DataFrame:
        if split != "train":
            return original_read_split(kind, split, mid)
        tr = original_read_split(kind, "train", mid)
        va = original_read_split(kind, "validate", mid)
        return pd.concat([tr, va], ignore_index=True).sort_values("hour").reset_index(drop=True)

    sim.read_split = read_split_trainval


def selected_pc(market: str) -> sim.PathCalibration:
    cfg = SELECTED_PATH[market]
    return sim.PathCalibration(
        activity_s=float(cfg["activity_s"]),
        churn_rho=float(cfg["churn_rho"]),
        drift_strength=float(cfg["drift_strength"]),
        drift_window=168,
        drift_clip=0.08,
        bs_coupling=bool(cfg["bs_coupling"]),
        bs_window=720,
        # path_level_calibrator.py did not enable these flags.
        dev_coupling_formula=False,
        constant_supply_direction=False,
    )


def run(args: argparse.Namespace) -> None:
    reset_component_constants()
    if args.fit_train_val:
        patch_train_as_trainval()
    sim.K = int(args.paths)

    out = Path(args.out_dir).expanduser().resolve() if args.out_dir else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)

    cal = sim.fit_calibration_once()
    name_to_id = {cal.id_to_name[m]: m for m in sim.MARKETS}
    markets = [args.market] if args.market != "all" else [cal.id_to_name[m] for m in sim.MARKETS]

    all_metrics = []
    all_detail = []
    for market in markets:
        mid = name_to_id[market]
        pc = selected_pc(market)
        print(f"[{market}] test evaluation with {asdict(pc)}", flush=True)
        detail = sim.simulate_one_market(
            mid,
            split="test",
            seed=int(args.seed),
            cal=cal,
            n_origins=args.origins,
            stride=int(args.stride),
            progress=False,
            path_cal=pc,
        )
        metrics = metric_table(detail)
        mdir = out / market.replace("/", "_")
        mdir.mkdir(parents=True, exist_ok=True)
        detail.to_csv(mdir / "final_4param_origin_predictions_test.csv", index=False)
        metrics.to_csv(mdir / "final_4param_metrics_test.csv", index=False)
        all_metrics.append(metrics)
        all_detail.append(detail)

    metrics_all = pd.concat(all_metrics, ignore_index=True)
    detail_all = pd.concat(all_detail, ignore_index=True)
    metrics_all.to_csv(out / "final_4param_metrics_test.csv", index=False)
    detail_all.to_csv(out / "final_4param_origin_predictions_test.csv", index=False)
    run_cfg = {
        "fit_train_val": bool(args.fit_train_val),
        "paths": int(args.paths),
        "stride": int(args.stride),
        "origins": args.origins,
        "seed": int(args.seed),
        "selected_path": SELECTED_PATH,
        "component_constants": {
            "BORROW_CT_BODY_W": sim.BORROW_CT_BODY_W,
            "BORROW_CT_TAIL_W": sim.BORROW_CT_TAIL_W,
            "BORROW_BODY_MARK_W": sim.BORROW_BODY_MARK_W,
            "BORROW_BODY_ALPHA": sim.BORROW_BODY_ALPHA,
            "BORROW_TAIL_ALPHA": sim.BORROW_TAIL_ALPHA,
            "BORROW_R_BM": sim.BORROW_R_BM,
            "BORROW_USE_TAIL_GLM": sim.BORROW_USE_TAIL_GLM,
            "SUPPLY_ACTIVE_EPS": sim.SUPPLY_ACTIVE_EPS,
            "SUPPLY_SCALE_W_BY_MARKET": sim.SUPPLY_SCALE_W_BY_MARKET,
            "SUPPLY_DIRECTION_W": sim.SUPPLY_DIRECTION_W,
            "SUPPLY_BODY_MARK_W": sim.SUPPLY_BODY_MARK_W,
            "INCLUDE_SUPPLY_ACCRUAL": sim.INCLUDE_SUPPLY_ACCRUAL,
        },
    }
    (out / "final_4param_run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    print("\nFinal 4-parameter test metrics:")
    print(metrics_all[["market", "series", "n", "crps", "cov90", "ci90_half_width", "median_bias_pct", "pit_ks_p"]].to_string(index=False))
    print(f"\nWrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="all", choices=["all", "CBBTC/USDC", "WBTC/USDC", "WBTC/USDT"])
    ap.add_argument("--paths", type=int, default=150)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--origins", type=int, default=None)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--fit-train-val", action="store_true", default=True)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
