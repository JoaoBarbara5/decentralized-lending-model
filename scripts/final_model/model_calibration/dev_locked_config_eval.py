#!/usr/bin/env python3
"""Evaluate the dev-locked joint configuration in the reconstructed repo.

This is intentionally not a grid. It sets the validation-selected configuration
from the development joint model and evaluates it on a chosen split.

Dev locked deliverable:
  - deployed coupled path config from ude_claude/joint_model/joint_coupled.py
    using supply_study/test_eval.S_BEST and supply_study/v1e.RHO_CHURN
  - point B-S coupling with W_rho=720
  - supply drift re-anchor WD=168, lambda=1, clip=0.08
  - constant supply direction probability, matching joint_sim.py

Important: this uses the reconstructed calibration simulator as the engine and
keeps the corrected no-fee supply accrual. It therefore verifies the locked
configuration on the current repo, not a byte-for-byte execution of ude_claude.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from scipy.stats import kstest

import calibrated_joint_sim as sim


SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DEFAULT = SCRIPT_DIR / "dev_locked_config_out"

# Deployed dev config: joint_coupled.py reads these from TE.S_BEST and v1e.RHO_CHURN.
# Do not replace with joint_report_bsopt.py / results_bs_optim.md values unless explicitly
# reproducing the alternative B+S-marginal-optimal ablation.
DEV_CONFIG = {
    "CBBTC/USDC": {"activity_s": 0.4, "churn_rho": 0.0},
    "WBTC/USDT": {"activity_s": 0.4, "churn_rho": -0.4},
    "WBTC/USDC": {"activity_s": 1.2, "churn_rho": 0.0},
}

# Dev supply scale winners from supply_study/test_eval.py.
DEV_SUPPLY_SCALE_W = {
    "CBBTC/USDC": 168,
    "WBTC/USDT": 336,
    "WBTC/USDC": 168,
}


def metric_table(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (market, series), g in detail.groupby(["market", "series"]):
        pit = g["origin_pit"].to_numpy(float)
        rows.append({
            "market": market,
            "series": series,
            "n": int(len(g)),
            "crps": float(g["origin_crps"].mean()),
            "cov50": float(g["origin_cov50"].mean()),
            "cov80": float(g["origin_cov80"].mean()),
            "cov90": float(g["origin_cov90"].mean()),
            "ci90_half_width": float(g["origin_ci90_half_width"].mean()),
            "median_bias_pct": float(g["origin_bias_pct"].mean()),
            "pit_ks_p": float(kstest(pit, "uniform").pvalue) if len(pit) > 3 else float("nan"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validate", choices=["validate", "test"])
    ap.add_argument("--market", default="all", choices=["all", "CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"])
    ap.add_argument("--paths", type=int, default=150)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--origins", type=int, default=None)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--no-supply-accrual", action="store_true", help="match original dev joint_sim.py omission of supply accrual")
    args = ap.parse_args()

    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Dev-equivalent borrow settings from borrow_jumps/results/leaderboard.csv
    # and run_grid.py. These are refit here from reconstructed repo data.
    sim.K = int(args.paths)
    sim.BORROW_CT_BODY_W = 168
    sim.BORROW_CT_TAIL_W = 672
    sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010
    sim.BORROW_TAIL_ALPHA = 0.10
    sim.BORROW_R_BM = 1.6
    sim.BORROW_USE_TAIL_GLM = True
    sim.SUPPLY_SCALE_W_BY_MARKET = DEV_SUPPLY_SCALE_W.copy()
    sim.INCLUDE_SUPPLY_ACCRUAL = not args.no_supply_accrual

    id_to_name, _ = sim.market_maps()
    study_id_to_name = {m: id_to_name[m] for m in sim.MARKETS}
    name_to_id = {v: k for k, v in study_id_to_name.items()}
    markets = list(DEV_CONFIG) if args.market == "all" else [args.market]

    all_details = []
    all_metrics = []
    run_meta = {
        "args": vars(args),
        "dev_config": DEV_CONFIG,
        "dev_supply_scale_w": DEV_SUPPLY_SCALE_W,
        "global_settings": {
            "BORROW_CT_BODY_W": sim.BORROW_CT_BODY_W,
            "BORROW_CT_TAIL_W": sim.BORROW_CT_TAIL_W,
            "BORROW_BODY_MARK_W": sim.BORROW_BODY_MARK_W,
            "BORROW_BODY_ALPHA": sim.BORROW_BODY_ALPHA,
            "BORROW_TAIL_ALPHA": sim.BORROW_TAIL_ALPHA,
            "BORROW_R_BM": sim.BORROW_R_BM,
            "BORROW_USE_TAIL_GLM": sim.BORROW_USE_TAIL_GLM,
            "SUPPLY_SCALE_W_BY_MARKET": sim.SUPPLY_SCALE_W_BY_MARKET,
            "INCLUDE_SUPPLY_ACCRUAL": sim.INCLUDE_SUPPLY_ACCRUAL,
            "W_RHO": 720,
            "drift_window": 168,
            "drift_strength": 1.0,
            "drift_clip": 0.08,
            "constant_supply_direction": True,
            "dev_coupling_formula": True,
            "supply_accrual": "included with corrected no-fee accounting" if sim.INCLUDE_SUPPLY_ACCRUAL else "omitted to match original dev joint_sim.py",
        },
        "mechanical_differences_vs_ude_claude": [
            "This runs the reconstructed calibrated_joint_sim.py engine, not ude_claude/joint_sim.py.",
            "Supply accrual is included here; exact ude_claude joint_sim.py omitted it.",
            "The same model families/windows/pooling/regularization values are refit here from reconstructed repo data.",
            "Remaining numerical differences can come from implementation details in empirical pools, exact preprocessing, and random draw order.",
        ],
    }

    for mi, market in enumerate(markets):
        mid = name_to_id[market]
        cal = sim.fit_calibration_once()
        pc = sim.PathCalibration(
            activity_s=float(DEV_CONFIG[market]["activity_s"]),
            churn_rho=float(DEV_CONFIG[market]["churn_rho"]),
            drift_strength=1.0,
            drift_window=168,
            drift_clip=0.08,
            bs_coupling=True,
            bs_window=720,
            dev_coupling_formula=True,
            constant_supply_direction=True,
        )
        if args.progress:
            print(f"[{market}] running locked dev config {asdict(pc)} with SUPPLY_SCALE_W={cal.supply_scale_w[market]}", flush=True)
        detail = sim.simulate_one_market(
            mid,
            split=args.split,
            seed=args.seed + mi * 1000,
            cal=cal,
            n_origins=args.origins,
            stride=args.stride,
            progress=args.progress,
            path_cal=pc,
        )
        market_dir = out / market.replace("/", "_")
        market_dir.mkdir(exist_ok=True)
        detail.to_csv(market_dir / f"dev_locked_origin_predictions_{args.split}.csv", index=False)
        metrics = metric_table(detail)
        metrics.to_csv(market_dir / f"dev_locked_metrics_{args.split}.csv", index=False)
        all_details.append(detail)
        all_metrics.append(metrics)

    detail_all = pd.concat(all_details, ignore_index=True)
    metrics_all = pd.concat(all_metrics, ignore_index=True)
    detail_all.to_csv(out / f"dev_locked_origin_predictions_{args.split}.csv", index=False)
    metrics_all.to_csv(out / f"dev_locked_metrics_{args.split}.csv", index=False)
    (out / "dev_locked_run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    print(metrics_all.sort_values(["market", "series"]).to_string(index=False))
    print(f"\nWrote artifacts to: {out}")


if __name__ == "__main__":
    main()
