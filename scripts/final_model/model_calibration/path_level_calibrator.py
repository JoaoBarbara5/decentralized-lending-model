#!/usr/bin/env python3
"""Path-level calibration grid for the joined borrow+supply simulator.

This script keeps the train-fitted component models fixed and tunes only the
validation-level path corrections:

  * supply activity clustering strength s
  * supply churn rho
  * supply drift re-anchor strength/window
  * borrow-supply coupling on/off with a trailing correlation window

Calibration is per market. The default is a smoke test. Use --full to run the
recommended grid.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

import calibrated_joint_sim as sim


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SCRIPT_DIR / "path_level_calibration_out"


DEV_ANCHORS = {
    "CBBTC/USDC": {"activity_s": 0.4, "churn_rho": 0.0},
    "WBTC/USDT": {"activity_s": 0.0, "churn_rho": -0.4},
    "WBTC/USDC": {"activity_s": 1.2, "churn_rho": -0.2},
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
            "cov90": float(g["origin_cov90"].mean()),
            "ci90_half_width": float(g["origin_ci90_half_width"].mean()),
            "median_bias_pct": float(g["origin_bias_pct"].mean()),
            "pit_ks_p": float(kstest(pit, "uniform").pvalue) if len(pit) > 3 else np.nan,
        })
    return pd.DataFrame(rows)


def scalar_score(metrics: pd.DataFrame) -> float:
    """Conservative ranking score.

    Coverage is treated as the main constraint, CRPS as sharpness/accuracy, and
    PIT rejection as a penalty. The weights are intentionally simple; final
    selection should still inspect the table.
    """
    u = metrics[metrics["series"] == "U"]
    if len(u) == 0:
        u = metrics
    crps = float(u["crps"].mean())
    cov_penalty = float(np.mean(np.abs(u["cov90"].to_numpy(float) - 0.90)))
    pit_penalty = float(np.mean(u["pit_ks_p"].to_numpy(float) < 0.05))
    return crps + 0.50 * cov_penalty + 0.05 * pit_penalty


def grid_for_market(market: str, full: bool, dev_minimal: bool = False) -> list[sim.PathCalibration]:
    if dev_minimal:
        anchor = DEV_ANCHORS.get(market, {"activity_s": 0.0, "churn_rho": 0.0})
        return [
            sim.PathCalibration(
                activity_s=float(anchor["activity_s"]),
                churn_rho=float(anchor["churn_rho"]),
                drift_strength=float(ds),
                drift_window=168,
                bs_coupling=bool(bc),
                bs_window=720,
            )
            for ds, bc in itertools.product([0.0, 0.5, 1.0], [False, True])
        ]

    if not full:
        anchor = DEV_ANCHORS.get(market, {"activity_s": 0.0, "churn_rho": 0.0})
        return [
            sim.PathCalibration(),
            sim.PathCalibration(
                activity_s=float(anchor["activity_s"]),
                churn_rho=float(anchor["churn_rho"]),
                drift_strength=0.5,
                drift_window=168,
                bs_coupling=True,
                bs_window=720,
            ),
        ]

    anchor = DEV_ANCHORS.get(market, {"activity_s": 0.4, "churn_rho": -0.2})
    s_grid = sorted(set([0.0, float(anchor["activity_s"]), 0.4, 0.8, 1.2]))
    rho_grid = sorted(set([0.0, float(anchor["churn_rho"]), -0.2, -0.4]))
    drift_strength_grid = [0.0, 0.5, 1.0]
    drift_window_grid = [168]
    coupling_grid = [False, True]
    bs_window_grid = [720]

    out = []
    for s, rho, ds, dw, bc, bw in itertools.product(
        s_grid, rho_grid, drift_strength_grid, drift_window_grid, coupling_grid, bs_window_grid
    ):
        out.append(sim.PathCalibration(
            activity_s=float(s),
            churn_rho=float(rho),
            drift_strength=float(ds),
            drift_window=int(dw),
            bs_coupling=bool(bc),
            bs_window=int(bw),
        ))
    return out


def run_grid(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_root = Path(args.out_dir).expanduser().resolve() if args.out_dir else DEFAULT_OUT
    out_root.mkdir(parents=True, exist_ok=True)
    sim.K = int(args.paths)
    cal = sim.fit_calibration_once()
    id_to_name = cal.id_to_name
    study_id_to_name = {m: id_to_name[m] for m in sim.MARKETS}
    name_to_id = {v: k for k, v in study_id_to_name.items()}
    markets = [args.market] if args.market != "all" else [study_id_to_name[m] for m in sim.MARKETS]

    summary_rows = []
    best_rows = []
    progress_path = out_root / f"calibration_progress_{args.split}.csv"
    pd.DataFrame(columns=[
        "elapsed_min", "market", "market_index", "n_markets", "config_id", "n_configs",
        "global_config_index", "global_n_configs", "score"
    ]).to_csv(progress_path, index=False)
    all_cfg_counts = []
    for mkt in markets:
        cfgs0 = grid_for_market(mkt, full=args.full, dev_minimal=args.dev_minimal)
        if args.max_configs is not None:
            cfgs0 = cfgs0[:args.max_configs]
        all_cfg_counts.append(len(cfgs0))
    global_total = int(sum(all_cfg_counts))
    global_done = 0

    for market_idx, market in enumerate(markets, start=1):
        mid = name_to_id[market]
        cfgs = grid_for_market(market, full=args.full, dev_minimal=args.dev_minimal)
        if args.max_configs is not None:
            cfgs = cfgs[:args.max_configs]
        n_cfg = len(cfgs)
        market_out = out_root / market.replace("/", "_")
        market_out.mkdir(parents=True, exist_ok=True)
        for j, pc in enumerate(cfgs, start=1):
            global_done += 1
            cfg_start = time.time()
            if args.progress:
                elapsed = (time.time() - t0) / 60.0
                print(
                    f"[{elapsed:6.1f}m] market {market_idx}/{len(markets)} {market} | "
                    f"config {j}/{n_cfg} | global {global_done}/{global_total} | {asdict(pc)}",
                    flush=True,
                )
            detail = sim.simulate_one_market(
                mid,
                split=args.split,
                seed=args.seed + 10000 * j,
                cal=cal,
                n_origins=args.origins,
                stride=args.stride,
                progress=False,
                path_cal=pc,
            )
            metrics = metric_table(detail)
            score = scalar_score(metrics)
            label = f"cfg_{j:03d}"
            # Save immediately after every config, so interrupted long runs keep usable artifacts.
            detail.to_csv(market_out / f"{label}_origin_predictions.csv", index=False)
            metrics.to_csv(market_out / f"{label}_metrics.csv", index=False)
            cfg_meta = {
                "config_id": j,
                "score": score,
                "elapsed_min": (time.time() - t0) / 60.0,
                "config_runtime_sec": time.time() - cfg_start,
                **asdict(pc),
            }
            (market_out / f"{label}_config.json").write_text(json.dumps(cfg_meta, indent=2), encoding="utf-8")
            for _, r in metrics.iterrows():
                summary_rows.append({
                    "config_id": j,
                    "score": score,
                    **asdict(pc),
                    **r.to_dict(),
                })
            pd.DataFrame([{
                "elapsed_min": (time.time() - t0) / 60.0,
                "market": market,
                "market_index": market_idx,
                "n_markets": len(markets),
                "config_id": j,
                "n_configs": n_cfg,
                "global_config_index": global_done,
                "global_n_configs": global_total,
                "score": score,
            }]).to_csv(progress_path, mode="a", header=False, index=False)
            if args.progress:
                print(
                    f"        saved {market_out / f'{label}_metrics.csv'} | "
                    f"score={score:.6g} | cfg_runtime={(time.time() - cfg_start):.1f}s",
                    flush=True,
                )
        summ = pd.DataFrame([r for r in summary_rows if r["market"] == market])
        summ.to_csv(market_out / "grid_metrics_long.csv", index=False)
        ranked = (
            summ[["config_id", "score", "activity_s", "churn_rho", "drift_strength", "drift_window", "bs_coupling", "bs_window"]]
            .drop_duplicates()
            .sort_values("score")
        )
        ranked.to_csv(market_out / "grid_config_ranking.csv", index=False)
        best_id = int(ranked.iloc[0]["config_id"])
        best_rows.append({"market": market, **ranked.iloc[0].to_dict()})

    all_summary = pd.DataFrame(summary_rows)
    all_summary.to_csv(out_root / f"calibration_grid_metrics_{args.split}.csv", index=False)
    best = pd.DataFrame(best_rows)
    best.to_csv(out_root / f"calibration_grid_best_{args.split}.csv", index=False)
    (out_root / "calibration_run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    print("\nBest configuration per market:")
    print(best.to_string(index=False))
    print(f"\nWrote artifacts to: {out_root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validate", choices=["validate", "test"])
    ap.add_argument("--market", default="all", choices=["all", "CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"])
    ap.add_argument("--paths", type=int, default=150)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--origins", type=int, default=3, help="default smoke-test limit per market")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--full", action="store_true", help="run the recommended full grid")
    ap.add_argument("--dev-minimal", action="store_true", help="run dev-anchor s/rho crossed with drift and B-S coupling only")
    ap.add_argument("--max-configs", type=int, default=None, help="debug limit on number of grid configs")
    ap.add_argument("--out-dir", default=None, help="artifact directory; default is path_level_calibration_out")
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args()

    if (args.full or args.dev_minimal) and args.origins == 3:
        args.origins = None

    run_grid(args)


if __name__ == "__main__":
    main()
