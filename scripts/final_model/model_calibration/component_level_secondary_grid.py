#!/usr/bin/env python3
"""Secondary component-level grid around fixed path-level calibration.

Purpose
-------
The first path-level grid tunes path corrections on top of locally calibrated
component models. This script keeps the selected path-level configuration fixed
per market and searches a small set of component-specification choices that were
known to differ between the local component calibration and the final/champion
model family.

It intentionally writes artifacts after every market/config pair so the first
fit can be inspected immediately and interrupted runs remain usable.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kstest

import calibrated_joint_sim as sim

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SCRIPT_DIR / "component_level_secondary_grid_out"

# ---- Component grid: intentionally small but covers the main non-path-level divergences. ----
DEFAULT_COMPONENT_GRID = {
    "BORROW_CT_BODY_W": [168, 336, 672],
    "BORROW_CT_TAIL_W": [336, 672],
    "BORROW_R_BM": [1.0, 1.3, 1.6],
    "BORROW_USE_TAIL_GLM": [False, True],
    "constant_supply_direction": [False, True],
}

# ---- Path-level grid placeholders.
# Replace these once the current path-level run finishes, or provide a JSON file
# with --path-config-json. Lists are accepted, so the same script can later grid
# path-level values too without structural changes.
DEFAULT_PATH_GRID_BY_MARKET: dict[str, dict[str, list[Any]]] = {
    # Per-market subgrids for the four path-level calibration components,
    # centered on the PIT-valid champions from the corrected full path grid.
    # The remaining component-level choices are crossed with these below.
    "CBBTC/USDC": {
        "activity_s": [0.4],
        "churn_rho": [-0.2, 0.0],
        "drift_strength": [1.0],
        "bs_coupling": [True],
        "drift_window": [168],
        "drift_clip": [0.08],
        "bs_window": [720],
        "dev_coupling_formula": [True],
    },
    "WBTC/USDT": {
        "activity_s": [1.2, 0.4],
        "churn_rho": [0.0],
        "drift_strength": [1.0],
        "bs_coupling": [True],
        "drift_window": [168],
        "drift_clip": [0.08],
        "bs_window": [720],
        "dev_coupling_formula": [True],
    },
    "WBTC/USDC": {
        "activity_s": [1.2],
        "churn_rho": [-0.2, 0.0],
        "drift_strength": [1.0],
        "bs_coupling": [True],
        "drift_window": [168],
        "drift_clip": [0.08],
        "bs_window": [720],
        "dev_coupling_formula": [True],
    },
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


def selection_score(metrics: pd.DataFrame) -> float:
    """Constraint-aware score; lower is better.

    This is for ranking only. It prioritizes U but penalizes PIT failures on any
    B/S/U series, avoiding the earlier issue where S could fail while U looked good.
    """
    u = metrics[metrics["series"] == "U"]
    if len(u) == 0:
        u = metrics
    u_crps = float(u["crps"].mean())
    u_cov_penalty = float(np.mean(np.abs(u["cov90"].to_numpy(float) - 0.90)))
    pit_fail_count = int((metrics["pit_ks_p"].to_numpy(float) <= 0.05).sum())
    width = float(u["ci90_half_width"].mean())
    return u_crps + 0.50 * u_cov_penalty + 0.05 * pit_fail_count + 0.01 * width


def load_path_grid(path: str | None) -> dict[str, dict[str, list[Any]]]:
    if path is None:
        return DEFAULT_PATH_GRID_BY_MARKET
    raw = json.loads(Path(path).read_text())
    out: dict[str, dict[str, list[Any]]] = {}
    for market, cfg in raw.items():
        out[market] = {k: (v if isinstance(v, list) else [v]) for k, v in cfg.items()}
    return out


def expand_path_configs(market: str, path_grid_by_market: dict[str, dict[str, list[Any]]]) -> list[sim.PathCalibration]:
    grid = path_grid_by_market[market]
    keys = [
        "activity_s", "churn_rho", "drift_strength", "drift_window", "drift_clip",
        "bs_coupling", "bs_window", "dev_coupling_formula",
    ]
    missing = [k for k in keys if k not in grid]
    if missing:
        raise ValueError(f"Missing path-grid keys for {market}: {missing}")
    out = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        kw = dict(zip(keys, vals))
        out.append(sim.PathCalibration(
            activity_s=float(kw["activity_s"]),
            churn_rho=float(kw["churn_rho"]),
            drift_strength=float(kw["drift_strength"]),
            drift_window=int(kw["drift_window"]),
            drift_clip=float(kw["drift_clip"]),
            bs_coupling=bool(kw["bs_coupling"]),
            bs_window=int(kw["bs_window"]),
            dev_coupling_formula=bool(kw["dev_coupling_formula"]),
            # This is set per component config below; do not hard-code here.
            constant_supply_direction=False,
        ))
    return out


def component_configs() -> list[dict[str, Any]]:
    keys = list(DEFAULT_COMPONENT_GRID.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(DEFAULT_COMPONENT_GRID[k] for k in keys))]


def apply_component_config(cfg: dict[str, Any]) -> None:
    sim.BORROW_CT_BODY_W = int(cfg["BORROW_CT_BODY_W"])
    sim.BORROW_CT_TAIL_W = int(cfg["BORROW_CT_TAIL_W"])
    sim.BORROW_R_BM = float(cfg["BORROW_R_BM"])
    sim.BORROW_USE_TAIL_GLM = bool(cfg["BORROW_USE_TAIL_GLM"])
    # Fixed corrected choices.
    sim.INCLUDE_SUPPLY_ACCRUAL = True
    sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.01
    sim.BORROW_TAIL_ALPHA = 0.10
    sim.SUPPLY_ACTIVE_EPS = 1e-4
    sim.SUPPLY_SCALE_W_BY_MARKET = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}


def run(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_root = Path(args.out_dir).expanduser().resolve() if args.out_dir else DEFAULT_OUT
    out_root.mkdir(parents=True, exist_ok=True)
    sim.K = int(args.paths)

    path_grid = load_path_grid(args.path_config_json)
    comp_cfgs = component_configs()

    # Build execution list first for transparent progress accounting.
    market_names = [args.market] if args.market != "all" else list(path_grid.keys())
    tasks = []
    for comp_i, ccfg in enumerate(comp_cfgs, start=1):
        for market in market_names:
            for path_i, pc0 in enumerate(expand_path_configs(market, path_grid), start=1):
                pc = replace(pc0, constant_supply_direction=bool(ccfg["constant_supply_direction"]))
                tasks.append((comp_i, ccfg, market, path_i, pc))
    if args.max_tasks is not None:
        tasks = tasks[: int(args.max_tasks)]

    progress_path = out_root / f"secondary_grid_progress_{args.split}.csv"
    pd.DataFrame(columns=[
        "elapsed_min", "task_index", "n_tasks", "component_id", "market", "path_id", "score"
    ]).to_csv(progress_path, index=False)

    all_summary = []
    cal_cache_key = None
    cal = None

    for task_i, (comp_i, ccfg, market, path_i, pc) in enumerate(tasks, start=1):
        start = time.time()
        # Refit train components only when component config changes.
        comp_key = json.dumps({k: ccfg[k] for k in ccfg if k != "constant_supply_direction"}, sort_keys=True)
        if comp_key != cal_cache_key:
            apply_component_config(ccfg)
            print(f"\nRefitting component config {comp_i}/{len(comp_cfgs)}: {ccfg}", flush=True)
            cal = sim.fit_calibration_once()
            cal_cache_key = comp_key
        assert cal is not None
        # Restrict name lookup to the three study markets; metadata contains
        # other markets with overlapping names.
        name_to_id = {cal.id_to_name[m]: m for m in sim.MARKETS}
        mid = name_to_id[market]

        label = f"comp_{comp_i:03d}__path_{path_i:03d}"
        market_out = out_root / market.replace("/", "_")
        market_out.mkdir(parents=True, exist_ok=True)
        print(
            f"[{(time.time()-t0)/60:.1f}m] task {task_i}/{len(tasks)} | {market} | {label} | "
            f"paths={args.paths} stride={args.stride} origins={args.origins} | {asdict(pc)}",
            flush=True,
        )
        detail = sim.simulate_one_market(
            mid,
            split=args.split,
            seed=int(args.seed) + 100000 * comp_i + 1000 * path_i,
            cal=cal,
            n_origins=args.origins,
            stride=args.stride,
            progress=False,
            path_cal=pc,
        )
        metrics = metric_table(detail)
        score = selection_score(metrics)

        detail.to_csv(market_out / f"{label}_origin_predictions.csv", index=False)
        metrics.to_csv(market_out / f"{label}_metrics.csv", index=False)
        meta = {
            "component_id": comp_i,
            "path_id": path_i,
            "score": score,
            "runtime_sec": time.time() - start,
            "component_config": ccfg,
            "path_config": asdict(pc),
            "fixed_choices": {
                "INCLUDE_SUPPLY_ACCRUAL": True,
                "BORROW_BODY_MARK_W": 336,
                "BORROW_BODY_ALPHA": 0.01,
                "BORROW_TAIL_ALPHA": 0.10,
                "SUPPLY_ACTIVE_EPS": 1e-4,
                "SUPPLY_SCALE_W_BY_MARKET": sim.SUPPLY_SCALE_W_BY_MARKET,
            },
        }
        (market_out / f"{label}_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        for _, r in metrics.iterrows():
            all_summary.append({
                "component_id": comp_i,
                "path_id": path_i,
                "score": score,
                **ccfg,
                **asdict(pc),
                **r.to_dict(),
            })
        pd.DataFrame([{
            "elapsed_min": (time.time() - t0) / 60.0,
            "task_index": task_i,
            "n_tasks": len(tasks),
            "component_id": comp_i,
            "market": market,
            "path_id": path_i,
            "score": score,
        }]).to_csv(progress_path, mode="a", header=False, index=False)
        print(f"        saved {market_out / f'{label}_metrics.csv'} | score={score:.6g} | runtime={time.time()-start:.1f}s", flush=True)

    summary = pd.DataFrame(all_summary)
    summary.to_csv(out_root / f"secondary_grid_metrics_{args.split}.csv", index=False)
    if not summary.empty:
        rank_cols = [
            "market", "component_id", "path_id", "score",
            "BORROW_CT_BODY_W", "BORROW_CT_TAIL_W", "BORROW_R_BM", "BORROW_USE_TAIL_GLM",
            "constant_supply_direction", "activity_s", "churn_rho", "drift_strength", "bs_coupling",
        ]
        ranked = summary[rank_cols].drop_duplicates().sort_values(["market", "score"])
        ranked.to_csv(out_root / f"secondary_grid_ranking_{args.split}.csv", index=False)
        best = ranked.groupby("market", as_index=False).head(1)
        best.to_csv(out_root / f"secondary_grid_best_{args.split}.csv", index=False)
        print("\nBest so far:")
        print(best.to_string(index=False))
    (out_root / "secondary_grid_run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"\nWrote artifacts to: {out_root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validate", choices=["validate", "test"])
    ap.add_argument("--market", default="all", choices=["all", "CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"])
    ap.add_argument("--paths", type=int, default=150)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--origins", type=int, default=None, help="None means all origins; use a small number for smoke tests")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--max-tasks", type=int, default=None, help="run only first N market/config tasks for immediate smoke feedback")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--path-config-json", default=None, help="optional per-market path grid JSON; values may be scalars or lists")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
