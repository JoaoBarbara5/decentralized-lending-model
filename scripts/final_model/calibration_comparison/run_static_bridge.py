#!/usr/bin/env python3
"""Static bridge between the original paper and rolling recalibration.

Fixed component settings match the later rolling model. Parameters that rolling
reselects are initialized at the original paper's validation-selected static
values. Borrow activity/drift start at zero because the original static model
did not contain those corrections.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from scipy.stats import kstest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_static_bridge"
MARKETS = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
ORIGINAL_SELECTED = {
    "CBBTC/USDC": (0.4, -0.2),
    "WBTC/USDT": (1.2, 0.0),
    "WBTC/USDC": (1.2, -0.2),
}


def configure() -> None:
    sim.H = 24
    sim.K = 150
    sim.BORROW_CT_BODY_W = 168
    sim.BORROW_CT_TAIL_W = 672
    sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010
    sim.BORROW_TAIL_ALPHA = 0.10
    sim.BORROW_R_BM = 1.6
    sim.BORROW_USE_TAIL_GLM = True
    sim.SUPPLY_SCALE_W_BY_MARKET = {
        "CBBTC/USDC": 168,
        "WBTC/USDT": 336,
        "WBTC/USDC": 168,
    }
    sim.INCLUDE_SUPPLY_ACCRUAL = True


def path_config(market: str):
    activity, churn = ORIGINAL_SELECTED[market]
    return sim.PathCalibration(
        activity_s=activity,
        churn_rho=churn,
        drift_strength=1.0,
        drift_window=168,
        drift_clip=0.08,
        bs_coupling=True,
        bs_window=720,
        dev_coupling_formula=True,
        constant_supply_direction=True,
        borrow_activity_s=0.0,
        borrow_drift_strength=0.0,
        borrow_drift_window=168,
        borrow_drift_clip=0.08,
    )


def metrics(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (market, series), g in detail.groupby(["market", "series"], sort=False):
        rows.append({
            "market": market,
            "series": series,
            "n": len(g),
            "crps": g.origin_crps.mean(),
            "cov90": g.origin_cov90.mean(),
            "ci90_half_width": g.origin_ci90_half_width.mean(),
            "median_bias_pct": g.origin_bias_pct.mean(),
            "pit_ks_p": kstest(g.origin_pit, "uniform").pvalue,
        })
    order_m = {m: i for i, m in enumerate(MARKETS)}
    order_s = {"B": 0, "S": 1, "U": 2}
    ans = pd.DataFrame(rows)
    ans["_m"] = ans.market.map(order_m)
    ans["_s"] = ans.series.map(order_s)
    return ans.sort_values(["_m", "_s"]).drop(columns=["_m", "_s"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure()
    cal = sim.fit_calibration_once()
    for split in ["validate", "test"]:
        parts = []
        for i, market in enumerate(MARKETS):
            mid = sim.MARKETS[sim.ORDER.index(market)]
            parts.append(sim.simulate_one_market(
                mid,
                split,
                130123 + i * 1000,
                cal,
                stride=24,
                path_cal=path_config(market),
            ))
        detail = pd.concat(parts, ignore_index=True)
        table = metrics(detail)
        detail.to_csv(OUT / f"static_bridge_{split}_origin_detail.csv", index=False)
        table.to_csv(OUT / f"static_bridge_{split}_metrics.csv", index=False)
        print(f"\n{split.upper()}\n{table.to_string(index=False)}", flush=True)

    manifest = {
        "paths": 150,
        "seed": 130123,
        "origin_stride": 24,
        "fixed_component_configuration": {
            "borrow_body_count_window": 168,
            "borrow_tail_count_window": 672,
            "borrow_body_mark_window": 336,
            "borrow_nb_dispersion": 1.6,
            "borrow_tail_glm": True,
            "supply_scale_windows": sim.SUPPLY_SCALE_W_BY_MARKET,
            "supply_accrual": True,
        },
        "original_selected_rolling_parameters": ORIGINAL_SELECTED,
        "path_configs": {m: asdict(path_config(m)) for m in MARKETS},
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
