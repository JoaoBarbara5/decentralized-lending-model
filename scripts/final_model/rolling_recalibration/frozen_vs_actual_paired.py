#!/usr/bin/env python3
"""Paired frozen-vs-actual-covariate forecasts under ONE fixed config, same origins/seed.

For each market we run the SAME fixed calibration components (per-market dev supply s,rho;
borrow correctors off; coupling natural W=720; drift/constant-direction on) twice over the
same test origins with the same seed: once with covariates FROZEN at origin (forecasting),
once with the REAL covariate paths (conditional). The only difference is the exogenous
feed, so the two 24h-ahead intervals are directly comparable per origin.

Outputs a paired per-origin CSV (frozen vs actual quantiles + obs) and the top-divergence
windows per market/series (largest |q50_frozen - q50_actual|), focused on the failing markets.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_frozen_vs_actual"
OUT.mkdir(exist_ok=True)

MARKETS = ["cbBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
DEV_SUPPLY_SR = {"cbBTC/USDC": (0.4, 0.0), "WBTC/USDT": (0.4, -0.4), "WBTC/USDC": (1.2, 0.0)}
DEV_REST = dict(drift_strength=1.0, drift_window=168, drift_clip=0.08, bs_coupling=True,
                bs_window=720, dev_coupling_formula=True, constant_supply_direction=True)
K_EVAL = 150
SEED = 20260711


def apply_dev_config():
    sim.BORROW_CT_BODY_W = 168; sim.BORROW_CT_TAIL_W = 672; sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010; sim.BORROW_TAIL_ALPHA = 0.10; sim.BORROW_R_BM = 1.6
    sim.BORROW_USE_TAIL_GLM = True
    sim.SUPPLY_SCALE_W_BY_MARKET = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}
    sim.INCLUDE_SUPPLY_ACCRUAL = True


def run(mid, cal, origins, pc, train_n, seed, freeze):
    sim.K = K_EVAL
    d = sim.simulate_one_market(mid, split="test", seed=seed, cal=cal, path_cal=pc,
                                panel_splits=["train", "validate", "test"], train_boundary=train_n,
                                origins_override=origins, freeze_exog=freeze)
    d["mode"] = "frozen" if freeze else "actual"
    return d


def main():
    apply_dev_config()
    cal = sim.fit_calibration_once()
    all_paired = []
    for name in MARKETS:
        mid = sim.MARKETS[sim.ORDER.index(name if name != "cbBTC/USDC" else "CBBTC/USDC")]
        s, rho = DEV_SUPPLY_SR[name]
        pc = sim.PathCalibration(activity_s=s, churn_rho=rho, **DEV_REST)
        _, bspans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
        train_n = bspans["train"].stop
        test_lo, test_hi = bspans["test"].start, bspans["test"].stop
        origins = list(range(test_lo, test_hi - sim.H, 24))
        print(f"[{name}] test origins={len(origins)} supply(s,rho)={(s,rho)}", flush=True)
        df = run(mid, cal, origins, pc, train_n, SEED, freeze=True)
        da = run(mid, cal, origins, pc, train_n, SEED, freeze=False)
        # pair on (origin_hour, series)
        keep = ["origin_hour", "series", "obs", "q05", "q25", "q50", "q75", "q95", "origin_crps"]
        m = df[keep].merge(da[keep], on=["origin_hour", "series"], suffixes=("_frozen", "_actual"))
        m["market"] = name
        m["q50_gap"] = (m["q50_frozen"] - m["q50_actual"]).abs()
        m["crps_gap"] = m["origin_crps_frozen"] - m["origin_crps_actual"]   # >0 => actual sharper/closer
        all_paired.append(m)
    paired = pd.concat(all_paired, ignore_index=True)
    paired.to_csv(OUT / "frozen_vs_actual_paired.csv", index=False)

    print("\n==== top frozen-vs-actual divergence windows (by |q50 gap|), failing markets & U ====", flush=True)
    for name in ["WBTC/USDT", "WBTC/USDC"]:
        for ser in ["U", "B"]:
            g = paired[(paired.market == name) & (paired.series == ser)].nlargest(3, "q50_gap")
            for _, r in g.iterrows():
                print(f"  {name:10s} {ser} hour={int(r.origin_hour)} | q50 frozen {r.q50_frozen:+.4f} "
                      f"actual {r.q50_actual:+.4f} (gap {r.q50_gap:.4f}) | obs {r.obs_frozen:+.4f} | "
                      f"CRPS frozen {r.origin_crps_frozen:.4f} actual {r.origin_crps_actual:.4f}", flush=True)
    # global CRPS frozen vs actual per market/series (how much drivers help)
    print("\n==== mean CRPS: frozen vs actual (driver value) ====", flush=True)
    agg = paired.groupby(["market", "series"]).agg(
        crps_frozen=("origin_crps_frozen", "mean"), crps_actual=("origin_crps_actual", "mean")).reset_index()
    agg["frozen_minus_actual"] = agg.crps_frozen - agg.crps_actual
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    print(f"\nWrote {OUT / 'frozen_vs_actual_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
