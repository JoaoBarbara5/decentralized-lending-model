#!/usr/bin/env python3
"""Regenerate + plot the 24h path fans (frozen vs fed) for the Feb-2026 stress window, 3 markets.

Per market, one figure with a 4x2 grid:
  rows  = B ($M), S ($M), U (%), Supply APY (%)
  cols  = FROZEN covariates | FED (real) covariates
Each panel: MC median path, MC 90% band (5-95%), and the realized path.

Conversions (verified from data): loan = USDC/USDT, 6 decimals => X_$ = exp(logX)/1e6 (stablecoin ~ $1).
borrow_apr = exp(ln_rt)*curve(U)*SPY ; supply_apy = U*borrow_apr (simple, fee=0, matches the panel).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_frozen_vs_actual"
OUT.mkdir(exist_ok=True)
DEC = 1e6            # USDC/USDT 6 decimals -> tokens ~ dollars
K = 150
SEED = 20260711

# (display name, ORDER name, origin unix hour, supply (s, rho), borrow_activity_s, borrow_drift_strength)
# borrow factor = the walk-forward-selected value for the block containing each origin (crucial for
# calibrating the WBTC markets' borrow marginal; cbBTC needs none).
WINDOWS = [
    ("cbBTC/USDC", "CBBTC/USDC", 1770285600, (0.4, 0.0), 0.0, 0.0),
    ("WBTC/USDT", "WBTC/USDT", 1770260400, (0.4, -0.4), 0.8, 0.0),
    ("WBTC/USDC", "WBTC/USDC", 1770246000, (1.2, 0.0), 0.8, 0.0),
]
DEV_REST = dict(drift_strength=1.0, drift_window=168, drift_clip=0.08, bs_coupling=True,
                bs_window=720, dev_coupling_formula=True, constant_supply_direction=True)


def apply_dev_config():
    sim.BORROW_CT_BODY_W = 168; sim.BORROW_CT_TAIL_W = 672; sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010; sim.BORROW_TAIL_ALPHA = 0.10; sim.BORROW_R_BM = 1.6
    sim.BORROW_USE_TAIL_GLM = True
    sim.SUPPLY_SCALE_W_BY_MARKET = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}
    sim.INCLUDE_SUPPLY_ACCRUAL = True


def series_from_paths(logB, logS, rt):
    """(K, H+1) log/rate arrays -> dict of (K, H+1) series in display units."""
    B = np.exp(logB) / DEC                       # $ (millions applied later)
    S = np.exp(logS) / DEC
    U = np.clip(np.exp(logB - logS), 1e-6, 0.999)
    apr = np.exp(rt) * sim.irm_curve(U) * sim.SPY
    apy = U * apr                                # supply APY (simple, fee 0)
    return {"B ($M)": B / 1e6, "S ($M)": S / 1e6, "U (%)": U * 100.0, "Supply APY (%)": apy * 100.0}


def realized_series(cfull, o, H):
    idx = np.arange(o, o + H + 1)
    logB = cfull["logB"].to_numpy(float)[idx]
    logS = cfull["logS"].to_numpy(float)[idx]
    U = np.clip(np.exp(logB - logS), 1e-6, 0.999)
    apr = cfull["borrow_apr"].to_numpy(float)[idx]     # realized panel APR
    apy = U * apr
    return {"B ($M)": np.exp(logB) / DEC / 1e6, "S ($M)": np.exp(logS) / DEC / 1e6,
            "U (%)": U * 100.0, "Supply APY (%)": apy * 100.0}


def main():
    import datetime as dt
    apply_dev_config()
    cal = sim.fit_calibration_once()
    H = sim.H
    rows = ["B ($M)", "S ($M)", "U (%)", "Supply APY (%)"]
    for disp, ordname, hour, (s, rho), b_act, b_drift in WINDOWS:
        mid = sim.MARKETS[sim.ORDER.index(ordname)]
        cfull, bspans = sim.concat_splits("combined_features", mid, ["train", "validate", "test"])
        train_n = bspans["train"].stop
        hours = cfull["hour"].to_numpy()
        o = int(np.where(hours == hour)[0][0])
        pc = sim.PathCalibration(activity_s=s, churn_rho=rho, borrow_activity_s=b_act,
                                 borrow_drift_strength=b_drift, borrow_drift_window=168,
                                 borrow_drift_clip=0.08, **DEV_REST)
        print(f"[{disp}] origin idx={o} hour={hour} ({dt.datetime.fromtimestamp(hour, dt.UTC):%Y-%m-%d %H:%M}) "
              f"supply(s,rho)=({s},{rho}) borrow(bAct,bDrift)=({b_act},{b_drift})", flush=True)

        modes = {}
        for freeze in (True, False):
            sink = []
            sim.K = K
            sim.simulate_one_market(mid, split="test", seed=SEED, cal=cal, path_cal=pc,
                                    panel_splits=["train", "validate", "test"], train_boundary=train_n,
                                    origins_override=[o], freeze_exog=freeze, path_sink=sink)
            a = sink[0]
            modes["frozen" if freeze else "fed"] = series_from_paths(a["logB"], a["logS"], a["rt"])
        real = realized_series(cfull, o, H)

        fig, axes = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True, sharex=True)
        x = np.arange(H + 1)
        for ci, mode in enumerate(["frozen", "fed"]):
            for ri, key in enumerate(rows):
                ax = axes[ri, ci]
                paths = modes[mode][key]
                q05 = np.percentile(paths, 5, axis=0)
                q25 = np.percentile(paths, 25, axis=0)
                q50 = np.percentile(paths, 50, axis=0)
                q75 = np.percentile(paths, 75, axis=0)
                q95 = np.percentile(paths, 95, axis=0)
                col = "#1f77b4" if mode == "frozen" else "#2ca02c"
                ax.fill_between(x, q05, q95, color=col, alpha=0.18, label="MC 90%")
                ax.fill_between(x, q25, q75, color=col, alpha=0.30, label="MC 50%")
                ax.plot(x, q50, color=col, lw=2.0, label="MC median")
                ax.plot(x, real[key], color="black", lw=2.0, ls="--", label="realized")
                ax.grid(True, alpha=0.25)
                if ci == 0:
                    ax.set_ylabel(key)
                if ri == 0:
                    ax.set_title(f"{'FROZEN covariates' if mode == 'frozen' else 'FED (real) covariates'}")
                if ri == 3:
                    ax.set_xlabel("hour ahead")
        axes[0, 1].legend(frameon=False, fontsize=8, loc="best")
        fig.suptitle(f"{disp} — 24h forecast, {dt.datetime.fromtimestamp(hour, dt.UTC):%Y-%m-%d} stress window "
                     f"(K={K}, frozen vs fed covariates)", y=1.02, fontsize=12)
        fn = OUT / f"paths_{disp.replace('/', '_')}_{hour}.png"
        fig.savefig(fn, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {fn}", flush=True)


if __name__ == "__main__":
    main()
