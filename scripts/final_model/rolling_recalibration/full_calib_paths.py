#!/usr/bin/env python3
"""Fully-calibrated 24h path fans (frozen vs fed), 3 markets x {stress, calm} windows.

For each window we apply the FULL walk-forward-selected config for the block containing the
origin: supply (s, rho) from the supply recal trajectory, borrow (bAct, bDrift) from the borrow
recal trajectory, plus the natural B<->S coupling. Frozen vs fed covariates, K=150, 4x2 grid
(B $M, S $M, U %, Supply APY %) x (frozen, fed), each panel: MC median + 90% band + realized.
Stress window = Feb-2026 event; calm window = a pre-crash low-activity point for comparison.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_full_calib"; OUT.mkdir(exist_ok=True)
DEC, K, SEED, BLK = 1e6, 150, 20260711, 336
DEV_REST = dict(drift_strength=1.0, drift_window=168, drift_clip=0.08, bs_coupling=True,
                bs_window=720, dev_coupling_formula=True, constant_supply_direction=True)

# name, ORDER name, dir tag, {stress, calm} unix hours, supply-dev fallback (s,rho)
MARKETS = [
    ("cbBTC/USDC", "CBBTC/USDC", "CBBTC_USDC", {"stress": 1770285600, "calm": 1766916000}, (0.4, 0.0)),
    ("WBTC/USDT", "WBTC/USDT", "WBTC_USDT", {"stress": 1770260400, "calm": 1766631600}, (0.4, -0.4)),
    ("WBTC/USDC", "WBTC/USDC", "WBTC_USDC", {"stress": 1770246000, "calm": 1768604400}, (1.2, 0.0)),
]


def apply_dev_config():
    sim.BORROW_CT_BODY_W = 168; sim.BORROW_CT_TAIL_W = 672; sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010; sim.BORROW_TAIL_ALPHA = 0.10; sim.BORROW_R_BM = 1.6
    sim.BORROW_USE_TAIL_GLM = True
    sim.SUPPLY_SCALE_W_BY_MARKET = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}
    sim.INCLUDE_SUPPLY_ACCRUAL = True


def lookup_block(csv, o, cols, default):
    p = HERE / csv
    if not p.exists():
        return default
    t = pd.read_csv(p)
    b = t[(t.origin_start <= o) & (o < t.origin_start + BLK)]
    row = b.iloc[0] if len(b) else t.iloc[(t.origin_start - o).abs().argmin()]
    return tuple(float(row[c]) for c in cols)


def series_from_paths(logB, logS, rt):
    B = np.exp(logB) / DEC; S = np.exp(logS) / DEC
    U = np.clip(np.exp(logB - logS), 1e-6, 0.999)
    apy = U * (np.exp(rt) * sim.irm_curve(U) * sim.SPY)
    return {"B ($M)": B / 1e6, "S ($M)": S / 1e6, "U (%)": U * 100, "Supply APY (%)": apy * 100}


def realized(cfull, o, H):
    idx = np.arange(o, o + H + 1)
    lB = cfull["logB"].to_numpy(float)[idx]; lS = cfull["logS"].to_numpy(float)[idx]
    U = np.clip(np.exp(lB - lS), 1e-6, 0.999); apy = U * cfull["borrow_apr"].to_numpy(float)[idx]
    return {"B ($M)": np.exp(lB) / DEC / 1e6, "S ($M)": np.exp(lS) / DEC / 1e6, "U (%)": U * 100, "Supply APY (%)": apy * 100}


def main():
    import datetime as dt
    apply_dev_config()
    cal = sim.fit_calibration_once()
    H = sim.H; rows = ["B ($M)", "S ($M)", "U (%)", "Supply APY (%)"]
    for disp, ordname, tag, hours, sup_dev in MARKETS:
        mid = sim.MARKETS[sim.ORDER.index(ordname)]
        cfull, bspans = sim.concat_splits("combined_features", mid, ["train", "validate", "test"])
        train_n = bspans["train"].stop; hh = cfull["hour"].to_numpy()
        for kind, hour in hours.items():
            o = int(np.where(hh == hour)[0][0])
            s, rho = lookup_block(f"out_{tag}_frozen/recal_selection_trajectory.csv", o, ["sel_s", "sel_rho"], sup_dev)
            bact, bdrift = lookup_block(f"out_borrow_{tag}_frozen/recal_selection_trajectory.csv", o, ["sel_bAct", "sel_bDrift"], (0.0, 0.0))
            pc = sim.PathCalibration(activity_s=s, churn_rho=rho, borrow_activity_s=bact, borrow_drift_strength=bdrift,
                                     borrow_drift_window=168, borrow_drift_clip=0.08, **DEV_REST)
            print(f"[{disp}/{kind}] o={o} {dt.datetime.fromtimestamp(hour, dt.UTC):%Y-%m-%d} | "
                  f"full config s={s} rho={rho} bAct={bact} bDrift={bdrift}", flush=True)
            modes = {}
            for freeze in (True, False):
                sink = []; sim.K = K
                sim.simulate_one_market(mid, "test", SEED, cal, path_cal=pc, panel_splits=["train", "validate", "test"],
                                        train_boundary=train_n, origins_override=[o], freeze_exog=freeze, path_sink=sink)
                a = sink[0]; modes["frozen" if freeze else "fed"] = series_from_paths(a["logB"], a["logS"], a["rt"])
            real = realized(cfull, o, H)
            fig, axes = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True, sharex=True)
            x = np.arange(H + 1)
            for ci, mode in enumerate(["frozen", "fed"]):
                col = "#1f77b4" if mode == "frozen" else "#2ca02c"
                for ri, key in enumerate(rows):
                    ax = axes[ri, ci]; pth = modes[mode][key]
                    q = np.percentile(pth, [5, 25, 50, 75, 95], axis=0)
                    ax.fill_between(x, q[0], q[4], color=col, alpha=0.18, label="MC 90%")
                    ax.fill_between(x, q[1], q[3], color=col, alpha=0.30, label="MC 50%")
                    ax.plot(x, q[2], color=col, lw=2, label="MC median")
                    ax.plot(x, real[key], "k--", lw=2, label="realized")
                    ax.grid(True, alpha=0.25)
                    if ci == 0: ax.set_ylabel(key)
                    if ri == 0: ax.set_title("FROZEN covariates" if mode == "frozen" else "FED (real) covariates")
                    if ri == 3: ax.set_xlabel("hour ahead")
            axes[0, 1].legend(frameon=False, fontsize=8)
            fig.suptitle(f"{disp} — {kind.upper()} window {dt.datetime.fromtimestamp(hour, dt.UTC):%Y-%m-%d} "
                         f"| full calib s={s:.1f} rho={rho:+.1f} bAct={bact:.1f} bDrift={bdrift:.1f} (K={K})", y=1.02)
            fn = OUT / f"paths_{tag}_{kind}_{hour}.png"; fig.savefig(fn, dpi=200, bbox_inches="tight"); plt.close(fig)
            print(f"  wrote {fn}", flush=True)


if __name__ == "__main__":
    main()
