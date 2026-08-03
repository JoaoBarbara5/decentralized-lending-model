#!/usr/bin/env python3
"""Walk-forward re-calibration of the BORROW-side path correctors (WBTC/USDT).

The supply-side grid re-cal (walk_forward_recalibration.py) fixed supply on test
(S PIT 0.05->0.27) but could not move borrow (B PIT ~1e-4) or U, because (s,rho)
are supply-only. The borrow divergence needs borrow-side path correctors.

Two correctors added to the model (per-channel, mirroring supply):
  * borrow_activity_s      : per-path lognormal multiplier on each channel's count
                             intensity (activity clustering / dispersion widening).
  * borrow_drift_strength  : cumulative Δlog B drift re-anchor onto recent realized drift.

Supply is HELD FIXED at the dev config (s=0.4, rho=-0.4, drift on, coupling W=720,
constant direction) so the borrow correctors are isolated. Same walk-forward scheme:
initial calibration on val, 2-week test blocks, 8-week rolling selection window,
K=50 selection / K=150 analysis. Scored on the B series (feasible cov90_B in
[.87,.93] & PIT_B>=.05, then min CRPS_B). Static baseline = borrow correctors OFF.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_borrow"
MARKET_NAME = "WBTC/USDT"
FREEZE_EXOG = False

COV_LO, COV_HI, PIT_MIN, INFEAS_PENALTY = 0.87, 0.93, 0.05, 10.0
WEEK, BLOCK, LOOKBACK = 168, 336, 1344

# Supply held fixed at each market's dev (s, rho); only borrow correctors are re-selected.
DEV_SUPPLY_SR = {"WBTC/USDT": (0.4, -0.4), "WBTC/USDC": (1.2, 0.0), "CBBTC/USDC": (0.4, 0.0)}
SUPPLY_SR = (0.4, -0.4)   # set per-market in main
DEV_REST = dict(drift_strength=1.0, drift_window=168, drift_clip=0.08, bs_coupling=True,
                bs_window=720, dev_coupling_formula=True, constant_supply_direction=True)


def apply_dev_config() -> None:
    sim.BORROW_CT_BODY_W = 168
    sim.BORROW_CT_TAIL_W = 672
    sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010
    sim.BORROW_TAIL_ALPHA = 0.10
    sim.BORROW_R_BM = 1.6
    sim.BORROW_USE_TAIL_GLM = True
    sim.SUPPLY_SCALE_W_BY_MARKET = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}
    sim.INCLUDE_SUPPLY_ACCRUAL = True


def make_pc(bs: float, bd: float):
    return sim.PathCalibration(borrow_activity_s=float(bs), borrow_drift_strength=float(bd),
                               borrow_drift_window=168, borrow_drift_clip=0.08,
                               activity_s=SUPPLY_SR[0], churn_rho=SUPPLY_SR[1], **DEV_REST)


def run_origins(mid, cal, origins, pc, k, train_n, seed):
    sim.K = int(k)
    return sim.simulate_one_market(mid, split="test", seed=seed, cal=cal, path_cal=pc,
                                   panel_splits=["train", "validate", "test"],
                                   train_boundary=train_n, origins_override=origins, freeze_exog=FREEZE_EXOG)


def summarise(detail):
    out = {}
    for s in ["B", "S", "U"]:
        g = detail[detail["series"] == s]
        if not len(g):
            continue
        pit = g["origin_pit"].to_numpy(float)
        out[s] = dict(n=int(len(g)), crps=float(g["origin_crps"].mean()),
                      cov90=float(g["origin_cov90"].mean()), ci=float(g["origin_ci90_half_width"].mean()),
                      bias=float(g["origin_bias_pct"].mean()),
                      pit_ks=float(kstest(pit, "uniform").pvalue) if len(pit) > 3 else float("nan"))
    return out


def score_on_B(detail):
    m = summarise(detail)
    b = m.get("B", {})
    feas = (COV_LO <= b.get("cov90", 0) <= COV_HI and b.get("pit_ks", 0) >= PIT_MIN)
    crps = b.get("crps", np.nan)
    return (crps if feas else crps + INFEAS_PENALTY), feas, m


def select_grid(mid, cal, origins, grid_bs, grid_bd, k_sel, train_n, seed, tag):
    print(f"\n  -- borrow grid [{tag}] on {len(origins)} origins, K={k_sel} --", flush=True)
    best, rows = None, []
    for bs in grid_bs:
        for bd in grid_bd:
            det = run_origins(mid, cal, origins, make_pc(bs, bd), k_sel, train_n, seed)
            sc, feas, m = score_on_B(det)
            b, u = m.get("B", {}), m.get("U", {})
            rows.append(dict(bs=bs, bd=bd, score=sc, feas=feas, crps_B=b.get("crps"),
                             cov90_B=b.get("cov90"), pit_B=b.get("pit_ks"),
                             cov90_U=u.get("cov90"), pit_U=u.get("pit_ks")))
            print(f"     bAct={bs:.1f} bDrift={bd:.1f} | score {sc:6.4f} feas {int(feas)} | "
                  f"B crps {b.get('crps',0):.4f} cov90 {b.get('cov90',0):.2f} PIT {b.get('pit_ks',0):.3f} | "
                  f"U cov90 {u.get('cov90',0):.2f} PIT {u.get('pit_ks',0):.3f}", flush=True)
            if best is None or sc < best[0]:
                best = (sc, bs, bd)
    print(f"  -> selected bAct={best[1]:.1f} bDrift={best[2]:.1f} (score {best[0]:.4f})", flush=True)
    return best[1], best[2], pd.DataFrame(rows)


def global_table(tag, detail):
    m = summarise(detail)
    df = pd.DataFrame([dict(config=tag, series=s, **v) for s, v in m.items()])
    print(f"\n==== {tag} — global test metrics ====", flush=True)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-sel", type=int, default=50)
    ap.add_argument("--k-eval", type=int, default=150)
    ap.add_argument("--sel-stride", type=int, default=72)
    ap.add_argument("--val-stride", type=int, default=96)
    ap.add_argument("--eval-stride", type=int, default=24)
    ap.add_argument("--grid-bs", default="0.0,0.4,0.8,1.2")
    ap.add_argument("--grid-bd", default="0.0,1.0")
    ap.add_argument("--seed", type=int, default=20260709)
    ap.add_argument("--market", default="WBTC/USDT")
    ap.add_argument("--freeze-exog", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    global OUT, MARKET_NAME, FREEZE_EXOG, SUPPLY_SR
    MARKET_NAME = args.market
    FREEZE_EXOG = args.freeze_exog
    SUPPLY_SR = DEV_SUPPLY_SR[MARKET_NAME]
    OUT = HERE / f"out_borrow_{MARKET_NAME.replace('/', '_')}_{'frozen' if FREEZE_EXOG else 'cond'}"
    OUT.mkdir(exist_ok=True)
    print(f"[mode] market={MARKET_NAME} freeze_exog={FREEZE_EXOG} supply(s,rho)={SUPPLY_SR}", flush=True)

    apply_dev_config()
    grid_bs = [float(x) for x in args.grid_bs.split(",")]
    grid_bd = [float(x) for x in args.grid_bd.split(",")]

    cal = sim.fit_calibration_once()
    mid = sim.MARKETS[sim.ORDER.index(MARKET_NAME)]   # study-market id (name can be non-unique)
    _, bspans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
    train_n = bspans["train"].stop
    val_lo, val_hi = bspans["validate"].start, bspans["validate"].stop
    test_lo, test_hi = bspans["test"].start, bspans["test"].stop
    print(f"[{MARKET_NAME}] train_n={train_n} val=[{val_lo},{val_hi}) test=[{test_lo},{test_hi})", flush=True)

    if args.smoke:
        grid_bs, grid_bd = [0.0, 0.8], [0.0, 1.0]
        args.k_sel, args.k_eval = 20, 20

    val_sel = list(range(val_lo, val_hi - sim.H, args.val_stride))
    if args.smoke:
        val_sel = val_sel[:6]
    b0, d0, val_tbl = select_grid(mid, cal, val_sel, grid_bs, grid_bd, args.k_sel, train_n, args.seed, "VAL init")
    val_tbl.to_csv(OUT / "val_initial_grid.csv", index=False)
    print(f"\n[INITIAL] borrow config_0 = (bAct={b0:.1f}, bDrift={d0:.1f})\n", flush=True)

    test_origins = list(range(test_lo, test_hi - sim.H, args.eval_stride))
    if args.smoke:
        test_origins = [o for o in test_origins if o < test_lo + BLOCK][:6]

    # STATIC = borrow correctors OFF (the delivered dev behaviour).
    print("==== STATIC baseline (borrow correctors OFF) ====", flush=True)
    static_detail = run_origins(mid, cal, test_origins, make_pc(0.0, 0.0), args.k_eval, train_n, args.seed + 1)
    static_detail["config"] = "static"
    static_g = global_table("STATIC (borrow off)", static_detail)

    print("\n==== RECAL walk-forward (borrow correctors, 2-week cycles, 8-week lookback) ====", flush=True)
    traj, recal_parts = [], []
    block_starts = list(range(test_lo, test_hi - sim.H, BLOCK))
    if args.smoke:
        block_starts = block_starts[:1]
    for bi, bstart in enumerate(block_starts, 1):
        bend = min(bstart + BLOCK, test_hi)
        blk = [o for o in test_origins if bstart <= o < bend]
        if not blk:
            continue
        lb = list(range(max(0, bstart - LOOKBACK), bstart - sim.H, args.sel_stride))
        if args.smoke:
            lb = lb[:6]
        print(f"\n[BLOCK {bi}/{len(block_starts)}] fc [{bstart},{bend}) ({len(blk)}) | lookback ({len(lb)})", flush=True)
        bs_b, bd_b, _ = select_grid(mid, cal, lb, grid_bs, grid_bd, args.k_sel, train_n, args.seed + 100 + bi, f"blk {bi}")
        det = run_origins(mid, cal, blk, make_pc(bs_b, bd_b), args.k_eval, train_n, args.seed + 200 + bi)
        det["config"] = "recal"; det["block"] = bi; det["sel_bAct"] = bs_b; det["sel_bDrift"] = bd_b
        recal_parts.append(det)
        traj.append(dict(block=bi, origin_start=bstart, sel_bAct=bs_b, sel_bDrift=bd_b))
        bm = summarise(det)
        print("  block fc: " + " | ".join(f"{k} cov90 {v['cov90']:.2f} PIT {v['pit_ks']:.3f}" for k, v in bm.items()), flush=True)

    recal_detail = pd.concat(recal_parts, ignore_index=True)
    recal_g = global_table("RECAL (borrow correctors)", recal_detail)

    traj_df = pd.DataFrame(traj)
    print("\n==== selected borrow-corrector trajectory ====", flush=True)
    print(traj_df.to_string(index=False), flush=True)
    print(f"\n(borrow config_0 from val = bAct={b0:.1f}, bDrift={d0:.1f})", flush=True)

    static_detail.to_csv(OUT / "static_origin_detail.csv", index=False)
    recal_detail.to_csv(OUT / "recal_origin_detail.csv", index=False)
    traj_df.to_csv(OUT / "recal_selection_trajectory.csv", index=False)
    pd.concat([static_g.assign(config="static"), recal_g.assign(config="recal")], ignore_index=True).to_csv(
        OUT / "static_vs_recal_global.csv", index=False)
    print(f"\nWrote artifacts to {OUT}", flush=True)


if __name__ == "__main__":
    main()
