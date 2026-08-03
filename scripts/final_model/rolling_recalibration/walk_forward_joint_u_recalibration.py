#!/usr/bin/env python3
"""Walk-forward re-calibration targeting U (WBTC/USDT): borrow-clustering x coupling-window.

Prior runs: supply grid fixed S; borrow clustering fixed the B marginal but *over-widened*
U (U over-covered, PIT still rejected). U is a JOINT quantity:
    Var(dlnU) = Var(dlnB) + Var(dlnS) - 2 Cov(dlnB, dlnS).
Borrow clustering raises Var(B); the B<->S coupling raises Cov(B,S) (narrows U). So U needs
the interacting PAIR. This harness holds supply at dev and re-selects, per 2-week block:
    * borrow_activity_s  (per-channel borrow count clustering -> fixes B, widens U)
    * bs_window          (the EXISTING rolling-coupling window -> narrows U)
scored on U (feasible cov90_U in [.87,.93] & PIT_U>=.05) with a B guard (cov90_B in [.85,.95]
& PIT_B>=.03), min CRPS_U. STATIC = delivered dev (borrow off, coupling W=720). Same scheme:
val init, 2-week test blocks, 8-week lookback, K=50 select / 150 analyse.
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

OUT = HERE / "out_joint_u"
OUT.mkdir(exist_ok=True)
MARKET_NAME = "WBTC/USDT"

COV_LO, COV_HI, PIT_MIN, PENALTY = 0.87, 0.93, 0.05, 10.0
B_COV_LO, B_COV_HI, B_PIT_MIN = 0.85, 0.95, 0.03
WEEK, BLOCK, LOOKBACK = 168, 336, 1344

# Supply fixed at dev; borrow drift off (prior run showed it hurt); vary bAct and coupling window.
DEV_FIXED = dict(activity_s=0.4, churn_rho=-0.4, drift_strength=1.0, drift_window=168,
                 drift_clip=0.08, bs_coupling=True, dev_coupling_formula=True,
                 constant_supply_direction=True, borrow_drift_strength=0.0,
                 borrow_drift_window=168, borrow_drift_clip=0.08)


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


def make_pc(b_act: float, w_rho: int):
    return sim.PathCalibration(borrow_activity_s=float(b_act), bs_window=int(w_rho), **DEV_FIXED)


def run_origins(mid, cal, origins, pc, k, train_n, seed):
    sim.K = int(k)
    return sim.simulate_one_market(mid, split="test", seed=seed, cal=cal, path_cal=pc,
                                   panel_splits=["train", "validate", "test"],
                                   train_boundary=train_n, origins_override=origins)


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


def score_on_U(detail):
    m = summarise(detail)
    b, u = m.get("B", {}), m.get("U", {})
    u_feas = COV_LO <= u.get("cov90", 0) <= COV_HI and u.get("pit_ks", 0) >= PIT_MIN
    b_guard = B_COV_LO <= b.get("cov90", 0) <= B_COV_HI and b.get("pit_ks", 0) >= B_PIT_MIN
    crps = u.get("crps", np.nan)
    feas = u_feas and b_guard
    return (crps if feas else crps + PENALTY), feas, m


def select_grid(mid, cal, origins, grid_b, grid_w, k_sel, train_n, seed, tag):
    print(f"\n  -- joint-U grid [{tag}] on {len(origins)} origins, K={k_sel} --", flush=True)
    best, rows = None, []
    for ba in grid_b:
        for wr in grid_w:
            det = run_origins(mid, cal, origins, make_pc(ba, wr), k_sel, train_n, seed)
            sc, feas, m = score_on_U(det)
            b, u = m.get("B", {}), m.get("U", {})
            rows.append(dict(b_act=ba, w_rho=wr, score=sc, feas=feas,
                             crps_U=u.get("crps"), cov90_U=u.get("cov90"), pit_U=u.get("pit_ks"),
                             cov90_B=b.get("cov90"), pit_B=b.get("pit_ks")))
            print(f"     bAct={ba:.1f} Wrho={wr:4d} | score {sc:6.4f} feas {int(feas)} | "
                  f"U crps {u.get('crps',0):.4f} cov90 {u.get('cov90',0):.2f} PIT {u.get('pit_ks',0):.3f} | "
                  f"B cov90 {b.get('cov90',0):.2f} PIT {b.get('pit_ks',0):.3f}", flush=True)
            if best is None or sc < best[0]:
                best = (sc, ba, wr)
    print(f"  -> selected bAct={best[1]:.1f} Wrho={best[2]} (score {best[0]:.4f})", flush=True)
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
    ap.add_argument("--grid-bact", default="0.0,0.4,0.8,1.2")
    ap.add_argument("--grid-wrho", default="168,336,720")
    ap.add_argument("--seed", type=int, default=20260710)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    apply_dev_config()
    grid_b = [float(x) for x in args.grid_bact.split(",")]
    grid_w = [int(x) for x in args.grid_wrho.split(",")]

    cal = sim.fit_calibration_once()
    name_to_id = {v: k for k, v in cal.id_to_name.items()}
    mid = name_to_id[MARKET_NAME]
    _, bspans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
    train_n = bspans["train"].stop
    val_lo, val_hi = bspans["validate"].start, bspans["validate"].stop
    test_lo, test_hi = bspans["test"].start, bspans["test"].stop
    print(f"[{MARKET_NAME}] train_n={train_n} val=[{val_lo},{val_hi}) test=[{test_lo},{test_hi})", flush=True)

    if args.smoke:
        grid_b, grid_w = [0.0, 0.8], [168, 720]
        args.k_sel, args.k_eval = 20, 20

    val_sel = list(range(val_lo, val_hi - sim.H, args.val_stride))
    if args.smoke:
        val_sel = val_sel[:6]
    b0, w0, val_tbl = select_grid(mid, cal, val_sel, grid_b, grid_w, args.k_sel, train_n, args.seed, "VAL init")
    val_tbl.to_csv(OUT / "val_initial_grid.csv", index=False)
    print(f"\n[INITIAL] config_0 = (bAct={b0:.1f}, Wrho={w0})\n", flush=True)

    test_origins = list(range(test_lo, test_hi - sim.H, args.eval_stride))
    if args.smoke:
        test_origins = [o for o in test_origins if o < test_lo + BLOCK][:6]

    # STATIC = delivered dev: borrow correctors off, coupling window 720.
    print("==== STATIC baseline (delivered dev: borrow off, Wrho=720) ====", flush=True)
    static_detail = run_origins(mid, cal, test_origins, make_pc(0.0, 720), args.k_eval, train_n, args.seed + 1)
    static_detail["config"] = "static"
    static_g = global_table("STATIC (dev)", static_detail)

    print("\n==== RECAL walk-forward (bAct x Wrho, target U, 2-week / 8-week) ====", flush=True)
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
        ba_b, wr_b, _ = select_grid(mid, cal, lb, grid_b, grid_w, args.k_sel, train_n, args.seed + 100 + bi, f"blk {bi}")
        det = run_origins(mid, cal, blk, make_pc(ba_b, wr_b), args.k_eval, train_n, args.seed + 200 + bi)
        det["config"] = "recal"; det["block"] = bi; det["sel_bAct"] = ba_b; det["sel_Wrho"] = wr_b
        recal_parts.append(det)
        traj.append(dict(block=bi, origin_start=bstart, sel_bAct=ba_b, sel_Wrho=wr_b))
        bm = summarise(det)
        print("  block fc: " + " | ".join(f"{k} cov90 {v['cov90']:.2f} PIT {v['pit_ks']:.3f}" for k, v in bm.items()), flush=True)

    recal_detail = pd.concat(recal_parts, ignore_index=True)
    recal_g = global_table("RECAL (bAct x Wrho, target U)", recal_detail)

    traj_df = pd.DataFrame(traj)
    print("\n==== selected (bAct, Wrho) trajectory ====", flush=True)
    print(traj_df.to_string(index=False), flush=True)
    print(f"\n(config_0 from val = bAct={b0:.1f}, Wrho={w0})", flush=True)

    static_detail.to_csv(OUT / "static_origin_detail.csv", index=False)
    recal_detail.to_csv(OUT / "recal_origin_detail.csv", index=False)
    traj_df.to_csv(OUT / "recal_selection_trajectory.csv", index=False)
    pd.concat([static_g.assign(config="static"), recal_g.assign(config="recal")], ignore_index=True).to_csv(
        OUT / "static_vs_recal_global.csv", index=False)
    print(f"\nWrote artifacts to {OUT}", flush=True)


if __name__ == "__main__":
    main()
