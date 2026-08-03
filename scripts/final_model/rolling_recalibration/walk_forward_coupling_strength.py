#!/usr/bin/env python3
"""FINAL try (WBTC/USDT): calibrate the B<->S coupling STRENGTH to tighten the ratio U.

The fundamental signals are corrected (supply via its grid; borrow via the clustering
corrector). U = B/S is a PRODUCT, not an independent dynamic, so it cannot be rescaled on
its own. The only coherent lever is the B<->S DEPENDENCE: a variance-preserving copula
that adjusts Cov(B,S) while leaving the B and S marginals untouched.

Run 3 varied the coupling WINDOW (re-estimating rho_bs) and capped out. This run instead
sweeps the coupling STRENGTH kappa: rho_eff = clip(kappa * rho_bs_est, +-0.98). kappa>1
imposes more B<->S cancellation than the (heavy-tail-biased, low) trailing estimate reads,
narrowing U. Grid (borrow_activity_s x kappa), supply fixed at dev, scored on U with B/S
guards. The trailing rho_bs estimate is logged per block for the imposed-vs-estimated
disclosure. STATIC = delivered dev (borrow off, kappa=1).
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

OUT = HERE / "out_coupling_kappa"
OUT.mkdir(exist_ok=True)
MARKET_NAME = "WBTC/USDT"

COV_LO, COV_HI, PIT_MIN, PENALTY = 0.87, 0.93, 0.05, 10.0
B_COV_LO, B_COV_HI, B_PIT_MIN = 0.85, 0.95, 0.03
WEEK, BLOCK, LOOKBACK = 168, 336, 1344

DEV_FIXED = dict(activity_s=0.4, churn_rho=-0.4, drift_strength=1.0, drift_window=168,
                 drift_clip=0.08, bs_coupling=True, bs_window=720, dev_coupling_formula=True,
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


def make_pc(b_act: float, kappa: float):
    return sim.PathCalibration(borrow_activity_s=float(b_act), coupling_strength=float(kappa), **DEV_FIXED)


def trailing_rho_bs(cfull, sfull, o, w=720):
    lo = max(1, o - w)
    bl = cfull["logB"].to_numpy(float)
    ba = pd.to_numeric(cfull["borrow_apr"], errors="coerce").ffill().fillna(0.0).to_numpy(float)
    bi = np.diff(bl[lo - 1:o]) - ba[lo:o] * sim.DT
    si = sfull["net_mark"].fillna(0.0).to_numpy(float)[lo:o]
    ok = np.isfinite(bi) & np.isfinite(si)
    if ok.sum() >= 48 and bi[ok].std() > 1e-12 and si[ok].std() > 1e-12:
        return float(np.clip(np.corrcoef(bi[ok], si[ok])[0, 1], -0.8, 0.8))
    return 0.0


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
    return (u.get("crps", np.nan) if (u_feas and b_guard) else u.get("crps", np.nan) + PENALTY), (u_feas and b_guard), m


def select_grid(mid, cal, origins, grid_b, grid_k, k_sel, train_n, seed, tag):
    print(f"\n  -- kappa grid [{tag}] on {len(origins)} origins, K={k_sel} --", flush=True)
    best, rows = None, []
    for ba in grid_b:
        for kp in grid_k:
            det = run_origins(mid, cal, origins, make_pc(ba, kp), k_sel, train_n, seed)
            sc, feas, m = score_on_U(det)
            b, u = m.get("B", {}), m.get("U", {})
            rows.append(dict(b_act=ba, kappa=kp, score=sc, feas=feas, crps_U=u.get("crps"),
                             cov90_U=u.get("cov90"), pit_U=u.get("pit_ks"),
                             cov90_B=b.get("cov90"), pit_B=b.get("pit_ks")))
            print(f"     bAct={ba:.1f} k={kp:.1f} | score {sc:6.4f} feas {int(feas)} | "
                  f"U crps {u.get('crps',0):.4f} cov90 {u.get('cov90',0):.2f} PIT {u.get('pit_ks',0):.3f} | "
                  f"B cov90 {b.get('cov90',0):.2f} PIT {b.get('pit_ks',0):.3f}", flush=True)
            if best is None or sc < best[0]:
                best = (sc, ba, kp)
    print(f"  -> selected bAct={best[1]:.1f} kappa={best[2]:.1f} (score {best[0]:.4f})", flush=True)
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
    ap.add_argument("--grid-bact", default="0.4,0.8,1.2")
    ap.add_argument("--grid-kappa", default="1.0,1.5,2.0,3.0")
    ap.add_argument("--seed", type=int, default=20260710)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    apply_dev_config()
    grid_b = [float(x) for x in args.grid_bact.split(",")]
    grid_k = [float(x) for x in args.grid_kappa.split(",")]

    cal = sim.fit_calibration_once()
    name_to_id = {v: k for k, v in cal.id_to_name.items()}
    mid = name_to_id[MARKET_NAME]
    cfull, bspans = sim.concat_splits("combined_features", mid, ["train", "validate", "test"])
    sfull, _ = sim.concat_splits("supply_features", mid, ["train", "validate", "test"])
    train_n = bspans["train"].stop
    val_lo, val_hi = bspans["validate"].start, bspans["validate"].stop
    test_lo, test_hi = bspans["test"].start, bspans["test"].stop
    print(f"[{MARKET_NAME}] train_n={train_n} val=[{val_lo},{val_hi}) test=[{test_lo},{test_hi})", flush=True)

    if args.smoke:
        grid_b, grid_k = [0.8], [1.0, 3.0]
        args.k_sel, args.k_eval = 20, 20

    val_sel = list(range(val_lo, val_hi - sim.H, args.val_stride))
    if args.smoke:
        val_sel = val_sel[:6]
    b0, k0, val_tbl = select_grid(mid, cal, val_sel, grid_b, grid_k, args.k_sel, train_n, args.seed, "VAL init")
    val_tbl.to_csv(OUT / "val_initial_grid.csv", index=False)
    print(f"\n[INITIAL] config_0 = (bAct={b0:.1f}, kappa={k0:.1f})\n", flush=True)

    test_origins = list(range(test_lo, test_hi - sim.H, args.eval_stride))
    if args.smoke:
        test_origins = [o for o in test_origins if o < test_lo + BLOCK][:6]

    print("==== STATIC baseline (delivered dev: borrow off, kappa=1) ====", flush=True)
    static_detail = run_origins(mid, cal, test_origins, make_pc(0.0, 1.0), args.k_eval, train_n, args.seed + 1)
    static_detail["config"] = "static"
    static_g = global_table("STATIC (dev)", static_detail)

    print("\n==== RECAL walk-forward (bAct x kappa, target U, 2-week / 8-week) ====", flush=True)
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
        rho_est = trailing_rho_bs(cfull, sfull, bstart, 720)
        print(f"\n[BLOCK {bi}/{len(block_starts)}] fc [{bstart},{bend}) ({len(blk)}) | lookback ({len(lb)}) | "
              f"trailing rho_bs_est={rho_est:+.3f}", flush=True)
        ba_b, kp_b, _ = select_grid(mid, cal, lb, grid_b, grid_k, args.k_sel, train_n, args.seed + 100 + bi, f"blk {bi}")
        det = run_origins(mid, cal, blk, make_pc(ba_b, kp_b), args.k_eval, train_n, args.seed + 200 + bi)
        det["config"] = "recal"; det["block"] = bi; det["sel_bAct"] = ba_b; det["sel_kappa"] = kp_b
        recal_parts.append(det)
        traj.append(dict(block=bi, origin_start=bstart, sel_bAct=ba_b, sel_kappa=kp_b,
                         rho_bs_est=rho_est, rho_eff=float(np.clip(kp_b * rho_est, -0.98, 0.98))))
        bm = summarise(det)
        print("  block fc: " + " | ".join(f"{k} cov90 {v['cov90']:.2f} PIT {v['pit_ks']:.3f}" for k, v in bm.items()), flush=True)

    recal_detail = pd.concat(recal_parts, ignore_index=True)
    recal_g = global_table("RECAL (bAct x kappa, target U)", recal_detail)

    traj_df = pd.DataFrame(traj)
    print("\n==== selected (bAct, kappa) trajectory + coupling disclosure ====", flush=True)
    print(traj_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    print(f"\n(config_0 from val = bAct={b0:.1f}, kappa={k0:.1f})", flush=True)

    static_detail.to_csv(OUT / "static_origin_detail.csv", index=False)
    recal_detail.to_csv(OUT / "recal_origin_detail.csv", index=False)
    traj_df.to_csv(OUT / "recal_selection_trajectory.csv", index=False)
    pd.concat([static_g.assign(config="static"), recal_g.assign(config="recal")], ignore_index=True).to_csv(
        OUT / "static_vs_recal_global.csv", index=False)
    print(f"\nWrote artifacts to {OUT}", flush=True)


if __name__ == "__main__":
    main()
