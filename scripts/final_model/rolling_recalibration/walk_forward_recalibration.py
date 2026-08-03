#!/usr/bin/env python3
"""Walk-forward re-calibration of the joint model on ONE market (WBTC/USDT).

Motivation: on test, the static (train-fit / val-calibrated) config's calibration
diverges on some markets. This harness periodically RE-RUNS THE PATH-LEVEL GRID
(activity clustering s, churn rho) on a trailing window and checks whether adapting
those choices around the divergence recovers calibration.

Design (grid-only; NO parametric re-fit):
  * Parametric layer (borrow/supply GLMs, Ridge mu, GPD, NB r) is fit ONCE on TRAIN
    and frozen (fit_calibration_once).
  * Initial config: grid selected on VALIDATION (as in the thesis).
  * Test is walked in 2-week (336h) blocks. Before each block, the (s, rho) grid is
    RE-SELECTED on the trailing 8-week (1344h) window, strictly past-only.
  * Everything else in the path config (drift re-anchor, B-S coupling W=720,
    constant direction) is held at the dev values; only (s, rho) is re-selected.
  * Selection uses K=50 paths; the reported block forecasts use K=150.

Baselines emitted:
  * STATIC  : the val-selected config held fixed across all of test (the thesis run).
  * RECAL   : the 2-week walk-forward re-selection.

Outputs (./out): global B/S/U metric table (static vs recal, thesis-comparable),
the per-block selected-(s,rho) trajectory, and per-origin detail. Verbose prints.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

HERE = Path(__file__).resolve().parent
MODEL_CAL = HERE.parent / "model_calibration"
sys.path.insert(0, str(MODEL_CAL))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

MARKET_NAME = "WBTC/USDT"
FREEZE_EXOG = False   # set from --freeze-exog: freeze exogenous drivers at origin (forecasting test)

# ---- final component configuration with deterministic supply accrual ----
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

# Path components held fixed while (s, rho) is re-selected.
BASE_PC = dict(drift_strength=1.0, drift_window=168, drift_clip=0.08,
               bs_coupling=True, bs_window=720, dev_coupling_formula=True,
               constant_supply_direction=True)

# Feasibility band (dev criterion): cov90 in [.87,.93] and PIT-KS >= .05 on B and S.
COV_LO, COV_HI, PIT_MIN, INFEAS_PENALTY = 0.87, 0.93, 0.05, 10.0

WEEK = 168
BLOCK = 2 * WEEK        # 2-week re-cal cycle
LOOKBACK = 8 * WEEK     # 8-week selection window


def make_pc(s: float, rho: float) -> "sim.PathCalibration":
    return sim.PathCalibration(activity_s=float(s), churn_rho=float(rho), **BASE_PC)


def run_origins(mid: str, cal, origins: list[int], pc, k: int, train_n: int, seed: int) -> pd.DataFrame:
    sim.K = int(k)
    return sim.simulate_one_market(
        mid, split="test", seed=seed, cal=cal, path_cal=pc,
        panel_splits=["train", "validate", "test"], train_boundary=train_n,
        origins_override=origins, freeze_exog=FREEZE_EXOG,
    )


def summarise(detail: pd.DataFrame) -> dict:
    out = {}
    for s in ["B", "S", "U"]:
        g = detail[detail["series"] == s]
        if not len(g):
            continue
        pit = g["origin_pit"].to_numpy(float)
        out[s] = dict(
            n=int(len(g)),
            crps=float(g["origin_crps"].mean()),
            cov90=float(g["origin_cov90"].mean()),
            ci=float(g["origin_ci90_half_width"].mean()),
            bias=float(g["origin_bias_pct"].mean()),
            pit_ks=float(kstest(pit, "uniform").pvalue) if len(pit) > 3 else float("nan"),
        )
    return out


def score_config(detail: pd.DataFrame) -> tuple[float, bool, dict]:
    m = summarise(detail)
    b, s = m.get("B", {}), m.get("S", {})
    crps = b.get("crps", np.nan) + s.get("crps", np.nan)
    feas = (COV_LO <= b.get("cov90", 0) <= COV_HI and COV_LO <= s.get("cov90", 0) <= COV_HI
            and b.get("pit_ks", 0) >= PIT_MIN and s.get("pit_ks", 0) >= PIT_MIN)
    return (crps if feas else crps + INFEAS_PENALTY), feas, m


def select_grid(mid: str, cal, origins: list[int], grid_s, grid_rho, k_sel: int,
                train_n: int, seed: int, tag: str) -> tuple[float, float, pd.DataFrame]:
    print(f"\n  -- grid selection [{tag}] on {len(origins)} origins, K={k_sel} --", flush=True)
    rows = []
    best = None
    for s in grid_s:
        for rho in grid_rho:
            det = run_origins(mid, cal, origins, make_pc(s, rho), k_sel, train_n, seed)
            sc, feas, m = score_config(det)
            rows.append(dict(s=s, rho=rho, score=sc, feasible=feas,
                             crps_B=m.get("B", {}).get("crps", np.nan),
                             crps_S=m.get("S", {}).get("crps", np.nan),
                             cov90_B=m.get("B", {}).get("cov90", np.nan),
                             cov90_S=m.get("S", {}).get("cov90", np.nan),
                             pit_B=m.get("B", {}).get("pit_ks", np.nan),
                             pit_S=m.get("S", {}).get("pit_ks", np.nan)))
            print(f"     s={s:.1f} rho={rho:+.1f} | score {sc:6.4f} feas {int(feas)} | "
                  f"crpsB {rows[-1]['crps_B']:.4f} crpsS {rows[-1]['crps_S']:.4f} "
                  f"cov90 B/S {rows[-1]['cov90_B']:.2f}/{rows[-1]['cov90_S']:.2f} "
                  f"PIT B/S {rows[-1]['pit_B']:.2f}/{rows[-1]['pit_S']:.2f}", flush=True)
            if best is None or sc < best[0]:
                best = (sc, s, rho)
    tbl = pd.DataFrame(rows)
    print(f"  -> selected s={best[1]:.1f} rho={best[2]:+.1f} (score {best[0]:.4f})", flush=True)
    return best[1], best[2], tbl


def global_table(tag: str, detail: pd.DataFrame) -> pd.DataFrame:
    m = summarise(detail)
    rows = [dict(config=tag, series=s, **v) for s, v in m.items()]
    df = pd.DataFrame(rows)
    print(f"\n==== {tag} — global test metrics ====", flush=True)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-sel", type=int, default=50)
    ap.add_argument("--k-eval", type=int, default=150)
    ap.add_argument("--sel-stride", type=int, default=72, help="origin stride within selection windows")
    ap.add_argument("--val-stride", type=int, default=96, help="origin stride for the initial val calibration")
    ap.add_argument("--eval-stride", type=int, default=24, help="forecast origin stride (24 = independent)")
    ap.add_argument("--grid-s", default="0.0,0.4,0.8,1.2")
    ap.add_argument("--grid-rho", default="0.0,-0.2,-0.4,-0.6")
    ap.add_argument("--seed", type=int, default=20260709)
    ap.add_argument("--market", default="WBTC/USDT", help="market to run the supply-grid re-cal on")
    ap.add_argument("--freeze-exog", action="store_true", help="freeze exogenous drivers at origin (forecasting test)")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 1 test block, 2-cell grid")
    args = ap.parse_args()

    global OUT, MARKET_NAME, FREEZE_EXOG
    MARKET_NAME = args.market
    FREEZE_EXOG = args.freeze_exog
    tag = "frozen" if FREEZE_EXOG else "cond"
    OUT = HERE / f"out_{MARKET_NAME.replace('/', '_')}_{tag}"
    OUT.mkdir(exist_ok=True)
    print(f"[mode] freeze_exog={FREEZE_EXOG} (exogenous drivers {'FROZEN at origin' if FREEZE_EXOG else 'teacher-forced from real path'})", flush=True)

    apply_dev_config()
    grid_s = [float(x) for x in args.grid_s.split(",")]
    grid_rho = [float(x) for x in args.grid_rho.split(",")]

    cal = sim.fit_calibration_once()
    mid = sim.MARKETS[sim.ORDER.index(MARKET_NAME)]   # study-market id (name can be non-unique in metadata)

    # Full-panel spans (indices align with simulate_one_market's internal concat).
    _, bspans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
    train_n = bspans["train"].stop
    val_lo, val_hi = bspans["validate"].start, bspans["validate"].stop
    test_lo, test_hi = bspans["test"].start, bspans["test"].stop
    print(f"[{MARKET_NAME}] train_n={train_n} val=[{val_lo},{val_hi}) test=[{test_lo},{test_hi}) "
          f"(test {test_hi - test_lo}h ~ {(test_hi-test_lo)/WEEK:.0f}w)", flush=True)

    if args.smoke:
        grid_s, grid_rho = [0.0, 0.4], [-0.4]
        args.k_sel, args.k_eval = 20, 20

    # ---- initial calibration on VALIDATION ----
    val_sel = list(range(val_lo, val_hi - sim.H, args.val_stride))
    if args.smoke:
        val_sel = val_sel[:6]
    s0, r0, val_tbl = select_grid(mid, cal, val_sel, grid_s, grid_rho, args.k_sel, train_n, args.seed, "VAL init")
    val_tbl.to_csv(OUT / "val_initial_grid.csv", index=False)
    print(f"\n[INITIAL] config_0 = (s={s0:.1f}, rho={r0:+.1f}) from validation\n", flush=True)

    # ---- test forecast origins ----
    test_origins = list(range(test_lo, test_hi - sim.H, args.eval_stride))
    if args.smoke:
        test_origins = [o for o in test_origins if o < test_lo + BLOCK][:6]

    # ---- STATIC baseline: config_0 held fixed across test ----
    print("==== STATIC baseline (config_0 fixed on test) ====", flush=True)
    static_detail = run_origins(mid, cal, test_origins, make_pc(s0, r0), args.k_eval, train_n, args.seed + 1)
    static_detail["config"] = "static"
    static_g = global_table("STATIC", static_detail)

    # ---- RECAL: 2-week walk-forward, re-select (s,rho) on trailing 8w ----
    print("\n==== RECAL walk-forward (2-week cycles, 8-week lookback) ====", flush=True)
    traj = []
    recal_parts = []
    block_starts = list(range(test_lo, test_hi - sim.H, BLOCK))
    if args.smoke:
        block_starts = block_starts[:1]
    for bi, bstart in enumerate(block_starts, 1):
        bend = min(bstart + BLOCK, test_hi)
        blk_origins = [o for o in test_origins if bstart <= o < bend]
        if not blk_origins:
            continue
        lb_lo = max(0, bstart - LOOKBACK)
        lb_origins = list(range(lb_lo, bstart - sim.H, args.sel_stride))
        if args.smoke:
            lb_origins = lb_origins[:6]
        print(f"\n[BLOCK {bi}/{len(block_starts)}] test origins [{bstart},{bend}) "
              f"({len(blk_origins)} fc) | lookback [{lb_lo},{bstart}) ({len(lb_origins)} sel)", flush=True)
        s_b, r_b, _ = select_grid(mid, cal, lb_origins, grid_s, grid_rho, args.k_sel, train_n,
                                  args.seed + 100 + bi, f"block {bi}")
        det = run_origins(mid, cal, blk_origins, make_pc(s_b, r_b), args.k_eval, train_n, args.seed + 200 + bi)
        det["config"] = "recal"
        det["block"] = bi
        det["sel_s"] = s_b
        det["sel_rho"] = r_b
        recal_parts.append(det)
        traj.append(dict(block=bi, origin_start=bstart, sel_s=s_b, sel_rho=r_b))
        bm = summarise(det)
        print(f"  block {bi} forecast: " + " | ".join(
            f"{k} cov90 {v['cov90']:.2f} PIT {v['pit_ks']:.2f} CRPS {v['crps']:.4f}" for k, v in bm.items()), flush=True)

    recal_detail = pd.concat(recal_parts, ignore_index=True)
    recal_g = global_table("RECAL", recal_detail)

    # ---- persist ----
    traj_df = pd.DataFrame(traj)
    print("\n==== selected (s, rho) trajectory ====", flush=True)
    print(traj_df.to_string(index=False), flush=True)
    print(f"\n(config_0 from val = s={s0:.1f}, rho={r0:+.1f})", flush=True)

    static_detail.to_csv(OUT / "static_origin_detail.csv", index=False)
    recal_detail.to_csv(OUT / "recal_origin_detail.csv", index=False)
    traj_df.to_csv(OUT / "recal_selection_trajectory.csv", index=False)
    comp = pd.concat([static_g.assign(config="static"), recal_g.assign(config="recal")], ignore_index=True)
    comp.to_csv(OUT / "static_vs_recal_global.csv", index=False)
    print(f"\nWrote artifacts to {OUT}", flush=True)


if __name__ == "__main__":
    main()
