#!/usr/bin/env python3
"""Exact development-model evaluator for the locked joint configuration.

Purpose
-------
This script is a bridge/audit runner: it evaluates the final development
configuration from /Users/joao.barbara/ude_claude using the actual dev modules.
It is intentionally separate from the reconstructed repo-native simulator.

Why this exists
---------------
The repo-native simulator can impose the same high-level path hyperparameters,
but it does not yet reproduce every fitted subcomponent exactly. This script
therefore recovers the complete dev configuration -- including borrow fitting,
regularization, dispersion settings, supply windows, drift re-anchor, and
B-S coupling -- without silently approximating them.

This is not self-contained: it imports ude_claude modules. Porting these exact
mechanics into the final repository remains a separate weekend cleanup task.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DEV_ROOT = Path("/Users/joao.barbara/ude_claude")
JOINT = DEV_ROOT / "joint_model"
SUPPLY = DEV_ROOT / "supply_study"
BORROW = DEV_ROOT / "borrow_jumps"

# Preserve dev import resolution: joint_model first, then supply_study, then borrow_jumps.
for p in [BORROW, SUPPLY, JOINT]:
    sys.path.insert(0, str(p))

import joint_sim as J  # noqa: E402
import test_eval as TE  # noqa: E402
import run_grid as G  # noqa: E402
import v1b  # noqa: E402
import v1d3  # noqa: E402
from joint_coupled import rho_series  # noqa: E402


SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DEFAULT = SCRIPT_DIR / "dev_exact_config_out"

# Final/report-facing dev deliverable: B+S marginal optimal config.
W_RHO = 720
RHO_BSOPT = {"cbBTC/USDC": 0.0, "WBTC/USDT": -0.4, "WBTC/USDC": -0.2}
S_BSOPT = {"cbBTC/USDC": 0.4, "WBTC/USDT": 0.0, "WBTC/USDC": 1.2}


def rows_to_df(rows: dict[str, list[dict]]) -> pd.DataFrame:
    out = []
    for series, rs in rows.items():
        for r in rs:
            q = dict(r)
            q["series"] = series
            out.append(q)
    return pd.DataFrame(out)


def run_exact(panels, mm, bm, tm, rBm, lo_key, e_lo, e_hi, bfull, seed, progress=False):
    rows = {"B": [], "S": [], "U": []}
    origins_rows = []
    for i, mid in enumerate(J.DENSE):
        full, n_tr, n_val, net, psi, W = panels[mid]
        nm = TE.DENSE[mid]
        sup = dict(
            W=W,
            mm=mm,
            ca=v1b.fit_active(full, lo_key[mid], TE.CA_C[nm]),
            p0=v1d3.mix_resid(full, lo_key[mid], mm),
            rtmin=float(full["ln_rt"].min()) - 0.5,
            rtmax=float(full["ln_rt"].max()) + 0.5,
        )
        bor = J.borrow_market(mid, i, bm, tm, bfull[mid])
        ra = rho_series(full, bfull[mid], W_RHO)
        rng = np.random.default_rng(seed + i)
        oB = {"B": [], "S": [], "U": []}
        sB = {"B": [], "S": [], "U": []}
        n_orig = len(range(e_lo[mid], e_hi[mid] - J.H, J.H))
        for oi, o in enumerate(range(e_lo[mid], e_hi[mid] - J.H, J.H), start=1):
            if progress:
                print(f"[{nm}] origin {oi}/{n_orig}", flush=True)
            dB, dS = J.joint_origin(
                o,
                sup,
                bor,
                bm,
                rBm,
                S_BSOPT[nm],
                RHO_BSOPT[nm],
                net,
                full,
                bfull[mid],
                rng,
                rho_bs=float(ra[o]),
            )
            yB = float(full["logB"].to_numpy()[o + J.H] - full["logB"].to_numpy()[o])
            yS = float(full["logS"].to_numpy()[o + J.H] - full["logS"].to_numpy()[o])
            sim_map = {"B": dB, "S": dS, "U": dB - dS}
            obs_map = {"B": yB, "S": yS, "U": yB - yS}
            for k in ["B", "S", "U"]:
                sB[k].append(sim_map[k])
                oB[k].append(obs_map[k])
                q = np.quantile(sim_map[k], [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
                origins_rows.append({
                    "market": nm,
                    "origin_idx": oi,
                    "origin_hour": int(full["hour"].to_numpy()[o]) if "hour" in full.columns else int(o),
                    "series": k,
                    "obs": obs_map[k],
                    "q05": q[0],
                    "q10": q[1],
                    "q25": q[2],
                    "q50": q[3],
                    "q75": q[4],
                    "q90": q[5],
                    "q95": q[6],
                    "pit": float((sim_map[k] <= obs_map[k]).mean()),
                })
        for k in ["B", "S", "U"]:
            r = J.battery(oB[k], sB[k])
            r["market"] = nm
            rows[k].append(r)
    return rows_to_df(rows), pd.DataFrame(origins_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validate", choices=["validate", "test", "both"])
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    panels = {mid: TE.prep_all(mid) for mid in J.DENSE}
    mm_tr = TE.fit_pooled_mu_at(panels, {mid: panels[mid][1] for mid in J.DENSE})
    mm_tv = TE.fit_pooled_mu_at(panels, {mid: panels[mid][2] for mid in J.DENSE})

    tr, va, te = G.load("train"), G.load("validate"), G.load("test")
    bfull = {
        mid: pd.concat([tr[mid], va[mid], te[mid]], ignore_index=True)
        .sort_values("hour")
        .reset_index(drop=True)
        for mid in J.DENSE
    }
    for mid in J.DENSE:
        num = bfull[mid].select_dtypes(include=[np.number]).columns
        bfull[mid][num] = bfull[mid][num].ffill().fillna(0.0)

    n_tr = {mid: panels[mid][1] for mid in J.DENSE}
    n_val = {mid: panels[mid][2] for mid in J.DENSE}
    n_all = {mid: len(panels[mid][0]) for mid in J.DENSE}

    run_meta = {
        "source": "ude_claude exact dev modules",
        "dev_root": str(DEV_ROOT),
        "locked_config": {
            "W_RHO": W_RHO,
            "RHO_BSOPT": RHO_BSOPT,
            "S_BSOPT": S_BSOPT,
            "borrow_model": "run_grid C1_pooled_pooled frozen selected from leaderboard",
            "supply_scale_windows": "TE.WBEST",
            "supply_activity_C": "TE.CA_C",
            "supply_drift_reanchor": "v1e.WD_ANCHOR=168, LAM_ANCHOR=1.0, CLIP_ANCHOR=0.08",
            "supply_accrual": "not present in exact ude_claude joint_sim.py",
        },
        "radical_mechanism_changes": [],
        "non_self_contained": True,
    }
    (out / "dev_exact_run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    if args.split in ("validate", "both"):
        bm_v, tm_v, rBmv, _ = J.borrow_fit(tr)
        metrics, origins = run_exact(panels, mm_tr, bm_v, tm_v, rBmv, n_tr, n_tr, n_val, bfull, 7, args.progress)
        metrics.to_csv(out / "dev_exact_metrics_validate.csv", index=False)
        origins.to_csv(out / "dev_exact_origin_predictions_validate.csv", index=False)
        print("\nVALIDATE")
        print(metrics.sort_values(["market", "series"]).to_string(index=False))

    if args.split in ("test", "both"):
        trv = {mid: pd.concat([tr[mid], va[mid]], ignore_index=True) for mid in J.DENSE}
        bm_t, tm_t, rBmt, _ = J.borrow_fit(trv)
        metrics, origins = run_exact(panels, mm_tv, bm_t, tm_t, rBmt, n_val, n_val, n_all, bfull, 99, args.progress)
        metrics.to_csv(out / "dev_exact_metrics_test.csv", index=False)
        origins.to_csv(out / "dev_exact_origin_predictions_test.csv", index=False)
        print("\nTEST")
        print(metrics.sort_values(["market", "series"]).to_string(index=False))

    print(f"\nWrote artifacts to: {out}")


if __name__ == "__main__":
    main()
