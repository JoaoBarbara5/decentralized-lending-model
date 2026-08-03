#!/usr/bin/env python3
"""Model (rolling-recal, frozen) vs a random-walk / persistence baseline on the test set.

Forecast target = 24h log-change of B, S, U (as stored in recal_origin_detail.csv). Persistence /
random-walk baseline: forecast the change as 0 with an empirical innovation band = the training
distribution of 24h log-changes (unconditional; for a log-change target this is the RW forecast).
'rate' = borrow APR implied by the utilization forecast at the origin's rate-at-target r0 (held
fixed): apr = r0*curve(U0*exp(dlogU))*SPY -> a monotone reparametrisation of U in economic units
(coverage/PIT mirror U by construction; CRPS/CI/bias are in rate units, %). NO model re-run.

Both model and baseline metrics are computed with the SAME functions from the 7 saved quantiles,
so the comparison is apples-to-apples (model CRPS cross-checked vs the file's origin_crps).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

LEVELS = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
QCOLS = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
MK = [("CBBTC/USDC", "CBBTC_USDC"), ("WBTC/USDT", "WBTC_USDT"), ("WBTC/USDC", "WBTC_USDC")]


def metrics(Q, obs):
    """Q: (N,7) sorted quantiles at LEVELS, obs: (N,). Identical for model & baseline."""
    q05, q50, q95 = Q[:, 0], Q[:, 3], Q[:, 6]
    cov90 = float(np.mean((obs >= q05) & (obs <= q95)))
    ci90 = float(np.mean((q95 - q05) / 2))
    bias = float(np.mean(q50 - obs))
    # CRPS ~ integral of quantile score 2*pinball over alpha (trapezoid on the 7 levels)
    QS = np.stack([2 * (LEVELS[j] - (obs < Q[:, j]).astype(float)) * (obs - Q[:, j]) for j in range(7)], 1)  # (N,7)
    crps = float(np.mean(np.trapezoid(QS, LEVELS, axis=1) / (LEVELS[-1] - LEVELS[0])))
    pit = np.array([np.interp(obs[i], Q[i], LEVELS) for i in range(len(obs))])
    ks = float(kstest(pit, "uniform").pvalue) if len(pit) > 3 else float("nan")
    return dict(crps=crps, cov90=cov90, ci90=ci90, pit_ks=ks, bias=bias)


def main():
    rows = []
    for disp, tag in MK:
        d = pd.read_csv(HERE / f"out_{tag}_frozen/recal_origin_detail.csv")
        mid = sim.MARKETS[sim.ORDER.index(disp)]
        c, bs = sim.concat_splits("combined_features", mid, ["train", "validate", "test"])
        hh = c["hour"].to_numpy()
        lB, lS, lr = c["logB"].to_numpy(float), c["logS"].to_numpy(float), c["ln_rt"].to_numpy(float)
        hist = slice(0, bs["test"].start)                       # train+val history for the RW band
        lU = lB - lS
        chg = {"B": lB[hist][24:] - lB[hist][:-24],
               "S": lS[hist][24:] - lS[hist][:-24],
               "U": lU[hist][24:] - lU[hist][:-24]}
        for ser in ["B", "S", "U"]:
            g = d[d.series == ser].copy()
            obs = g.obs.to_numpy(float)
            Qm = g[QCOLS].to_numpy(float)
            mm = metrics(Qm, obs)
            band = np.quantile(chg[ser][np.isfinite(chg[ser])], LEVELS)     # RW empirical band (change=0 + innov)
            Qp = np.tile(band, (len(obs), 1))
            mp = metrics(Qp, obs)
            for meth, m in [("model", mm), ("persist", mp)]:
                rows.append(dict(market=disp, series=ser, method=meth, **m))
        # rate: monotone U->apr transform (r0 fixed at origin)
        gU = d[d.series == "U"].copy()
        oidx = np.array([int(np.where(hh == h)[0][0]) for h in gU.origin_hour])
        U0 = np.exp(lB[oidx] - lS[oidx]); r0 = np.exp(lr[oidx])
        def to_apr(x):
            return r0 * sim.irm_curve(np.clip(U0 * np.exp(x), 1e-6, 0.999)) * sim.SPY * 100.0  # %
        obs_r = to_apr(gU.obs.to_numpy(float))
        Qm_r = np.sort(np.stack([to_apr(gU[q].to_numpy(float)) for q in QCOLS], 1), axis=1)
        bandU = np.quantile(chg["U"][np.isfinite(chg["U"])], LEVELS)
        Qp_r = np.sort(np.stack([to_apr(np.full(len(U0), bandU[j])) for j in range(7)], 1), axis=1)
        rows.append(dict(market=disp, series="rate", method="model", **metrics(Qm_r, obs_r)))
        rows.append(dict(market=disp, series="rate", method="persist", **metrics(Qp_r, obs_r)))

    R = pd.DataFrame(rows)
    R.to_csv(HERE / "model_vs_persistence.csv", index=False)
    # sanity: model CRPS vs file's origin_crps
    for disp, tag in MK[:1]:
        d = pd.read_csv(HERE / f"out_{tag}_frozen/recal_origin_detail.csv")
        chk = d.groupby("series").origin_crps.mean()
        print(f"[sanity {disp}] file origin_crps mean: {dict(chk.round(4))}", flush=True)

    print("\n=== Model vs Persistence (random walk) — test set, per market/series ===")
    print("CRPS lower=better | cov90 target 0.90 | CI90hw=sharpness | PIT p>0.05 ok | (rate in %)\n")
    for disp, _ in MK:
        print(f"--- {disp} ---")
        for ser in ["B", "S", "U", "rate"]:
            m = R[(R.market == disp) & (R.series == ser) & (R.method == "model")].iloc[0]
            p = R[(R.market == disp) & (R.series == ser) & (R.method == "persist")].iloc[0]
            win = "MODEL" if m.crps < p.crps else "persist"
            print(f"  {ser:5s} | CRPS model {m.crps:.4f} vs persist {p.crps:.4f} ({100*(p.crps-m.crps)/p.crps:+.0f}% -> {win}) "
                  f"| cov90 {m.cov90:.2f}/{p.cov90:.2f} | CI90hw {m.ci90:.4f}/{p.ci90:.4f} | PITp {m.pit_ks:.2f}/{p.pit_ks:.2f}")
    print(f"\nwrote {HERE/'model_vs_persistence.csv'}")


if __name__ == "__main__":
    main()
