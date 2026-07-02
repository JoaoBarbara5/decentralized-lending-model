#!/usr/bin/env python3
"""Borrow-supply contemporaneous coupling diagnostic.

Measures whether same-hour borrow and supply stochastic innovations are
independent after removing deterministic accrual. This motivates the optional
copula-style B-S coupling used later in joint path calibration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
PREMATURE = SCRIPT_DIR.parent / "premature_join"
sys.path.insert(0, str(PREMATURE))

import premature_joint_sim as P  # noqa: E402

DATA = REPO / "data"
OUT = SCRIPT_DIR / "borrow_supply_coupling_out"
OUT.mkdir(parents=True, exist_ok=True)


def read(kind: str, split: str, mid: str) -> pd.DataFrame:
    p = DATA / kind / split / f"{mid}.csv"
    return pd.read_csv(p).sort_values("hour").reset_index(drop=True)


def get_series(mid: str, split: str, cal: P.Calibration) -> pd.DataFrame:
    c = read("combined_features", split, mid)
    s = read("supply_features", split, mid)
    b = read("borrow_features", split, mid)
    n = min(len(c), len(s), len(b))
    c = c.iloc[:n].reset_index(drop=True)
    s = s.iloc[:n].reset_index(drop=True)
    b = b.iloc[:n].reset_index(drop=True)

    logB = c["logB"].to_numpy(float)
    dlogB = np.r_[np.nan, np.diff(logB)]
    borrow_apr = c["borrow_apr"].to_numpy(float)
    borrow_accr = borrow_apr * P.DT
    borrow_jump = dlogB - borrow_accr

    # Supply net_mark is already the ex-accrual stochastic supply mark in the feature set.
    supply_mark = s["net_mark"].fillna(0.0).to_numpy(float)

    # Residualized version: subtract train-fitted conditional mean from supply mark.
    # Borrow residualization is kept simple: ex-accrual jump minus its sample mean,
    # since the purpose is contemporaneous coupling, not one-step forecast quality.
    id_to_name = cal.id_to_name
    market = id_to_name[mid]
    full_s = s.copy()
    fallback = cal.fallback_psi[market]
    psi = np.zeros(n)
    for i in range(n):
        psi[i] = P.psi_trailing(supply_mark[:i], P.SUPPLY_SCALE_W, fallback)
    e = np.divide(supply_mark, psi, out=np.zeros_like(supply_mark), where=psi > 0)
    active = np.abs(supply_mark) > P.EPS
    full_s["eps_lag1"] = pd.Series(e).shift(1).fillna(0.0).to_numpy()
    nm6 = pd.Series(supply_mark).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
    full_s["nm6_norm"] = np.divide(nm6, psi, out=np.zeros_like(nm6), where=psi > 0)
    full_s["U_hi"] = np.maximum(full_s["U"].to_numpy(float) - P.U_TARGET, 0.0)
    mu = P.predict_supply_mu_many(cal.s_mu, full_s)
    supply_resid = supply_mark - active.astype(float) * psi * mu

    out = pd.DataFrame({
        "hour": c["hour"].to_numpy(),
        "borrow_jump": borrow_jump,
        "supply_mark": supply_mark,
        "borrow_jump_centered": borrow_jump - np.nanmean(borrow_jump),
        "supply_resid": supply_resid,
        "U": c["U"].to_numpy(float),
    })
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def corr_row(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if len(x) < 5 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return {"n": int(len(x)), "pearson": np.nan, "pearson_p": np.nan, "spearman": np.nan, "spearman_p": np.nan}
    pr = pearsonr(x, y)
    sr = spearmanr(x, y)
    return {
        "n": int(len(x)),
        "pearson": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }


def main() -> None:
    id_to_name, _ = P.market_maps()
    cal = P.fit_calibration_once()
    rows = []
    plot_data = {}
    for mid in P.MARKETS:
        market = id_to_name[mid]
        for split in ["train", "validate"]:
            d = get_series(mid, split, cal)
            r_raw = corr_row(d["borrow_jump"].to_numpy(float), d["supply_mark"].to_numpy(float))
            r_resid = corr_row(d["borrow_jump_centered"].to_numpy(float), d["supply_resid"].to_numpy(float))
            rows.append({
                "market": market,
                "split": split,
                "n": r_raw["n"],
                "pearson_raw": r_raw["pearson"],
                "pearson_raw_p": r_raw["pearson_p"],
                "spearman_raw": r_raw["spearman"],
                "spearman_raw_p": r_raw["spearman_p"],
                "pearson_residualized": r_resid["pearson"],
                "pearson_residualized_p": r_resid["pearson_p"],
                "spearman_residualized": r_resid["spearman"],
                "spearman_residualized_p": r_resid["spearman_p"],
            })
            if split == "validate":
                plot_data[market] = d
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "borrow_supply_coupling_diagnostic.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (market, d) in zip(axes, plot_data.items()):
        # Winsorize visually only.
        x = d["borrow_jump"].to_numpy(float)
        y = d["supply_mark"].to_numpy(float)
        lo_x, hi_x = np.nanquantile(x, [0.01, 0.99])
        lo_y, hi_y = np.nanquantile(y, [0.01, 0.99])
        m = (x >= lo_x) & (x <= hi_x) & (y >= lo_y) & (y <= hi_y)
        ax.scatter(x[m], y[m], s=6, alpha=0.35)
        ax.axhline(0, color="grey", lw=0.7)
        ax.axvline(0, color="grey", lw=0.7)
        ax.set_title(market)
        ax.set_xlabel("Borrow jump")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Supply net mark")
    fig.tight_layout()
    fig.savefig(OUT / "borrow_supply_coupling_validate_scatter.png", dpi=220)
    plt.close(fig)

    latex = df.copy()
    for c in latex.columns:
        if c not in ["market", "split", "n"]:
            latex[c] = latex[c].map(lambda x: f"{x:.3g}")
    (OUT / "borrow_supply_coupling_diagnostic_latex.tex").write_text(latex.to_latex(index=False, escape=False))
    (OUT / "borrow_supply_coupling_config.json").write_text(json.dumps({
        "borrow_jump": "diff(logB) - borrow_apr * DT",
        "supply_mark": "net_mark from supply_features, interpreted as ex-accrual stochastic supply mark",
        "residualized_supply": "supply_mark - active * psi * mu_hat, with mu fitted on train through premature_joint_sim calibration",
        "purpose": "detect contemporaneous dependence left after marginal construction",
    }, indent=2))
    print(df.to_string(index=False))
    print(f"\nWrote artifacts to {OUT}")


if __name__ == "__main__":
    main()
