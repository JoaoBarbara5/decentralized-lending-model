#!/usr/bin/env python3
"""Supply churn diagnostic after conditional-location model.

Tests whether lag-1 serial dependence remains in the scaled net supply flow
after subtracting the train-fitted conditional mean mu_t. This motivates the
path-level churn term rho * m^S_{t-1}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
PREMATURE = SCRIPT_DIR.parent / "premature_join"
sys.path.insert(0, str(PREMATURE))

import premature_joint_sim as P  # noqa: E402

OUT = SCRIPT_DIR / "supply_churn_residual_acf_out"
OUT.mkdir(parents=True, exist_ok=True)


def lag1_acf(x: np.ndarray) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, len(x)
    a = x[1:]
    b = x[:-1]
    ok = np.isfinite(a) & np.isfinite(b)
    a = a[ok]
    b = b[ok]
    n = len(a)
    if n < 5 or np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
        return np.nan, np.nan, n
    r = float(np.corrcoef(a, b)[0, 1])
    # Large-sample normal approximation under no serial correlation.
    z = r * np.sqrt(n)
    p = float(2 * (1 - norm.cdf(abs(z))))
    return r, p, n


def compute_market(mid: str, market: str, mu_tuple, fallback_psi: float) -> dict[str, float]:
    train = P.read_split("supply_features", "train", mid)
    val = P.read_split("supply_features", "validate", mid)
    full = pd.concat([train, val], ignore_index=True).reset_index(drop=True)
    n_tr = len(train)

    net = full["net_mark"].fillna(0.0).to_numpy(float)
    active = np.abs(net) > P.EPS

    psi = np.zeros(len(full))
    for i in range(len(full)):
        psi[i] = P.psi_trailing(net[:i], P.SUPPLY_SCALE_W, fallback_psi)
    e = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)

    hist = full.copy()
    hist["eps_lag1"] = pd.Series(e).shift(1).fillna(0.0).to_numpy()
    nm6 = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
    hist["nm6_norm"] = np.divide(nm6, psi, out=np.zeros_like(nm6), where=psi > 0)
    hist["U_hi"] = np.maximum(hist["U"].to_numpy(float) - P.U_TARGET, 0.0)
    muhat = P.predict_supply_mu_many(mu_tuple, hist)

    # Mu is only emitted when the activity gate fires. In inactive hours the model's
    # base active move is zero, so subtracting mu there would create a false signal.
    residual = e - active.astype(float) * muhat

    val_slice = slice(n_tr, len(full))
    e_val = e[val_slice]
    residual_val = residual[val_slice]
    active_val = active[val_slice]

    raw_acf, raw_p, raw_n = lag1_acf(e_val)
    resid_acf, resid_p, resid_n = lag1_acf(residual_val)
    active_resid_acf, active_resid_p, active_resid_n = lag1_acf(residual_val[active_val])

    return {
        "market": market,
        "n_val_hours": int(len(e_val)),
        "active_rate_val": float(active_val.mean()),
        "lag1_acf_scaled_net": raw_acf,
        "lag1_p_scaled_net": raw_p,
        "lag1_n_scaled_net": int(raw_n),
        "lag1_acf_after_mu": resid_acf,
        "lag1_p_after_mu": resid_p,
        "lag1_n_after_mu": int(resid_n),
        "lag1_acf_after_mu_active_only": active_resid_acf,
        "lag1_p_after_mu_active_only": active_resid_p,
        "lag1_n_after_mu_active_only": int(active_resid_n),
    }


def make_plot(df: pd.DataFrame) -> None:
    x = np.arange(len(df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.axhline(0, color="black", lw=0.8)
    ax.bar(x - w / 2, df["lag1_acf_scaled_net"], width=w, label="Scaled net flow")
    ax.bar(x + w / 2, df["lag1_acf_after_mu"], width=w, label="After $\\mu_t$")
    ax.set_xticks(x)
    ax.set_xticklabels(df["market"], rotation=0)
    ax.set_ylabel("Lag-1 autocorrelation")
    ax.set_xlabel("Market")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "supply_churn_lag1_acf.png", dpi=220)
    plt.close(fig)


def main() -> None:
    id_to_name, _ = P.market_maps()
    mu_tuple = P.fit_supply_mu(id_to_name)
    fallback = mu_tuple[-1]
    rows = []
    for mid in P.MARKETS:
        rows.append(compute_market(mid, id_to_name[mid], mu_tuple, fallback[id_to_name[mid]]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "supply_churn_residual_acf.csv", index=False)
    make_plot(df)
    latex = df[[
        "market",
        "active_rate_val",
        "lag1_acf_scaled_net",
        "lag1_p_scaled_net",
        "lag1_acf_after_mu",
        "lag1_p_after_mu",
    ]].copy()
    for c in latex.columns:
        if c != "market":
            latex[c] = latex[c].map(lambda x: f"{x:.3g}")
    (OUT / "supply_churn_residual_acf_latex.tex").write_text(latex.to_latex(index=False, escape=False))
    (OUT / "supply_churn_residual_acf_config.json").write_text(json.dumps({
        "split": "validate",
        "mu_fit": "pooled Ridge fitted on train only",
        "scaled_flow": "e_t = net_mark_t / psi_t, with psi_t causal trailing median",
        "post_mu_residual": "e_t - active_t * mu_hat_t",
        "lag1_p_value": "large-sample normal approximation for lag-1 correlation",
        "purpose": "diagnose residual serial dependence left after conditional-location model",
    }, indent=2))
    print(df.to_string(index=False))
    print(f"\nWrote artifacts to {OUT}")


if __name__ == "__main__":
    main()
