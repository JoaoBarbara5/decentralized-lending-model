"""Supply residual-innovation direction comparison.

After activity, scale, and conditional location, compare models for the residual
innovation direction D_t = 1{epsilon_t > 0} on active hours:
  - static empirical train p_up
  - trailing empirical p_up over past W active residual signs
  - logistic GLM using the dev v1c direction features

Fit split: train only. Evaluation split: validation active residuals only. Test untouched.
Artifacts are written to supply_innovation_direction_out/.
"""
from __future__ import annotations

import json
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "supply_innovation_direction_out"
SCALE_SCRIPT = HERE / "supply_scale_diagnostics.py"
EPS = 1e-12
W_PSI = 168
RIDGE_ALPHA = 5.0
LOGIT_C = 1.0
TRAILING_WINDOWS = [72, 168, 336, 672, 1344]

# Final pooled mu features from v1d3.
MU_FEATS = [
    "eps_lag1", "nm6_norm", "spread", "incentive_apr", "U", "U_hi", "ln_rt",
    "log_age", "proto_logTVL", "proto_act_168h", "btc_vol_24h_log", "dd_7d",
]

# Direction features from the dev v1c attempt.
DIR_FEATS = ["net_mom_6h", "net_mom_24h", "spread", "incentive_apr", "xmkt_supply_apy_dev", "coll_ret_24h"]


def load_scale_module():
    spec = importlib.util.spec_from_file_location("supply_scale_diagnostics", SCALE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def psi_trailing_with_train_fallback(net: np.ndarray, W: int, train_n: int) -> np.ndarray:
    a = np.where(np.abs(net) > EPS, np.abs(net), np.nan)
    s = pd.Series(a).rolling(W, min_periods=min(10, W)).median().shift(1)
    g = np.nanmedian(a[:train_n]) if np.isfinite(a[:train_n]).any() else 1e-3
    return np.maximum(s.fillna(g).to_numpy(), 1e-3)


def add_features(df: pd.DataFrame, psi: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    net = out["net_mark"].to_numpy(float)
    out["psi"] = psi
    out["eps"] = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)
    out["eps_lag1"] = pd.Series(out["eps"]).shift(1).fillna(0.0).to_numpy()
    out["net_mom_6h"] = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
    if "net_mom_24h" not in out.columns:
        out["net_mom_24h"] = pd.Series(net).rolling(24, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
    out["nm6_norm"] = np.divide(out["net_mom_6h"].to_numpy(float), psi, out=np.zeros_like(net), where=psi > 0)
    out["U_hi"] = np.maximum(pd.to_numeric(out["U"], errors="coerce").fillna(0.0).to_numpy() - 0.9, 0.0)
    return out


def fit_ridge(X: np.ndarray, y: np.ndarray):
    fill = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), fill, X)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0) + 1e-9
    from sklearn.linear_model import Ridge
    r = Ridge(alpha=RIDGE_ALPHA).fit((Xf - mu) / sd, y)
    return r, fill, mu, sd


def pred_ridge(fit, X: np.ndarray) -> np.ndarray:
    r, fill, mu, sd = fit
    Xf = np.where(np.isnan(X), fill, X)
    return r.predict((Xf - mu) / sd)


def fit_logit(X: np.ndarray, y: np.ndarray):
    fill = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), fill, X)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0) + 1e-9
    clf = LogisticRegression(C=LOGIT_C, penalty="l2", max_iter=3000).fit((Xf - mu) / sd, y)
    return clf, fill, mu, sd


def pred_logit(fit, X: np.ndarray) -> np.ndarray:
    clf, fill, mu, sd = fit
    Xf = np.where(np.isnan(X), fill, X)
    return clf.predict_proba((Xf - mu) / sd)[:, 1]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    val = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            val += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(val)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    y = np.asarray(y, int)
    return {
        "n": int(len(y)),
        "obs_up": float(y.mean()),
        "pred_up": float(p.mean()),
        "nll": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece10": ece(y, p, bins=10),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
    }


def trailing_probs(y_hist: np.ndarray, active_hist: np.ndarray, train_n: int, W: int) -> np.ndarray:
    """Sequential trailing p_up for full train+val active rows, using prior active signs only."""
    out = np.full(len(y_hist), np.nan)
    train_rate = np.nanmean(y_hist[:train_n][active_hist[:train_n]])
    for t in range(len(y_hist)):
        if not active_hist[t]:
            continue
        lo = max(0, t - W)
        m = active_hist[lo:t]
        vals = y_hist[lo:t][m]
        out[t] = vals.mean() if len(vals) >= 10 else train_rate
    return np.clip(out, 1e-5, 1 - 1e-5)


def simple_latex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Market & Model & $n$ & Obs. up & Pred. up & NLL & Brier & AUC \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['market']} & {r['model']} & {int(r['n'])} & {r['obs_up']:.3f} & {r['pred_up']:.3f} & "
            f"{r['nll']:.4f} & {r['brier']:.4f} & {r['auc']:.3f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ssd = load_scale_module()
    id_to_name, mids = ssd.market_maps()

    # Build full train+validation panels and fit pooled mu on train only.
    panels = {}
    X_mu_train = []
    y_mu_train = []
    for mid in mids:
        market = id_to_name[mid]
        tr = ssd.read_panel("train", mid)
        va = ssd.read_panel("validate", mid)
        full = pd.concat([tr, va], ignore_index=True)
        train_n = len(tr)
        net = full["net_mark"].to_numpy(float)
        psi = psi_trailing_with_train_fallback(net, W_PSI, train_n)
        full = add_features(full, psi)
        active = np.abs(full["net_mark"].to_numpy(float)) > EPS
        mtr = active.copy(); mtr[train_n:] = False
        X = full[MU_FEATS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        X_mu_train.append(X[mtr])
        y_mu_train.append(full["eps"].to_numpy(float)[mtr])
        panels[market] = {"full": full, "train_n": train_n, "active": active, "X_mu": X}

    mu_fit = fit_ridge(np.vstack(X_mu_train), np.concatenate(y_mu_train))

    rows = []
    coef_rows = []
    reliability_records = []

    for market, d in panels.items():
        full = d["full"]
        train_n = d["train_n"]
        active = d["active"]
        eps = full["eps"].to_numpy(float)
        muhat = pred_ridge(mu_fit, d["X_mu"])
        resid = eps - muhat
        y_full = (resid > 0).astype(int)

        train_active = active.copy(); train_active[train_n:] = False
        val_active = active.copy(); val_active[:train_n] = False
        y_train = y_full[train_active]
        y_val = y_full[val_active]

        # Static empirical train probability.
        p_static = np.full_like(y_val, np.clip(y_train.mean(), 1e-5, 1 - 1e-5), dtype=float)
        rows.append({"market": market, "model": "static", "window_h": np.nan, **metrics(y_val, p_static)})

        # Trailing probabilities.
        for W in TRAILING_WINDOWS:
            p_all = trailing_probs(y_full, active, train_n, W)
            p_val = p_all[val_active]
            rows.append({"market": market, "model": f"trailing_{W}h", "window_h": W, **metrics(y_val, p_val)})

        # Logistic GLM using dev v1c direction features.
        X_dir = full[DIR_FEATS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        logit_fit = fit_logit(X_dir[train_active], y_train)
        p_val = pred_logit(logit_fit, X_dir[val_active])
        rows.append({"market": market, "model": "logistic_glm", "window_h": np.nan, **metrics(y_val, p_val)})
        clf, fill, mu, sd = logit_fit
        for feat, coef in zip(DIR_FEATS, clf.coef_[0]):
            coef_rows.append({"market": market, "feature": feat, "coef_standardized": coef})

        # reliability bins for GLM only
        bins = pd.qcut(pd.Series(p_val), q=10, duplicates="drop")
        rel = pd.DataFrame({"p": p_val, "y": y_val, "bin": bins}).groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index(drop=True)
        rel["market"] = market
        reliability_records.append(rel)

    res = pd.DataFrame(rows)
    coef = pd.DataFrame(coef_rows)
    rel = pd.concat(reliability_records, ignore_index=True)

    res.to_csv(OUT / "supply_innovation_direction_comparison.csv", index=False)
    coef.to_csv(OUT / "supply_innovation_direction_glm_coefficients.csv", index=False)
    rel.to_csv(OUT / "supply_innovation_direction_glm_reliability.csv", index=False)

    compact_models = ["static", "trailing_72h", "trailing_168h", "trailing_336h", "trailing_672h", "trailing_1344h", "logistic_glm"]
    compact = res[res.model.isin(compact_models)].copy()
    (OUT / "supply_innovation_direction_comparison_latex.tex").write_text(simple_latex(compact), encoding="utf-8")

    # Plot NLL by model/window.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    for ax, market in zip(axes, [id_to_name[m] for m in mids]):
        sub = res[res.market == market].copy()
        order = ["static"] + [f"trailing_{W}h" for W in TRAILING_WINDOWS] + ["logistic_glm"]
        sub = sub.set_index("model").loc[order].reset_index()
        ax.bar(range(len(sub)), sub["nll"], color=["grey"] + ["tab:blue"] * len(TRAILING_WINDOWS) + ["tab:orange"])
        ax.set_title(market)
        ax.set_ylabel("validation NLL")
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(["static"] + [str(W) for W in TRAILING_WINDOWS] + ["GLM"], rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "supply_innovation_direction_nll.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Reliability plot for GLM.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharex=True, sharey=True)
    for ax, market in zip(axes, [id_to_name[m] for m in mids]):
        sub = rel[rel.market == market]
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.8, alpha=0.5)
        ax.scatter(sub["pred"], sub["obs"], s=25)
        ax.set_title(market)
        ax.set_xlabel("predicted up probability")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("observed up frequency")
    fig.tight_layout()
    fig.savefig(OUT / "supply_innovation_direction_glm_reliability.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    config = {
        "fit_split": "train only",
        "eval_split": "validation only; test untouched",
        "target": "direction of residual innovation after pooled mu: 1{epsilon_t > 0}",
        "scale_window_h": W_PSI,
        "mu_model": f"pooled Ridge alpha={RIDGE_ALPHA} on MU_FEATS",
        "direction_features_dev_v1c": DIR_FEATS,
        "models": ["static", "trailing empirical windows", "L2 logistic GLM"],
        "metrics": ["Bernoulli NLL", "Brier", "ECE", "AUC", "mean predicted vs observed up frequency"],
    }
    (OUT / "supply_innovation_direction_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Wrote", OUT)
    print(res.to_string(index=False))
    print("\nGLM coefficients")
    print(coef.sort_values(["market", "coef_standardized"], key=lambda s: s.abs() if s.name == "coef_standardized" else s).to_string(index=False))


if __name__ == "__main__":
    main()
