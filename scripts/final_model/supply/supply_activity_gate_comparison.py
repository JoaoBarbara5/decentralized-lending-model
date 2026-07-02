#!/usr/bin/env python3
"""Supply activity-gate comparison.

Compares three Bernoulli gates for ex-accrual net-supply activity:
  1. Static/global per-market train active frequency.
  2. Trailing empirical active frequency, past-only.
  3. Per-market logistic GLM on covariates.

Fit on train, evaluate on validation. Test split untouched.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import warnings
import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"scikit-learn is required for this script: {exc}")

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
META = DATA / "decoded_data" / "market_metadata.csv"
OUT = Path(__file__).resolve().parent / "supply_activity_gate_out"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY_NAMES = {"WBTC/USDC", "CBBTC/USDC", "WBTC/USDT"}
ORDER = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
EPS = 1e-12
PCLIP = 1e-4
TRAILING_WINDOWS = [72, 168, 336, 720]

# Matches final v1b activity gate features.
GLM_FEATURES = [
    "proto_logTVL",
    "log_age",
    "spread",
    "incentive_apr",
    "btc_vol_24h_log",
    "U",
    "act_24h",
]
# Final implementation used small per-market C choices.
C_BY_MARKET = {"CBBTC/USDC": 0.3, "WBTC/USDT": 0.3, "WBTC/USDC": 1.0}


def market_maps() -> tuple[dict[str, str], list[str]]:
    m = pd.read_csv(META)
    id_to_name = dict(zip(m.market_id, m.market_name))
    prim = m.loc[m.primary_study_market.astype(bool) & m.market_name.isin(PRIMARY_NAMES)]
    name_to_id = dict(zip(prim.market_name, prim.market_id))
    mids = [name_to_id[n] for n in ORDER]
    return id_to_name, mids


def read_panel(split: str, mid: str) -> pd.DataFrame:
    p = DATA / "supply_features" / split / f"{mid}.csv"
    df = pd.read_csv(p)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
    if "active" not in df.columns:
        df["active"] = (pd.to_numeric(df["net_mark"], errors="coerce").fillna(0.0).abs() > EPS).astype(int)
    else:
        df["active"] = pd.to_numeric(df["active"], errors="coerce").fillna(0).astype(int)
    # Match supply_study/v1b.py: past-only 24h active-rate feature.
    a = pd.Series(df["active"].astype(float))
    df["act_24h"] = a.rolling(24, min_periods=1).mean().shift(1).fillna(float(a.mean())).to_numpy()
    return df


def clip_p(p: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), PCLIP, 1 - PCLIP)


def bernoulli_nll(y: np.ndarray, p: np.ndarray) -> float:
    p = clip_p(p)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    p = clip_p(p)
    y = np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = clip_p(p)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        if m.any():
            out += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(out)


def calib_by_bins(market: str, model: str, y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    y = np.asarray(y, dtype=float)
    p = clip_p(p)
    qs = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    qs[0] = 0.0
    qs[-1] = 1.0
    rows = []
    for i in range(n_bins):
        lo, hi = qs[i], qs[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if not mask.any():
            continue
        rows.append({
            "market": market,
            "model": model,
            "bin": i + 1,
            "n": int(mask.sum()),
            "p_mean": float(p[mask].mean()),
            "obs_rate": float(y[mask].mean()),
        })
    return rows


def metrics(market: str, model: str, y: np.ndarray, p: np.ndarray, extra: dict | None = None) -> dict:
    p = clip_p(p)
    row = {
        "market": market,
        "model": model,
        "n_val": int(len(y)),
        "obs_rate": float(np.mean(y)),
        "pred_rate": float(np.mean(p)),
        "nll": bernoulli_nll(y, p),
        "brier": brier(y, p),
        "ece10": ece(y, p, 10),
    }
    try:
        row["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan
    except Exception:
        row["auc"] = np.nan
    if extra:
        row.update(extra)
    return row


def train_glm(train: pd.DataFrame, val: pd.DataFrame, market: str) -> tuple[np.ndarray, LogisticRegression, list[str]]:
    feats = [f for f in GLM_FEATURES if f in train.columns and f in val.columns]
    Xtr = train[feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    Xva = val[feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    fill = np.nanmedian(Xtr, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, fill)
    Xva = np.where(np.isfinite(Xva), Xva, fill)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    ytr = train["active"].to_numpy(int)
    C = C_BY_MARKET.get(market, 0.3)
    clf = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=2000)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xva)[:, 1]
    return p, clf, feats


def trailing_probs(train: pd.DataFrame, val: pd.DataFrame, W: int) -> np.ndarray:
    joined = pd.concat([train[["active"]], val[["active"]]], ignore_index=True)
    # Past-only trailing active rate. For validation rows this can use prior validation observations,
    # matching the sequential forecasting convention used elsewhere.
    p = joined["active"].astype(float).shift(1).rolling(W, min_periods=max(10, min(W, 24))).mean()
    fallback = float(train["active"].mean())
    p = p.fillna(fallback).to_numpy()
    return clip_p(p[len(train):])


def simple_latex(df: pd.DataFrame, digits: int = 4) -> str:
    br = " \\\\" 
    cols = list(df.columns)
    lines = [r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule"]
    lines.append(" & ".join(c.replace("_", r"\_") for c in cols) + br)
    lines.append(r"\midrule")
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.{digits}g}")
            else:
                vals.append(str(v).replace("_", r"\_"))
        lines.append(" & ".join(vals) + br)
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def main() -> None:
    id_to_name, mids = market_maps()
    rows = []
    coef_rows = []
    cal_rows = []
    for mid in mids:
        market = id_to_name[mid]
        train = read_panel("train", mid)
        val = read_panel("validate", mid)
        y = val["active"].to_numpy(int)

        p_static = np.full(len(val), float(train["active"].mean()))
        rows.append(metrics(market, "static", y, p_static, {"window_h": ""}))
        cal_rows.extend(calib_by_bins(market, "static", y, p_static))

        for W in TRAILING_WINDOWS:
            p_tr = trailing_probs(train, val, W)
            rows.append(metrics(market, f"trailing_{W}h", y, p_tr, {"window_h": W}))
            cal_rows.extend(calib_by_bins(market, f"trailing_{W}h", y, p_tr))

        p_glm, clf, feats = train_glm(train, val, market)
        rows.append(metrics(market, "logistic_glm", y, p_glm, {"window_h": "", "n_features": len(feats)}))
        cal_rows.extend(calib_by_bins(market, "logistic_glm", y, p_glm))
        for feat, coef in zip(feats, clf.coef_[0]):
            coef_rows.append({"market": market, "feature": feat, "coef_standardized": float(coef)})
        coef_rows.append({"market": market, "feature": "intercept", "coef_standardized": float(clf.intercept_[0])})

    res = pd.DataFrame(rows)
    res = res[["market", "model", "window_h", "n_val", "obs_rate", "pred_rate", "nll", "brier", "ece10", "auc"] + (["n_features"] if "n_features" in res.columns else [])]
    res.to_csv(OUT / "supply_activity_gate_comparison.csv", index=False)
    pd.DataFrame(coef_rows).to_csv(OUT / "supply_activity_gate_glm_coefficients.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "supply_activity_gate_calibration_bins.csv", index=False)

    # Best row per market by NLL and compact comparison.
    best = res.loc[res.groupby("market")["nll"].idxmin()].sort_values("market")
    best.to_csv(OUT / "supply_activity_gate_best_by_market.csv", index=False)
    compact = res[res["model"].isin(["static", "logistic_glm", "trailing_168h", "trailing_336h", "trailing_720h"])].copy()
    compact.to_csv(OUT / "supply_activity_gate_compact.csv", index=False)
    (OUT / "supply_activity_gate_compact_latex.tex").write_text(simple_latex(compact, 4))

    config = {
        "target": "active indicator on ex-accrual supply net_mark",
        "fit_split": "train",
        "eval_split": "validate",
        "models": ["static train frequency", "past-only trailing empirical active frequency", "per-market L2 logistic GLM"],
        "features": GLM_FEATURES,
        "trailing_windows_h": TRAILING_WINDOWS,
        "metrics": ["Bernoulli NLL", "Brier", "ECE10", "AUC"],
        "test_untouched": True,
    }
    (OUT / "supply_activity_gate_config.json").write_text(json.dumps(config, indent=2))

    print("Wrote", OUT)
    print("\nCOMPARISON")
    print(res.to_string(index=False))
    print("\nBEST BY MARKET")
    print(best.to_string(index=False))
    print("\nCOMPACT")
    print(compact.to_string(index=False))

if __name__ == "__main__":
    main()
