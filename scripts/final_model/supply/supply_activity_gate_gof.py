#!/usr/bin/env python3
"""Goodness-of-fit for the final supply activity gate.

Runs Bernoulli reliability diagnostics for the per-market logistic GLM activity gate:
  - decile calibration table
  - ECE10
  - Hosmer-Lemeshow grouped statistic/p-value
  - reliability panel plot

Fit on train, evaluate on validation. Test split untouched.
"""
from __future__ import annotations

from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    from sklearn.linear_model import LogisticRegression
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"Required dependency unavailable: {exc}")

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
META = DATA / "decoded_data" / "market_metadata.csv"
OUT = Path(__file__).resolve().parent / "supply_activity_gate_gof_out"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY_NAMES = {"WBTC/USDC", "CBBTC/USDC", "WBTC/USDT"}
ORDER = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
EPS = 1e-12
PCLIP = 1e-4
N_BINS = 10
GLM_FEATURES = ["proto_logTVL", "log_age", "spread", "incentive_apr", "btc_vol_24h_log", "U", "act_24h"]
C_BY_MARKET = {"CBBTC/USDC": 0.3, "WBTC/USDT": 0.3, "WBTC/USDC": 1.0}


def market_maps() -> tuple[dict[str, str], list[str]]:
    m = pd.read_csv(META)
    id_to_name = dict(zip(m.market_id, m.market_name))
    prim = m.loc[m.primary_study_market.astype(bool) & m.market_name.isin(PRIMARY_NAMES)]
    name_to_id = dict(zip(prim.market_name, prim.market_id))
    return id_to_name, [name_to_id[n] for n in ORDER]


def read_panel(split: str, mid: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "supply_features" / split / f"{mid}.csv")
    if "active" not in df.columns:
        df["active"] = (pd.to_numeric(df["net_mark"], errors="coerce").fillna(0.0).abs() > EPS).astype(int)
    else:
        df["active"] = pd.to_numeric(df["active"], errors="coerce").fillna(0).astype(int)
    a = pd.Series(df["active"].astype(float))
    df["act_24h"] = a.rolling(24, min_periods=1).mean().shift(1).fillna(float(a.mean())).to_numpy()
    return df


def clip_p(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), PCLIP, 1 - PCLIP)


def fit_predict(train: pd.DataFrame, val: pd.DataFrame, market: str) -> tuple[np.ndarray, np.ndarray]:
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
    clf = LogisticRegression(C=C_BY_MARKET.get(market, 0.3), penalty="l2", solver="lbfgs", max_iter=2000)
    clf.fit(Xtr, ytr)
    return val["active"].to_numpy(int), clip_p(clf.predict_proba(Xva)[:, 1])


def reliability_bins(market: str, y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    qs = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    qs[0], qs[-1] = 0.0, 1.0
    rows = []
    for i in range(n_bins):
        lo, hi = qs[i], qs[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if not mask.any():
            continue
        n = int(mask.sum())
        obs = float(y[mask].mean())
        pred = float(p[mask].mean())
        rows.append({
            "market": market,
            "bin": i + 1,
            "n": n,
            "p_min": float(p[mask].min()),
            "p_max": float(p[mask].max()),
            "pred_rate": pred,
            "obs_rate": obs,
            "abs_gap": abs(obs - pred),
        })
    return pd.DataFrame(rows)


def gof_summary(market: str, bins: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict:
    ece = float(((bins["n"] / len(y)) * bins["abs_gap"]).sum())
    hl = 0.0
    for _, r in bins.iterrows():
        n = float(r["n"])
        obs = float(r["obs_rate"] * n)
        pred = float(r["pred_rate"] * n)
        denom = max(pred * (1 - float(r["pred_rate"])), 1e-12)
        hl += (obs - pred) ** 2 / denom
    dof = max(len(bins) - 2, 1)
    pval = float(1 - chi2.cdf(hl, dof))
    return {
        "market": market,
        "n_val": int(len(y)),
        "obs_rate": float(np.mean(y)),
        "pred_rate": float(np.mean(p)),
        "ece10": ece,
        "hl_stat": float(hl),
        "hl_df": int(dof),
        "hl_p_value": pval,
    }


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
    bin_frames = []
    summaries = []
    preds = []
    for mid in mids:
        market = id_to_name[mid]
        train = read_panel("train", mid)
        val = read_panel("validate", mid)
        y, p = fit_predict(train, val, market)
        bins = reliability_bins(market, y, p)
        bin_frames.append(bins)
        summaries.append(gof_summary(market, bins, y, p))
        preds.append(pd.DataFrame({"market": market, "active": y, "p_hat": p}))

    bins_all = pd.concat(bin_frames, ignore_index=True)
    summ = pd.DataFrame(summaries)
    pred_all = pd.concat(preds, ignore_index=True)

    bins_all.to_csv(OUT / "supply_activity_gate_reliability_bins.csv", index=False)
    summ.to_csv(OUT / "supply_activity_gate_gof_summary.csv", index=False)
    pred_all.to_csv(OUT / "supply_activity_gate_validation_predictions.csv", index=False)
    (OUT / "supply_activity_gate_gof_summary_latex.tex").write_text(simple_latex(summ, 4))

    fig, axes = plt.subplots(1, len(mids), figsize=(12, 3.6), sharex=True, sharey=True)
    if len(mids) == 1:
        axes = [axes]
    for ax, mid in zip(axes, mids):
        market = id_to_name[mid]
        b = bins_all[bins_all.market == market]
        ax.plot([0, 1], [0, 1], color="black", linewidth=1, linestyle="--")
        ax.scatter(b["pred_rate"], b["obs_rate"], s=np.maximum(20, b["n"] / b["n"].max() * 120), alpha=0.85)
        ax.plot(b["pred_rate"], b["obs_rate"], alpha=0.6)
        ax.set_title(market)
        ax.set_xlabel("Predicted activity probability")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed active frequency")
    fig.tight_layout()
    fig.savefig(OUT / "supply_activity_gate_reliability.png", dpi=180)
    plt.close(fig)

    config = {
        "component": "supply activity gate logistic GLM",
        "fit_split": "train",
        "eval_split": "validate",
        "features": GLM_FEATURES,
        "diagnostics": ["decile reliability bins", "ECE10", "Hosmer-Lemeshow grouped statistic", "reliability plot"],
        "test_untouched": True,
    }
    (OUT / "supply_activity_gate_gof_config.json").write_text(json.dumps(config, indent=2))

    print("Wrote", OUT)
    print("\nSUMMARY")
    print(summ.to_string(index=False))
    print("\nBINS")
    print(bins_all.to_string(index=False))

if __name__ == "__main__":
    main()
