#!/usr/bin/env python3
"""Supply-vs-borrow net-flow diagnostics.

Outputs train-only descriptive diagnostics for tests 2-5 and a fair validation
one-step predictability comparison for net borrow vs net supply.

Signals:
  B_net: hourly sum of event-level borrow log increments, ex-accrual
  S_net: hourly supply net_mark, ex-accrual

The predictive test uses the same lag/state/exogenous feature palette for both
signals, fitted on train and evaluated on validation. Features are lagged one
hour so the movement at t is predicted using information available before t.
"""
from __future__ import annotations

from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "supply_net_diagnostics_out"
OUT.mkdir(parents=True, exist_ok=True)

BORROW_EVENTS = Path(__file__).resolve().parents[0].parent / "borrow"
TRAIN_EVENTS = BORROW_EVENTS / "borrow_log_increments_train.csv"
VAL_EVENTS = BORROW_EVENTS / "borrow_log_increments_validate.csv"
META = DATA / "decoded_data" / "market_metadata.csv"
EPS = 1e-12
ALPHA = 5.0

SAFE_COMMON_FEATURES = [
    "U", "ln_rt", "dist_kink", "regime", "avail_liq", "borrow_apr", "supply_apy",
    "oracle_div", "coll_ret_1h", "coll_ret_4h", "coll_ret_24h", "abs_ret_24h",
    "dd_7d", "btc_vol_24h_log", "gas_avg_log", "gas_stress", "hour_sin",
    "hour_cos", "dow_sin", "dow_cos", "log_age", "aave_apy", "aave_loan",
    "spread", "d_spread_24h", "incentive_apr", "xmkt_U_dev", "xmkt_apr_dev",
]

PRIMARY_NAMES = {"WBTC/USDC", "CBBTC/USDC", "WBTC/USDT"}


def market_maps() -> tuple[dict[str, str], list[str]]:
    m = pd.read_csv(META)
    id_to_name = dict(zip(m.market_id, m.market_name))
    prim = m.loc[m.primary_study_market.astype(bool) & m.market_name.isin(PRIMARY_NAMES)].copy()
    order_names = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
    name_to_id = dict(zip(prim.market_name, prim.market_id))
    primary = [name_to_id[n] for n in order_names if n in name_to_id]
    return id_to_name, primary


def read_panel(kind: str, split: str, mid: str) -> pd.DataFrame:
    p = DATA / kind / split / f"{mid}.csv"
    df = pd.read_csv(p)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
    return df


def borrow_net_by_split(split: str) -> dict[str, pd.Series]:
    p = TRAIN_EVENTS if split == "train" else VAL_EVENTS
    ev = pd.read_csv(p)
    ev["model_hour"] = pd.to_numeric(ev["model_hour"], errors="coerce")
    ev["log_increment"] = pd.to_numeric(ev["log_increment"], errors="coerce").fillna(0.0)
    out = {}
    for mid, g in ev.groupby("market_id"):
        out[mid] = g.groupby("model_hour")["log_increment"].sum()
    return out


def attach_targets(split: str, mid: str, bnet: dict[str, pd.Series]) -> pd.DataFrame:
    # combined gives the broad common state/exogenous features; supply gives net_mark.
    c = read_panel("combined_features", split, mid)
    s = read_panel("supply_features", split, mid)[["hour", "net_mark"]]
    df = c.merge(s, on="hour", how="left", suffixes=("", "_supply"))
    df["S_net"] = pd.to_numeric(df["net_mark"], errors="coerce").fillna(0.0)
    df["B_net"] = df["hour"].map(bnet.get(mid, pd.Series(dtype=float))).fillna(0.0).astype(float)
    return df


def descriptive_stats(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    xa = x[np.abs(x) > EPS]
    q75, q25 = np.quantile(x, [0.75, 0.25]) if len(x) else (np.nan, np.nan)
    aq75, aq25 = np.quantile(xa, [0.75, 0.25]) if len(xa) else (np.nan, np.nan)
    return {
        "n_hours": int(len(x)),
        "n_active": int(len(xa)),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
        "iqr": float(q75 - q25),
        "q95_abs": float(np.quantile(np.abs(x), 0.95)) if len(x) else np.nan,
        "sd_active": float(np.std(xa, ddof=1)) if len(xa) > 1 else np.nan,
        "iqr_active": float(aq75 - aq25),
        "q95_abs_active": float(np.quantile(np.abs(xa), 0.95)) if len(xa) else np.nan,
    }


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fill = np.nanmedian(X, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    Xf = np.where(np.isfinite(X), X, fill)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (Xf - mu) / sd, mu, sd, fill


def standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, fill: np.ndarray) -> np.ndarray:
    Xf = np.where(np.isfinite(X), X, fill)
    return (Xf - mu) / sd


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    X1 = np.column_stack([np.ones(len(X)), X])
    P = np.eye(X1.shape[1]) * alpha
    P[0, 0] = 0.0
    return np.linalg.pinv(X1.T @ X1 + P) @ (X1.T @ y)


def ridge_pred(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X]) @ beta


def build_predictive_frame(train: pd.DataFrame, val: pd.DataFrame, signal: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    common = [c for c in SAFE_COMMON_FEATURES if c in train.columns and c in val.columns]
    all_df = pd.concat([train.assign(_split="train"), val.assign(_split="validate")], ignore_index=True)
    y = pd.to_numeric(all_df[signal], errors="coerce").fillna(0.0)
    all_df["own_lag1"] = y.shift(1)
    all_df["own_sum6"] = y.shift(1).rolling(6, min_periods=1).sum()
    all_df["own_sum24"] = y.shift(1).rolling(24, min_periods=1).sum()
    all_df["own_abs_sum24"] = y.abs().shift(1).rolling(24, min_periods=1).sum()
    all_df["own_act24"] = (y.abs() > EPS).astype(float).shift(1).rolling(24, min_periods=1).mean()
    # Lag exogenous/state features by one row to avoid contemporaneous look-ahead.
    lagged = []
    for c in common:
        lc = f"lag_{c}"
        all_df[lc] = pd.to_numeric(all_df[c], errors="coerce").shift(1)
        lagged.append(lc)
    feats = ["own_lag1", "own_sum6", "own_sum24", "own_abs_sum24", "own_act24"] + lagged
    tr = all_df[all_df._split == "train"].copy()
    va = all_df[all_df._split == "validate"].copy()
    # Missing feature values are filled from train medians inside standardize_fit.
    # Keep rows as long as the target exists; this avoids throwing away whole markets
    # because one optional exogenous series is sparse.
    tr = tr.dropna(subset=[signal])
    va = va.dropna(subset=[signal])
    return tr, va, feats


def fit_eval(train: pd.DataFrame, val: pd.DataFrame, signal: str) -> dict[str, float]:
    tr, va, feats = build_predictive_frame(train, val, signal)
    Xtr_raw = tr[feats].to_numpy(float)
    Xva_raw = va[feats].to_numpy(float)
    ytr = tr[signal].to_numpy(float)
    yva = va[signal].to_numpy(float)
    Xtr, mu, sd, fill = standardize_fit(Xtr_raw)
    Xva = standardize_apply(Xva_raw, mu, sd, fill)
    beta = ridge_fit(Xtr, ytr)
    pred_tr = ridge_pred(Xtr, beta)
    pred_va = ridge_pred(Xva, beta)
    base = np.full_like(yva, ytr.mean())
    sse = float(np.sum((yva - pred_va) ** 2))
    sst = float(np.sum((yva - ytr.mean()) ** 2))
    active = np.abs(yva) > EPS
    pred_active = pred_va[active]
    y_active = yva[active]
    sign_acc = float(np.mean(np.sign(pred_active) == np.sign(y_active))) if len(y_active) else np.nan
    corr = float(np.corrcoef(yva, pred_va)[0, 1]) if len(yva) > 2 and np.std(pred_va) > 0 and np.std(yva) > 0 else np.nan
    return {
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "val_R2": float(1 - sse / sst) if sst > 0 else np.nan,
        "val_RMSE": float(np.sqrt(np.mean((yva - pred_va) ** 2))),
        "baseline_RMSE": float(np.sqrt(np.mean((yva - base) ** 2))),
        "val_corr_pred_actual": corr,
        "active_sign_accuracy": sign_acc,
        "n_val_active": int(active.sum()),
        "n_features": int(len(feats)),
    }


def simple_latex(df: pd.DataFrame, float_digits: int = 4) -> str:
    cols = list(df.columns)
    br = " \\"
    lines = [r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule"]
    lines.append(" & ".join(cols).replace("_", r"\_") + br)
    lines.append(r"\midrule")
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.{float_digits}g}")
            else:
                vals.append(str(v).replace("_", r"\_"))
        lines.append(" & ".join(vals) + br)
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main() -> None:
    id_to_name, mids = market_maps()
    b_train = borrow_net_by_split("train")
    b_val = borrow_net_by_split("validate")

    desc_rows = []
    pred_rows = []
    train_panels = {}
    val_panels = {}
    for mid in mids:
        train = attach_targets("train", mid, b_train)
        val = attach_targets("validate", mid, b_val)
        train_panels[mid] = train
        val_panels[mid] = val
        for signal in ["B_net", "S_net"]:
            st = descriptive_stats(train[signal].to_numpy(float))
            st.update({"market_id": mid, "market": id_to_name[mid], "signal": signal})
            desc_rows.append(st)
            ev = fit_eval(train, val, signal)
            ev.update({"market_id": mid, "market": id_to_name[mid], "signal": signal})
            pred_rows.append(ev)

    desc = pd.DataFrame(desc_rows)[["market", "signal", "n_hours", "n_active", "sd", "iqr", "q95_abs", "sd_active", "iqr_active", "q95_abs_active"]]
    desc.to_csv(OUT / "net_flow_descriptive_diagnostics.csv", index=False)

    # Cross-market heterogeneity for tests 2-5.
    het_rows = []
    for signal, g in desc.groupby("signal"):
        row = {"signal": signal}
        for metric in ["sd", "iqr", "q95_abs", "sd_active", "iqr_active", "q95_abs_active"]:
            vals = g[metric].astype(float).to_numpy()
            row[f"cv_{metric}"] = float(np.std(vals, ddof=1) / np.mean(vals)) if np.mean(vals) != 0 else np.nan
            row[f"min_{metric}"] = float(np.min(vals))
            row[f"max_{metric}"] = float(np.max(vals))
        het_rows.append(row)
    het = pd.DataFrame(het_rows)
    het.to_csv(OUT / "net_flow_cross_market_heterogeneity.csv", index=False)

    pred = pd.DataFrame(pred_rows)[["market", "signal", "n_train", "n_val", "n_features", "val_R2", "val_RMSE", "baseline_RMSE", "val_corr_pred_actual", "active_sign_accuracy", "n_val_active"]]
    pred.to_csv(OUT / "net_flow_predictability_ridge.csv", index=False)

    pred_summary = pred.groupby("signal").agg(
        mean_val_R2=("val_R2", "mean"),
        median_val_R2=("val_R2", "median"),
        mean_sign_acc=("active_sign_accuracy", "mean"),
        mean_rmse_ratio=("val_RMSE", lambda x: np.nan),
    ).reset_index()
    # Compute RMSE ratio separately.
    ratios = pred.assign(rmse_ratio=pred["val_RMSE"] / pred["baseline_RMSE"]).groupby("signal")["rmse_ratio"].mean()
    pred_summary["mean_rmse_ratio"] = pred_summary["signal"].map(ratios)
    pred_summary.to_csv(OUT / "net_flow_predictability_summary.csv", index=False)

    # LaTeX artifacts.
    (OUT / "net_flow_descriptive_diagnostics_latex.tex").write_text(simple_latex(desc, 6))
    (OUT / "net_flow_cross_market_heterogeneity_latex.tex").write_text(simple_latex(het, 4))
    (OUT / "net_flow_predictability_ridge_latex.tex").write_text(simple_latex(pred, 4))

    meta = {
        "signals": {"B_net": "hourly event-level borrow log increments, ex-accrual", "S_net": "hourly net_mark supply flow, ex-accrual"},
        "descriptive_tests": ["sd", "iqr", "q95_abs", "cross-market CV for each"],
        "predictive_model": "Ridge regression, alpha=5, same lagged common state/exogenous features for B_net and S_net, train fit and validation evaluation",
        "lookahead_control": "state/exogenous features and own-flow lags are shifted by one hour",
        "markets": [id_to_name[m] for m in mids],
    }
    (OUT / "diagnostic_config.json").write_text(json.dumps(meta, indent=2))

    print("Wrote", OUT)
    print("\nDESCRIPTIVE")
    print(desc.to_string(index=False))
    print("\nHETEROGENEITY")
    print(het.to_string(index=False))
    print("\nPREDICTABILITY")
    print(pred.to_string(index=False))
    print("\nPREDICTABILITY SUMMARY")
    print(pred_summary.to_string(index=False))

if __name__ == "__main__":
    main()
