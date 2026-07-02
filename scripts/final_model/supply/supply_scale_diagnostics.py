#!/usr/bin/env python3
"""Supply scale-normalization diagnostics.

Tests whether trailing-median scaling reduces time-variation in active net-supply
mark magnitudes. For each primary market and candidate window W:
  - compute psi_t = trailing median |net_mark| over active hours, past-only
  - compute normalized active mark e_t = net_mark / psi_t
  - compare rolling magnitude-scale instability before/after scaling

Train split only for stationarity diagnostics; validation only used for a simple
one-step empirical-window score to summarize the window tradeoff. Test untouched.
"""
from __future__ import annotations

from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"matplotlib required: {exc}")

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
META = DATA / "decoded_data" / "market_metadata.csv"
OUT = Path(__file__).resolve().parent / "supply_scale_diagnostics_out"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY_NAMES = {"WBTC/USDC", "CBBTC/USDC", "WBTC/USDT"}
ORDER = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
WINDOWS = [72, 168, 336, 672, 1344]
ROLL_EVAL_W = 336
EPS = 1e-12
PSI_FLOOR = 1e-3

# Development/final selected scale windows from v1d3.WBEST.
SELECTED_W = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}


def market_maps() -> tuple[dict[str, str], list[str]]:
    m = pd.read_csv(META)
    id_to_name = dict(zip(m.market_id, m.market_name))
    prim = m.loc[m.primary_study_market.astype(bool) & m.market_name.isin(PRIMARY_NAMES)]
    name_to_id = dict(zip(prim.market_name, prim.market_id))
    return id_to_name, [name_to_id[n] for n in ORDER]


def read_panel(split: str, mid: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "supply_features" / split / f"{mid}.csv")
    df["net_mark"] = pd.to_numeric(df["net_mark"], errors="coerce").fillna(0.0)
    if "active" not in df.columns:
        df["active"] = (df["net_mark"].abs() > EPS).astype(int)
    else:
        df["active"] = pd.to_numeric(df["active"], errors="coerce").fillna(0).astype(int)
    return df


def psi_trailing(net: np.ndarray, W: int) -> np.ndarray:
    a = np.where(np.abs(net) > EPS, np.abs(net), np.nan)
    s = pd.Series(a).rolling(W, min_periods=min(10, W)).median().shift(1)
    g = np.nanmedian(a) if np.isfinite(a).any() else PSI_FLOOR
    return np.maximum(s.fillna(g).to_numpy(), PSI_FLOOR)


def rolling_active_median_abs(x: np.ndarray, W: int = ROLL_EVAL_W) -> np.ndarray:
    a = np.where(np.abs(x) > EPS, np.abs(x), np.nan)
    return pd.Series(a).rolling(W, min_periods=min(24, W)).median().to_numpy()


def instability_metrics(series: np.ndarray) -> dict[str, float]:
    v = np.asarray(series, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if len(v) < 5:
        return {"cv": np.nan, "q90_q10": np.nan, "iqr_over_median": np.nan, "median": np.nan}
    q10, q25, q50, q75, q90 = np.quantile(v, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "cv": float(np.std(v, ddof=1) / np.mean(v)),
        "q90_q10": float(q90 / q10) if q10 > 0 else np.nan,
        "iqr_over_median": float((q75 - q25) / q50) if q50 > 0 else np.nan,
        "median": float(q50),
    }


def crps_sample(sample: np.ndarray, y: float) -> float:
    x = np.asarray(sample, dtype=float)
    if len(x) == 0:
        return np.nan
    x = np.sort(x)
    n = len(x)
    term1 = np.mean(np.abs(x - y))
    # Efficient E|X-X'| for empirical sample.
    coeff = np.arange(1, n + 1)
    term2 = (2.0 / (n * n)) * np.sum((2 * coeff - n - 1) * x)
    return float(term1 - 0.5 * term2)


def window_empirical_score(train: pd.DataFrame, val: pd.DataFrame, W: int) -> dict[str, float]:
    # Sequential empirical normalized-mark score: at each validation active mark,
    # use past W hours of normalized active marks as predictive empirical law.
    all_df = pd.concat([train[["net_mark", "active"]], val[["net_mark", "active"]]], ignore_index=True)
    net = all_df["net_mark"].to_numpy(float)
    psi = psi_trailing(net, W)
    e = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)
    start = len(train)
    crps_vals = []
    abs_vals = []
    for t in range(start, len(all_df)):
        if abs(net[t]) <= EPS:
            continue
        lo = max(0, t - W)
        pool = e[lo:t][np.abs(net[lo:t]) > EPS]
        if len(pool) < 20:
            pool = e[:start][np.abs(net[:start]) > EPS]
        crps_vals.append(crps_sample(pool, e[t]))
        abs_vals.append(abs(e[t]))
    return {
        "val_active_n": int(len(crps_vals)),
        "val_norm_crps": float(np.nanmean(crps_vals)) if crps_vals else np.nan,
        "val_norm_abs_median": float(np.nanmedian(abs_vals)) if abs_vals else np.nan,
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
    rows = []
    raw_rows = []
    plot_data = []
    for mid in mids:
        market = id_to_name[mid]
        tr = read_panel("train", mid)
        va = read_panel("validate", mid)
        net_tr = tr["net_mark"].to_numpy(float)
        raw_roll = rolling_active_median_abs(net_tr, ROLL_EVAL_W)
        raw_m = instability_metrics(raw_roll)
        raw_rows.append({"market": market, **{f"raw_{k}": v for k, v in raw_m.items()}})
        for W in WINDOWS:
            psi = psi_trailing(net_tr, W)
            e = np.divide(net_tr, psi, out=np.zeros_like(net_tr), where=psi > 0)
            norm_roll = rolling_active_median_abs(e, ROLL_EVAL_W)
            norm_m = instability_metrics(norm_roll)
            sc = window_empirical_score(tr, va, W)
            row = {
                "market": market,
                "W_h": W,
                "selected_final": W == SELECTED_W[market],
                "raw_cv": raw_m["cv"],
                "norm_cv": norm_m["cv"],
                "cv_reduction_pct": 100 * (raw_m["cv"] - norm_m["cv"]) / raw_m["cv"] if raw_m["cv"] and np.isfinite(raw_m["cv"]) else np.nan,
                "raw_q90_q10": raw_m["q90_q10"],
                "norm_q90_q10": norm_m["q90_q10"],
                "q90_q10_reduction_pct": 100 * (raw_m["q90_q10"] - norm_m["q90_q10"]) / raw_m["q90_q10"] if raw_m["q90_q10"] and np.isfinite(raw_m["q90_q10"]) else np.nan,
                "raw_iqr_over_median": raw_m["iqr_over_median"],
                "norm_iqr_over_median": norm_m["iqr_over_median"],
                "iqr_over_median_reduction_pct": 100 * (raw_m["iqr_over_median"] - norm_m["iqr_over_median"]) / raw_m["iqr_over_median"] if raw_m["iqr_over_median"] and np.isfinite(raw_m["iqr_over_median"]) else np.nan,
                **sc,
            }
            rows.append(row)
            plot_data.append(pd.DataFrame({"market": market, "W_h": W, "kind": "normalized", "rolling_scale": norm_roll}))
        plot_data.append(pd.DataFrame({"market": market, "W_h": 0, "kind": "raw", "rolling_scale": raw_roll}))

    res = pd.DataFrame(rows)
    raw = pd.DataFrame(raw_rows)
    res.to_csv(OUT / "supply_scale_window_diagnostics.csv", index=False)
    raw.to_csv(OUT / "supply_scale_raw_instability.csv", index=False)
    selected = res[res.selected_final].copy()
    selected.to_csv(OUT / "supply_scale_selected_windows.csv", index=False)
    (OUT / "supply_scale_selected_windows_latex.tex").write_text(simple_latex(selected[["market", "W_h", "raw_cv", "norm_cv", "cv_reduction_pct", "raw_q90_q10", "norm_q90_q10", "q90_q10_reduction_pct", "val_norm_crps"]], 4))

    # Plot raw vs selected normalized rolling median scale.
    fig, axes = plt.subplots(len(mids), 1, figsize=(10, 7.5), sharex=False)
    if len(mids) == 1:
        axes = [axes]
    for ax, mid in zip(axes, mids):
        market = id_to_name[mid]
        tr = read_panel("train", mid)
        net_tr = tr["net_mark"].to_numpy(float)
        raw_roll = rolling_active_median_abs(net_tr, ROLL_EVAL_W)
        W = SELECTED_W[market]
        e = net_tr / psi_trailing(net_tr, W)
        norm_roll = rolling_active_median_abs(e, ROLL_EVAL_W)
        # Normalize raw rolling scale by its median so both lines are comparable visually.
        rr = raw_roll / np.nanmedian(raw_roll)
        nr = norm_roll / np.nanmedian(norm_roll)
        ax.plot(rr, label="Raw |mark| rolling median / median", alpha=0.85)
        ax.plot(nr, label=f"Scaled |e| rolling median / median (W={W}h)", alpha=0.85)
        ax.set_title(market)
        ax.set_ylabel("Relative rolling scale")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Train hour index")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "supply_scale_raw_vs_scaled_rolling_scale.png", dpi=180)
    plt.close(fig)

    config = {
        "component": "supply trailing median scale psi",
        "fit_split_for_stationarity": "train",
        "validation_usage": "sequential empirical normalized-mark score only; test untouched",
        "windows_h": WINDOWS,
        "rolling_eval_window_h": ROLL_EVAL_W,
        "selected_final_windows_h": SELECTED_W,
        "metrics": ["rolling active median abs CV", "q90/q10", "IQR/median", "validation normalized empirical CRPS"],
    }
    (OUT / "supply_scale_diagnostics_config.json").write_text(json.dumps(config, indent=2))

    print("Wrote", OUT)
    print("\nSELECTED WINDOWS")
    print(selected.to_string(index=False))
    print("\nALL WINDOWS")
    print(res.to_string(index=False))

if __name__ == "__main__":
    main()
