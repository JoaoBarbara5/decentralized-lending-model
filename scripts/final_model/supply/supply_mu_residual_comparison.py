"""Supply conditional-location residual comparison.

Compares three conditional-location specifications for the normalized active supply mark
    e_t = net_mark_t / psi_t
using the final v1d3 feature set:
    no location:      mu_t = 0
    per-market Ridge: mu_t = f_m(z_t)
    pooled Ridge:     mu_t = f(z_t) fit across all markets

Fit split: train only. Diagnostics are reported on validation active marks, with train
metrics included for audit. Test split untouched.

Artifacts written to supply_mu_residual_comparison_out/.
"""
from __future__ import annotations

import json
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "supply_mu_residual_comparison_out"
SCALE_SCRIPT = HERE / "supply_scale_diagnostics.py"
EPS = 1e-12
W_COMMON = 168
RIDGE_ALPHA = 5.0

DYN = ["eps_lag1", "nm6_norm", "spread", "incentive_apr", "U", "U_hi", "ln_rt"]
CTX = ["log_age", "proto_logTVL", "proto_act_168h", "btc_vol_24h_log", "dd_7d"]
FEATS = DYN + CTX


def load_scale_module():
    spec = importlib.util.spec_from_file_location("supply_scale_diagnostics", SCALE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def add_mu_features(df: pd.DataFrame, psi: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    net = out["net_mark"].to_numpy(float)
    out["psi"] = psi
    out["eps"] = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)
    out["eps_lag1"] = pd.Series(out["eps"]).shift(1).fillna(0.0).to_numpy()
    if "net_mom_6h" in out.columns:
        nm6 = pd.to_numeric(out["net_mom_6h"], errors="coerce").fillna(0.0).to_numpy()
    else:
        nm6 = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
    out["nm6_norm"] = np.divide(nm6, psi, out=np.zeros_like(nm6), where=psi > 0)
    out["U_hi"] = np.maximum(pd.to_numeric(out["U"], errors="coerce").fillna(0.0).to_numpy() - 0.9, 0.0)
    return out


def load_market_panels(ssd):
    id_to_name, mids = ssd.market_maps()
    panels = {}
    for mid in mids:
        market = id_to_name[mid]
        tr_raw = ssd.read_panel("train", mid)
        va_raw = ssd.read_panel("validate", mid)
        both_net = pd.concat([tr_raw[["net_mark"]], va_raw[["net_mark"]]], ignore_index=True)["net_mark"].to_numpy(float)
        # Use one causal psi over train+val so validation psi can use previous validation history, as in simulation.
        psi_all = ssd.psi_trailing(both_net, W_COMMON)
        tr = add_mu_features(tr_raw, psi_all[:len(tr_raw)])
        va = add_mu_features(va_raw, psi_all[len(tr_raw):])
        panels[market] = {"train": tr, "val": va, "mid": mid}
    return panels


def active_xy(df: pd.DataFrame):
    active = df["net_mark"].abs().to_numpy(float) > EPS
    X = df[FEATS].apply(pd.to_numeric, errors="coerce").to_numpy(float)[active]
    y = df["eps"].to_numpy(float)[active]
    return X, y, active


def fit_ridge(X: np.ndarray, y: np.ndarray):
    fill = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), fill, X)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0) + 1e-9
    model = Ridge(alpha=RIDGE_ALPHA).fit((Xf - mu) / sd, y)
    return model, fill, mu, sd


def pred_ridge(fit, X: np.ndarray) -> np.ndarray:
    model, fill, mu, sd = fit
    Xf = np.where(np.isnan(X), fill, X)
    return model.predict((Xf - mu) / sd)


def acf1(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    x = x - x.mean()
    denom = np.dot(x, x)
    return float(np.dot(x[1:], x[:-1]) / denom) if denom > 0 else np.nan


def slope_on_lag(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan
    y = x[1:]
    lag = x[:-1]
    slope, intercept, r, p, se = stats.linregress(lag, y)
    return float(slope), float(p)


def lb_p_sq(x: np.ndarray, lag: int = 10) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < lag + 5:
        return np.nan
    return float(acorr_ljungbox(x**2, lags=[lag], return_df=True)["lb_pvalue"].iloc[0])


def summarize_resid(market: str, split: str, model_name: str, y: np.ndarray, muhat: np.ndarray) -> dict:
    resid = y - muhat
    mean = float(np.mean(resid))
    se = float(np.std(resid, ddof=1) / np.sqrt(len(resid))) if len(resid) > 1 else np.nan
    t = mean / se if se and np.isfinite(se) else np.nan
    p = float(2 * stats.t.sf(abs(t), df=len(resid)-1)) if len(resid) > 1 and np.isfinite(t) else np.nan
    lag_slope, lag_p = slope_on_lag(resid)
    return {
        "market": market,
        "split": split,
        "model": model_name,
        "n_active": len(y),
        "resid_mean": mean,
        "resid_mean_t": t,
        "resid_mean_p": p,
        "resid_median": float(np.median(resid)),
        "resid_sd": float(np.std(resid, ddof=1)),
        "resid_mae": float(mean_absolute_error(y, muhat)),
        "resid_rmse": float(np.sqrt(mean_squared_error(y, muhat))),
        "r2": float(r2_score(y, muhat)) if len(np.unique(y)) > 1 else np.nan,
        "acf1_resid": acf1(resid),
        "lag_slope_resid": lag_slope,
        "lag_slope_p": lag_p,
        "lb10_resid_sq_p": lb_p_sq(resid, lag=10),
        "skew": float(stats.skew(resid, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(resid, fisher=True, bias=False)),
    }


def simple_latex(df: pd.DataFrame, cols: list[str]) -> str:
    d = df[cols].copy()
    lines = [r"\begin{tabular}{lllrrrrrr}", r"\toprule"]
    lines.append(r"Market & Split & Model & Mean & $p_{mean}$ & RMSE & $R^2$ & ACF(1) \\")
    lines.append(r"\midrule")
    for _, r in d.iterrows():
        p = "<0.001" if r["resid_mean_p"] < 0.001 else f"{r['resid_mean_p']:.3f}"
        lines.append(
            f"{r['market']} & {r['split']} & {r['model']} & {r['resid_mean']:.4f} & {p} & "
            f"{r['resid_rmse']:.4f} & {r['r2']:.3f} & {r['acf1_resid']:.3f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ssd = load_scale_module()
    panels = load_market_panels(ssd)

    # Fit per-market Ridge and pooled Ridge on train active marks only.
    per_fits = {}
    pooled_X, pooled_y = [], []
    for market, parts in panels.items():
        Xtr, ytr, _ = active_xy(parts["train"])
        per_fits[market] = fit_ridge(Xtr, ytr)
        pooled_X.append(Xtr)
        pooled_y.append(ytr)
    pooled_fit = fit_ridge(np.vstack(pooled_X), np.concatenate(pooled_y))

    rows = []
    resid_plot_records = []
    coef_rows = []

    for market, fit in per_fits.items():
        model, fill, mu, sd = fit
        for feat, coef in zip(FEATS, model.coef_):
            coef_rows.append({"fit": "per_market", "market": market, "feature": feat, "coef_standardized": coef})
    model, fill, mu, sd = pooled_fit
    for feat, coef in zip(FEATS, model.coef_):
        coef_rows.append({"fit": "pooled", "market": "Pooled", "feature": feat, "coef_standardized": coef})

    for market, parts in panels.items():
        for split in ["train", "val"]:
            X, y, active = active_xy(parts[split])
            preds = {
                "none": np.zeros_like(y),
                "per_market_ridge": pred_ridge(per_fits[market], X),
                "pooled_ridge": pred_ridge(pooled_fit, X),
            }
            for name, muhat in preds.items():
                rows.append(summarize_resid(market, split, name, y, muhat))
                if split == "val":
                    resid = y - muhat
                    resid_plot_records.append(pd.DataFrame({
                        "market": market,
                        "model": name,
                        "resid": resid,
                    }))

    res = pd.DataFrame(rows)
    coef = pd.DataFrame(coef_rows)
    res.to_csv(OUT / "supply_mu_residual_diagnostics.csv", index=False)
    coef.to_csv(OUT / "supply_mu_ridge_coefficients.csv", index=False)
    val = res[res.split == "val"].copy()
    (OUT / "supply_mu_residual_diagnostics_latex.tex").write_text(
        simple_latex(val, ["market", "split", "model", "resid_mean", "resid_mean_p", "resid_rmse", "r2", "acf1_resid"]),
        encoding="utf-8",
    )

    # Residual density figure: one panel per market, three curves.
    plot_df = pd.concat(resid_plot_records, ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    markets = list(panels.keys())
    colors = {"none": "black", "per_market_ridge": "tab:blue", "pooled_ridge": "tab:orange"}
    labels = {"none": "No location", "per_market_ridge": "Per-market Ridge", "pooled_ridge": "Pooled Ridge"}
    for ax, market in zip(axes, markets):
        subm = plot_df[plot_df.market == market]
        lo, hi = np.nanquantile(subm.resid, [0.01, 0.99])
        xs = np.linspace(lo, hi, 400)
        for name in ["none", "per_market_ridge", "pooled_ridge"]:
            vals = subm[subm.model == name].resid.to_numpy(float)
            vals = vals[np.isfinite(vals)]
            if len(vals) < 10:
                continue
            kde = stats.gaussian_kde(vals)
            ax.plot(xs, kde(xs), color=colors[name], label=labels[name], linewidth=1.7)
            ax.axvline(np.mean(vals), color=colors[name], linestyle="--", alpha=0.45, linewidth=0.9)
        ax.axvline(0, color="grey", linewidth=0.9, alpha=0.6)
        ax.set_title(market)
        ax.set_xlabel("validation residual")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("density")
    axes[-1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "supply_mu_validation_residual_densities.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    config = {
        "split_fit": "train active marks only",
        "split_eval": "train and validation active marks; test untouched",
        "scale_window_h": W_COMMON,
        "ridge_alpha": RIDGE_ALPHA,
        "features_final_v1d3": FEATS,
        "models": ["none", "per_market_ridge", "pooled_ridge"],
        "target": "e_t = net_mark_t / psi_t on active supply hours",
        "residual": "epsilon_hat = e_t - mu_hat_t",
        "diagnostics": ["mean t-test", "RMSE", "MAE", "R2", "ACF(1)", "lag-slope test", "Ljung-Box on squared residuals", "skew", "excess kurtosis"],
    }
    (OUT / "supply_mu_residual_comparison_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Wrote", OUT)
    print("\nVALIDATION DIAGNOSTICS")
    cols = ["market", "model", "n_active", "resid_mean", "resid_mean_p", "resid_rmse", "r2", "acf1_resid", "lag_slope_resid", "lag_slope_p", "lb10_resid_sq_p", "skew", "excess_kurtosis"]
    print(val[cols].to_string(index=False))
    print("\nPOOLED COEFFICIENTS")
    print(coef[(coef.fit == "pooled")].sort_values("coef_standardized", key=lambda s: s.abs(), ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
