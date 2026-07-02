"""Supply residual innovation body/tail diagnostics.

Diagnostics for the residual innovation law eps0 after activity, scale and pooled mu:
  - body: empirical distribution, compare global/static vs trailing windows on validation body marks
  - tail: per-market/per-direction GPD fit on train exceedances; PIT Anderson-Darling MC GoF;
          QQ and fitted-CDF panel figures

Fit: train only. Body evaluation: validation only. Test untouched.
Artifacts written to supply_innovation_law_out/.
"""
from __future__ import annotations

import json
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import genpareto
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
OUT = HERE / "supply_innovation_law_out"
SCALE_SCRIPT = HERE / "supply_scale_diagnostics.py"
EPS = 1e-12
W_PSI = 168
RIDGE_ALPHA = 5.0
Q_TAIL = 0.975
WINDOWS = [("3 days", 72), ("1 week", 168), ("2 weeks", 336), ("4 weeks", 672), ("8 weeks", 1344)]
MC_B = 10000
RNG_SEED = 12345

MU_FEATS = [
    "eps_lag1", "nm6_norm", "spread", "incentive_apr", "U", "U_hi", "ln_rt",
    "log_age", "proto_logTVL", "proto_act_168h", "btc_vol_24h_log", "dd_7d",
]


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
    out["nm6_norm"] = np.divide(out["net_mom_6h"].to_numpy(float), psi, out=np.zeros_like(net), where=psi > 0)
    out["U_hi"] = np.maximum(pd.to_numeric(out["U"], errors="coerce").fillna(0.0).to_numpy() - 0.9, 0.0)
    return out


def fit_ridge(X: np.ndarray, y: np.ndarray):
    fill = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), fill, X)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0) + 1e-9
    r = Ridge(alpha=RIDGE_ALPHA).fit((Xf - mu) / sd, y)
    return r, fill, mu, sd


def pred_ridge(fit, X: np.ndarray) -> np.ndarray:
    r, fill, mu, sd = fit
    Xf = np.where(np.isnan(X), fill, X)
    return r.predict((Xf - mu) / sd)


def crps_sample(sample: np.ndarray, y: float) -> float:
    x = np.sort(np.asarray(sample, float))
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    term1 = np.mean(np.abs(x - y))
    coeff = np.arange(1, n + 1)
    term2 = (2.0 / (n * n)) * np.sum((2 * coeff - n - 1) * x)
    return float(term1 - 0.5 * term2)


def pit_empirical(sample: np.ndarray, y: float) -> float:
    x = np.asarray(sample, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return float(np.mean(x <= y))


def ad_uniform_stat(p: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12))
    n = len(x)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(x) + np.log(1 - x[::-1]))))


def ad_uniform_mc_p(p: np.ndarray, B: int = MC_B, seed: int = RNG_SEED) -> tuple[float, float]:
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    n = len(p)
    if n < 5:
        return np.nan, np.nan
    obs = ad_uniform_stat(p)
    rng = np.random.default_rng(seed)
    sims = np.array([ad_uniform_stat(rng.random(n)) for _ in range(B)])
    return obs, float((np.sum(sims >= obs) + 1) / (B + 1))


def build_panels():
    ssd = load_scale_module()
    id_to_name, mids = ssd.market_maps()
    panels = {}
    Xtr_all, ytr_all = [], []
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
        X = full[MU_FEATS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        y = full["eps"].to_numpy(float)
        mtr = active.copy(); mtr[train_n:] = False
        Xtr_all.append(X[mtr]); ytr_all.append(y[mtr])
        panels[market] = {"full": full, "train_n": train_n, "active": active, "X": X, "y": y}
    mu_fit = fit_ridge(np.vstack(Xtr_all), np.concatenate(ytr_all))
    for market, d in panels.items():
        d["mu_hat"] = pred_ridge(mu_fit, d["X"])
        d["eps0"] = d["y"] - d["mu_hat"]
    return panels


def classify_thresholds(eps0_train_active: np.ndarray):
    up = eps0_train_active[eps0_train_active > 0]
    dn = -eps0_train_active[eps0_train_active < 0]
    u_up = float(np.quantile(up, Q_TAIL)) if len(up) >= 30 else np.inf
    u_dn = float(np.quantile(dn, Q_TAIL)) if len(dn) >= 30 else np.inf
    return u_up, u_dn


def is_body_signed(x: np.ndarray, u_up: float, u_dn: float) -> np.ndarray:
    x = np.asarray(x, float)
    return ((x > 0) & (x <= u_up)) | ((x < 0) & (-x <= u_dn))


def body_window_diagnostics(panels: dict) -> pd.DataFrame:
    rows = []
    detail_rows = []
    pits_by_model = {label: [] for label, _ in WINDOWS}
    pits_by_model["Global/static"] = []
    for market, d in panels.items():
        full = d["full"]; train_n = d["train_n"]; active = d["active"]; eps0 = d["eps0"]
        train_active = active.copy(); train_active[train_n:] = False
        val_active = active.copy(); val_active[:train_n] = False
        u_up, u_dn = classify_thresholds(eps0[train_active])
        train_body = train_active & is_body_signed(eps0, u_up, u_dn)
        val_body = val_active & is_body_signed(eps0, u_up, u_dn)
        idx = np.where(val_body)[0]
        global_pool = eps0[train_body]
        for label, W in WINDOWS + [("Global/static", -1)]:
            crps_vals = []
            pits = []
            for t in idx:
                if W == -1:
                    pool = eps0[:t][train_body[:t]]  # this is effectively all train body in validation
                    if len(pool) < 30:
                        pool = global_pool
                else:
                    lo = max(0, t - W)
                    m = active[lo:t] & is_body_signed(eps0[lo:t], u_up, u_dn)
                    pool = eps0[lo:t][m]
                    if len(pool) < 30:
                        pool = global_pool
                crps_vals.append(crps_sample(pool, eps0[t]))
                pits.append(pit_empirical(pool, eps0[t]))
            A2, p_ad = ad_uniform_mc_p(np.array(pits), seed=RNG_SEED + len(rows))
            rows.append({
                "market": market,
                "window": label,
                "window_h": W,
                "n_val_body": int(len(idx)),
                "mean_crps": float(np.nanmean(crps_vals)),
                "median_crps": float(np.nanmedian(crps_vals)),
                "pit_ad_A2": A2,
                "pit_ad_p": p_ad,
                "pit_mean": float(np.nanmean(pits)),
                "pit_sd": float(np.nanstd(pits, ddof=1)),
            })
            pits_by_model[label].extend(pits)
            detail_rows.extend({"market": market, "window": label, "pit": p, "crps": c} for p, c in zip(pits, crps_vals))

    # aggregate row matching thesis-style table
    agg = []
    detail = pd.DataFrame(detail_rows)
    for label, W in WINDOWS + [("Global/static", -1)]:
        sub = detail[detail.window == label]
        A2, p_ad = ad_uniform_mc_p(sub.pit.to_numpy(), seed=RNG_SEED + 999 + (0 if W == -1 else W))
        agg.append({
            "window": label,
            "window_h": W,
            "mean_crps": float(sub.crps.mean()),
            "median_crps": float(sub.crps.median()),
            "pit_ad_A2": A2,
            "pit_ad_p": p_ad,
            "val_marks": int(len(sub)),
        })
    pd.DataFrame(rows).to_csv(OUT / "supply_body_empirical_window_by_market.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(OUT / "supply_body_empirical_window_detail.csv", index=False)
    return pd.DataFrame(agg)


def tail_gpd_diagnostics(panels: dict) -> tuple[pd.DataFrame, pd.DataFrame, float, float, int]:
    rows = []
    pit_records = []
    for market, d in panels.items():
        train_n = d["train_n"]; active = d["active"]; eps0 = d["eps0"]
        train_active = active.copy(); train_active[train_n:] = False
        u_up, u_dn = classify_thresholds(eps0[train_active])
        for direction, signed_vals, u in [
            ("+", eps0[train_active & (eps0 > 0)], u_up),
            ("-", -eps0[train_active & (eps0 < 0)], u_dn),
        ]:
            vals = signed_vals[np.isfinite(signed_vals) & (signed_vals > 0)]
            exc = vals[vals > u] - u
            if len(exc) >= 8:
                xi, _, beta = genpareto.fit(exc, floc=0.0)
                pit = genpareto.cdf(exc, xi, loc=0.0, scale=beta)
                pit = np.clip(pit, 1e-12, 1 - 1e-12)
                A2, p_ad_row = ad_uniform_mc_p(pit, seed=RNG_SEED + len(rows))
            else:
                xi = beta = np.nan
                pit = np.array([])
                A2 = p_ad_row = np.nan
            rows.append({
                "channel": f"S{direction}",
                "market": market,
                "n_tail": int(len(exc)),
                "u": float(u),
                "xi": float(xi),
                "beta": float(beta),
                "pit_mean": float(np.mean(pit)) if len(pit) else np.nan,
                "pit_sd": float(np.std(pit, ddof=1)) if len(pit) > 1 else np.nan,
                "pit_ad_A2": A2,
                "pit_ad_p": p_ad_row,
            })
            for p, e in zip(pit, exc):
                pit_records.append({"channel": f"S{direction}", "market": market, "pit": p, "excess": e, "u": u, "xi": xi, "beta": beta})
    table = pd.DataFrame(rows)
    pits = pd.DataFrame(pit_records)
    A2_pool, p_pool = ad_uniform_mc_p(pits.pit.to_numpy(), seed=RNG_SEED + 4242)
    return table, pits, A2_pool, p_pool, len(pits)


def make_tail_figures(tail: pd.DataFrame, pits: pd.DataFrame):
    # QQ panels
    order = [("S+", "CBBTC/USDC"), ("S+", "WBTC/USDT"), ("S+", "WBTC/USDC"),
             ("S-", "CBBTC/USDC"), ("S-", "WBTC/USDT"), ("S-", "WBTC/USDC")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, (ch, market) in zip(axes.ravel(), order):
        row = tail[(tail.channel == ch) & (tail.market == market)].iloc[0]
        sub = pits[(pits.channel == ch) & (pits.market == market)]
        exc = np.sort(sub.excess.to_numpy(float))
        n = len(exc)
        if n > 0:
            pp = (np.arange(1, n + 1) - 0.5) / n
            q = genpareto.ppf(pp, row.xi, loc=0.0, scale=row.beta)
            ax.scatter(q, exc, s=12, alpha=0.75)
            lim = max(np.nanmax(q), np.nanmax(exc)) * 1.05
            ax.plot([0, lim], [0, lim], color="black", linewidth=1.0, alpha=0.7)
        ax.set_title(f"{market} {ch} (n={int(row.n_tail)})")
        ax.set_xlabel("Fitted GPD quantile")
        ax.set_ylabel("Observed excess")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "supply_tail_gpd_qq.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # CDF panels
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, (ch, market) in zip(axes.ravel(), order):
        row = tail[(tail.channel == ch) & (tail.market == market)].iloc[0]
        sub = pits[(pits.channel == ch) & (pits.market == market)]
        exc = np.sort(sub.excess.to_numpy(float))
        n = len(exc)
        if n > 0:
            emp = np.arange(1, n + 1) / n
            xs = np.linspace(0, max(exc) * 1.05, 250)
            cdf = genpareto.cdf(xs, row.xi, loc=0.0, scale=row.beta)
            ax.scatter(exc, emp, s=12, alpha=0.75, label="Observed tail points")
            ax.plot(xs, cdf, color="black", linewidth=1.2, label="Fitted GPD CDF")
        ax.set_title(f"{market} {ch} (n={int(row.n_tail)})")
        ax.set_xlabel("Excess over threshold")
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.2)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(OUT / "supply_tail_gpd_cdf.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def latex_body(df: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Window & Mean CRPS & Median CRPS & PIT AD $p$ & PIT mean & Val. marks \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r['window']} & {r['mean_crps']:.4f} & {r['median_crps']:.4f} & {r['pit_ad_p']:.4f} & {r.get('pit_mean', np.nan):.3f} & {int(r['val_marks'])} \\")
        if r['window'] == '8 weeks':
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def latex_tail(df: pd.DataFrame, A2: float, p: float, n: int) -> str:
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Channel & Market & $n_{tail}$ & $u$ & $\xi$ & $\beta_m$ & PIT mean & PIT sd \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(f"${r['channel']}$ & {r['market']} & {int(r['n_tail'])} & {r['u']:.3f} & {r['xi']:.3f} & {r['beta']:.3f} & {r['pit_mean']:.3f} & {r['pit_sd']:.3f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", "",
              f"% Pooled PIT sample: n={n}, AD A2={A2:.3f}, MC p={p:.4f}\n"]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panels = build_panels()

    body = body_window_diagnostics(panels)
    body.to_csv(OUT / "supply_body_empirical_window_summary.csv", index=False)
    (OUT / "supply_body_empirical_window_summary_latex.tex").write_text(latex_body(body), encoding="utf-8")

    tail, pits, A2_pool, p_pool, n_pool = tail_gpd_diagnostics(panels)
    tail.to_csv(OUT / "supply_tail_gpd_parameters_pit.csv", index=False)
    pits.to_csv(OUT / "supply_tail_gpd_pits.csv", index=False)
    (OUT / "supply_tail_gpd_parameters_pit_latex.tex").write_text(latex_tail(tail, A2_pool, p_pool, n_pool), encoding="utf-8")
    make_tail_figures(tail, pits)

    config = {
        "split_fit": "train only",
        "body_eval_split": "validation body marks only; test untouched",
        "scale_window_h": W_PSI,
        "tail_quantile_per_direction": Q_TAIL,
        "mu_model": f"pooled Ridge alpha={RIDGE_ALPHA}",
        "tail_model": "per-market, per-direction GPD fitted by MLE on exceedances over q=0.975",
        "body_models": ["global/static empirical train body", "trailing empirical body windows"],
        "pooled_tail_pit_ad": {"n": n_pool, "A2": A2_pool, "mc_p": p_pool, "mc_B": MC_B},
    }
    (OUT / "supply_innovation_law_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Wrote", OUT)
    print("\nBODY WINDOW SUMMARY")
    print(body.to_string(index=False))
    print("\nTAIL GPD TABLE")
    print(tail.to_string(index=False))
    print(f"\nPooled tail PIT AD: n={n_pool}, A2={A2_pool:.4f}, MC p={p_pool:.4f}")


if __name__ == "__main__":
    main()
