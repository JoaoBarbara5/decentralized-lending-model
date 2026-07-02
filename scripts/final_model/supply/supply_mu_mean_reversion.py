"""Supply conditional-location mean-reversion diagnostic.

Train-only diagnostic for the normalized active supply mark e_t = net_mark_t / psi_t.
The final conditional-location model uses eps_lag1, i.e. the previous-hour normalized
mark, as a predictor of the current active mark. This script tests that specific
mechanism by regressing e_t on e_{t-1} for current active hours.

Outputs are written to supply_mu_mean_reversion_out/:
  - supply_mu_mean_reversion.csv
  - supply_mu_mean_reversion_latex.tex
  - supply_mu_mean_reversion_scatter.png
  - supply_mu_mean_reversion_config.json
"""
from __future__ import annotations

import json
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "supply_mu_mean_reversion_out"
SCALE_SCRIPT = HERE / "supply_scale_diagnostics.py"
EPS = 1e-12


def load_scale_module():
    spec = importlib.util.spec_from_file_location("supply_scale_diagnostics", SCALE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def ols_lag_test(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """OLS y = a + b x with standard t-test for b=0."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    n = len(y)
    if n < 5 or np.var(x) <= 0 or np.var(y) <= 0:
        return dict(n=n, beta=np.nan, intercept=np.nan, corr=np.nan, t_stat=np.nan, p_value=np.nan, r2=np.nan)
    xbar = x.mean()
    ybar = y.mean()
    sxx = np.sum((x - xbar) ** 2)
    sxy = np.sum((x - xbar) * (y - ybar))
    beta = sxy / sxx
    intercept = ybar - beta * xbar
    resid = y - (intercept + beta * x)
    sigma2 = np.sum(resid ** 2) / (n - 2)
    se_beta = np.sqrt(sigma2 / sxx)
    t_stat = beta / se_beta
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 2)
    corr = np.corrcoef(x, y)[0, 1]
    r2 = corr ** 2
    return dict(n=n, beta=beta, intercept=intercept, corr=corr, t_stat=t_stat, p_value=p_value, r2=r2)


def simple_latex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Market & $W_\psi$ & $n$ & $\hat\beta_{lag}$ & Corr. & $t$ & $p$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        pval = "<0.001" if r["p_value"] < 0.001 else f"{r['p_value']:.3f}"
        lines.append(
            f"{r['market']} & {int(r['W_h'])} & {int(r['n'])} & "
            f"{r['beta']:.4f} & {r['corr']:.4f} & {r['t_stat']:.2f} & {pval} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ssd = load_scale_module()
    OUT.mkdir(parents=True, exist_ok=True)
    id_to_name, mids = ssd.market_maps()

    rows = []
    pooled_x = []
    pooled_y = []
    plot_records = []

    for mid in mids:
        market = id_to_name[mid]
        W = 168  # methodology scale window used for all three markets until path-level refit
        tr = ssd.read_panel("train", mid)
        net = tr["net_mark"].to_numpy(float)
        psi = ssd.psi_trailing(net, W)
        e = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)
        e_lag = np.r_[0.0, e[:-1]]
        active_now = np.abs(net) > EPS
        # Match the model: current active rows only, previous-hour normalized mark as predictor.
        x = e_lag[active_now]
        y = e[active_now]
        d = ols_lag_test(x, y)
        rows.append({"market": market, "W_h": W, **d})
        pooled_x.append(x)
        pooled_y.append(y)

        # For plotting, winsorize only the displayed points to keep the figure readable.
        px = np.clip(x, np.nanquantile(x, 0.005), np.nanquantile(x, 0.995))
        py = np.clip(y, np.nanquantile(y, 0.005), np.nanquantile(y, 0.995))
        plot_records.append(pd.DataFrame({"market": market, "e_lag1": px, "e_t": py}))

    pooled_x = np.concatenate(pooled_x)
    pooled_y = np.concatenate(pooled_y)
    pooled = ols_lag_test(pooled_x, pooled_y)
    rows.append({"market": "Pooled", "W_h": -1, **pooled})

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "supply_mu_mean_reversion.csv", index=False)
    (OUT / "supply_mu_mean_reversion_latex.tex").write_text(simple_latex(res), encoding="utf-8")

    # Figure: three market panels plus pooled relationship via table only.
    fig, axes = plt.subplots(1, len(mids), figsize=(12, 3.5), sharex=False, sharey=False)
    if len(mids) == 1:
        axes = [axes]
    plot_df = pd.concat(plot_records, ignore_index=True)
    for ax, mid in zip(axes, mids):
        market = id_to_name[mid]
        sub = plot_df[plot_df.market == market]
        rr = res[res.market == market].iloc[0]
        ax.scatter(sub.e_lag1, sub.e_t, s=5, alpha=0.16, linewidths=0)
        xs = np.linspace(sub.e_lag1.min(), sub.e_lag1.max(), 100)
        ax.plot(xs, rr.intercept + rr.beta * xs, color="crimson", linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.4)
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.4)
        ax.set_title(f"{market} (W={int(rr.W_h)}h)")
        ax.set_xlabel(r"$e_{t-1}$")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(r"$e_t$ on active hours")
    fig.tight_layout()
    fig.savefig(OUT / "supply_mu_mean_reversion_scatter.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    config = {
        "split": "train only",
        "target": "current active normalized supply mark e_t = net_mark_t / psi_t",
        "predictor": "previous-hour normalized mark e_{t-1}, matching eps_lag1 in the conditional-location model",
        "rows_used": "current active hours only; previous hour may be inactive and then contributes near zero",
        "test": "OLS slope/t-test and Pearson correlation for e_t = alpha + beta e_{t-1} + error",
        "alternative_interpretation": "negative beta/correlation indicates short-run mean reversion/cancellation",
        "scale_windows_h": ssd.SELECTED_W,
    }
    (OUT / "supply_mu_mean_reversion_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Wrote", OUT)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
