"""Parametric goodness-of-fit tests for borrow body marks.

Body marks are train-only event-level magnitudes below the deployed q=0.97
market/channel threshold. Candidate positive-support distributions are fit by
truncated maximum likelihood on (0, u), where u is the body/tail threshold.

Goodness of fit uses PIT -> Anderson-Darling for uniformity, with a parametric
bootstrap null: simulate from fitted truncated candidate, refit, recompute AD.
This accounts for parameter estimation and avoids the anti-conservative plain
uniform null.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
INPUT = HERE / "borrow_log_increments_train.csv"
OUT_DIR = HERE / "borrow_body_mark_parametric_gof_out"
OUT_DIR.mkdir(exist_ok=True)

Q = 0.97
BOOT = 300
SEED = 20260625
EPS = 1e-12
MARKETS = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
CHANNELS = ["B+", "B-"]
FAMILIES = ["exponential", "gamma", "lognormal", "weibull", "gpd"]


@dataclass
class Fit:
    family: str
    params: tuple[float, ...]
    nll: float
    converged: bool


def ad_uniform_stat(p: np.ndarray) -> float:
    p = np.sort(np.clip(np.asarray(p, float), EPS, 1.0 - EPS))
    n = len(p)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(p) + np.log(1.0 - p[::-1]))))


def cdf_raw(family: str, x: np.ndarray | float, params: tuple[float, ...]) -> np.ndarray:
    if family == "exponential":
        (scale,) = params
        return stats.expon.cdf(x, loc=0.0, scale=scale)
    if family == "gamma":
        a, scale = params
        return stats.gamma.cdf(x, a, loc=0.0, scale=scale)
    if family == "lognormal":
        sigma, scale = params
        return stats.lognorm.cdf(x, sigma, loc=0.0, scale=scale)
    if family == "weibull":
        c, scale = params
        return stats.weibull_min.cdf(x, c, loc=0.0, scale=scale)
    if family == "gpd":
        xi, scale = params
        return stats.genpareto.cdf(x, xi, loc=0.0, scale=scale)
    raise ValueError(family)


def logpdf_raw(family: str, x: np.ndarray, params: tuple[float, ...]) -> np.ndarray:
    if family == "exponential":
        (scale,) = params
        return stats.expon.logpdf(x, loc=0.0, scale=scale)
    if family == "gamma":
        a, scale = params
        return stats.gamma.logpdf(x, a, loc=0.0, scale=scale)
    if family == "lognormal":
        sigma, scale = params
        return stats.lognorm.logpdf(x, sigma, loc=0.0, scale=scale)
    if family == "weibull":
        c, scale = params
        return stats.weibull_min.logpdf(x, c, loc=0.0, scale=scale)
    if family == "gpd":
        xi, scale = params
        return stats.genpareto.logpdf(x, xi, loc=0.0, scale=scale)
    raise ValueError(family)


def unpack(family: str, z: np.ndarray) -> tuple[float, ...]:
    if family == "exponential":
        return (float(np.exp(z[0])),)
    if family == "gamma":
        return (float(np.exp(z[0])), float(np.exp(z[1])))
    if family == "lognormal":
        return (float(np.exp(z[0])), float(np.exp(z[1])))
    if family == "weibull":
        return (float(np.exp(z[0])), float(np.exp(z[1])))
    if family == "gpd":
        # xi can be negative, but keep away from impossible/unstable regions.
        xi = float(-0.95 + 5.95 / (1.0 + np.exp(-z[0])))
        return (xi, float(np.exp(z[1])))
    raise ValueError(family)


def initial_z(family: str, x: np.ndarray) -> np.ndarray:
    m = max(float(np.mean(x)), EPS)
    s = max(float(np.std(x, ddof=1)), EPS)
    if family == "exponential":
        return np.array([np.log(m)])
    if family == "gamma":
        a = max((m / s) ** 2, 0.2)
        scale = max(s * s / m, EPS)
        return np.log([a, scale])
    if family == "lognormal":
        lx = np.log(np.maximum(x, EPS))
        return np.array([np.log(max(float(np.std(lx, ddof=1)), 0.05)), float(np.mean(lx))])
    if family == "weibull":
        return np.log([1.0, m])
    if family == "gpd":
        xi0 = 0.2
        zxi = np.log((xi0 + 0.95) / (5.0 - xi0))
        return np.array([zxi, np.log(m)])
    raise ValueError(family)


def fit_truncated(family: str, x: np.ndarray, u: float) -> Fit:
    x = np.asarray(x, float)
    z0 = initial_z(family, x)

    def nll(z: np.ndarray) -> float:
        params = unpack(family, z)
        fu = float(cdf_raw(family, u, params))
        if not np.isfinite(fu) or fu <= EPS:
            return 1e100
        lp = logpdf_raw(family, x, params) - np.log(fu)
        if not np.all(np.isfinite(lp)):
            return 1e100
        return -float(lp.sum())

    opt = optimize.minimize(nll, z0, method="Nelder-Mead", options={"maxiter": 5000, "xatol": 1e-7, "fatol": 1e-7})
    if not opt.success:
        opt2 = optimize.minimize(nll, z0, method="BFGS", options={"maxiter": 2000})
        if opt2.fun < opt.fun:
            opt = opt2
    return Fit(family=family, params=unpack(family, opt.x), nll=float(opt.fun), converged=bool(opt.success))


def pit_truncated(x: np.ndarray, u: float, fit: Fit) -> np.ndarray:
    fu = float(cdf_raw(fit.family, u, fit.params))
    return np.clip(cdf_raw(fit.family, x, fit.params) / max(fu, EPS), EPS, 1.0 - EPS)


def sample_truncated(n: int, u: float, fit: Fit, rng: np.random.Generator) -> np.ndarray:
    fu = float(cdf_raw(fit.family, u, fit.params))
    p = rng.uniform(EPS, max(fu, EPS), size=n)
    if fit.family == "exponential":
        (scale,) = fit.params
        return stats.expon.ppf(p, loc=0.0, scale=scale)
    if fit.family == "gamma":
        a, scale = fit.params
        return stats.gamma.ppf(p, a, loc=0.0, scale=scale)
    if fit.family == "lognormal":
        sigma, scale = fit.params
        return stats.lognorm.ppf(p, sigma, loc=0.0, scale=scale)
    if fit.family == "weibull":
        c, scale = fit.params
        return stats.weibull_min.ppf(p, c, loc=0.0, scale=scale)
    if fit.family == "gpd":
        xi, scale = fit.params
        return stats.genpareto.ppf(p, xi, loc=0.0, scale=scale)
    raise ValueError(fit.family)


def bootstrap_pvalue(x: np.ndarray, u: float, fit: Fit, a2_obs: float, rng: np.random.Generator) -> tuple[float, float, float]:
    sims = []
    failures = 0
    for _ in range(BOOT):
        xb = sample_truncated(len(x), u, fit, rng)
        fb = fit_truncated(fit.family, xb, u)
        if not np.isfinite(fb.nll):
            failures += 1
            continue
        pb = pit_truncated(xb, u, fb)
        sims.append(ad_uniform_stat(pb))
    sims = np.asarray(sims, float)
    p = float((np.sum(sims >= a2_obs) + 1) / (len(sims) + 1)) if len(sims) else float("nan")
    return p, float(np.quantile(sims, 0.95)) if len(sims) else float("nan"), float(failures)


def body_samples(df: pd.DataFrame, market: str, channel: str) -> tuple[np.ndarray, float, int, int]:
    x_all = df.loc[(df["market"] == market) & (df["channel"] == channel), "log_increment"].abs().to_numpy()
    u = float(np.quantile(x_all, Q))
    x_body = x_all[(x_all > 0) & (x_all < u)]
    return x_body, u, len(x_all), int(np.sum(x_all > u))


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(INPUT)
    rows = []
    best_rows = []
    qq_examples = []

    for channel in CHANNELS:
        for market in MARKETS:
            x, u, n_events, n_tail = body_samples(df, market, channel)
            for fam in FAMILIES:
                fit = fit_truncated(fam, x, u)
                pit = pit_truncated(x, u, fit)
                a2 = ad_uniform_stat(pit)
                p_boot, cv95, failures = bootstrap_pvalue(x, u, fit, a2, rng)
                rows.append({
                    "channel": channel,
                    "market": market,
                    "family": fam,
                    "n_body": len(x),
                    "n_events": n_events,
                    "n_tail": n_tail,
                    "u_log": u,
                    "u_pct": float(np.expm1(u) * 100.0),
                    "params": ";".join(f"{v:.8g}" for v in fit.params),
                    "nll": fit.nll,
                    "ad_stat": a2,
                    "boot_p_value": p_boot,
                    "boot_cv95": cv95,
                    "boot_reps": BOOT,
                    "boot_failures": failures,
                    "decision_5pct": "reject" if p_boot < 0.05 else "fail_to_reject",
                    "converged": fit.converged,
                })
                qq_examples.append((channel, market, fam, x, u, fit, pit))

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "borrow_body_mark_parametric_gof.csv", index=False)

    best = res.sort_values(["channel", "market", "boot_p_value"], ascending=[True, True, False]).groupby(["channel", "market"], as_index=False).first()
    best.to_csv(OUT_DIR / "borrow_body_mark_best_parametric_by_group.csv", index=False)

    # Compact heatmap-like p-value table.
    piv = res.pivot_table(index=["channel", "market"], columns="family", values="boot_p_value", aggfunc="first").reset_index()
    piv.to_csv(OUT_DIR / "borrow_body_mark_parametric_pvalues_wide.csv", index=False)

    # Plot PIT QQ panels for the best-by-bootstrap-p family in each market/channel.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for r, channel in enumerate(CHANNELS):
        for c, market in enumerate(MARKETS):
            ax = axes[r, c]
            brow = best[(best["channel"] == channel) & (best["market"] == market)].iloc[0]
            fam = brow["family"]
            rec = next(t for t in qq_examples if t[0] == channel and t[1] == market and t[2] == fam)
            pit = np.sort(rec[6])
            q = (np.arange(1, len(pit) + 1) - 0.5) / len(pit)
            ax.scatter(q, pit, s=5, alpha=0.45)
            ax.plot([0, 1], [0, 1], color="black", linewidth=1)
            ax.set_title(f"{market} {channel}: {fam}, p={brow['boot_p_value']:.3g}")
            ax.set_xlabel("Uniform quantile")
            ax.set_ylabel("PIT quantile")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "borrow_body_mark_best_parametric_pit_qq.png", dpi=200)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print("Bootstrap AD p-values by candidate family")
    print(piv.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    print("\nBest candidate per market/channel")
    print(best[["channel", "market", "family", "n_body", "ad_stat", "boot_p_value", "decision_5pct", "params"]].to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    print(f"\nWrote artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
