#!/usr/bin/env python3
"""Supply activity clustering diagnostic.

Computes the over-dispersion of 24h active-hour counts relative to an
independent Bernoulli activity model with the same average hourly active rate.

This motivates the path-level lognormal activity multiplier used later in the
joint multi-horizon calibration.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
DATA = REPO / "data" / "supply_features"
OUT = SCRIPT_DIR / "supply_activity_clustering_out"
OUT.mkdir(parents=True, exist_ok=True)

MARKETS = {
    "0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64": "CBBTC/USDC",
    "0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99": "WBTC/USDT",
    "0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49": "WBTC/USDC",
}
H = 24
EPS = 1e-12


def load_train(mid: str) -> pd.DataFrame:
    p = DATA / "train" / f"{mid}.csv"
    d = pd.read_csv(p).sort_values("hour").reset_index(drop=True)
    if "active" not in d.columns:
        d["active"] = (d["net_mark"].abs() > EPS).astype(int)
    return d


def active_count_diagnostic(active: np.ndarray) -> dict[str, float]:
    active = np.asarray(active, dtype=float)
    p = float(active.mean())
    # Non-overlapping 24h blocks to match the final forecast evaluation.
    n_blocks = len(active) // H
    counts = active[: n_blocks * H].reshape(n_blocks, H).sum(axis=1)
    mean_count = float(counts.mean())
    obs_var = float(counts.var(ddof=1))
    bern_var = float(H * p * (1.0 - p))
    ratio = float(obs_var / bern_var) if bern_var > 0 else np.nan
    return {
        "n_hours": int(len(active)),
        "n_24h_blocks": int(n_blocks),
        "hourly_active_rate": p,
        "mean_24h_active_count": mean_count,
        "observed_var_24h_count": obs_var,
        "independent_bernoulli_var": bern_var,
        "dispersion_ratio": ratio,
    }, counts


def make_plots(counts_by_market: dict[str, tuple[np.ndarray, float]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    xs = np.arange(H + 1)
    for ax, (market, (counts, p)) in zip(axes, counts_by_market.items()):
        bins = np.arange(-0.5, H + 1.5, 1.0)
        ax.hist(counts, bins=bins, density=True, alpha=0.65, label="Observed")
        ax.plot(xs, binom.pmf(xs, H, p), marker="o", ms=3, lw=1.2, label="Independent Bernoulli")
        ax.set_title(market)
        ax.set_xlabel("Active hours in 24h")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Probability")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "supply_activity_24h_count_distribution.png", dpi=220)
    plt.close(fig)


def main() -> None:
    rows = []
    counts_by_market = {}
    for mid, name in MARKETS.items():
        d = load_train(mid)
        diag, counts = active_count_diagnostic(d["active"].to_numpy())
        diag["market"] = name
        rows.append(diag)
        counts_by_market[name] = (counts, diag["hourly_active_rate"])
    out = pd.DataFrame(rows)[[
        "market",
        "n_hours",
        "n_24h_blocks",
        "hourly_active_rate",
        "mean_24h_active_count",
        "observed_var_24h_count",
        "independent_bernoulli_var",
        "dispersion_ratio",
    ]]
    out.to_csv(OUT / "supply_activity_clustering_diagnostic.csv", index=False)
    make_plots(counts_by_market)
    latex = out.copy()
    for c in ["hourly_active_rate", "mean_24h_active_count", "observed_var_24h_count", "independent_bernoulli_var", "dispersion_ratio"]:
        latex[c] = latex[c].map(lambda x: f"{x:.3f}")
    (OUT / "supply_activity_clustering_diagnostic_latex.tex").write_text(
        latex.to_latex(index=False, escape=False)
    )
    (OUT / "supply_activity_clustering_config.json").write_text(json.dumps({
        "split": "train",
        "horizon_hours": H,
        "activity_definition": "abs(net_mark) > 1e-12",
        "blocks": "non-overlapping 24h blocks",
        "dispersion_ratio": "Var(observed 24h active count) / (24*p*(1-p))",
    }, indent=2))
    print(out.to_string(index=False))
    print(f"\nWrote artifacts to {OUT}")


if __name__ == "__main__":
    main()
