#!/usr/bin/env python3
"""Supply drift re-anchor diagnostic.

Checks whether recent realized net-supply drift contains information about the
next 24h cumulative net-supply movement. This motivates the post-path local-level
re-anchor used later in joint calibration.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
DATA = REPO / "data" / "supply_features"
OUT = SCRIPT_DIR / "supply_drift_reanchor_out"
OUT.mkdir(parents=True, exist_ok=True)

MARKETS = {
    "0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64": "CBBTC/USDC",
    "0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99": "WBTC/USDT",
    "0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49": "WBTC/USDC",
}

H = 24
WD = 168


def read_split(mid: str, split: str) -> pd.DataFrame:
    p = DATA / split / f"{mid}.csv"
    return pd.read_csv(p).sort_values("hour").reset_index(drop=True)


def make_pairs(mid: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (recent projected drift, next 24h realized move).

    For validation, train is prepended only as past warm-up. Forecast origins are
    non-overlapping 24h origins inside the requested split.
    """
    train = read_split(mid, "train")
    if split == "train":
        full = train
        start = WD
        stop = len(full)
    else:
        target = read_split(mid, split)
        full = pd.concat([train, target], ignore_index=True)
        start = len(train)
        stop = len(full)
    net = full["net_mark"].fillna(0.0).to_numpy(float)
    xs, ys = [], []
    for o in range(start, stop - H, H):
        if o < WD:
            continue
        recent_projected = H * float(np.mean(net[o - WD:o]))
        realized_next = float(net[o + 1:o + 1 + H].sum())
        xs.append(recent_projected)
        ys.append(realized_next)
    return np.asarray(xs, float), np.asarray(ys, float)


def summarize(mid: str, market: str, split: str) -> dict[str, float]:
    x, y = make_pairs(mid, split)
    if len(x) < 5 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return {
            "market": market,
            "split": split,
            "n_origins": int(len(x)),
            "corr": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "p_value": np.nan,
            "mae_zero": float(np.mean(np.abs(y))) if len(y) else np.nan,
            "mae_recent_drift": float(np.mean(np.abs(y - x))) if len(y) else np.nan,
            "bias_zero": float(np.mean(-y)) if len(y) else np.nan,
            "bias_recent_drift": float(np.mean(x - y)) if len(y) else np.nan,
        }
    lr = linregress(x, y)
    return {
        "market": market,
        "split": split,
        "n_origins": int(len(x)),
        "corr": float(lr.rvalue),
        "slope": float(lr.slope),
        "intercept": float(lr.intercept),
        "p_value": float(lr.pvalue),
        "mae_zero": float(np.mean(np.abs(y))),
        "mae_recent_drift": float(np.mean(np.abs(y - x))),
        "bias_zero": float(np.mean(-y)),
        "bias_recent_drift": float(np.mean(x - y)),
    }


def plot_pairs() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=False, sharey=False)
    for row, split in enumerate(["train", "validate"]):
        for col, (mid, market) in enumerate(MARKETS.items()):
            ax = axes[row, col]
            x, y = make_pairs(mid, split)
            ax.scatter(x, y, s=12, alpha=0.6)
            if len(x) >= 5 and np.std(x) > 1e-15:
                lr = linregress(x, y)
                xx = np.linspace(np.nanmin(x), np.nanmax(x), 100)
                ax.plot(xx, lr.intercept + lr.slope * xx, color="black", lw=1)
            ax.axhline(0, color="grey", lw=0.7)
            ax.axvline(0, color="grey", lw=0.7)
            ax.set_title(f"{market} ({split})")
            ax.grid(alpha=0.25)
            if row == 1:
                ax.set_xlabel("Recent 168h drift projected to 24h")
            if col == 0:
                ax.set_ylabel("Next realized 24h net supply")
    fig.tight_layout()
    fig.savefig(OUT / "supply_drift_reanchor_scatter.png", dpi=220)
    plt.close(fig)


def main() -> None:
    rows = []
    for mid, market in MARKETS.items():
        for split in ["train", "validate"]:
            rows.append(summarize(mid, market, split))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "supply_drift_reanchor_diagnostic.csv", index=False)
    plot_pairs()
    latex = df.copy()
    for c in ["corr", "slope", "p_value", "mae_zero", "mae_recent_drift", "bias_zero", "bias_recent_drift"]:
        latex[c] = latex[c].map(lambda x: f"{x:.3g}")
    (OUT / "supply_drift_reanchor_diagnostic_latex.tex").write_text(latex.to_latex(index=False, escape=False))
    (OUT / "supply_drift_reanchor_config.json").write_text(json.dumps({
        "recent_drift_window_hours": WD,
        "forecast_horizon_hours": H,
        "origin_stride_hours": H,
        "recent_drift": "24 * mean(net_mark over previous 168h)",
        "target": "sum of net_mark over next 24h, using non-overlapping origins",
        "purpose": "motivate local-level post-path re-anchor; no simulation used",
    }, indent=2))
    print(df.to_string(index=False))
    print(f"\nWrote artifacts to {OUT}")


if __name__ == "__main__":
    main()
