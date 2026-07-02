#!/usr/bin/env python3
"""EVT threshold-stability diagnostics for log-flow jump magnitudes.

This script reproduces the peaks-over-threshold diagnostic used to choose the
body/tail split for the jump magnitude distributions in the final model.

Inputs are TRAIN only:
  - Borrow mark: |Delta logB|, two-sided.
  - Supply marks: Delta logS > 0 and -Delta logS for Delta logS < 0.

For each market/signal/direction and each candidate threshold quantile q:
  1. Set u = quantile(magnitudes, q).
  2. Fit a GPD to exceedances x - u by MLE with loc fixed at zero.
  3. Record shape xi, asymptotic SE(xi), number of exceedances and mean excess.

The automatic selection is a codified version of the usual visual rule:
"choose the lowest threshold after which xi is stable and the mean-excess plot
is approximately linear."  The final-model reference quantiles are also marked
and reported:
  - logB magnitude: q = 0.970
  - logS directional magnitudes: q = 0.975
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "data"
FEATURE_DIR = DATA_DIR / "combined_features" / "train"
METADATA_PATH = DATA_DIR / "decoded_data" / "market_metadata.csv"
OUT_DIR = SCRIPT_DIR / "out"

Q_GRID = np.unique(
    np.round(
        np.concatenate(
            [
                np.linspace(0.80, 0.995, 40),
                np.array([0.970, 0.975]),
            ]
        ),
        6,
    )
)

REFERENCE_Q = {
    ("logB", "abs"): 0.970,
    ("logS", "up"): 0.975,
    ("logS", "down"): 0.975,
}

MIN_EXCEEDANCES = 25
MIN_SUFFIX_POINTS = 5
STABLE_SHARE_REQUIRED = 0.80
MEAN_EXCESS_R2_REQUIRED = 0.90

OUTPUT_TABLE = OUT_DIR / "evt_threshold_selection.csv"
FIGURE_SPECS = [
    ("logB", "abs", OUT_DIR / "evt_threshold_stability__logB_abs.png"),
    ("logS", "up", OUT_DIR / "evt_threshold_stability__logS_up.png"),
    ("logS", "down", OUT_DIR / "evt_threshold_stability__logS_down.png"),
]


@dataclass(frozen=True)
class SeriesSpec:
    signal: str
    direction: str
    label: str
    reference_q: float


SERIES_SPECS = [
    SeriesSpec("logB", "abs", r"$|\Delta \ln B|$", 0.970),
    SeriesSpec("logS", "up", r"$\Delta \ln S > 0$", 0.975),
    SeriesSpec("logS", "down", r"$-\Delta \ln S,\ \Delta \ln S < 0$", 0.975),
]


def load_primary_markets() -> pd.DataFrame:
    metadata = pd.read_csv(METADATA_PATH)
    metadata["market_id"] = metadata["market_id"].str.lower()
    primary = metadata[metadata["primary_study_market"]].copy()
    return primary.sort_values(
        ["loan_symbol", "collateral_symbol", "feature_rows"],
        ascending=[True, True, False],
    )


def load_train_market(market_id: str) -> pd.DataFrame:
    path = FEATURE_DIR / f"{market_id}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, usecols=["datetime", "logB", "logS"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=False)
    return df.sort_values("datetime").reset_index(drop=True)


def build_magnitudes(df: pd.DataFrame, spec: SeriesSpec) -> np.ndarray:
    if spec.signal == "logB":
        increments = df["logB"].astype(float).diff().dropna().to_numpy()
        magnitudes = np.abs(increments)
    elif spec.signal == "logS" and spec.direction == "up":
        increments = df["logS"].astype(float).diff().dropna().to_numpy()
        magnitudes = increments[increments > 0.0]
    elif spec.signal == "logS" and spec.direction == "down":
        increments = df["logS"].astype(float).diff().dropna().to_numpy()
        magnitudes = -increments[increments < 0.0]
    else:
        raise ValueError(f"Unhandled series spec: {spec}")

    magnitudes = magnitudes[np.isfinite(magnitudes)]
    magnitudes = magnitudes[magnitudes > 0.0]
    if len(magnitudes) < 100:
        raise ValueError(f"Too few positive magnitudes for {spec.signal}/{spec.direction}: {len(magnitudes)}")
    return magnitudes


def fit_threshold_grid(
    magnitudes: np.ndarray,
    market_id: str,
    market: str,
    spec: SeriesSpec,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for q in Q_GRID:
        u = float(np.quantile(magnitudes, q))
        exceed = magnitudes[magnitudes > u] - u
        n_exc = len(exceed)
        if n_exc < MIN_EXCEEDANCES:
            xi = np.nan
            beta = np.nan
            se_xi = np.nan
            mean_excess = np.nan
        else:
            xi, loc, beta = genpareto.fit(exceed, floc=0.0)
            xi = float(xi)
            beta = float(beta)
            # First-order asymptotic approximation used for visual threshold stability.
            se_xi = float((1.0 + xi) / np.sqrt(n_exc)) if (1.0 + xi) > 0.0 else np.nan
            mean_excess = float(np.mean(exceed))

        rows.append(
            {
                "market_id": market_id,
                "market": market,
                "signal": spec.signal,
                "direction": spec.direction,
                "q": float(q),
                "u": u,
                "n_exc": int(n_exc),
                "xi": xi,
                "beta": beta,
                "se_xi": se_xi,
                "xi_lower": xi - se_xi if np.isfinite(xi) and np.isfinite(se_xi) else np.nan,
                "xi_upper": xi + se_xi if np.isfinite(xi) and np.isfinite(se_xi) else np.nan,
                "mean_excess": mean_excess,
            }
        )
    return pd.DataFrame(rows)


def linear_r2(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.allclose(y, y.mean()):
        return np.nan
    coef = np.polyfit(x, y, deg=1)
    y_hat = np.polyval(coef, x)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan


def select_stable_threshold(grid: pd.DataFrame) -> pd.Series:
    usable = grid[np.isfinite(grid["xi"]) & np.isfinite(grid["se_xi"]) & np.isfinite(grid["mean_excess"])].copy()
    usable = usable[usable["n_exc"] >= MIN_EXCEEDANCES].sort_values("q").reset_index(drop=True)
    if usable.empty:
        return grid.iloc[-1]

    for idx in range(len(usable)):
        suffix = usable.iloc[idx:].copy()
        if len(suffix) < MIN_SUFFIX_POINTS:
            continue

        plateau = float(suffix["xi"].median())
        within = (suffix["xi"] - plateau).abs() <= suffix["se_xi"]
        stable_share = float(within.mean())
        mean_excess_r2 = linear_r2(suffix["u"].to_numpy(), suffix["mean_excess"].to_numpy())

        if (
            stable_share >= STABLE_SHARE_REQUIRED
            and np.isfinite(mean_excess_r2)
            and mean_excess_r2 >= MEAN_EXCESS_R2_REQUIRED
        ):
            selected = suffix.iloc[0].copy()
            selected["plateau_xi"] = plateau
            selected["stable_share_from_selection"] = stable_share
            selected["mean_excess_linear_r2_from_selection"] = mean_excess_r2
            return selected

    # Conservative fallback: choose the lowest threshold in the final five stable-looking
    # candidates if the formal criterion is too strict for a sparse sample.
    fallback = usable.iloc[max(0, len(usable) - MIN_SUFFIX_POINTS)].copy()
    suffix = usable[usable["q"] >= fallback["q"]]
    fallback["plateau_xi"] = float(suffix["xi"].median())
    fallback["stable_share_from_selection"] = float(((suffix["xi"] - fallback["plateau_xi"]).abs() <= suffix["se_xi"]).mean())
    fallback["mean_excess_linear_r2_from_selection"] = linear_r2(suffix["u"].to_numpy(), suffix["mean_excess"].to_numpy())
    return fallback


def nearest_row(grid: pd.DataFrame, q: float) -> pd.Series:
    idx = (grid["q"] - q).abs().idxmin()
    return grid.loc[idx]


def make_selection_table(all_grid: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (market_id, market, signal, direction), grid in all_grid.groupby(
        ["market_id", "market", "signal", "direction"],
        sort=False,
    ):
        spec_ref_q = REFERENCE_Q[(signal, direction)]
        selected = select_stable_threshold(grid)
        reference = nearest_row(grid, spec_ref_q)
        rows.append(
            {
                "market_id": market_id,
                "market": market,
                "signal": signal,
                "direction": direction,
                "selected_q": float(selected["q"]),
                "selected_u": float(selected["u"]),
                "selected_n_exc": int(selected["n_exc"]),
                "selected_xi": float(selected["xi"]),
                "selected_se_xi": float(selected["se_xi"]),
                "selected_xi_minus_se": float(selected["xi"] - selected["se_xi"]),
                "selected_xi_plus_se": float(selected["xi"] + selected["se_xi"]),
                "selected_plateau_xi": float(selected.get("plateau_xi", np.nan)),
                "selected_stable_share": float(selected.get("stable_share_from_selection", np.nan)),
                "selected_mean_excess_linear_r2": float(selected.get("mean_excess_linear_r2_from_selection", np.nan)),
                "reference_q": float(reference["q"]),
                "reference_u": float(reference["u"]),
                "reference_n_exc": int(reference["n_exc"]),
                "reference_xi": float(reference["xi"]),
                "reference_se_xi": float(reference["se_xi"]),
                "reference_xi_minus_se": float(reference["xi"] - reference["se_xi"]),
                "reference_xi_plus_se": float(reference["xi"] + reference["se_xi"]),
                "reference_inside_or_above_selected_stable_region": bool(reference["q"] >= selected["q"]),
            }
        )
    return pd.DataFrame(rows)


def plot_stability(all_grid: pd.DataFrame, selection: pd.DataFrame, markets: pd.DataFrame) -> None:
    market_ids = list(markets["market_id"])
    market_names = dict(zip(markets["market_id"], markets["market_name"]))

    for signal, direction, output_path in FIGURE_SPECS:
        fig, axes = plt.subplots(
            2,
            len(market_ids),
            figsize=(5.0 * len(market_ids), 6.8),
            constrained_layout=True,
            sharex=False,
        )
        if len(market_ids) == 1:
            axes = np.asarray(axes).reshape(2, 1)

        for col, market_id in enumerate(market_ids):
            panel = all_grid[
                (all_grid["market_id"] == market_id)
                & (all_grid["signal"] == signal)
                & (all_grid["direction"] == direction)
            ].sort_values("q")
            row = selection[
                (selection["market_id"] == market_id)
                & (selection["signal"] == signal)
                & (selection["direction"] == direction)
            ].iloc[0]

            valid = panel[np.isfinite(panel["xi"])].copy()
            ref_q = float(row["reference_q"])
            selected_q = float(row["selected_q"])
            ref_u = float(row["reference_u"])
            selected_u = float(row["selected_u"])

            ax_xi = axes[0, col]
            ax_xi.plot(valid["q"], valid["xi"], color="#1f77b4", lw=1.8, label=r"$\hat{\xi}(u)$")
            ax_xi.fill_between(
                valid["q"].to_numpy(),
                valid["xi_lower"].to_numpy(),
                valid["xi_upper"].to_numpy(),
                color="#1f77b4",
                alpha=0.18,
                label=r"$\pm$ SE",
            )
            ax_xi.axvline(ref_q, color="#d62728", ls="--", lw=1.2, label="final-model q")
            ax_xi.axvline(selected_q, color="#2ca02c", ls=":", lw=1.4, label="selected q")
            ax_xi.set_title(market_names[market_id])
            ax_xi.set_xlabel("threshold quantile q")
            if col == 0:
                ax_xi.set_ylabel(r"GPD shape $\xi$")
            ax_xi.grid(True, alpha=0.25)

            ax_me = axes[1, col]
            ax_me.plot(valid["u"], valid["mean_excess"], color="#1f77b4", lw=1.8)
            ax_me.axvline(ref_u, color="#d62728", ls="--", lw=1.2)
            ax_me.axvline(selected_u, color="#2ca02c", ls=":", lw=1.4)
            ax_me.set_xlabel("absolute threshold u")
            if col == 0:
                ax_me.set_ylabel("mean excess e(u)")
            ax_me.grid(True, alpha=0.25)

        spec_label = next(s.label for s in SERIES_SPECS if s.signal == signal and s.direction == direction)
        fig.suptitle(f"EVT threshold stability: {spec_label}", y=1.02)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
        fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    markets = load_primary_markets()

    grid_parts: list[pd.DataFrame] = []
    for market in markets.itertuples(index=False):
        df = load_train_market(market.market_id)
        for spec in SERIES_SPECS:
            magnitudes = build_magnitudes(df, spec)
            grid_parts.append(
                fit_threshold_grid(
                    magnitudes=magnitudes,
                    market_id=market.market_id,
                    market=market.market_name,
                    spec=spec,
                )
            )

    all_grid = pd.concat(grid_parts, ignore_index=True)
    selection = make_selection_table(all_grid)
    selection.to_csv(OUTPUT_TABLE, index=False)
    all_grid.to_csv(OUT_DIR / "evt_threshold_grid.csv", index=False)

    plot_stability(all_grid, selection, markets)

    display_cols = [
        "market",
        "signal",
        "direction",
        "selected_q",
        "selected_u",
        "selected_xi",
        "selected_se_xi",
        "selected_n_exc",
        "reference_q",
        "reference_xi",
        "reference_se_xi",
        "reference_n_exc",
    ]
    print("EVT threshold selection summary:")
    print(selection[display_cols].to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print(f"\nWrote {OUTPUT_TABLE}")
    print(f"Wrote {OUT_DIR / 'evt_threshold_grid.csv'}")
    for _, _, output_path in FIGURE_SPECS:
        print(f"Wrote {output_path}")
        print(f"Wrote {output_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
