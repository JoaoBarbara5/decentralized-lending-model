#!/usr/bin/env python3
"""Risk-signal tests for B, S, and U under the final simulator configuration.

For every market, series, covariate mode, and non-overlapping daily test origin:

Width signal
    Mean hourly width of the simulated 90% band in log-movement space.
Outcome
    Realized volatility: square root of the sum of squared hourly log changes.

Tail signal
    Fraction of Monte Carlo paths whose maximum absolute log displacement
    exceeds a market/series threshold fixed at the pre-test 90th percentile.
Outcome
    Realized maximum absolute log displacement over the same 24-hour horizon.

Associations are measured with Spearman correlation. Pooled results use
within-market percentile ranks. Confidence intervals use bootstrap resampling,
stratified by market for pooled estimates.

The model setup mirrors rolling_recalibration/full_calib_paths.py:
the final component configuration, all six signal-level calibration
applications, and rolling supply/borrow selections used in the presentation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROLLING = HERE.parent / "rolling_recalibration"
MODEL_CAL = HERE.parent / "model_calibration"
sys.path.insert(0, str(MODEL_CAL))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_risk_signal_bsu"
OUT.mkdir(exist_ok=True)

H = 24
K = 150
SEED = 20260724
TAIL_Q = 0.90
BOOTSTRAPS = 2000

DEV_REST = dict(
    drift_strength=1.0,
    drift_window=168,
    drift_clip=0.08,
    bs_coupling=True,
    bs_window=720,
    dev_coupling_formula=True,
    constant_supply_direction=True,
)

MARKETS = [
    ("CBBTC/USDC", "CBBTC_USDC"),
    ("WBTC/USDT", "WBTC_USDT"),
    ("WBTC/USDC", "WBTC_USDC"),
]


def apply_final_component_config() -> None:
    """Apply the exact component constants used by the presentation path script."""
    sim.BORROW_CT_BODY_W = 168
    sim.BORROW_CT_TAIL_W = 672
    sim.BORROW_BODY_MARK_W = 336
    sim.BORROW_BODY_ALPHA = 0.010
    sim.BORROW_TAIL_ALPHA = 0.10
    sim.BORROW_R_BM = 1.6
    sim.BORROW_USE_TAIL_GLM = True
    sim.SUPPLY_SCALE_W_BY_MARKET = {
        "CBBTC/USDC": 168,
        "WBTC/USDT": 336,
        "WBTC/USDC": 168,
    }
    sim.INCLUDE_SUPPLY_ACCRUAL = True


def load_trajectory(tag: str, borrow: bool) -> pd.DataFrame:
    """Load the rolling selections used by full_calib_paths.py."""
    prefix = "out_borrow_" if borrow else "out_"
    path = ROLLING / f"{prefix}{tag}_frozen" / "recal_selection_trajectory.csv"
    return pd.read_csv(path).sort_values("origin_start").reset_index(drop=True)


def selected_row(table: pd.DataFrame, origin: int) -> pd.Series:
    """Return the most recent past-only rolling selection for an origin."""
    eligible = table[table["origin_start"] <= origin]
    return table.iloc[0] if eligible.empty else eligible.iloc[-1]


def make_path_cal(srow: pd.Series, brow: pd.Series) -> sim.PathCalibration:
    return sim.PathCalibration(
        activity_s=float(srow["sel_s"]),
        churn_rho=float(srow["sel_rho"]),
        borrow_activity_s=float(brow["sel_bAct"]),
        borrow_drift_strength=float(brow["sel_bDrift"]),
        borrow_drift_window=168,
        borrow_drift_clip=0.08,
        **DEV_REST,
    )


def terminal_shifts(
    pc: sim.PathCalibration,
    origin: int,
    sim_b: np.ndarray,
    sim_s: np.ndarray,
    cfull: pd.DataFrame,
    sfull: pd.DataFrame,
) -> tuple[float, float]:
    """Reproduce the simulator's post-path terminal B and S drift corrections."""
    d_b = sim_b[:, -1] - sim_b[:, 0]
    d_s = sim_s[:, -1] - sim_s[:, 0]
    shift_b = 0.0
    shift_s = 0.0

    if pc.borrow_drift_strength > 0:
        w = int(pc.borrow_drift_window)
        recent = np.diff(cfull["logB"].to_numpy(float)[max(0, origin - w):origin + 1])
        reference = float(np.mean(recent) * H) if len(recent) else 0.0
        proposed = float(pc.borrow_drift_strength) * (reference - float(np.median(d_b)))
        shift_b = float(np.clip(proposed, -pc.borrow_drift_clip, pc.borrow_drift_clip))

    if pc.drift_strength > 0:
        w = int(pc.drift_window)
        recent = sfull["net_mark"].fillna(0.0).to_numpy(float)[max(0, origin - w):origin]
        reference = float(np.mean(recent) * H) if len(recent) else 0.0
        proposed = float(pc.drift_strength) * (reference - float(np.median(d_s)))
        shift_s = float(np.clip(proposed, -pc.drift_clip, pc.drift_clip))

    return shift_b, shift_s


def pretest_thresholds(cfull: pd.DataFrame, test_start: int) -> dict[str, float]:
    """Fix series-specific thresholds using non-overlapping pre-test 24h paths."""
    log_b = cfull["logB"].to_numpy(float)
    log_s = cfull["logS"].to_numpy(float)
    series = {"B": log_b, "S": log_s, "U": log_b - log_s}
    origins = np.arange(0, test_start - H, H)
    thresholds = {}
    for name, values in series.items():
        maximum_movements = np.array([
            np.max(np.abs(values[o:o + H + 1] - values[o])) for o in origins
        ])
        thresholds[name] = float(np.quantile(maximum_movements, TAIL_Q))
    return thresholds


def path_statistics(
    simulated_log_values: np.ndarray,
    realized_log_values: np.ndarray,
    threshold: float,
) -> tuple[float, float, float, float]:
    """Calculate the two simulator signals and their corresponding outcomes."""
    simulated_movements = simulated_log_values - simulated_log_values[:, [0]]
    q05 = np.quantile(simulated_movements, 0.05, axis=0)
    q95 = np.quantile(simulated_movements, 0.95, axis=0)
    mean_width90 = float(np.mean((q95 - q05)[1:]))

    realized_hourly_changes = np.diff(realized_log_values)
    realized_volatility = float(np.sqrt(np.sum(realized_hourly_changes ** 2)))
    realized_maximum_movement = float(np.max(np.abs(realized_log_values - realized_log_values[0])))
    simulated_maximum_movement = np.max(np.abs(simulated_movements), axis=1)
    tail_probability = float(np.mean(simulated_maximum_movement > threshold))
    return mean_width90, realized_volatility, tail_probability, realized_maximum_movement


def bootstrap_ci(
    frame: pd.DataFrame,
    x: str,
    y: str,
    pooled: bool,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = []
    groups = [g.reset_index(drop=True) for _, g in frame.groupby("market")]
    for _ in range(BOOTSTRAPS):
        if pooled:
            sample = pd.concat([
                g.iloc[rng.integers(0, len(g), len(g))] for g in groups
            ], ignore_index=True)
            sx = sample.groupby("market")[x].rank(pct=True)
            sy = sample.groupby("market")[y].rank(pct=True)
        else:
            sample = frame.iloc[rng.integers(0, len(frame), len(frame))]
            sx, sy = sample[x], sample[y]
        rho = spearmanr(sx, sy).statistic
        if np.isfinite(rho):
            estimates.append(float(rho))
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def correlation_rows(data: pd.DataFrame) -> pd.DataFrame:
    tests = [
        ("width_vs_realized_volatility", "mean_width90", "realized_volatility"),
        ("tail_probability_vs_maximum_movement", "tail_probability", "realized_maximum_movement"),
    ]
    rows = []
    for mode in ["fed", "frozen"]:
        for series in ["B", "S", "U"]:
            subset = data[(data["mode"] == mode) & (data["series"] == series)]
            for test, x, y in tests:
                for market, g in subset.groupby("market"):
                    result = spearmanr(g[x], g[y])
                    lo, hi = bootstrap_ci(
                        g, x, y, pooled=False,
                        seed=SEED + len(rows),
                    )
                    rows.append({
                        "mode": mode,
                        "series": series,
                        "test": test,
                        "market": market,
                        "n": len(g),
                        "spearman_rho": float(result.statistic),
                        "p_value": float(result.pvalue),
                        "bootstrap_ci_low": lo,
                        "bootstrap_ci_high": hi,
                    })

                ranked_x = subset.groupby("market")[x].rank(pct=True)
                ranked_y = subset.groupby("market")[y].rank(pct=True)
                result = spearmanr(ranked_x, ranked_y)
                lo, hi = bootstrap_ci(
                    subset, x, y, pooled=True,
                    seed=SEED + len(rows),
                )
                rows.append({
                    "mode": mode,
                    "series": series,
                    "test": test,
                    "market": "POOLED_WITHIN_MARKET_RANK",
                    "n": len(subset),
                    "spearman_rho": float(result.statistic),
                    "p_value": float(result.pvalue),
                    "bootstrap_ci_low": lo,
                    "bootstrap_ci_high": hi,
                })
    return pd.DataFrame(rows)


def main() -> None:
    apply_final_component_config()
    sim.K = K
    calibration = sim.fit_calibration_once()
    records: list[dict] = []

    for market_index, (market, tag) in enumerate(MARKETS):
        mid = sim.MARKETS[sim.ORDER.index(market)]
        cfull, cspans = sim.concat_splits("combined_features", mid, ["train", "validate", "test"])
        sfull, _ = sim.concat_splits("supply_features", mid, ["train", "validate", "test"])
        _, bspans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
        train_boundary = bspans["train"].stop
        test_start = cspans["test"].start
        test_stop = cspans["test"].stop
        origins = list(range(test_start, test_stop - H, H))
        thresholds = pretest_thresholds(cfull, test_start)
        supply_trajectory = load_trajectory(tag, borrow=False)
        borrow_trajectory = load_trajectory(tag, borrow=True)

        config_groups: dict[tuple[float, float, float, float], list[int]] = {}
        config_rows: dict[tuple[float, float, float, float], tuple[pd.Series, pd.Series]] = {}
        for origin in origins:
            srow = selected_row(supply_trajectory, origin)
            brow = selected_row(borrow_trajectory, origin)
            key = (
                float(srow["sel_s"]),
                float(srow["sel_rho"]),
                float(brow["sel_bAct"]),
                float(brow["sel_bDrift"]),
            )
            config_groups.setdefault(key, []).append(origin)
            config_rows[key] = (srow, brow)

        print(
            f"[{market}] origins={len(origins)} thresholds "
            + " ".join(f"{s}={thresholds[s]:.5f}" for s in ["B", "S", "U"]),
            flush=True,
        )

        for mode, freeze_exog in [("fed", False), ("frozen", True)]:
            for group_index, (key, group_origins) in enumerate(config_groups.items()):
                srow, brow = config_rows[key]
                path_cal = make_path_cal(srow, brow)
                sink: list[dict] = []
                sim.simulate_one_market(
                    mid,
                    split="test",
                    # Common random numbers make fed/frozen differences attributable
                    # to covariate treatment rather than Monte Carlo seed variation.
                    seed=SEED + market_index * 10000 + group_index,
                    cal=calibration,
                    path_cal=path_cal,
                    panel_splits=["train", "validate", "test"],
                    train_boundary=train_boundary,
                    origins_override=group_origins,
                    freeze_exog=freeze_exog,
                    path_sink=sink,
                )

                for origin, paths in zip(group_origins, sink):
                    simulated_b = paths["logB"].copy()
                    simulated_s = paths["logS"].copy()
                    shift_b, shift_s = terminal_shifts(
                        path_cal, origin, simulated_b, simulated_s, cfull, sfull
                    )
                    # Drift re-anchoring modifies only the evaluated terminal outcome.
                    simulated_b[:, -1] += shift_b
                    simulated_s[:, -1] += shift_s
                    simulated = {
                        "B": simulated_b,
                        "S": simulated_s,
                        "U": simulated_b - simulated_s,
                    }

                    realized_b = cfull["logB"].to_numpy(float)[origin:origin + H + 1]
                    realized_s = cfull["logS"].to_numpy(float)[origin:origin + H + 1]
                    realized = {
                        "B": realized_b,
                        "S": realized_s,
                        "U": realized_b - realized_s,
                    }

                    for series in ["B", "S", "U"]:
                        width, volatility, tail_probability, maximum_movement = path_statistics(
                            simulated[series], realized[series], thresholds[series]
                        )
                        records.append({
                            "market": market,
                            "mode": mode,
                            "series": series,
                            "origin": origin,
                            "hour": int(cfull.loc[origin, "hour"]),
                            "K": K,
                            "tail_threshold": thresholds[series],
                            "mean_width90": width,
                            "realized_volatility": volatility,
                            "tail_probability": tail_probability,
                            "realized_maximum_movement": maximum_movement,
                            "activity_s": key[0],
                            "churn_rho": key[1],
                            "borrow_activity_s": key[2],
                            "borrow_drift_strength": key[3],
                        })

            print(f"  completed {mode} mode", flush=True)

    origin_data = pd.DataFrame(records)
    origin_data.to_csv(OUT / "origin_level_risk_signals.csv", index=False)
    correlations = correlation_rows(origin_data)
    correlations.to_csv(OUT / "risk_signal_correlations.csv", index=False)

    print("\nRISK-SIGNAL CORRELATIONS", flush=True)
    print(
        correlations.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
        flush=True,
    )
    print(f"\nWrote outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
