#!/usr/bin/env python3
"""Exploratory risk diagnostics for the final rolling-recalibrated simulator.

The configuration mirrors rolling_recalibration/full_calib_paths.py:
  * final dev component specification;
  * rolling supply (activity/churn) and borrow (activity/drift) selections;
  * fixed supply drift, B-S coupling, and supply-direction convention;
  * realized future exogenous paths (conditional-simulation evaluation).

Daily, non-overlapping 24-hour test origins are used. The script evaluates:
  1. terminal 90% utilization interval width versus subsequently realized
     terminal and maximum-within-horizon utilization movement;
  2. Monte Carlo probabilities of a high-utilization crossing and of an
     extreme terminal utilization movement. Thresholds are fixed from the
     pre-test history separately for each market.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROLLING = HERE.parent / "rolling_recalibration"
MODEL_CAL = HERE.parent / "model_calibration"
sys.path.insert(0, str(MODEL_CAL))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out_final_model"
OUT.mkdir(exist_ok=True)

H = 24
K = 150
SEED = 20260724
BLOCK = 336
TAIL_Q = 0.90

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
    prefix = "out_borrow_" if borrow else "out_"
    path = ROLLING / f"{prefix}{tag}_frozen" / "recal_selection_trajectory.csv"
    table = pd.read_csv(path).sort_values("origin_start").reset_index(drop=True)
    return table


def selected_row(table: pd.DataFrame, origin: int) -> pd.Series:
    eligible = table[table["origin_start"] <= origin]
    if eligible.empty:
        return table.iloc[0]
    return eligible.iloc[-1]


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


def historical_thresholds(log_u: np.ndarray, test_start: int) -> tuple[float, float, float, float, float, float]:
    origins = np.arange(0, test_start - H, H)
    terminal_abs = np.abs(log_u[origins + H] - log_u[origins])
    maximum_abs = np.array([
        np.abs(log_u[o:o + H + 1] - log_u[o]).max() for o in origins
    ])
    max_u = np.array([np.exp(log_u[o:o + H + 1]).max() for o in origins])
    move_threshold = float(np.quantile(terminal_abs, TAIL_Q))
    maximum_move_threshold = float(np.quantile(maximum_abs, TAIL_Q))
    high_u_threshold = float(np.quantile(max_u, TAIL_Q))
    return (
        move_threshold,
        maximum_move_threshold,
        high_u_threshold,
        float(np.mean(terminal_abs > move_threshold)),
        float(np.mean(maximum_abs > maximum_move_threshold)),
        float(np.mean(max_u > high_u_threshold)),
    )


def auc_rank(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(p, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def probability_summary(g: pd.DataFrame, prob: str, event: str, base: str) -> dict:
    p = g[prob].to_numpy(float)
    y = g[event].to_numpy(float)
    p0 = g[base].to_numpy(float)
    brier = float(np.mean((p - y) ** 2))
    brier_base = float(np.mean((p0 - y) ** 2))
    return {
        "n": len(g),
        "events": int(y.sum()),
        "event_rate": float(y.mean()),
        "mean_probability": float(p.mean()),
        "brier": brier,
        "climatology_brier": brier_base,
        "brier_skill": float(1.0 - brier / brier_base) if brier_base > 0 else float("nan"),
        "auc": auc_rank(y, p),
    }


def reliability_table(data: pd.DataFrame, prob: str, event: str, label: str) -> pd.DataFrame:
    rows = []
    for market, g in data.groupby("market"):
        # Quantile bins remain populated even when probabilities are concentrated.
        bins = pd.qcut(g[prob].rank(method="first"), q=min(5, len(g)), labels=False)
        for b, z in g.groupby(bins):
            rows.append({
                "diagnostic": label,
                "market": market,
                "bin": int(b) + 1,
                "n": len(z),
                "mean_probability": float(z[prob].mean()),
                "event_rate": float(z[event].mean()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    apply_final_component_config()
    sim.K = K
    calibration = sim.fit_calibration_once()
    records: list[dict] = []

    for market, tag in MARKETS:
        mid = sim.MARKETS[sim.ORDER.index(market)]
        cfull, cspans = sim.concat_splits("combined_features", mid, ["train", "validate", "test"])
        sfull, _ = sim.concat_splits("supply_features", mid, ["train", "validate", "test"])
        _, bspans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
        train_n = bspans["train"].stop
        test_start = cspans["test"].start
        test_stop = cspans["test"].stop
        log_u = cfull["logB"].to_numpy(float) - cfull["logS"].to_numpy(float)
        move_thr, max_move_thr, high_u_thr, move_base, max_move_base, high_u_base = historical_thresholds(
            log_u, test_start
        )
        supply_traj = load_trajectory(tag, borrow=False)
        borrow_traj = load_trajectory(tag, borrow=True)
        origins = list(range(test_start, test_stop - H, H))

        groups: dict[tuple[float, float, float, float], list[int]] = {}
        rows_for_key: dict[tuple[float, float, float, float], tuple[pd.Series, pd.Series]] = {}
        for origin in origins:
            sr = selected_row(supply_traj, origin)
            br = selected_row(borrow_traj, origin)
            key = (float(sr["sel_s"]), float(sr["sel_rho"]),
                   float(br["sel_bAct"]), float(br["sel_bDrift"]))
            groups.setdefault(key, []).append(origin)
            rows_for_key[key] = (sr, br)

        print(
            f"[{market}] {len(origins)} daily test origins; "
            f"|dlogU| tail={move_thr:.4f}, max|dlogU| tail={max_move_thr:.4f}, "
            f"high-U crossing={high_u_thr:.4f}",
            flush=True,
        )
        for gi, (key, group_origins) in enumerate(groups.items()):
            sr, br = rows_for_key[key]
            pc = make_path_cal(sr, br)
            sink: list[dict] = []
            sim.simulate_one_market(
                mid,
                split="test",
                seed=SEED + 1000 * MARKETS.index((market, tag)) + gi,
                cal=calibration,
                path_cal=pc,
                panel_splits=["train", "validate", "test"],
                train_boundary=train_n,
                origins_override=group_origins,
                freeze_exog=False,
                path_sink=sink,
            )
            for origin, paths in zip(group_origins, sink):
                sim_b = paths["logB"]
                sim_s = paths["logS"]
                shift_b, shift_s = terminal_shifts(pc, origin, sim_b, sim_s, cfull, sfull)
                d_u_sim = (sim_b[:, -1] - sim_b[:, 0] + shift_b) - (
                    sim_s[:, -1] - sim_s[:, 0] + shift_s
                )
                simulated_u = np.exp(sim_b - sim_s)
                simulated_u[:, -1] = np.exp(
                    (sim_b[:, -1] + shift_b) - (sim_s[:, -1] + shift_s)
                )
                simulated_log_u_move = np.log(simulated_u) - np.log(simulated_u[:, [0]])
                hourly_widths = np.quantile(simulated_log_u_move, 0.95, axis=0) - np.quantile(
                    simulated_log_u_move, 0.05, axis=0
                )

                realized_path = log_u[origin:origin + H + 1] - log_u[origin]
                realized_terminal = float(realized_path[-1])
                realized_max_abs = float(np.max(np.abs(realized_path)))
                realized_max_u = float(np.exp(log_u[origin:origin + H + 1]).max())
                q05, q95 = np.quantile(d_u_sim, [0.05, 0.95])
                records.append({
                    "market": market,
                    "origin": origin,
                    "hour": int(cfull.loc[origin, "hour"]),
                    "activity_s": key[0],
                    "churn_rho": key[1],
                    "borrow_activity_s": key[2],
                    "borrow_drift_strength": key[3],
                    "terminal_u_width90": float(q95 - q05),
                    "mean_path_u_width90": float(np.mean(hourly_widths[1:])),
                    "maximum_path_u_width90": float(np.max(hourly_widths[1:])),
                    "realized_abs_terminal_dlogu": abs(realized_terminal),
                    "realized_max_abs_dlogu": realized_max_abs,
                    "move_tail_threshold": move_thr,
                    "move_tail_probability": float(np.mean(np.abs(d_u_sim) > move_thr)),
                    "move_tail_event": int(abs(realized_terminal) > move_thr),
                    "move_tail_climatology": move_base,
                    "maximum_move_tail_threshold": max_move_thr,
                    "maximum_move_tail_probability": float(
                        np.mean(np.max(np.abs(simulated_log_u_move), axis=1) > max_move_thr)
                    ),
                    "maximum_move_tail_event": int(realized_max_abs > max_move_thr),
                    "maximum_move_tail_climatology": max_move_base,
                    "high_u_threshold": high_u_thr,
                    "high_u_probability": float(np.mean(simulated_u.max(axis=1) > high_u_thr)),
                    "high_u_event": int(realized_max_u > high_u_thr),
                    "high_u_climatology": high_u_base,
                })

    data = pd.DataFrame(records)
    data.to_csv(OUT / "origin_risk_diagnostics.csv", index=False)

    correlation_rows = []
    for market, g in list(data.groupby("market")) + [("POOLED_WITHIN_MARKET_RANK", data)]:
        for width_name in ["terminal_u_width90", "mean_path_u_width90", "maximum_path_u_width90"]:
            if market == "POOLED_WITHIN_MARKET_RANK":
                width = data.groupby("market")[width_name].rank(pct=True)
                terminal = data.groupby("market")["realized_abs_terminal_dlogu"].rank(pct=True)
                maximum = data.groupby("market")["realized_max_abs_dlogu"].rank(pct=True)
            else:
                width = g[width_name]
                terminal = g["realized_abs_terminal_dlogu"]
                maximum = g["realized_max_abs_dlogu"]
            for outcome_name, outcome in [
                ("absolute_terminal_dlogu", terminal),
                ("maximum_absolute_dlogu", maximum),
            ]:
                rho, pvalue = spearmanr(width, outcome)
                correlation_rows.append({
                    "market": market,
                    "width_measure": width_name,
                    "outcome": outcome_name,
                    "n": len(width),
                    "spearman_rho": float(rho),
                    "p_value": float(pvalue),
                })
    correlations = pd.DataFrame(correlation_rows)
    correlations.to_csv(OUT / "width_instability_correlations.csv", index=False)

    quartile_rows = []
    for market, g in data.groupby("market"):
        q1, q3 = g["terminal_u_width90"].quantile([0.25, 0.75])
        low = g[g["terminal_u_width90"] <= q1]
        high = g[g["terminal_u_width90"] >= q3]
        quartile_rows.append({
            "market": market,
            "low_n": len(low),
            "high_n": len(high),
            "low_mean_max_abs_dlogu": float(low["realized_max_abs_dlogu"].mean()),
            "high_mean_max_abs_dlogu": float(high["realized_max_abs_dlogu"].mean()),
            "high_to_low_ratio": float(
                high["realized_max_abs_dlogu"].mean() / low["realized_max_abs_dlogu"].mean()
            ),
        })
    quartiles = pd.DataFrame(quartile_rows)
    quartiles.to_csv(OUT / "width_quartile_instability.csv", index=False)

    probability_rows = []
    for market, g in list(data.groupby("market")) + [("ALL", data)]:
        for label, prob, event, base in [
            ("absolute_terminal_move_tail", "move_tail_probability", "move_tail_event", "move_tail_climatology"),
            ("maximum_within_path_move_tail", "maximum_move_tail_probability",
             "maximum_move_tail_event", "maximum_move_tail_climatology"),
            ("high_utilization_crossing", "high_u_probability", "high_u_event", "high_u_climatology"),
        ]:
            probability_rows.append({
                "market": market,
                "diagnostic": label,
                **probability_summary(g, prob, event, base),
            })
    probabilities = pd.DataFrame(probability_rows)
    probabilities.to_csv(OUT / "tail_probability_scores.csv", index=False)

    reliability = pd.concat([
        reliability_table(data, "move_tail_probability", "move_tail_event", "absolute_terminal_move_tail"),
        reliability_table(data, "maximum_move_tail_probability", "maximum_move_tail_event",
                          "maximum_within_path_move_tail"),
        reliability_table(data, "high_u_probability", "high_u_event", "high_utilization_crossing"),
    ], ignore_index=True)
    reliability.to_csv(OUT / "tail_probability_reliability.csv", index=False)

    print("\nWIDTH–INSTABILITY CORRELATIONS", flush=True)
    print(correlations.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    print("\nWIDTH QUARTILES", flush=True)
    print(quartiles.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    print("\nTAIL-PROBABILITY SCORES", flush=True)
    print(probabilities.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    print(f"\nWrote diagnostics to {OUT}", flush=True)


if __name__ == "__main__":
    main()
