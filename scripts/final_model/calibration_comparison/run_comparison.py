#!/usr/bin/env python3
"""Matched evaluation of no, static, and rolling path calibration."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "model_calibration"
sys.path.insert(0, str(MODEL_DIR))
import calibrated_joint_sim as sim  # noqa: E402

OUT = HERE / "out"
TRAJECTORY_FILE = HERE / "rolling_selection_trajectories.csv"
HISTORICAL_UNCAL = (
    MODEL_DIR / "original_no_path_calibration_validate_out"
    / "original_metrics_validate.csv"
)
SERIES_ORDER = {"B": 0, "S": 1, "U": 2}
MARKET_ORDER = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
MARKET_TAG = {
    "CBBTC/USDC": "CBBTC_USDC",
    "WBTC/USDT": "WBTC_USDT",
    "WBTC/USDC": "WBTC_USDC",
}

# Best frozen-information validation selections from the grids shipped with the
# presentation code. A selected value of zero is a legitimate grid outcome.
STATIC_SELECTED = {
    "CBBTC/USDC": dict(activity_s=1.2, churn_rho=-0.2,
                       borrow_activity_s=0.0, borrow_drift_strength=0.0),
    "WBTC/USDT": dict(activity_s=1.2, churn_rho=-0.2,
                      borrow_activity_s=0.0, borrow_drift_strength=0.0),
    "WBTC/USDC": dict(activity_s=1.2, churn_rho=-0.4,
                      borrow_activity_s=0.0, borrow_drift_strength=0.0),
}
COMMON_CALIBRATION = dict(
    drift_strength=1.0,
    drift_window=168,
    drift_clip=0.08,
    bs_coupling=True,
    bs_window=720,
    dev_coupling_formula=True,
    constant_supply_direction=True,
    borrow_drift_window=168,
    borrow_drift_clip=0.08,
)


def apply_final_component_configuration(paths: int) -> None:
    """Apply the component configuration used for presentation-era paths."""
    sim.H = 24
    sim.K = int(paths)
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


def metrics(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (market, series), g in detail.groupby(["market", "series"], sort=False):
        pit = g["origin_pit"].to_numpy(float)
        rows.append({
            "market": market,
            "series": series,
            "n": int(len(g)),
            "crps": float(g["origin_crps"].mean()),
            "cov90": float(g["origin_cov90"].mean()),
            "ci90_half_width": float(g["origin_ci90_half_width"].mean()),
            "median_bias_pct": float(g["origin_bias_pct"].mean()),
            "pit_ks_p": float(kstest(pit, "uniform").pvalue),
        })
    ans = pd.DataFrame(rows)
    ans["_m"] = ans["market"].map({m: i for i, m in enumerate(MARKET_ORDER)})
    ans["_s"] = ans["series"].map(SERIES_ORDER)
    return ans.sort_values(["_m", "_s"]).drop(columns=["_m", "_s"]).reset_index(drop=True)


def latex_table(frame: pd.DataFrame, caption: str, label: str) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Market & Series & CRPS & 90\% Cov. & $\mathrm{CI}_{90}/2$ & Bias (\%) & PIT KS $p$ \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        market = str(row.market).replace("/", "/")
        lines.append(
            f"{market} & ${row.series}$ & {row.crps:.4f} & {row.cov90:.3f} & "
            f"{row.ci90_half_width:.4f} & {row.median_bias_pct:.3f} & "
            f"{row.pit_ks_p:.3f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(lines)


def comparison_latex(frame: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Configuration & Series & CRPS & 90\% Cov. & $\mathrm{CI}_{90}/2$ & PIT KS $p$ \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        label = {
            "uncalibrated": "None",
            "static": "Static",
            "rolling": "Rolling",
        }[row.configuration]
        lines.append(
            f"{label} & ${row.series}$ & {row.crps:.4f} & {row.cov90:.3f} & "
            f"{row.ci90_half_width:.4f} & {row.pit_ks_p:.3f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Aggregate test performance across path-calibration stages.}",
        r"\label{tab:path_calibration_stage_comparison}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def trajectory_for(tag: str, component: str) -> pd.DataFrame:
    tr = pd.read_csv(TRAJECTORY_FILE)
    return tr[(tr["market"] == tag) & (tr["component"] == component)].sort_values("origin_start")


def rolling_pc(market: str, origin_start: int) -> sim.PathCalibration:
    vals = {}
    for component in ["supply", "borrow"]:
        tr = trajectory_for(MARKET_TAG[market], component)
        eligible = tr[tr["origin_start"] <= origin_start]
        if eligible.empty:
            raise ValueError(f"No {component} trajectory for {market} at {origin_start}")
        row = eligible.iloc[-1]
        vals[component] = (float(row["value_1"]), float(row["value_2"]))
    return sim.PathCalibration(
        activity_s=vals["supply"][0],
        churn_rho=vals["supply"][1],
        borrow_activity_s=vals["borrow"][0],
        borrow_drift_strength=vals["borrow"][1],
        **COMMON_CALIBRATION,
    )


def run_market_blocks(mid: str, market: str, cal, paths: int, seed: int,
                      smoke: bool) -> dict[str, pd.DataFrame]:
    _, spans = sim.concat_splits("borrow_features", mid, ["train", "validate", "test"])
    train_n = spans["train"].stop
    test_lo, test_hi = spans["test"].start, spans["test"].stop
    origins = list(range(test_lo, test_hi - sim.H, 24))
    if smoke:
        origins = origins[:4]

    rolling_starts = trajectory_for(MARKET_TAG[market], "supply")["origin_start"].astype(int).tolist()
    block_groups = []
    for block_start in rolling_starts:
        selected = [o for o in origins if block_start <= o < block_start + 336]
        if selected:
            block_groups.append((block_start, selected))
    covered = sorted(o for _, group in block_groups for o in group)
    if covered != origins:
        missing = sorted(set(origins) - set(covered))
        raise ValueError(f"Rolling trajectory does not cover test origins for {market}: {missing[:5]}")

    pcs = {
        "uncalibrated": sim.PathCalibration(),
        "static": sim.PathCalibration(**STATIC_SELECTED[market], **COMMON_CALIBRATION),
    }
    parts = {name: [] for name in ["uncalibrated", "static", "rolling"]}
    for block_i, (block_start, block_origins) in enumerate(block_groups):
        block_seed = seed + block_i
        block_pcs = {**pcs, "rolling": rolling_pc(market, block_start)}
        for name, pc in block_pcs.items():
            sim.K = int(paths)
            det = sim.simulate_one_market(
                mid,
                split="test",
                seed=block_seed,
                cal=cal,
                path_cal=pc,
                panel_splits=["train", "validate", "test"],
                train_boundary=train_n,
                origins_override=block_origins,
            )
            det["configuration"] = name
            det["block_start"] = block_start
            parts[name].append(det)
    return {name: pd.concat(value, ignore_index=True) for name, value in parts.items()}


def validation_backward_compatibility(cal, paths: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the old no-path-calibration validation table."""
    pieces = []
    for market_i, market in enumerate(MARKET_ORDER):
        mid = sim.MARKETS[sim.ORDER.index(market)]
        sim.K = int(paths)
        pieces.append(sim.simulate_one_market(
            mid, "validate", 123 + market_i * 1000, cal,
            stride=24, path_cal=sim.PathCalibration(),
        ))
    reproduced = metrics(pd.concat(pieces, ignore_index=True))
    historical = pd.read_csv(HISTORICAL_UNCAL)
    joined = reproduced.merge(historical, on=["market", "series"], suffixes=("_new", "_old"))
    for col in ["crps", "cov90", "ci90_half_width", "median_bias_pct", "pit_ks_p"]:
        joined[f"delta_{col}"] = joined[f"{col}_new"] - joined[f"{col}_old"]
    return reproduced, joined


def comparison_table(details: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for config, detail in details.items():
        for series, g in detail.groupby("series"):
            pit = g["origin_pit"].to_numpy(float)
            rows.append({
                "configuration": config,
                "series": series,
                "n": len(g),
                "crps": g["origin_crps"].mean(),
                "cov90": g["origin_cov90"].mean(),
                "ci90_half_width": g["origin_ci90_half_width"].mean(),
                "median_bias_pct": g["origin_bias_pct"].mean(),
                "pit_ks_p": kstest(pit, "uniform").pvalue,
            })
    ans = pd.DataFrame(rows)
    ans["_c"] = ans["configuration"].map({"uncalibrated": 0, "static": 1, "rolling": 2})
    ans["_s"] = ans["series"].map(SERIES_ORDER)
    return ans.sort_values(["_c", "_s"]).drop(columns=["_c", "_s"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=150)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-legacy-audit", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    apply_final_component_configuration(args.paths)
    cal = sim.fit_calibration_once()

    all_parts = {name: [] for name in ["uncalibrated", "static", "rolling"]}
    for market_i, market in enumerate(MARKET_ORDER):
        print(f"[{market}] matched calibration comparison", flush=True)
        mid = sim.MARKETS[sim.ORDER.index(market)]
        result = run_market_blocks(
            mid, market, cal, args.paths,
            seed=args.seed + market_i * 1000,
            smoke=args.smoke,
        )
        for name, detail in result.items():
            all_parts[name].append(detail)

    details = {name: pd.concat(parts, ignore_index=True) for name, parts in all_parts.items()}
    captions = {
        "uncalibrated": "Test performance before path-level calibration.",
        "static": "Test performance with validation-selected path calibration held static.",
        "rolling": "Test performance with two-week rolling path recalibration.",
    }
    for name, detail in details.items():
        detail.to_csv(OUT / f"{name}_origin_detail.csv", index=False)
        table = metrics(detail)
        table.to_csv(OUT / f"{name}_metrics.csv", index=False)
        (OUT / f"{name}_metrics.tex").write_text(
            latex_table(table, captions[name], f"tab:{name}_path_calibration"),
            encoding="utf-8",
        )
        print(f"\n{name.upper()}\n{table.to_string(index=False)}", flush=True)

    comp = comparison_table(details)
    comp.to_csv(OUT / "calibration_stage_comparison.csv", index=False)
    (OUT / "calibration_stage_comparison.tex").write_text(
        comparison_latex(comp), encoding="utf-8"
    )

    if not args.skip_legacy_audit:
        legacy, audit = validation_backward_compatibility(cal, args.paths)
        legacy.to_csv(OUT / "legacy_uncalibrated_validation_reproduction.csv", index=False)
        audit.to_csv(OUT / "legacy_uncalibrated_validation_audit.csv", index=False)

    manifest = {
        "paths": args.paths,
        "seed": args.seed,
        "horizon_hours": sim.H,
        "origin_stride_hours": 24,
        "evaluation_split": "test",
        "forward_covariates": "realized paths",
        "component_fit": "train only",
        "rolling_cycle_hours": 336,
        "rolling_lookback_hours": 1344,
        "static_selected": STATIC_SELECTED,
        "common_calibration": COMMON_CALIBRATION,
        "rolling_selection_source": (
            "presentation-era frozen-information supply and borrow grid trajectories"
        ),
        "component_configuration": {
            "borrow_count_body_window": sim.BORROW_CT_BODY_W,
            "borrow_count_tail_window": sim.BORROW_CT_TAIL_W,
            "borrow_body_mark_window": sim.BORROW_BODY_MARK_W,
            "borrow_nb_dispersion": sim.BORROW_R_BM,
            "borrow_tail_glm": sim.BORROW_USE_TAIL_GLM,
            "supply_scale_windows": sim.SUPPLY_SCALE_W_BY_MARKET,
            "supply_accrual": sim.INCLUDE_SUPPLY_ACCRUAL,
        },
        "static_path_calibration_objects": {
            m: asdict(sim.PathCalibration(**STATIC_SELECTED[m], **COMMON_CALIBRATION))
            for m in MARKET_ORDER
        },
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nArtifacts written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
