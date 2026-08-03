#!/usr/bin/env python3
"""USR-style synthetic collateral stress for the three BTC lending markets.

This is a qualitative counterfactual stress test. It takes one stable test origin
per market, replaces the future collateral/oracle path with an effective price
shock based on the historical USR collapse multiplier, and runs the locked
validation-selected joint simulator. No parameters are selected or fitted on the
synthetic path.

Outputs are written beside this script under out_usr_style_collateral_stress/.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
CAL_DIR = SCRIPT_DIR.parent / "model_calibration"
REPO = SCRIPT_DIR.parents[2]
DATA = REPO / "data"
OUT = SCRIPT_DIR / "out_usr_style_collateral_stress"
OUT.mkdir(parents=True, exist_ok=True)
SCENARIO_REFERENCE = OUT / "CBBTC_USDC__borrow_features__scenario_model_input.csv"

sys.path.insert(0, str(CAL_DIR))
import calibrated_joint_sim as sim  # noqa: E402
import component_level_secondary_grid as grid  # noqa: E402

SELECTED = {
    "CBBTC/USDC": (10, 2),
    "WBTC/USDC": (6, 1),
    "WBTC/USDT": (14, 1),
}
MARKET_ORDER = ["CBBTC/USDC", "WBTC/USDC", "WBTC/USDT"]
H = 24
K = 300
SEED = 240626
STRESS_SPLIT = "stress_usr_style"


def market_maps() -> tuple[dict[str, str], dict[str, str]]:
    meta = pd.read_csv(DATA / "decoded_data" / "market_metadata.csv")
    id_to_name = dict(zip(meta.market_id, meta.market_name))
    name_to_id = {v: k for k, v in id_to_name.items()}
    return id_to_name, name_to_id


def read_base(kind: str, split: str, mid: str) -> pd.DataFrame:
    p = DATA / kind / split / f"{mid}.csv"
    df = pd.read_csv(p)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").astype("int64")
    return df.sort_values("hour").reset_index(drop=True)


def choose_stable_origin(mid: str) -> int:
    """Return row index in test split with stable/moderate state and low recent vol."""
    b = read_base("borrow_features", "test", mid)
    usable = b.iloc[:-H-1].copy()
    cond = (
        usable["U"].between(0.45, 0.85)
        & (usable["btc_vol_24h_log"].rank(pct=True) < 0.35)
        & (usable["abs_ret_24h"].rank(pct=True) < 0.35)
    )
    cand = usable[cond]
    if len(cand) == 0:
        # fall back to most stable row by low vol/abs return and away from kink
        score = usable["btc_vol_24h_log"].rank(pct=True) + usable["abs_ret_24h"].rank(pct=True) + (usable["U"] - 0.70).abs()
        return int(score.idxmin())
    # pick middle candidate to avoid cherry-picking a visually convenient point
    return int(cand.index[len(cand)//2])


def compute_price_features(price: np.ndarray) -> dict[str, np.ndarray]:
    logp = np.log(np.maximum(price, 1e-12))
    n = len(price)
    ret1 = np.r_[0.0, np.diff(logp)]
    ret4 = np.zeros(n)
    ret24 = np.zeros(n)
    dd7 = np.zeros(n)
    vol24 = np.zeros(n)
    for i in range(n):
        ret4[i] = logp[i] - logp[max(0, i-4)]
        ret24[i] = logp[i] - logp[max(0, i-24)]
        w7 = logp[max(0, i-168):i+1]
        dd7[i] = logp[i] - np.max(w7) if len(w7) else 0.0
        w24 = ret1[max(0, i-23):i+1]
        vol24[i] = float(np.sqrt(np.sum(w24 * w24)))
    return {
        "coll_ret_1h": ret1,
        "coll_ret_4h": ret4,
        "coll_ret_24h": ret24,
        "abs_ret_24h": np.abs(ret24),
        "dd_7d": dd7,
        "btc_vol_24h_log": vol24,
    }


def make_stress_split(kind: str, base_test: pd.DataFrame, origin_idx: int, multiplier: np.ndarray) -> pd.DataFrame:
    """Create H+1 synthetic rows. Row 0 is origin; rows 1..H are stressed future context."""
    # Need H+1 rows because evaluator observes o+H.
    src = base_test.iloc[origin_idx:origin_idx+H+1].copy().reset_index(drop=True)
    origin = base_test.iloc[origin_idx].copy()
    # Freeze non-calendar/non-collateral state at origin. Calendar stays from actual future rows.
    calendar_cols = {"hour", "datetime", "hour_sin", "hour_cos", "dow_sin", "dow_cos"}
    stress_meta_cols = {"scenario_hour", "usr_usd", "effective_collateral_multiplier", "scenario_variant"}
    for c in src.columns:
        if c not in calendar_cols:
            src[c] = origin[c]
    # Build effective collateral proxy using an implicit synthetic price. If no raw price exists,
    # use exp(cumulative stressed returns) because model only consumes derived features.
    base_price = np.ones(H+1)
    eff_price = base_price * multiplier[:H+1]
    feats = compute_price_features(eff_price)
    for c, v in feats.items():
        if c in src.columns:
            src[c] = v
    # Oracle divergence: assume oracle follows multiplier with a one-hour lag to create stress divergence.
    oracle_mult = np.r_[multiplier[0], multiplier[:H]]
    if "oracle_div" in src.columns:
        src["oracle_div"] = np.log(np.maximum(oracle_mult, 1e-12) / np.maximum(multiplier[:H+1], 1e-12))
    if "scenario_hour" not in src.columns:
        src["scenario_hour"] = np.arange(H+1)
    src["usr_usd"] = 1.0 / np.maximum(multiplier[:H+1], 1e-12)
    src["effective_collateral_multiplier"] = multiplier[:H+1]
    src["scenario_variant"] = "usr_style_effective_collateral_price"
    return src


def patch_read_split(stress_frames: dict[tuple[str, str], pd.DataFrame]) -> Any:
    original = sim.read_split
    def patched(kind: str, split: str, mid: str) -> pd.DataFrame:
        if split == STRESS_SPLIT:
            key = (kind, mid)
            if key not in stress_frames:
                raise KeyError(f"missing synthetic stress frame {key}")
            return stress_frames[key].copy()
        return original(kind, split, mid)
    sim.read_split = patched
    return original


def metric_table(detail: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import kstest
    rows = []
    for (market, series), g in detail.groupby(["market", "series"]):
        pit = g["origin_pit"].to_numpy(float)
        rows.append({
            "market": market,
            "series": series,
            "n": int(len(g)),
            "crps": float(g["origin_crps"].mean()),
            "cov90": float(g["origin_cov90"].mean()),
            "ci90_half_width": float(g["origin_ci90_half_width"].mean()),
            "median_bias_pct": float(g["origin_bias_pct"].mean()),
            "pit_ks_p": float(kstest(pit, "uniform").pvalue) if len(pit) > 3 else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    sim.K = K
    id_to_name, _name_to_id_all = market_maps()
    # Restrict name lookup to the three study market IDs; metadata includes duplicate display names.
    name_to_id = {id_to_name[m]: m for m in sim.MARKETS}
    # Recover the retained USR-style multiplier from the repository-owned
    # scenario input. Cumulative one-hour log returns reproduce the prescribed
    # effective collateral-price path without depending on a developer machine.
    scenario_reference = pd.read_csv(SCENARIO_REFERENCE)
    multiplier = np.exp(
        np.cumsum(scenario_reference["coll_ret_1h"].to_numpy(float)[: H + 1])
    )
    if len(multiplier) != H + 1:
        raise ValueError(f"Scenario reference must contain at least {H + 1} rows")

    comp_cfgs = grid.component_configs()
    path_grid = grid.DEFAULT_PATH_GRID_BY_MARKET
    summary_rows = []
    all_details = []

    for market in MARKET_ORDER:
        mid = name_to_id[market]
        origin_idx = choose_stable_origin(mid)
        origin_test = read_base("combined_features", "test", mid).iloc[origin_idx]
        stress_frames = {}
        for kind in ["borrow_features", "supply_features", "combined_features"]:
            base = read_base(kind, "test", mid)
            stress = make_stress_split(kind, base, origin_idx, multiplier)
            stress_frames[(kind, mid)] = stress
            stress.to_csv(OUT / f"{market.replace('/','_')}__{kind}__scenario_model_input.csv", index=False)

        component_id, path_id = SELECTED[market]
        ccfg = comp_cfgs[component_id - 1]
        grid.apply_component_config(ccfg)
        cal = sim.fit_calibration_once()
        pc0 = grid.expand_path_configs(market, path_grid)[path_id - 1]
        pc = replace(pc0, constant_supply_direction=bool(ccfg["constant_supply_direction"]))

        original_read = patch_read_split(stress_frames)
        try:
            detail = sim.simulate_one_market(
                mid,
                split=STRESS_SPLIT,
                seed=SEED + 1000 * MARKET_ORDER.index(market),
                cal=cal,
                n_origins=1,
                stride=24,
                progress=False,
                path_cal=pc,
            )
        finally:
            sim.read_split = original_read

        detail["scenario"] = "usr_style_collateral_stress"
        detail["origin_test_index"] = origin_idx
        detail.to_csv(OUT / f"{market.replace('/','_')}__stress_distribution_24h.csv", index=False)
        all_details.append(detail)

        m = metric_table(detail)
        m["origin_test_index"] = origin_idx
        m["origin_hour"] = int(origin_test["hour"])
        m["origin_U"] = float(origin_test["U"])
        m["origin_borrow_apr"] = float(origin_test.get("borrow_apr", np.nan))
        m["peak_multiplier"] = float(np.max(multiplier))
        m["component_id"] = component_id
        m["path_id"] = path_id
        summary_rows.append(m)

        meta = {
            "market": market,
            "market_id": mid,
            "origin_test_index": int(origin_idx),
            "origin_hour": int(origin_test["hour"]),
            "origin_U": float(origin_test["U"]),
            "origin_borrow_apr": float(origin_test.get("borrow_apr", np.nan)),
            "component_id": component_id,
            "path_id": path_id,
            "component_config": ccfg,
            "path_config": asdict(pc),
            "K": K,
            "H": H,
            "scenario": "USR-style collateral multiplier applied to BTC collateral/oracle features",
            "interpretation": "qualitative counterfactual stress, not a statistical backtest",
        }
        (OUT / f"{market.replace('/','_')}__scenario_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summary = pd.concat(summary_rows, ignore_index=True)
    summary.to_csv(OUT / "stress_summary_metrics.csv", index=False)
    all_detail = pd.concat(all_details, ignore_index=True)
    all_detail.to_csv(OUT / "stress_distribution_24h_all_markets.csv", index=False)

    # Figure: one 24h final distribution per market/series, compared to no-stress placeholder observed state.
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 7.8), sharex=False)
    for j, market in enumerate(MARKET_ORDER):
        d = all_detail[all_detail["market"] == market]
        for i, series in enumerate(["B", "S", "U"]):
            ax = axes[i, j]
            r = d[d["series"] == series].iloc[0]
            qs = [r["q05"], r["q25"], r["q50"], r["q75"], r["q95"]]
            ax.axvspan(qs[0], qs[4], color="#4C78A8", alpha=0.18, label="90% interval" if (i,j)==(0,0) else None)
            ax.axvspan(qs[1], qs[3], color="#4C78A8", alpha=0.30, label="50% interval" if (i,j)==(0,0) else None)
            ax.axvline(qs[2], color="#4C78A8", lw=2, label="median" if (i,j)==(0,0) else None)
            ax.axvline(r["obs"], color="#F58518", lw=1.7, ls="--", label="frozen/no-stress placeholder" if (i,j)==(0,0) else None)
            ax.axvline(0, color="black", lw=0.7, alpha=0.35)
            ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(market)
            if j == 0:
                ax.set_ylabel(f"24h $\\Delta\\log {series}$")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(OUT / "usr_style_stress_24h_distributions.png", dpi=220, bbox_inches="tight")

    # OOD audit for core collateral features vs train+validation range.
    audit_rows = []
    feat_cols = ["coll_ret_1h", "coll_ret_4h", "coll_ret_24h", "abs_ret_24h", "dd_7d", "btc_vol_24h_log", "oracle_div"]
    for market in MARKET_ORDER:
        mid = name_to_id[market]
        ref = pd.concat([read_base("borrow_features", "train", mid), read_base("borrow_features", "validate", mid)], ignore_index=True)
        scen = pd.read_csv(OUT / f"{market.replace('/','_')}__borrow_features__scenario_model_input.csv")
        for f in feat_cols:
            if f not in ref.columns or f not in scen.columns:
                continue
            rv = pd.to_numeric(ref[f], errors="coerce").dropna()
            sv = pd.to_numeric(scen[f], errors="coerce").dropna()
            audit_rows.append({
                "market": market,
                "feature": f,
                "reference_min": float(rv.min()),
                "reference_max": float(rv.max()),
                "scenario_min": float(sv.min()),
                "scenario_max": float(sv.max()),
                "outside_reference_range": bool((sv.min() < rv.min()) or (sv.max() > rv.max())),
            })
    pd.DataFrame(audit_rows).to_csv(OUT / "feature_ood_audit.csv", index=False)

    report = """# USR-style collateral stress test\n\nThis directory contains a qualitative counterfactual stress test for the three BTC collateral markets. A stable test-origin state is selected independently for each market. The future collateral/oracle feature path is then replaced by an effective collateral multiplier matching the historical USR collapse path used in the earlier borrow-only stress scenario. The simulator is run with the validation-selected final market-specific configurations; no model parameters are refit on the synthetic scenario.\n\nInterpretation: this is not a statistical backtest. It is a qualitative scenario probe of whether the fitted grey-box simulator reacts coherently to extreme collateral/oracle volatility while preserving the deterministic IRM/accounting mechanics.\n\nKey outputs:\n\n- `stress_summary_metrics.csv`: final 24h distribution summaries.\n- `stress_distribution_24h_all_markets.csv`: final scenario distribution rows for all markets.\n- `usr_style_stress_24h_distributions.png`: compact distribution figure.\n- `feature_ood_audit.csv`: train+validation range audit for stressed collateral features.\n- `*_scenario_model_input.csv`: synthetic feature path used for each market and feature table.\n"""
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Wrote outputs to {OUT}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
