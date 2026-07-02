#!/usr/bin/env python3
"""Generate 24h path-band visuals for the USR-style collateral stress scenario."""

from __future__ import annotations

import inspect
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CAL_DIR = SCRIPT_DIR.parent / "model_calibration"
sys.path.insert(0, str(CAL_DIR))

import calibrated_joint_sim as sim  # noqa: E402
import component_level_secondary_grid as grid  # noqa: E402
import usr_style_collateral_stress as stress  # noqa: E402

OUT = SCRIPT_DIR / "out_usr_style_collateral_stress"
OUT.mkdir(parents=True, exist_ok=True)


def build_horizon_simulator():
    src = inspect.getsource(sim.simulate_one_market)
    src = src.replace("def simulate_one_market(", "def simulate_one_market_horizon(")
    src = src.replace(
        "    if n_origins is not None:\n        origins = origins[:n_origins]\n",
        "    origins = [start]\n",
    )
    old = '''        obsB = float(cfull.loc[o + H, "logB"] - cfull.loc[o, "logB"])
        obsS = float(cfull.loc[o + H, "logS"] - cfull.loc[o, "logS"])
        sim_dB = simB[:, -1] - simB[:, 0]
        sim_dS = simS[:, -1] - simS[:, 0]
        if path_cal.drift_strength > 0:
            shift = float(path_cal.drift_strength) * (drift_ref - float(np.median(sim_dS)))
            shift = float(np.clip(shift, -float(path_cal.drift_clip), float(path_cal.drift_clip)))
            sim_dS = sim_dS + shift

        for series, obs, sim in [("B", obsB, sim_dB), ("S", obsS, sim_dS), ("U", obsB - obsS, sim_dB - sim_dS)]:
            q = np.quantile(sim, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
            rows.append({
                "market": market, "origin_hour": int(cfull.loc[o, "hour"]), "series": series,
                "obs": obs, "q05": q[0], "q10": q[1], "q25": q[2], "q50": q[3],
                "q75": q[4], "q90": q[5], "q95": q[6],
                "origin_crps": crps_sample(sim, obs),
                "origin_pit": float(np.mean(sim <= obs)),
                "origin_cov50": bool(q[2] <= obs <= q[4]),
                "origin_cov80": bool(q[1] <= obs <= q[5]),
                "origin_cov90": bool(q[0] <= obs <= q[6]),
                "origin_ci90_half_width": float((q[6] - q[0]) / 2.0),
                "origin_bias_pct": float((np.expm1(q[3]) - np.expm1(obs)) * 100.0),
            })
    return pd.DataFrame(rows)
'''
    new = '''        sim_dS_end = simS[:, -1] - simS[:, 0]
        shift = 0.0
        if path_cal.drift_strength > 0:
            shift = float(path_cal.drift_strength) * (drift_ref - float(np.median(sim_dS_end)))
            shift = float(np.clip(shift, -float(path_cal.drift_clip), float(path_cal.drift_clip)))
        origin_logB = float(cfull.loc[o, "logB"])
        origin_logS = float(cfull.loc[o, "logS"])
        origin_logU = origin_logB - origin_logS
        for hh in range(H + 1):
            frac = hh / H if H else 0.0
            sim_dB = simB[:, hh] - simB[:, 0]
            sim_dS = simS[:, hh] - simS[:, 0] + frac * shift
            obsB = float(cfull.loc[o + hh, "logB"] - origin_logB)
            obsS = float(cfull.loc[o + hh, "logS"] - origin_logS)
            obsU = float((cfull.loc[o + hh, "logB"] - cfull.loc[o + hh, "logS"]) - origin_logU)
            for series, obs, vals in [("B", obsB, sim_dB), ("S", obsS, sim_dS), ("U", obsU, sim_dB - sim_dS)]:
                q = np.quantile(vals, [0.05, 0.25, 0.50, 0.75, 0.95])
                rows.append({
                    "market": market,
                    "origin_hour": int(cfull.loc[o, "hour"]),
                    "horizon": hh,
                    "series": series,
                    "obs_reference": obs,
                    "obs_level": np.exp(obs) if series in ["B", "S", "U"] else obs,
                    "q05": q[0],
                    "q25": q[1],
                    "q50": q[2],
                    "q75": q[3],
                    "q95": q[4],
                    "level_q05": np.exp(q[0]),
                    "level_q25": np.exp(q[1]),
                    "level_q50": np.exp(q[2]),
                    "level_q75": np.exp(q[3]),
                    "level_q95": np.exp(q[4]),
                })
        break
    return pd.DataFrame(rows)
'''
    if old not in src:
        raise RuntimeError("Could not locate simulator aggregation block")
    src = src.replace(old, new)
    ns = sim.__dict__.copy()
    exec(src, ns)
    return ns["simulate_one_market_horizon"]


def main() -> None:
    sim_horizon = build_horizon_simulator()
    sim.K = stress.K
    id_to_name, _ = stress.market_maps()
    name_to_id = {id_to_name[m]: m for m in sim.MARKETS}

    usr = pd.read_csv(stress.USR_SCENARIO_DIR / "usr_hourly_path.csv")
    mult24 = usr["effective_collateral_multiplier"].to_numpy(float)
    multiplier = np.r_[mult24, mult24[-1]]

    comp_cfgs = grid.component_configs()
    path_grid = grid.DEFAULT_PATH_GRID_BY_MARKET
    all_rows = []

    for market in stress.MARKET_ORDER:
        mid = name_to_id[market]
        origin_idx = stress.choose_stable_origin(mid)
        stress_frames = {}
        for kind in ["borrow_features", "supply_features", "combined_features"]:
            base = stress.read_base(kind, "test", mid)
            stress_frames[(kind, mid)] = stress.make_stress_split(kind, base, origin_idx, multiplier)

        component_id, path_id = stress.SELECTED[market]
        ccfg = comp_cfgs[component_id - 1]
        grid.apply_component_config(ccfg)
        cal = sim.fit_calibration_once()
        pc0 = grid.expand_path_configs(market, path_grid)[path_id - 1]
        pc = replace(pc0, constant_supply_direction=bool(ccfg["constant_supply_direction"]))

        original_read = stress.patch_read_split(stress_frames)
        try:
            d = sim_horizon(
                mid,
                split=stress.STRESS_SPLIT,
                seed=stress.SEED + 9000 + 1000 * stress.MARKET_ORDER.index(market),
                cal=cal,
                n_origins=1,
                stride=24,
                progress=False,
                path_cal=pc,
            )
        finally:
            sim.read_split = original_read
        all_rows.append(d)

    paths = pd.concat(all_rows, ignore_index=True)
    paths.to_csv(OUT / "usr_style_stress_24h_level_path_bands.csv", index=False)

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 8.2), sharex=True)
    ylabs = {"B": r"$B_t/B_0$", "S": r"$S_t/S_0$", "U": r"$U_t/U_0$"}
    for j, market in enumerate(stress.MARKET_ORDER):
        for i, series in enumerate(["B", "S", "U"]):
            ax = axes[i, j]
            g = paths[(paths["market"] == market) & (paths["series"] == series)].sort_values("horizon")
            x = g["horizon"].to_numpy()
            ax.fill_between(x, g["level_q05"].to_numpy(), g["level_q95"].to_numpy(), color="#D62728", alpha=0.18)
            ax.fill_between(x, g["level_q25"].to_numpy(), g["level_q75"].to_numpy(), color="#D62728", alpha=0.30)
            ax.plot(x, g["level_q50"].to_numpy(), color="#D62728", lw=1.8)
            ax.plot(x, g["obs_level"].to_numpy(), color="#555555", lw=1.3, ls="--")
            ax.axhline(1.0, color="black", lw=0.5, alpha=0.35)
            ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(market)
            if j == 0:
                ax.set_ylabel(ylabs[series])
            if i == 2:
                ax.set_xlabel("Horizon (hours)")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="#D62728", alpha=0.18, label="90% stress MC interval"),
        Patch(facecolor="#D62728", alpha=0.30, label="50% stress MC interval"),
        Line2D([0], [0], color="#D62728", lw=1.8, label="stress MC median"),
        Line2D([0], [0], color="#555555", lw=1.3, ls="--", label="frozen no-stress reference"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.065, 1, 1])
    fig.savefig(OUT / "usr_style_stress_24h_level_path_bands.png", dpi=220, bbox_inches="tight")
    print(f"Wrote {OUT / 'usr_style_stress_24h_level_path_bands.png'}")
    print(f"Wrote {OUT / 'usr_style_stress_24h_level_path_bands.csv'}")


if __name__ == "__main__":
    main()
