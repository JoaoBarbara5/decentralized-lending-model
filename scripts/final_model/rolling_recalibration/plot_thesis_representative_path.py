#!/usr/bin/env python3
"""Create the single-column representative path figure used in the thesis.

The origin is the pre-specified cbBTC/USDC February 2026 stress window used
by ``full_calib_paths.py``.  The plot uses the final rolling-selected
path-level configuration for that block, K=150 paths, and realized
covariates.  It is therefore an illustration of conditional path generation,
not a deployable forecast with future covariates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "model_calibration"))
import calibrated_joint_sim as sim  # noqa: E402

OUT = ROOT / "ThesisFinal" / "media"
OUT.mkdir(parents=True, exist_ok=True)

MARKET_ORDER_NAME = "CBBTC/USDC"
MARKET_LABEL = "cbBTC/USDC"
ORIGIN_HOUR = 1770285600
K = 150
SEED = 20260711
BLOCK_HOURS = 336
DECIMALS = 1e6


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


def selected_values(path: Path, origin: int, columns: list[str]) -> tuple[float, ...]:
    table = pd.read_csv(path)
    block = table[
        (table["origin_start"] <= origin)
        & (origin < table["origin_start"] + BLOCK_HOURS)
    ]
    if block.empty:
        block = table.iloc[[(table["origin_start"] - origin).abs().argmin()]]
    return tuple(float(block.iloc[0][column]) for column in columns)


def main() -> None:
    apply_final_component_config()
    calibration = sim.fit_calibration_once()
    market_id = sim.MARKETS[sim.ORDER.index(MARKET_ORDER_NAME)]
    combined, spans = sim.concat_splits(
        "combined_features", market_id, ["train", "validate", "test"]
    )
    hours = combined["hour"].to_numpy()
    origin = int(np.where(hours == ORIGIN_HOUR)[0][0])

    activity_s, churn_rho = selected_values(
        HERE / "out_CBBTC_USDC_frozen" / "recal_selection_trajectory.csv",
        origin,
        ["sel_s", "sel_rho"],
    )
    borrow_activity_s, borrow_drift = selected_values(
        HERE / "out_borrow_CBBTC_USDC_frozen" / "recal_selection_trajectory.csv",
        origin,
        ["sel_bAct", "sel_bDrift"],
    )
    path_calibration = sim.PathCalibration(
        activity_s=activity_s,
        churn_rho=churn_rho,
        borrow_activity_s=borrow_activity_s,
        borrow_drift_strength=borrow_drift,
        borrow_drift_window=168,
        borrow_drift_clip=0.08,
        drift_strength=1.0,
        drift_window=168,
        drift_clip=0.08,
        bs_coupling=True,
        bs_window=720,
        dev_coupling_formula=True,
        constant_supply_direction=True,
    )

    sink: list[dict] = []
    sim.K = K
    sim.simulate_one_market(
        market_id,
        "test",
        SEED,
        calibration,
        path_cal=path_calibration,
        panel_splits=["train", "validate", "test"],
        train_boundary=spans["train"].stop,
        origins_override=[origin],
        freeze_exog=False,
        path_sink=sink,
    )

    generated = sink[0]
    log_b = generated["logB"]
    log_s = generated["logS"]
    paths = {
        "Borrowing ($M)": np.exp(log_b) / DECIMALS / 1e6,
        "Supply ($M)": np.exp(log_s) / DECIMALS / 1e6,
        "Utilization (%)": np.clip(np.exp(log_b - log_s), 1e-6, 0.999) * 100,
    }

    horizon = sim.H
    index = np.arange(origin, origin + horizon + 1)
    realized_log_b = combined["logB"].to_numpy(float)[index]
    realized_log_s = combined["logS"].to_numpy(float)[index]
    realized = {
        "Borrowing ($M)": np.exp(realized_log_b) / DECIMALS / 1e6,
        "Supply ($M)": np.exp(realized_log_s) / DECIMALS / 1e6,
        "Utilization (%)": np.clip(
            np.exp(realized_log_b - realized_log_s), 1e-6, 0.999
        )
        * 100,
    }

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 6.2,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.6,
            "ytick.labelsize": 5.6,
            "legend.fontsize": 5.8,
        }
    )
    x = np.arange(horizon + 1)
    fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.55), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.22, top=0.78, wspace=0.29)
    color = "#2b6cb0"
    panel_titles = {
        "Borrowing ($M)": r"$B$ (\$M)",
        "Supply ($M)": r"$S$ (\$M)",
        "Utilization (%)": r"$U$ (%)",
    }
    for axis, label in zip(axes, paths):
        q05, q50, q95 = np.percentile(paths[label], [5, 50, 95], axis=0)
        axis.fill_between(
            x, q05, q95, color=color, alpha=0.20, linewidth=0, label="90% interval"
        )
        axis.plot(x, q50, color=color, linewidth=1.35, label="Simulated median")
        axis.plot(
            x,
            realized[label],
            color="black",
            linewidth=1.25,
            linestyle="--",
            label="Realized",
        )
        axis.set_title(panel_titles[label], pad=2, fontsize=6.8)
        axis.grid(True, linewidth=0.35, alpha=0.28)
        axis.margins(x=0)
        axis.set_xticks([0, 12, 24])
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(axis="y", pad=1)
        for tick_label in axis.get_yticklabels():
            tick_label.set_rotation(35)
            tick_label.set_horizontalalignment("right")
            tick_label.set_rotation_mode("anchor")

    axes[1].set_xlabel("Hour ahead", labelpad=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        handlelength=1.8,
        columnspacing=0.9,
    )

    png = OUT / "representative_cbbtc_usdc_paths.png"
    pdf = OUT / "representative_cbbtc_usdc_paths.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")
    print(
        "Selected rolling configuration: "
        f"s={activity_s}, rho={churn_rho}, "
        f"bAct={borrow_activity_s}, bDrift={borrow_drift}"
    )


if __name__ == "__main__":
    main()
