"""Shared estimation utilities for the Bertucci diffusion replications."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
BORROW_FEATURES = REPO_ROOT / "data" / "borrow_features"

MARKETS = {
    "WBTC/USDC": "0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49",
    "CBBTC/USDC": "0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64",
    "WBTC/USDT": "0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99",
}


def normalize_market_pair(market_pair: str) -> str:
    """Normalize and validate a primary-study market pair."""
    pair = market_pair.strip().upper().replace("-", "/")
    if pair not in MARKETS:
        supported = ", ".join(MARKETS)
        raise ValueError(f"Unknown market pair {market_pair!r}. Supported pairs: {supported}")
    return pair


def load_split(market_id: str, split: Literal["train", "validate"]) -> pd.DataFrame:
    """Load the three columns required by the reduced-form diffusion."""
    path = BORROW_FEATURES / split / f"{market_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Borrow-feature data not found: {path}")

    frame = pd.read_csv(path, usecols=["datetime", "U", "borrow_apr"])
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="raise")
    frame = (
        frame.sort_values("datetime")
        .drop_duplicates("datetime", keep="last")
        .dropna(subset=["datetime", "U", "borrow_apr"])
        .reset_index(drop=True)
    )
    return frame


def make_regression_frame(
    observations: pd.DataFrame,
    frequency: Literal["daily", "hourly"],
) -> pd.DataFrame:
    """Construct non-overlapping daily or consecutive hourly increments."""
    data = observations.set_index("datetime")[["U", "borrow_apr"]].sort_index()

    if frequency == "daily":
        data = data.resample("1D").last().dropna()
        expected_gap = pd.Timedelta(days=1)
    elif frequency == "hourly":
        expected_gap = pd.Timedelta(hours=1)
    else:
        raise ValueError(f"Unsupported frequency: {frequency}")

    result = pd.DataFrame(
        {
            "previous_datetime": data.index.to_series().shift(1),
            "datetime": data.index,
            "U_previous": data["U"].shift(1),
            "U": data["U"],
            "rate_previous": data["borrow_apr"].shift(1),
        }
    ).reset_index(drop=True)

    # Do not treat observations separated by a data gap as one-period increments.
    result = result[
        (result["datetime"] - result["previous_datetime"]) == expected_gap
    ].copy()
    result["delta_U"] = result["U"] - result["U_previous"]
    return result.reset_index(drop=True)


def fit_ols(train: pd.DataFrame) -> dict[str, float]:
    """Fit delta_U = intercept + rate_coefficient * previous_rate."""
    y = train["delta_U"].to_numpy(dtype=float)
    rate = train["rate_previous"].to_numpy(dtype=float)
    design = np.column_stack((np.ones(len(rate)), rate))

    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    intercept, rate_coefficient = map(float, beta)
    residuals = y - design @ beta

    # Equivalent to residual standard error with two fitted coefficients.
    sigma = float(np.sqrt(np.sum(residuals**2) / (len(y) - 2)))
    ss_total = float(np.sum((y - y.mean()) ** 2))
    ss_residual = float(np.sum(residuals**2))
    train_r2 = 1.0 - ss_residual / ss_total if ss_total > 0 else float("nan")

    return {
        "intercept": intercept,
        "rate_coefficient": rate_coefficient,
        "b0": -intercept,
        "b1": -rate_coefficient,
        "sigma": sigma,
        "train_r2": train_r2,
    }


def apply_fit(frame: pd.DataFrame, parameters: dict[str, float]) -> pd.DataFrame:
    """Add fitted values and residuals without re-estimating any parameter."""
    result = frame.copy()
    result["fitted_delta_U"] = (
        parameters["intercept"]
        + parameters["rate_coefficient"] * result["rate_previous"]
    )
    result["residual"] = result["delta_U"] - result["fitted_delta_U"]
    result["standardized_residual"] = result["residual"] / parameters["sigma"]
    return result


def run_fit(market_pair: str, frequency: Literal["daily", "hourly"]) -> dict:
    """Fit on train and apply the unchanged fit to train and validation."""
    pair = normalize_market_pair(market_pair)
    market_id = MARKETS[pair]

    train = make_regression_frame(load_split(market_id, "train"), frequency)
    validation = make_regression_frame(load_split(market_id, "validate"), frequency)
    if len(train) <= 2:
        raise ValueError(f"Insufficient training observations for {pair}: {len(train)}")

    parameters = fit_ols(train)
    train = apply_fit(train, parameters)
    validation = apply_fit(validation, parameters)

    parameters = {
        **parameters,
        "n_train": len(train),
        "n_validation": len(validation),
    }
    return {
        "market_pair": pair,
        "market_id": market_id,
        "frequency": frequency,
        "parameters": parameters,
        "train": train,
        "validation": validation,
    }
