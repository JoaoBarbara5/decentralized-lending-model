"""Daily Bertucci diffusion fit without diagnostics or simulation.

Example
-------
from bertucci_daily import fit_bertucci

result = fit_bertucci("WBTC/USDC")
parameters = result["parameters"]
train_residuals = result["train"]["residual"]
validation_residuals = result["validation"]["residual"]
"""

try:
    from ._bertucci import run_fit
except ImportError:  # Support importing with scripts/diffusion directly on sys.path.
    from _bertucci import run_fit


def fit_bertucci(market_pair: str) -> dict:
    """Fit the daily model on train and apply it unchanged to validation."""
    return run_fit(market_pair, frequency="daily")


__all__ = ["fit_bertucci"]
