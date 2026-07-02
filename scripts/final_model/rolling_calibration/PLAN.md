# Rolling Calibration Plan

Goal: evaluate the grey-box lending simulator under walk-forward calibration instead of one fixed train/validation/test split.

## Protocol

For each rolling origin `t`:

1. Fit data-rich components on a past rolling window, e.g. 90--180 days.
2. Calibrate path-level parameters on the most recent calibration window, e.g. 14--30 days.
3. Freeze all parameters.
4. Evaluate 24h Monte Carlo forecasts on the next unseen test block.
5. Roll the origin forward and repeat.

## Multi-timescale estimation

Not every component should use the same window:

- Frequent components: refit locally.
  - borrow body counts
  - supply activity gate
  - supply location model
  - body empirical marks / local scales
  - path-level calibration parameters

- Rare tail components: estimate slowly to avoid unstable EVT fits.
  - use expanding or long-history estimation for GPD shape
  - use pooling/shrinkage where needed
  - adapt tail frequencies with recent trailing corrections rather than fully refitting tails in short windows

## Main diagnostics

Report rolling-origin distributions of:

- CRPS
- empirical 90% coverage
- interval width
- PIT calibration p-values
- bias
- regime-conditioned performance

## Key question

Does walk-forward recalibration improve calibration and robustness under changing DeFi lending regimes without simply widening intervals?
