# Thesis result artifacts

All paths below are relative to the repository root.

## Participant-flow component studies

- Borrow studies and outputs: `scripts/final_model/borrow/`
- Supply studies and outputs: `scripts/final_model/supply/`
- Initial joint composition:
  `scripts/final_model/model_calibration/original_no_path_calibration_validate_seed130123_out/`

## Path calibration results

- Reproduction scripts and staged outputs:
  `scripts/final_model/calibration_comparison/`
- Static validation:
  `scripts/final_model/calibration_comparison/out_static_bridge/static_bridge_validate_metrics.csv`
- Static test:
  `scripts/final_model/calibration_comparison/out_static_bridge/static_bridge_test_metrics.csv`
- Final rolling test:
  `scripts/final_model/calibration_comparison/out/rolling_metrics.csv`
- Final rolling-recalibration implementation and saved supply/borrow
  trajectories: `scripts/final_model/rolling_recalibration/`
- Earlier rolling-calibration studies: `scripts/final_model/rolling_calibration/`

## Forecasting results

- Workflow and commands:
  `scripts/final_model/forecasting/order_selection/README.md`
- Validation order grid:
  `scripts/final_model/forecasting/order_selection/out/validation_grid.csv`
- Selected ARIMA/ARIMAX orders:
  `scripts/final_model/forecasting/order_selection/out/selected_orders.csv`
- Full test metrics:
  `scripts/final_model/forecasting/order_selection/out_test/full_metrics_aggregated.csv`
- Market-level test metrics:
  `scripts/final_model/forecasting/order_selection/out_test/full_metrics_by_market.csv`
- Top-5% stress metrics:
  `scripts/final_model/forecasting/order_selection/out_test/stress_metrics_aggregated.csv`
- All origin-level forecasts:
  `scripts/final_model/forecasting/order_selection/out_test/origin_forecasts.csv`
- Frozen-covariate rolling-simulator paths reused by the comparison:
  `scripts/final_model/forecasting/out_simulator_vs_arimax/origin_forecasts.csv`

## Risk-potential results

- Scripts and complete outputs: `scripts/final_model/risk_diagnostics/`
- B/S/U risk-signal associations:
  `scripts/final_model/risk_diagnostics/out_risk_signal_bsu/risk_signal_correlations.csv`
- Origin-level width and tail signals:
  `scripts/final_model/risk_diagnostics/out_risk_signal_bsu/origin_level_risk_signals.csv`

## Environment

Create and activate a virtual environment, then install:

```bash
python -m pip install -r requirements.txt
```

The saved result files are included so the thesis artifacts can be inspected
without rerunning the Monte Carlo experiments.

## Provenance note

The saved rolling trajectories and thesis result files preserve the historical
runs used for the submitted tables. The maintained simulator now enables
deterministic supply accrual, estimates numerical borrow-tail caps from training
data only, and updates causal borrow body-mark pools with all observations
available before each origin. The walk-forward scripts default to realized
historical covariates when selecting on completed calibration windows. A fresh
full rerun can therefore differ slightly from the retained thesis artifacts.
