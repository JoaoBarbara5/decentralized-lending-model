# Decentralized Lending Market Simulator

Code, data products, and empirical artifacts for the thesis:

**Probabilistic Simulation of Decentralized Lending Markets: A Grey-Box
Simulator for Short-Horizon Dynamics in Morpho Blue**

The project develops a grey-box Monte Carlo simulator for isolated Morpho Blue
lending markets. Protocol accounting, utilization, interest accrual, liquidity
constraints, and the adaptive interest-rate mechanism are imposed explicitly.
Borrower and supplier activity are learned from historical market and exogenous
data as discrete, heavy-tailed stochastic flows.

The empirical study focuses on three tokenized-BTC collateral markets:

- cbBTC/USDC;
- WBTC/USDT;
- WBTC/USDC.

The final thesis is available as [thesis.pdf](thesis.pdf). A compact overview is
available as [OnePager.pdf](OnePager.pdf).

## Research workflow

The repository supports the complete study pipeline:

1. reconstruct hourly market states from decoded on-chain events;
2. apply chronological 60/20/20 train, validation, and test splits;
3. diagnose market selection and temporal resolution;
4. test and reject utilization and conditional Gaussian diffusion baselines;
5. estimate borrow count, mark, and extreme-tail components;
6. estimate supply activity, scale, location, direction, and tail components;
7. combine both participant-flow plants with deterministic protocol mechanics;
8. calibrate recursive 24-hour path distributions, including rolling
   recalibration;
9. compare the simulator median with persistence, ARIMA, and ARIMAX forecasts;
10. test whether interval width and simulated tail probability identify future
    instability;
11. run qualitative counterfactual collateral-stress scenarios.

The primary outputs are distributions of 24-hour borrowing, supply, and
utilization paths rather than point forecasts alone.

## Repository structure

```text
data/
  decoded_data/             Decoded market data and external covariates
  market_hourly_grid/       Reconstructed hourly protocol states
  market_hourly_filtered/   Stabilized hourly market samples
  market_events_hourly/     Accrual-aware participant events
  borrow_features/          Borrow panels split into train/validate/test
  supply_features/          Supply panels split into train/validate/test
  combined_features/        Aligned panels used by the joint simulator

scripts/
  data_engineering/         State reconstruction and feature construction
  data_analysis/            Market and temporal-resolution diagnostics
  diffusion/                Bertucci-style utilization diffusion utilities
  conditional_diffusion/    Conditional Gaussian diffusion diagnostics
  jump_diff/                EVT threshold and tail-removed diffusion studies
  final_model/
    borrow/                 Borrow count, mark, and GPD-tail studies
    supply/                 Supply activity, scale, location, and tail studies
    model_calibration/      Main simulator and calibration mechanisms
    calibration_comparison/ Staged composition/static/rolling evaluation
    rolling_recalibration/  Walk-forward calibration and path generation
    forecasting/            ARIMA/ARIMAX selection and test comparison
    risk_diagnostics/       Width and tail-probability risk experiments
    stress_test/            Qualitative collateral-stress experiments
    premature_join/         Earlier joint-model audit implementation

pure_diffusion.ipynb        Bertucci residual diagnostics retained as a notebook
requirements.txt            Python dependencies
thesis.pdf                  Final submitted thesis
```

`scripts/final_model/DELIVERY_ARTIFACTS.md` maps the principal thesis results
to their saved repository outputs.

## Environment

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The main dependencies are NumPy, pandas, SciPy, scikit-learn, statsmodels,
Matplotlib, PyArrow, and tqdm.

Run commands from the repository root. Full Monte Carlo searches can be
computationally expensive; the saved result files allow inspection without
rerunning them.

## Data reconstruction

Generated panels are already included. To rebuild them from the decoded inputs:

```bash
python scripts/data_engineering/build_hourly_market_grid.py
python scripts/data_engineering/filter_hourly_markets.py
python scripts/data_engineering/build_market_events.py
python scripts/data_engineering/build_borrow_features.py
python scripts/data_engineering/build_supply_features.py
python scripts/data_engineering/build_combined_features.py
```

The feature manifests under `data/borrow_features/`, `data/supply_features/`,
and `data/combined_features/` describe the resulting panels.

## Diagnostics and diffusion baselines

```bash
python scripts/data_analysis/assess_market_selection.py
python scripts/data_analysis/variance_ratio_utilization.py
python scripts/data_analysis/variance_ratio_balances.py
python scripts/data_analysis/utilization_abs_delta_dependence.py

python scripts/diffusion/bertucci_daily.py
python scripts/diffusion/bertucci_hourly.py
python scripts/conditional_diffusion/gaussian_diffusion_logflow_misspecification.py
python scripts/jump_diff/evt_threshold_stability.py
python scripts/jump_diff/body_only_gaussian_diffusion.py
```

The additional Bertucci residual table and plots used in the appendix remain
in `pure_diffusion.ipynb`.

## Participant-flow component studies

### Borrow plant

```bash
python scripts/final_model/borrow/build_borrow_log_increment_events.py
python scripts/final_model/borrow/borrow_body_count_nb_poisson.py
python scripts/final_model/borrow/borrow_body_count_intensity_comparison.py
python scripts/final_model/borrow/borrow_body_mark_parametric_gof.py
python scripts/final_model/borrow/borrow_body_mark_window_scoring.py
python scripts/final_model/borrow/borrow_tail_count_pooling_lrt.py
python scripts/final_model/borrow/borrow_tail_gpd_pooling_lrt.py
python scripts/final_model/borrow/borrow_tail_gpd_pit_gof.py
```

### Supply plant

```bash
python scripts/final_model/supply/supply_net_diagnostics.py
python scripts/final_model/supply/supply_activity_gate_comparison.py
python scripts/final_model/supply/supply_activity_gate_gof.py
python scripts/final_model/supply/supply_scale_diagnostics.py
python scripts/final_model/supply/supply_mu_mean_reversion.py
python scripts/final_model/supply/supply_mu_residual_comparison.py
python scripts/final_model/supply/supply_innovation_direction_comparison.py
python scripts/final_model/supply/supply_innovation_law_diagnostics.py
python scripts/final_model/supply/supply_tail_pooling_comparison.py
```

Each study writes its tables, diagnostics, and plots beside the corresponding
script in a named output directory.

## Joint simulator and calibration

The maintained joint engine is:

```text
scripts/final_model/model_calibration/calibrated_joint_sim.py
```

It implements:

- train-fitted borrow and supply conditional laws;
- deterministic borrow and supply interest accrual;
- utilization and liquidity constraints;
- recursive adaptive-IRM updates;
- activity clustering for borrow and supply;
- supply churn and terminal drift re-anchoring;
- borrow drift re-anchoring;
- rolling borrow-supply innovation coupling;
- realized-path, frozen-covariate, and prescribed-scenario modes.

Component and calibration diagnostics can be reproduced with:

```bash
python scripts/final_model/model_calibration/calibrated_joint_sim.py --run
python scripts/final_model/model_calibration/supply_activity_clustering.py
python scripts/final_model/model_calibration/supply_churn_residual_acf.py
python scripts/final_model/model_calibration/supply_drift_reanchor_diagnostic.py
python scripts/final_model/model_calibration/borrow_supply_coupling_diagnostic.py
python scripts/final_model/model_calibration/path_level_calibrator.py --full
python scripts/final_model/model_calibration/component_level_secondary_grid.py
python scripts/final_model/model_calibration/final_4param_test_eval.py
```

The final staged comparison is under
`scripts/final_model/calibration_comparison/`:

```bash
python scripts/final_model/calibration_comparison/run_static_bridge.py
python scripts/final_model/calibration_comparison/run_comparison.py --paths 150
```

Walk-forward supply and borrow selection scripts are under
`scripts/final_model/rolling_recalibration/`. They use an eight-week trailing
selection window, update every two weeks, use only completed historical
observations, and default to realized historical covariates within the
calibration window.

## Forecasting evaluation

The simulator is not fitted as a point forecaster. Its terminal median is
nevertheless compared with persistence and separately selected ARIMA and ARIMAX
benchmarks.

```bash
python scripts/final_model/forecasting/order_selection/select_arima_arimax.py
python scripts/final_model/forecasting/simulator_vs_arimax.py
python scripts/final_model/forecasting/order_selection/run_selected_test.py
```

Orders are selected on validation only. The test experiment reports 24-hour
terminal MAE, RMSE, and directional accuracy globally and for the largest 5% of
realized movements.

## Risk diagnostics

```bash
python scripts/final_model/risk_diagnostics/risk_signal_tests_bsu.py
```

For borrowing, supply, and utilization, the study relates:

- mean 90% path-interval width to subsequently realized path volatility;
- simulated tail probability to subsequently realized maximum displacement.

Associations use Spearman correlation, and pooled estimates rank observations
within market before combining them.

## Stress experiments

```bash
python scripts/final_model/stress_test/usr_style_collateral_stress.py
python scripts/final_model/stress_test/stress_path_figure.py
```

These are qualitative counterfactual probes rather than historical backtests.
The retained scenario input is repository-local; no developer-machine path is
required.

## Reproducibility and provenance

- Model fitting uses training data; model and window selection use validation;
  the test split is reserved for final evaluation.
- Empirical pools and rolling corrections use observations strictly preceding
  each simulation origin.
- Numerical borrow-tail caps are estimated from training data only.
- Random seeds and simulation settings are stored in scripts and run manifests.
- Generated thesis tables and plots are retained with the code.
- Historical thesis result files are intentionally not overwritten. They were
  produced before deterministic supply accrual and the final causal borrow-pool
  corrections were enabled. A new full run can therefore differ slightly.
- The saved rolling trajectories came from the historical frozen-covariate
  selection runs. Current walk-forward scripts use realized covariates from the
  already completed calibration window by default.
- Some `dev_*` and `dev_coupled_port/` files are retained for development
  provenance and are not part of the clean reproduction path.

## License and citation

This repository accompanies an academic thesis. If using the code or artifacts,
cite the thesis and link to this repository:

```text
https://github.com/JoaoBarbara5/decentralized-lending-model
```
