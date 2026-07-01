# Decentralized Lending Model

This repository contains the empirical code and generated data products for the thesis:

**Probabilistic Forecasting of Decentralized Lending Markets: A Grey-Box Simulator for Short-Horizon Dynamics in Morpho Blue**

The thesis asks whether decentralized lending-market dynamics can be forecast with a grey-box probabilistic simulator: protocol accounting and the interest-rate mechanism are treated as known structure, while borrower and supplier behavior is learned from historical data. The empirical focus is three tokenized-BTC collateral markets on Morpho Blue:

- `WBTC/USDC`
- `cbBTC/USDC`
- `WBTC/USDT`

The model reconstructs hourly market states, learns discrete heavy-tailed borrow and supply flow components, joins them in a closed-loop simulator, calibrates 24-hour path distributions on validation data, and evaluates the validation-selected model on a held-out test split.

## Thesis Connection

The thesis studies short-horizon market-state uncertainty rather than point prediction. It models borrowing and supply as event-driven stochastic processes, then embeds them inside deterministic protocol mechanics: balances, utilization, interest accrual, and the adaptive interest-rate response.

In thesis terms, this repository covers:

- data reconstruction and 60/20/20 chronological train/validation/test splits;
- raw market diagnostics and diffusion-baseline rejection tests;
- borrow-side count, mark, and tail-law diagnostics;
- supply-side activity, direction, scale, conditional-location, and tail-law diagnostics;
- joint borrow-supply simulation;
- path-level calibration and final held-out test evaluation;
- qualitative collateral stress experiments used as exploratory analysis.

The core empirical conclusion reflected by the scripts is that the grey-box simulator can generate calibrated short-horizon distributions in stable regimes, but out-of-sample performance remains regime-dependent, with borrow-channel instability limiting reliability in at least one market.

## Repository Layout

```text
data/
  borrow_features/          Borrow-side hourly panels and manifest
  supply_features/          Supply-side hourly panels and manifest
  combined_features/        Unified borrow/supply panels used by joint simulation
  decoded_data/             Decoded inputs and external covariates

scripts/
  data_engineering/         Raw state/event reconstruction and feature building
  data_analysis/            Market-selection and raw-process diagnostics
  diffusion/                Bertucci-style utilization diffusion fit helpers
  conditional_diffusion/    Gaussian drift-diffusion log-flow misspecification tests
  jump_diff/                EVT threshold and body-only diffusion diagnostics
  final_model/
    borrow/                 Borrow component diagnostics and fitted-law tests
    supply/                 Supply component diagnostics and fitted-law tests
    premature_join/         Early joint simulator/audit implementation
    model_calibration/      Joint simulator, calibration grids, test evaluation
    stress_test/            Qualitative collateral stress scenarios
```

## Data Flow

The intended data pipeline is:

1. Reconstruct hourly market states from decoded on-chain data.
2. Build event-level borrow/supply records.
3. Build borrow and supply hourly feature panels.
4. Combine panels for joint simulation.
5. Fit and validate component models on `train` and `validate`.
6. Calibrate joint 24-hour path distributions on `validate`.
7. Evaluate validation-selected configurations on `test`.

The generated panel manifests summarize the current data:

- `data/borrow_features/MANIFEST.md`: 7 markets, 50 borrow-side columns, chronological 60/20/20 split.
- `data/supply_features/MANIFEST.md`: 7 markets, 81 supply-side columns, chronological 60/20/20 split.
- `data/combined_features/MANIFEST.csv`: 82-column combined panels for train, validation, and test.

## Main Reproduction Path

The following order matches the thesis logic. Some scripts assume upstream data files already exist.

```bash
# Data reconstruction and panels
python scripts/data_engineering/build_hourly_market_grid.py
python scripts/data_engineering/filter_hourly_markets.py
python scripts/data_engineering/build_market_events.py
python scripts/data_engineering/build_borrow_features.py
python scripts/data_engineering/build_supply_features.py
python scripts/data_engineering/build_combined_features.py

# Descriptive and baseline diagnostics
python scripts/data_analysis/assess_market_selection.py
python scripts/data_analysis/variance_ratio_utilization.py
python scripts/data_analysis/variance_ratio_balances.py
python scripts/conditional_diffusion/gaussian_diffusion_logflow_misspecification.py
python scripts/jump_diff/body_only_gaussian_diffusion.py

# Borrow plant
python scripts/final_model/borrow/build_borrow_log_increment_events.py
python scripts/final_model/borrow/borrow_tail_gpd_pooling_lrt.py
python scripts/final_model/borrow/borrow_tail_gpd_pit_gof.py
python scripts/final_model/borrow/borrow_tail_count_pooling_lrt.py
python scripts/final_model/borrow/borrow_body_mark_parametric_gof.py
python scripts/final_model/borrow/borrow_body_mark_window_scoring.py
python scripts/final_model/borrow/borrow_body_count_nb_poisson.py
python scripts/final_model/borrow/borrow_body_count_intensity_comparison.py

# Supply plant
python scripts/final_model/supply/supply_activity_gate_comparison.py
python scripts/final_model/supply/supply_activity_gate_gof.py
python scripts/final_model/supply/supply_scale_diagnostics.py
python scripts/final_model/supply/supply_mu_mean_reversion.py
python scripts/final_model/supply/supply_mu_residual_comparison.py
python scripts/final_model/supply/supply_innovation_direction_comparison.py
python scripts/final_model/supply/supply_innovation_law_diagnostics.py

# Joint model and calibration
python scripts/final_model/model_calibration/calibrated_joint_sim.py --run
python scripts/final_model/model_calibration/path_level_calibrator.py --full
python scripts/final_model/model_calibration/component_level_secondary_grid.py
python scripts/final_model/model_calibration/final_4param_test_eval.py
```

The repo contains generated outputs from several full, smoke, and development runs. The thesis final path is primarily under `scripts/final_model`, while older development and audit runs are retained for provenance.

## Script Guide

### Data Engineering

| Script | Role |
| --- | --- |
| `scripts/data_engineering/build_hourly_market_grid.py` | Reconstructs hourly market state panels from decoded market data. |
| `scripts/data_engineering/filter_hourly_markets.py` | Filters hourly market panels and writes audit information. |
| `scripts/data_engineering/build_market_events.py` | Converts decoded transaction data into hourly market event artifacts. |
| `scripts/data_engineering/build_borrow_features.py` | Builds borrow-side model panels with state, exogenous, event-count, self-excitation, and cross-market features. |
| `scripts/data_engineering/build_supply_features.py` | Builds supply-side model panels with net supply marks, activity/direction/tail labels, event history, incentives, and exogenous features. |
| `scripts/data_engineering/build_combined_features.py` | Joins borrow and supply panels into unified feature panels for the joint simulator. |
| `scripts/data_engineering/load_marks.py` | Utility for loading event marks used by earlier experiments. |
| `scripts/data_engineering/body_intensity.py` | Earlier borrow body-count intensity diagnostic. Superseded by final-model borrow scripts. |
| `scripts/data_engineering/intensity_v2.py` | Earlier borrow intensity experiment. Superseded by final-model borrow scripts. |

### Data Analysis And Baselines

| Script | Role |
| --- | --- |
| `scripts/data_analysis/assess_market_selection.py` | Produces the market-selection summary for the seven BTC-backed markets and identifies the three primary markets. |
| `scripts/data_analysis/variance_ratio_utilization.py` | Runs Lo-MacKinlay variance-ratio diagnostics on hourly utilization. |
| `scripts/data_analysis/variance_ratio_balances.py` | Runs Lo-MacKinlay variance-ratio diagnostics on raw borrow and supply balances. |
| `scripts/data_analysis/utilization_abs_delta_dependence.py` | Checks serial dependence in raw absolute utilization changes at hourly versus daily resolution. |
| `scripts/diffusion/_bertucci.py` | Shared OLS fit utilities for Bertucci-style utilization diffusion replications. |
| `scripts/diffusion/bertucci_daily.py` | Daily Bertucci-style utilization diffusion fit wrapper. |
| `scripts/diffusion/bertucci_hourly.py` | Hourly Bertucci-style utilization diffusion fit wrapper. |
| `scripts/conditional_diffusion/gaussian_diffusion_logflow_misspecification.py` | Fits Gaussian drift plus conditional-volatility log-flow benchmarks and reports validation residual misspecification. |
| `scripts/conditional_diffusion/verify_lb.py` | Helper check for Ljung-Box behavior under extreme standardized residuals. |
| `scripts/jump_diff/evt_threshold_stability.py` | EVT threshold-stability diagnostics for choosing body/tail splits. |
| `scripts/jump_diff/body_only_gaussian_diffusion.py` | Repeats conditional diffusion diagnostics after removing tail observations. |

### Borrow Model

| Script | Role |
| --- | --- |
| `scripts/final_model/borrow/build_borrow_log_increment_events.py` | Creates event-level borrow log-increment rows for `B+` borrow and `B-` repay/liquidation channels. |
| `scripts/final_model/borrow/borrow_tail_gpd_pooling_lrt.py` | Tests nested borrow-tail GPD pooling structures across markets. |
| `scripts/final_model/borrow/borrow_tail_gpd_pit_gof.py` | Validates deployed borrow-tail GPD laws using PIT and Anderson-Darling diagnostics. |
| `scripts/final_model/borrow/borrow_tail_count_pooling_lrt.py` | Tests pooled versus market-specific Poisson borrow-tail arrival rates. |
| `scripts/final_model/borrow/borrow_body_mark_parametric_gof.py` | Tests parametric candidate distributions for borrow body marks. |
| `scripts/final_model/borrow/borrow_body_mark_window_scoring.py` | Scores trailing empirical borrow body-mark windows on validation marks. |
| `scripts/final_model/borrow/borrow_body_count_nb_poisson.py` | Compares Poisson and NB2 laws for borrow body counts. |
| `scripts/final_model/borrow/borrow_body_count_intensity_comparison.py` | Compares borrow body-count intensity models on validation data. |

### Supply Model

| Script | Role |
| --- | --- |
| `scripts/final_model/supply/supply_net_diagnostics.py` | Compares borrow and supply net-flow scale, heterogeneity, and predictability. |
| `scripts/final_model/supply/supply_activity_gate_comparison.py` | Compares static, trailing, and logistic-GLM supply activity gates. |
| `scripts/final_model/supply/supply_activity_gate_gof.py` | Runs reliability, ECE, and Hosmer-Lemeshow diagnostics for the final activity gate. |
| `scripts/final_model/supply/supply_scale_diagnostics.py` | Tests trailing-median scale normalization for active supply marks. |
| `scripts/final_model/supply/supply_mu_mean_reversion.py` | Tests mean reversion in normalized active supply marks. |
| `scripts/final_model/supply/supply_mu_residual_comparison.py` | Compares no-location, per-market Ridge, and pooled Ridge conditional-location models. |
| `scripts/final_model/supply/supply_innovation_direction_comparison.py` | Compares supply residual direction models. |
| `scripts/final_model/supply/supply_innovation_law_diagnostics.py` | Fits and validates the supply residual innovation law: empirical body and GPD tails. |
| `scripts/final_model/supply/supply_tail_pooling_comparison.py` | Compares pooled and market-specific supply-tail GPD specifications. |

### Joint Simulator And Calibration

| Script | Role |
| --- | --- |
| `scripts/final_model/premature_join/premature_joint_sim.py` | Early explicit joint borrow-supply simulator and feature-path audit. |
| `scripts/final_model/model_calibration/calibrated_joint_sim.py` | Main repo-native joint simulator before path-level corrections. |
| `scripts/final_model/model_calibration/supply_activity_clustering.py` | Diagnoses 24-hour supply activity clustering for path-level calibration. |
| `scripts/final_model/model_calibration/supply_churn_residual_acf.py` | Diagnoses residual supply-flow churn after conditional-location removal. |
| `scripts/final_model/model_calibration/supply_drift_reanchor_diagnostic.py` | Tests whether recent supply drift predicts the next 24-hour net supply movement. |
| `scripts/final_model/model_calibration/borrow_supply_coupling_diagnostic.py` | Measures contemporaneous borrow-supply innovation dependence. |
| `scripts/final_model/model_calibration/path_level_calibrator.py` | Tunes path-level corrections on validation data: activity clustering, churn, drift re-anchor, and borrow-supply coupling. |
| `scripts/final_model/model_calibration/component_level_secondary_grid.py` | Searches secondary component choices around fixed path-level configurations. |
| `scripts/final_model/model_calibration/final_4param_test_eval.py` | Evaluates selected path-level configurations on the held-out test split. |
| `scripts/final_model/model_calibration/dev_locked_config_eval.py` | Evaluates a locked development configuration in the reconstructed repo. Audit/development support. |
| `scripts/final_model/model_calibration/dev_exact_config_eval.py` | Bridge to exact external development modules. Not self-contained. |

### Stress Testing

| Script | Role |
| --- | --- |
| `scripts/final_model/stress_test/usr_style_collateral_stress.py` | Runs a qualitative collateral/oracle stress scenario through the final joint model. |
| `scripts/final_model/stress_test/stress_path_figure.py` | Generates path-band visuals for the qualitative stress scenario. |

### Miscellaneous

| Script | Role |
| --- | --- |
| `scripts/final_model/logchannel_correlations.py` | Computes borrow/supply log-channel correlations used during model exploration. |
| `pure_diffusion.ipynb` | Notebook containing Bertucci residual diagnostic table/plot code. This should be converted to a script for full scripted thesis reproduction. |

## Known Reproducibility Notes

- The repository currently has no tracked virtual environment. Create a fresh environment before rerunning scripts.
- Common Python dependencies include `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, and `pyarrow`.
- Some scripts are smoke-test by default and require flags such as `--run` or `--full` for full runs.
- Several `dev_*` scripts preserve development provenance and may reference external paths or modules. They are not required for the clean thesis reproduction path.
- Bertucci residual diagnostics for Table 4 / Figures 4-5 are in `pure_diffusion.ipynb`, while the fit helpers are scripted under `scripts/diffusion`.
- The final selected model outputs exist in the repo, but the exact final path-plot script for the thesis example path figure is not clearly isolated outside generated artifacts.

## GitHub Repository

The thesis references:

```text
https://github.com/JoaoBarbara5/decentralized-lending-model
```

[Click here to view the one-page PDF](OnePager.pdf)

[Click here to view the thesis PDF](DecentralizedFramework.pdf)
