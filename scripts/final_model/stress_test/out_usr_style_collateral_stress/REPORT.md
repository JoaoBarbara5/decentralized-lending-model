# USR-style collateral stress test

This directory contains a qualitative counterfactual stress test for the three BTC collateral markets. A stable test-origin state is selected independently for each market. The future collateral/oracle feature path is then replaced by an effective collateral multiplier matching the historical USR collapse path used in the earlier borrow-only stress scenario. The simulator is run with the validation-selected final market-specific configurations; no model parameters are refit on the synthetic scenario.

Interpretation: this is not a statistical backtest. It is a qualitative scenario probe of whether the fitted grey-box simulator reacts coherently to extreme collateral/oracle volatility while preserving the deterministic IRM/accounting mechanics.

Key outputs:

- `stress_summary_metrics.csv`: final 24h distribution summaries.
- `stress_distribution_24h_all_markets.csv`: final scenario distribution rows for all markets.
- `usr_style_stress_24h_distributions.png`: compact distribution figure.
- `feature_ood_audit.csv`: train+validation range audit for stressed collateral features.
- `*_scenario_model_input.csv`: synthetic feature path used for each market and feature table.
