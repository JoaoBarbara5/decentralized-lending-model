# ARIMA and ARIMAX order selection

`select_arima_arimax.py` selects separate ARIMA and ARIMAX orders for borrowing
(`B`), supply (`S`), and utilization (`U`) in each of the three thesis markets.
Selection uses only non-overlapping 24-hour validation origins. The response is
the hourly log change and converged candidates are ranked by terminal 24-hour
MAE, with RMSE as a tie-breaker. Test observations are not involved.

Run from the repository root:

```bash
python scripts/final_model/forecasting/order_selection/select_arima_arimax.py
```

Outputs are written to `out/`:

- `selected_orders.csv`: the 18 selected market--signal--model specifications;
- `validation_grid.csv`: every candidate and validation score;
- `selection_config.json`: grid, features, horizon and future-covariate rules.

`run_selected_test.py` refits the selected specifications on train+validation
and compares their 24-hour test forecasts with persistence and the final
frozen-covariate simulator median. It writes full-sample and top-5% stress
results to `out_test/`. The validation-winning WBTC/USDC utilization
ARIMA(3,0,2) does not converge after the final refit, so the script uses the
next validation-ranked converged specification, ARIMA(6,0,0).

From the repository root, reproduce the saved test comparison with:

```bash
python scripts/final_model/forecasting/order_selection/run_selected_test.py
```

The test runner reuses
`../out_simulator_vs_arimax/origin_forecasts.csv`, which contains the final
rolling-recalibrated simulator medians generated with frozen future
covariates. To regenerate those simulator paths first, run:

```bash
python scripts/final_model/forecasting/simulator_vs_arimax.py
```
