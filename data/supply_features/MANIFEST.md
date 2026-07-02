# supply_features panels — manifest

- 7 markets; split 60/20/20 per-market chronological (train/validate/test).
- 81 columns. Transforms applied, NOT z-scored/winsorized (done at model time on train).
- TARGET = net_mark (net Delta log S); decomposition active/up/is_tail (train-only dir thresholds).
- aave/spread aligned by unix-hour; xtest_* = collateral (endogenous, TEST-ONLY, not free-run state).

## columns

hour, logB, logS, U, ln_rt, dist_kink, regime, avail_liq, borrow_apr, supply_apy, oracle_div, coll_ret_1h, coll_ret_4h, coll_ret_24h, U_hi, U_lo, abs_ret_24h, dd_7d, btc_vol_24h_log, gas_avg_log, gas_stress, hour_sin, hour_cos, dow_sin, dow_cos, log_age, aave_apy, aave_loan, spread, d_spread_24h, incentive_apr, s_plus, s_minus, net_mark, active, up, is_tail, net_mom_24h, net_mom_168h, body_cnt_Sp, tail_cnt_Sp, cnt_Sp, selfx_Sp_1h, selfx_Sp_6h, selfx_Sp_24h, selfx_Sp_168h, own_act_30d_Sp, body_cnt_Sm, tail_cnt_Sm, cnt_Sm, selfx_Sm_1h, selfx_Sm_6h, selfx_Sm_24h, selfx_Sm_168h, own_act_30d_Sm, body_cnt_Bp, tail_cnt_Bp, cnt_Bp, selfx_Bp_1h, selfx_Bp_6h, selfx_Bp_24h, selfx_Bp_168h, own_act_30d_Bp, body_cnt_Bm, tail_cnt_Bm, cnt_Bm, selfx_Bm_1h, selfx_Bm_6h, selfx_Bm_24h, selfx_Bm_168h, own_act_30d_Bm, dlogS_7d, dlogS_30d, xtest_coll_usd_log, xtest_dcoll_24h, n_peers, xmkt_U_dev, xmkt_supply_apy_dev, proto_logTVL, proto_act_168h, datetime

## per-market rows / activity
| market | id | rows | train | val | test | n_active | %act | n_tail | n_Sp evt | n_Sm evt |
|---|---|---|---|---|---|---|---|---|---|---|
| other | 0xbf02d6c6 | 10050 | 6030 | 2010 | 2010 | 5787 | 58% | 146 | 9077 | 8833 |
| other | 0x461da967 | 14921 | 8952 | 2984 | 2985 | 671 | 4% | 9 | 585 | 448 |
| other | 0xe4cfbee9 | 15529 | 9317 | 3106 | 3106 | 5866 | 38% | 124 | 6819 | 7074 |
| WBTC/USDT | 0xa921ef34 | 18821 | 11292 | 3764 | 3765 | 7700 | 41% | 111 | 23225 | 14129 |
| other | 0xba3ba077 | 6222 | 3733 | 1244 | 1245 | 1501 | 24% | 31 | 1589 | 1295 |
| WBTC/USDC | 0x3a85e619 | 18484 | 11090 | 3697 | 3697 | 8454 | 46% | 144 | 18254 | 15442 |
| cbBTC/USDC | 0x64d65c9a | 13630 | 8178 | 2726 | 2726 | 8530 | 63% | 118 | 49173 | 43972 |

Dense supply targets: cbBTC/USDC, WBTC/USDC, WBTC/USDT (+ bf02d6c6, e4cfbee9 viable). ba3ba077, 461da967 sparse. aave_apy = loan-token Aave rate (USDC or USDT per aave_loan), DeFiLlama hourly (validated vs Aave-official daily: correct, noisier). incentive_apr = Morpho reward-only APR (net-native from API fetch); native supply_apy unchanged. All Ethereum mainnet.