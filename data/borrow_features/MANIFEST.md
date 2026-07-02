# borrow_features panels — manifest

- 7 markets; split 60/20/20 per-market chronological (train/validate/test).
- 50 columns. Transforms applied, NOT z-scored/winsorized (do that at model time on train).
- Superset of borrow_final: adds dlogS_7d, dlogS_30d, own_act_30d_{Bp,Bm}, proto_logTVL, proto_act_168h.

## columns

hour, logB, logS, U, ln_rt, dist_kink, regime, avail_liq, borrow_apr, supply_apy, oracle_div, coll_ret_1h, coll_ret_4h, coll_ret_24h, U_hi, U_lo, abs_ret_24h, dd_7d, btc_vol_24h_log, gas_avg_log, gas_stress, hour_sin, hour_cos, dow_sin, dow_cos, log_age, body_cnt_Bp, tail_cnt_Bp, cnt_Bp, selfx_Bp_1h, selfx_Bp_6h, selfx_Bp_24h, selfx_Bp_168h, own_act_30d_Bp, body_cnt_Bm, tail_cnt_Bm, cnt_Bm, selfx_Bm_1h, selfx_Bm_6h, selfx_Bm_24h, selfx_Bm_168h, own_act_30d_Bm, dlogS_7d, dlogS_30d, n_peers, xmkt_U_dev, xmkt_apr_dev, proto_logTVL, proto_act_168h, datetime

## per-market rows & inception

| market | id | rows | train | val | test | inception | n_Bp evt | n_Bm evt |
|---|---|---|---|---|---|---|---|---|
| other | 0xbf02d6c6 | 10050 | 6030 | 2010 | 2010 | 2025-01-29 | 356 | 317 |
| other | 0x461da967 | 14921 | 8952 | 2984 | 2985 | 2024-07-17 | 345 | 345 |
| other | 0xe4cfbee9 | 15529 | 9317 | 3106 | 3106 | 2024-05-28 | 324 | 283 |
| WBTC/USDT | 0xa921ef34 | 18821 | 11292 | 3764 | 3765 | 2024-01-31 | 3341 | 2519 |
| other | 0xba3ba077 | 6222 | 3733 | 1244 | 1245 | 2025-06-25 | 283 | 302 |
| WBTC/USDC | 0x3a85e619 | 18484 | 11090 | 3697 | 3697 | 2024-01-17 | 5925 | 5429 |
| cbBTC/USDC | 0x64d65c9a | 13630 | 8178 | 2726 | 2726 | 2024-09-04 | 4428 | 3815 |

Dense (primary borrow targets): cbBTC/USDC, WBTC/USDT, WBTC/USDC. Others = cross-market reference / sparse-borrow.