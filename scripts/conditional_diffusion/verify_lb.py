"""Verify the Ljung-Box results from the misspecification script.

Question: are the LB(10) p-values on z^2 (some ~1.0) genuine 'no clustering',
or an artifact of extreme outliers destroying the test's power?

For each (market, signal, vol_model) we recompute z on validation and report:
  - LB(10) p on z^2            (what the main script reports)
  - LB(10) p on |z|            (less outlier-sensitive)
  - LB(10) p on rank(z^2)      (fully outlier-robust, rank-based)
  - top5_share                 (share of sum(z^2) from the 5 largest points)
  - acf1_z2                    (lag-1 autocorr of z^2)
  - z_std, max_abs_z, kurtosis
If LB-on-z^2 says 'no clustering' (p high) while the robust tests reject,
the p~1 is a power artifact, not absence of clustering.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, rankdata
from statsmodels.stats.diagnostic import acorr_ljungbox

HERE = Path(__file__).resolve().parent
spec = iu.spec_from_file_location("misspec", HERE / "gaussian_diffusion_logflow_misspecification.py")
M = iu.module_from_spec(spec)
sys.modules["misspec"] = M
spec.loader.exec_module(M)


def lb_p(series, lags=10):
    return float(acorr_ljungbox(series, lags=[lags], return_df=True)["lb_pvalue"].iloc[0])


def acf1(series):
    s = series - series.mean()
    return float((s[1:] * s[:-1]).sum() / (s**2).sum())


def main():
    markets = M.load_primary_markets()
    rows = []
    for mi, market in enumerate(markets.itertuples(index=False)):
        train_df = M.load_feature_file(M.TRAIN_SPLIT, market.market_id)
        val_df = M.load_feature_file(M.VALIDATION_SPLIT, market.market_id)
        feats = M.enforce_numeric_features(train_df, M.selected_features(list(train_df.columns)))
        for si, signal in enumerate(M.SIGNALS):
            train = M.prepare_split(train_df, signal, feats, validation=False)
            val = M.prepare_split(val_df, signal, feats, validation=True)
            _, xtr, xval, rtr, rval = M.fit_drift(train, val)
            vols = [M.fit_linear_vol(xtr, rtr, seed=1000 + mi * 10 + si),
                    M.fit_nn_vol(xtr, rtr, seed=2000 + mi * 10 + si)]
            for vf in vols:
                z, _ = M.standardize_residuals(vf, xval, rval)
                z2 = z**2
                order = np.sort(z2)[::-1]
                rows.append({
                    "market": market.market_name,
                    "signal": signal,
                    "vol": vf.model_name,
                    "LB_z2": lb_p(z2),
                    "LB_absz": lb_p(np.abs(z)),
                    "LB_rank_z2": lb_p(rankdata(z2)),
                    "top5_share": float(order[:5].sum() / z2.sum()),
                    "acf1_z2": acf1(z2),
                    "z_std": float(np.std(z, ddof=1)),
                    "max_abs_z": float(np.max(np.abs(z))),
                    "ex_kurt": float(kurtosis(z, fisher=True, bias=False)),
                })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.max_columns", 50)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
