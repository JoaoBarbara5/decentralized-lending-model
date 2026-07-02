#!/usr/bin/env python3
"""Borrow body-count intensity comparison.

Fits train-only intensity components and evaluates on validation:
  - static/global NB rate
  - pooled covariate GLM mean
  - trailing-only causal rates over a window grid
  - GLM multiplied by causal trailing realized/predicted correction c_t

Outputs:
  borrow_body_count_intensity_out/borrow_body_count_intensity_comparison.csv
  borrow_body_count_intensity_out/borrow_body_count_intensity_comparison_latex.tex
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
DATA = REPO / 'data' / 'borrow_features'
OUT = SCRIPT_DIR / 'borrow_body_count_intensity_out'
OUT.mkdir(parents=True, exist_ok=True)

DENSE = [
    '0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64',
    '0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99',
    '0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49',
]
EXOG = ['coll_ret_1h', 'coll_ret_4h', 'coll_ret_24h', 'abs_ret_24h', 'dd_7d', 'btc_vol_24h_log',
        'oracle_div', 'gas_avg_log', 'gas_stress']
STATE = ['U', 'U_hi', 'U_lo', 'avail_liq', 'ln_rt', 'dist_kink', 'regime']
STRUCT = ['logS', 'log_age', 'xmkt_U_dev', 'xmkt_apr_dev', 'n_peers']
TIME = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
SLOW = ['dlogS_7d', 'dlogS_30d', 'proto_logTVL', 'proto_act_168h']
SELFX_L = [1, 6, 24, 168]
NOSCALE = {'U_hi', 'U_lo', 'regime', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'mkt1', 'mkt2'}
WINSOR = ['coll_ret_1h', 'coll_ret_4h', 'coll_ret_24h', 'abs_ret_24h']
WINDOWS = {'3d': 72, '1w': 168, '2w': 336, '4w': 672, '8w': 1344}
ALPHA = 0.01


def selfx_cols(ch):
    return [f'selfx_{ch}_{L}h' for L in SELFX_L]


def body_feats(ch):
    return EXOG + selfx_cols(ch) + STATE + STRUCT + TIME + SLOW + [f'own_act_30d_{ch}']


def nb_loglik_vec(y, mu, r):
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    return (
        gammaln(y + r) - gammaln(r) - gammaln(y + 1)
        + r * np.log(r / (r + mu))
        + y * np.log(mu / (r + mu) + 1e-300)
    )


def fit_r(y, mu):
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)

    def obj(log_r):
        return -float(np.sum(nb_loglik_vec(y, mu, np.exp(log_r))))

    res = minimize_scalar(obj, bounds=(-10, 12), method='bounded', options={'xatol': 1e-9})
    return float(np.exp(res.x))


def count_crps_single(y, mu, r):
    upper = int(max(y + 50, nbinom.ppf(0.999999, r, r / (r + mu))))
    ks = np.arange(0, upper + 1)
    F = nbinom.cdf(ks, r, r / (r + mu))
    H = (ks >= y).astype(float)
    return float(np.sum((F - H) ** 2))


def ad_uniform_stat(u):
    u = np.clip(np.sort(np.asarray(u, dtype=float)), 1e-12, 1 - 1e-12)
    n = len(u)
    return float(-n - np.mean((2 * np.arange(1, n + 1) - 1) * (np.log(u) + np.log(1 - u[::-1]))))


def ad_uniform_mc_pvalue(ad_obs, n, n_mc=5000, seed=123):
    rng = np.random.default_rng(seed)
    sims = np.empty(n_mc)
    for i in range(n_mc):
        sims[i] = ad_uniform_stat(rng.random(n))
    return float((np.sum(sims >= ad_obs) + 1) / (n_mc + 1))


def eval_metrics(y, mu, r, seed=1):
    y = np.asarray(y, dtype=int)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    nll = -float(np.mean(nb_loglik_vec(y, mu, r)))
    crps = float(np.mean([count_crps_single(int(yy), float(mm), r) for yy, mm in zip(y, mu)]))
    rng = np.random.default_rng(seed)
    fm1 = nbinom.cdf(y - 1, r, r / (r + mu))
    pmf = nbinom.pmf(y, r, r / (r + mu))
    pit = np.clip(fm1 + rng.random(len(y)) * pmf, 1e-12, 1 - 1e-12)
    ad = ad_uniform_stat(pit)
    ad_p = ad_uniform_mc_pvalue(ad, len(pit), n_mc=5000, seed=10_000 + seed)
    return {
        'n_eval': len(y),
        'nb_nll': nll,
        'count_crps': crps,
        'pit_ad': float(ad),
        'pit_ad_p_value': ad_p,
        'obs_total': int(y.sum()),
        'pred_total': float(mu.sum()),
        'pred_obs_ratio': float(mu.sum() / max(y.sum(), 1)),
    }


def rolling_rate(counts, W):
    s = pd.Series(counts)
    return (s.rolling(W, min_periods=48).sum().shift(1) / W).fillna(
        s.expanding().mean().shift(1)
    ).fillna(s.mean()).clip(lower=1e-9).to_numpy()


def ct_ratio(counts, pred, W):
    so = pd.Series(counts).rolling(W, min_periods=48).sum().shift(1)
    sp = pd.Series(pred).rolling(W, min_periods=48).sum().shift(1)
    return (so / (sp + 1e-9)).fillna(1.0).clip(0.1, 10.0).to_numpy()


def main():
    tr = {m: pd.read_csv(DATA / 'train' / f'{m}.csv') for m in DENSE}
    va = {m: pd.read_csv(DATA / 'validate' / f'{m}.csv') for m in DENSE}
    cat = pd.concat([tr[m] for m in DENSE], ignore_index=True)
    bnds = {c: (cat[c].quantile(0.001), cat[c].quantile(0.999)) for c in WINSOR}

    def prep(d):
        d = d.copy()
        for c, (lo, hi) in bnds.items():
            d[c] = d[c].clip(lo, hi)
        return d

    def fit_glm(ch):
        feats = body_feats(ch)
        target = f'body_cnt_{ch}'
        cols = feats + ['mkt1', 'mkt2']
        frames = []
        for i, m in enumerate(DENSE):
            d = prep(tr[m]).copy()
            d['mkt1'] = float(i == 1)
            d['mkt2'] = float(i == 2)
            frames.append(d)
        TR = pd.concat(frames, ignore_index=True).dropna(subset=feats + [target])
        X = TR[cols].to_numpy(float)
        y = TR[target].to_numpy(float)
        sidx = [j for j, c in enumerate(cols) if c not in NOSCALE]
        sc = StandardScaler().fit(X[:, sidx])
        Xs = X.copy()
        Xs[:, sidx] = sc.transform(X[:, sidx])
        mdl = PoissonRegressor(alpha=ALPHA, max_iter=1000).fit(Xs, y)
        lam = np.maximum(mdl.predict(Xs), 1e-9)
        return {'mdl': mdl, 'sc': sc, 'sidx': sidx, 'cols': cols, 'feats': feats, 'target': target, 'r': fit_r(y, lam)}

    def pred_glm(d, M, mkt_i):
        X = prep(d)[M['feats']].copy()
        X['mkt1'] = float(mkt_i == 1)
        X['mkt2'] = float(mkt_i == 2)
        A = X[M['cols']].to_numpy(float)
        A[:, M['sidx']] = M['sc'].transform(A[:, M['sidx']])
        lam = np.full(len(d), np.nan)
        mask = np.isfinite(A).all(axis=1)
        lam[mask] = np.maximum(M['mdl'].predict(A[mask]), 1e-9)
        return lam, mask

    rows = []
    for ch in ['Bp', 'Bm']:
        label = 'B+' if ch == 'Bp' else 'B-'
        M = fit_glm(ch)
        train_y, train_glm, val_y, val_glm, all_market = [], [], [], [], {}
        for i, m in enumerate(DENSE):
            yt = tr[m][f'body_cnt_{ch}'].fillna(0).astype(int).to_numpy()
            yv = va[m][f'body_cnt_{ch}'].fillna(0).astype(int).to_numpy()
            lt, mt = pred_glm(tr[m], M, i)
            lv, mv = pred_glm(va[m], M, i)
            train_y.append(yt[mt])
            train_glm.append(lt[mt])
            val_y.append(yv[mv])
            val_glm.append(lv[mv])
            glm_all = np.concatenate([lt, lv])
            glm_all = np.where(np.isfinite(glm_all), glm_all, np.nanmean(lt))
            all_market[m] = {'y': np.concatenate([yt, yv]), 'glm': glm_all, 'ntr': len(yt), 'val_mask': mv}

        ytr = np.concatenate(train_y)
        yv = np.concatenate(val_y)
        lv = np.concatenate(val_glm)

        static_rate = max(ytr.mean(), 1e-9)
        r_static = fit_r(ytr, np.full_like(ytr, static_rate, dtype=float))
        rows.append({'channel': label, 'model': 'static_global', 'window': '-', 'nb_r': r_static,
                     **eval_metrics(yv, np.full_like(yv, static_rate, dtype=float), r_static, seed=10)})
        rows.append({'channel': label, 'model': 'glm', 'window': '-', 'nb_r': M['r'],
                     **eval_metrics(yv, lv, M['r'], seed=11)})

        full_ytr = np.concatenate([tr[m][f'body_cnt_{ch}'].fillna(0).astype(int).to_numpy() for m in DENSE])
        for wlab, W in WINDOWS.items():
            tr_mu, va_mu = [], []
            for d in all_market.values():
                rate = rolling_rate(d['y'], W)
                tr_mu.append(rate[:d['ntr']])
                va_mu.append(rate[d['ntr']:][d['val_mask']])
            r_trail = fit_r(full_ytr, np.concatenate(tr_mu))
            rows.append({'channel': label, 'model': 'trailing_only', 'window': wlab, 'nb_r': r_trail,
                         **eval_metrics(yv, np.concatenate(va_mu), r_trail, seed=20 + W)})

            va_mu = []
            for d in all_market.values():
                c = ct_ratio(d['y'], d['glm'], W)
                mu = d['glm'] * c
                va_mu.append(mu[d['ntr']:][d['val_mask']])
            rows.append({'channel': label, 'model': 'glm_plus_ct', 'window': wlab, 'nb_r': M['r'],
                         **eval_metrics(yv, np.concatenate(va_mu), M['r'], seed=30 + W)})

    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'borrow_body_count_intensity_comparison.csv', index=False)
    tex = out[['channel', 'model', 'window', 'nb_nll', 'count_crps', 'pit_ad', 'pit_ad_p_value', 'obs_total', 'pred_obs_ratio']].to_latex(
        index=False,
        escape=False,
        float_format='%.4f',
        caption='Validation comparison of borrow body-count intensity models.',
        label='tab:borrow_body_count_intensity_comparison',
    )
    (OUT / 'borrow_body_count_intensity_comparison_latex.tex').write_text(tex)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
