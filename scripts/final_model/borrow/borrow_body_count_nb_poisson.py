#!/usr/bin/env python3
"""Borrow body-count distribution diagnostics: Poisson vs Negative Binomial.

Train split only. Tests whether hourly body counts satisfy the Poisson variance
restriction, and compares intercept-only Poisson and NB2 likelihoods.

Outputs:
  borrow_body_count_nb_poisson_out/borrow_body_count_nb_poisson.csv
  borrow_body_count_nb_poisson_out/borrow_body_count_nb_poisson_latex.tex
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
DATA = REPO / 'data' / 'borrow_features' / 'train'
OUT = SCRIPT_DIR / 'borrow_body_count_nb_poisson_out'
OUT.mkdir(parents=True, exist_ok=True)

DENSE = [
    '0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64',
    '0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99',
    '0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49',
]
NAME = {DENSE[0]: 'CBBTC/USDC', DENSE[1]: 'WBTC/USDT', DENSE[2]: 'WBTC/USDC'}
COLS = {'B+': 'body_cnt_Bp', 'B-': 'body_cnt_Bm'}


def poisson_ll(y):
    y = np.asarray(y, dtype=float)
    mu = y.mean()
    ll = np.sum(y * np.log(mu + 1e-300) - mu - gammaln(y + 1))
    return float(ll), float(mu)


def nb_ll(y, r, mu=None):
    y = np.asarray(y, dtype=float)
    if mu is None:
        mu = y.mean()
    return float(np.sum(
        gammaln(y + r) - gammaln(r) - gammaln(y + 1)
        + r * np.log(r / (r + mu))
        + y * np.log(mu / (r + mu) + 1e-300)
    ))


def fit_nb_intercept(y):
    y = np.asarray(y, dtype=float)
    mu = y.mean()

    def obj(log_r):
        return -nb_ll(y, np.exp(log_r), mu)

    res = minimize_scalar(obj, bounds=(-10, 12), method='bounded', options={'xatol': 1e-10})
    r = float(np.exp(res.x))
    return -float(res.fun), float(mu), r


def dispersion_index(x):
    x = np.asarray(x, dtype=float)
    return float(x.var(ddof=1) / x.mean()) if x.mean() > 0 else np.nan


def bootstrap_ci(x, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    n = len(x)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        xb = x[rng.integers(0, n, n)]
        vals[i] = dispersion_index(xb)
    return np.percentile(vals, [2.5, 97.5])


def main():
    rows = []
    for mid in DENSE:
        df = pd.read_csv(DATA / f'{mid}.csv')
        for ch, col in COLS.items():
            y = df[col].fillna(0).astype(int).to_numpy()
            ci = bootstrap_ci(y, seed=sum(map(ord, mid + ch)))
            pll, _ = poisson_ll(y)
            nll, _, r = fit_nb_intercept(y)
            lr = 2 * (nll - pll)
            rows.append({
                'market': NAME[mid],
                'channel': ch,
                'n_hours': len(y),
                'events': int(y.sum()),
                'mean_count': float(y.mean()),
                'var_count': float(y.var(ddof=1)),
                'dispersion': dispersion_index(y),
                'dispersion_ci_low': float(ci[0]),
                'dispersion_ci_high': float(ci[1]),
                'poisson_loglik': pll,
                'nb_loglik': nll,
                'nb_r': r,
                'lr_nb_vs_poisson': lr,
                'chi2_1_p_value_reference': float(chi2.sf(lr, 1)),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'borrow_body_count_nb_poisson.csv', index=False)

    latex = out.copy()
    latex['ci'] = latex.apply(lambda r: f"[{r.dispersion_ci_low:.3f}, {r.dispersion_ci_high:.3f}]", axis=1)
    latex = latex[['market', 'channel', 'n_hours', 'events', 'mean_count', 'dispersion', 'ci', 'nb_r', 'lr_nb_vs_poisson']]
    tex = latex.to_latex(
        index=False,
        escape=False,
        float_format='%.3f',
        column_format='llrrrrlrr',
        caption='Poisson versus negative-binomial diagnostics for borrow body counts on the train split.',
        label='tab:borrow_body_count_nb_poisson',
    )
    (OUT / 'borrow_body_count_nb_poisson_latex.tex').write_text(tex)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
