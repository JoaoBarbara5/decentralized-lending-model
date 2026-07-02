"""FINAL held-out evaluation of the net-supply engine (v1e general model).
VAL: fit components on TRAIN, eval rolling-origin 24h on VALIDATE.
TEST: REFIT on TRAIN+VAL, eval rolling-origin 24h on TEST (held-out, touched once).
Components fit at the given cutoff: p_active(z) [per-mkt logistic], pooled-mu [Ridge across mkts], residual
mixture [per-mkt body/GPD]. Fixed (selected on val, not re-tuned): W_psi, latent-activity s. ψ trailing = no fit.
Metrics: CRPS, cov50/80/90, CI½, bias%, PIT-KS + per-origin CRPS dist. Run: python test_eval.py -> results/test_eval.md
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kstest
from sklearn.linear_model import Ridge
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import v0, v1a, v1b, v1c, v1d, v1d3, v1e
EPS, DENSE, H, K, STEP = v0.EPS, v0.DENSE, v0.H, 300, 24
WBEST = {'cbBTC/USDC': 168, 'WBTC/USDT': 336, 'WBTC/USDC': 168}
S_BEST = {'cbBTC/USDC': 0.4, 'WBTC/USDT': 0.4, 'WBTC/USDC': 1.2}
CA_C = {'cbBTC/USDC': 0.3, 'WBTC/USDT': 0.3, 'WBTC/USDC': 1.0}
DATA = Path('/Users/joao.barbara/decentralized-lending-model/data/supply_features')
DIAG_DIR = Path(os.path.dirname(os.path.abspath(__file__))).parent / 'diagnostics'
DIAG_DIR.mkdir(parents=True, exist_ok=True)
_MU_FIT_SEQ = 0


def _append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode='a', header=not path.exists(), index=False)


def _dump_supply_mu_ridge(mdl, mu, sd, fill, X, y, n_fits):
    global _MU_FIT_SEQ
    _MU_FIT_SEQ += 1
    rows = []
    for j, feature in enumerate(v1d3.FEATS):
        rows.append(dict(
            fit_seq=_MU_FIT_SEQ, nobs=int(len(y)), y_mean=float(np.mean(y)), y_sd=float(np.std(y)),
            alpha=float(mdl.alpha), intercept=float(mdl.intercept_), feature=feature,
            coef_scaled=float(mdl.coef_[j]), scaler_mean=float(mu[j]), scaler_scale=float(sd[j]), fill=float(fill[j]),
            cutoffs=';'.join(f'{DENSE[mid]}:{int(n)}' for mid, n in n_fits.items()),
        ))
    _append_csv(DIAG_DIR / 'supply_mu_ridge_coefficients.csv', rows)
    print(f"[DIAG] supply mu Ridge fit_seq={_MU_FIT_SEQ} nobs={len(y)} alpha={mdl.alpha} -> {DIAG_DIR/'supply_mu_ridge_coefficients.csv'}", flush=True)


def prep_all(mid):
    tr = pd.read_csv(DATA / 'train' / f'{mid}.csv'); va = pd.read_csv(DATA / 'validate' / f'{mid}.csv')
    te = pd.read_csv(DATA / 'test' / f'{mid}.csv')
    full = pd.concat([tr, va, te], ignore_index=True)
    n_tr, n_val = len(tr), len(tr) + len(va)
    full = v1c.add_feats(full)
    net = full['net_mark'].to_numpy(); W = WBEST[DENSE[mid]]; psi = v1a.psi_trailing(net, W)
    full['psi'] = psi; full['eps'] = net / psi
    full['eps_lag1'] = pd.Series(full['eps']).shift(1).fillna(0).to_numpy()
    full['nm6_norm'] = full['net_mom_6h'].to_numpy() / psi
    full['U_hi'] = np.maximum(full['U'].to_numpy() - 0.9, 0.0)
    return full, n_tr, n_val, net, psi, W


def fit_pooled_mu_at(panels, n_fits):
    Xs, ys = [], []
    for mid, (full, *_rest) in panels.items():
        n = n_fits[mid]; act = np.abs(full['net_mark'].to_numpy()) > EPS; m = act.copy(); m[n:] = False
        Xs.append(full[v1d3.FEATS].to_numpy()[m]); ys.append(full['eps'].to_numpy()[m])
    X = np.vstack(Xs); y = np.concatenate(ys); fill = np.nanmedian(X, 0); X = np.where(np.isnan(X), fill, X)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    mdl = Ridge(alpha=5.0).fit((X - mu) / sd, y)
    _dump_supply_mu_ridge(mdl, mu, sd, fill, X, y, n_fits)
    return mdl, mu, sd, fill


def battery(per):
    df = pd.DataFrame(per); pit = df['pit'].to_numpy()
    return dict(n=len(df), crps=df.crps.mean(), cov50=df.c50.mean(), cov80=df.c80.mean(), cov90=df.c90.mean(),
                ci=df.ci.mean(), bias=df.bias.mean(), pit_ks=float(kstest(pit, 'uniform').pvalue),
                cp05=df.crps.quantile(.05), cmed=df.crps.median(), cp95=df.crps.quantile(.95))


def eval_origins(full, net, p0, mm, W, ca, s, lo, hi, seed):
    rng = np.random.default_rng(seed); per = []
    for i in range(lo, hi - H, STEP):
        y = float(net[i + 1:i + 1 + H].sum())
        cum = v1e.sim(i, full, net, p0, mm, W, ca, s, rng)
        q = np.quantile(cum, [.05, .10, .25, .75, .90, .95])
        per.append(dict(crps=v0.crps(cum, y), c50=q[2] <= y <= q[3], c80=q[1] <= y <= q[4], c90=q[0] <= y <= q[5],
                        ci=(q[5] - q[0]) / 2, bias=(np.expm1(np.median(cum)) - np.expm1(y)) * 100, pit=(cum <= y).mean()))
    return battery(per)


def main():
    panels = {mid: prep_all(mid) for mid in DENSE}
    mm_val = fit_pooled_mu_at(panels, {mid: panels[mid][1] for mid in DENSE})      # fit TRAIN
    mm_test = fit_pooled_mu_at(panels, {mid: panels[mid][2] for mid in DENSE})     # refit TRAIN+VAL
    rows = {}
    for mid, nm in DENSE.items():
        full, n_tr, n_val, net, psi, W = panels[mid]; s = S_BEST[nm]; C = CA_C[nm]
        # VAL: fit on train, eval on validate
        ca_v = v1b.fit_active(full, n_tr, C); p0_v = v1d3.mix_resid(full, n_tr, mm_val)
        val = eval_origins(full, net, p0_v, mm_val, W, ca_v, s, n_tr, n_val, 12345)
        # TEST: refit on train+val, eval on test
        ca_t = v1b.fit_active(full, n_val, C); p0_t = v1d3.mix_resid(full, n_val, mm_test)
        test = eval_origins(full, net, p0_t, mm_test, W, ca_t, s, n_val, len(full), 999)
        rows[nm] = (val, test)
        print(f"{nm}: VAL CRPS={val['crps']:.4f} cov90={val['cov90']:.2f} PIT={val['pit_ks']:.3f} | "
              f"TEST CRPS={test['crps']:.4f} cov90={test['cov90']:.2f} PIT={test['pit_ks']:.3f} (n_test={test['n']})", flush=True)
    L = ['# Net-supply engine — final held-out evaluation (VAL fit-train / TEST refit-train+val)', '',
         '24h-cumulative net DlogS, rolling-origin (step 24h, K=300). Model = general v1e (pooled-mu + latent',
         'activity clustering). W_psi & s fixed from val; p_active/mu/mixture refit at each cutoff.', '',
         '| market | split | n_orig | CRPS | cov50/80/90 | CI½ | bias% | PIT-KS | CRPS p05/med/p95 |',
         '|---|---|---|---|---|---|---|---|---|']
    for nm in [DENSE[m] for m in DENSE]:
        for lab, r in [('val', rows[nm][0]), ('test', rows[nm][1])]:
            L.append(f"| {nm} | {lab} | {r['n']} | {r['crps']:.4f} | {r['cov50']:.2f}/{r['cov80']:.2f}/{r['cov90']:.2f} | "
                     f"{r['ci']:.4f} | {r['bias']:+.2f} | {r['pit_ks']:.3f} | {r['cp05']:.4f}/{r['cmed']:.4f}/{r['cp95']:.4f} |")
    (Path(os.path.dirname(os.path.abspath(__file__))) / 'results' / 'test_eval.md').write_text('\n'.join(L))
    print('\nWrote results/test_eval.md')


if __name__ == '__main__':
    main()
