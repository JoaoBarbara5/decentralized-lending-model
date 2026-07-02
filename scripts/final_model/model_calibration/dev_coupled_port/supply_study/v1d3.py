"""v1d3 — GENERAL model: ONE POOLED conditional-mean mu fit across all markets (with market-context
features), applied per-market in the closed-loop sim. Resolves the per-market-mu architecture problem:
single mu architecture, no per-market feature sets, no non-linear (Ridge — GBT didn't beat it).

net_active = psi*(mu_pooled(z) + eps0). mu_pooled = Ridge on DYN+CTX, fit on POOLED train (all dense mkts;
eps=net/psi comparable). Residual mixture fit PER-MARKET on eps0 (shapes/scale/p_active stay per-market).
Closed loop: DYN recomputed per-path/hr (eps_lag1, nm6, spread, U, U_hi), ln_rt + all CTX frozen at origin.
DM vs v1b. Run: python v1d3.py -> results/v1d3_report.md
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kstest
from scipy.stats import t as tdist
from sklearn.linear_model import Ridge
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import v0, v1a, v1b, v1c, v1d
EPS, DENSE, H = v0.EPS, v0.DENSE, v0.H
RESULTS = Path(os.path.dirname(os.path.abspath(__file__))) / 'results'
K, STEP, SEED = 300, 24, 12345
WBEST = {'cbBTC/USDC': 168, 'WBTC/USDT': 336, 'WBTC/USDC': 168}
DYN = ['eps_lag1', 'nm6_norm', 'spread', 'incentive_apr', 'U', 'U_hi', 'ln_rt']
CTX = ['log_age', 'proto_logTVL', 'proto_act_168h', 'btc_vol_24h_log', 'dd_7d']
FEATS = DYN + CTX
FROZEN_IN_SIM = ['ln_rt', 'incentive_apr'] + CTX  # recomputed: eps_lag1, nm6_norm, spread, U, U_hi
V1B_REF = {'cbBTC/USDC': 0.0210, 'WBTC/USDT': 0.0386, 'WBTC/USDC': 0.0276}
V1D_LMIN = {'cbBTC/USDC': 0.0207, 'WBTC/USDT': 0.0381, 'WBTC/USDC': 0.0263}
REAL_VR = {'cbBTC/USDC': 0.66, 'WBTC/USDT': 1.37, 'WBTC/USDC': 0.83}


def prep(mid):
    full = v1c.add_feats(v0.load_full(mid)[2]); n_tr = len(v0.load_full(mid)[0]); W = WBEST[DENSE[mid]]
    net = full['net_mark'].to_numpy(); psi = v1a.psi_trailing(net, W)
    full['psi'] = psi; full['eps'] = net / psi
    full['eps_lag1'] = pd.Series(full['eps']).shift(1).fillna(0).to_numpy()
    full['nm6_norm'] = full['net_mom_6h'].to_numpy() / psi
    full['U_hi'] = np.maximum(full['U'].to_numpy() - 0.9, 0.0)
    return full, n_tr, W, net, psi


def fit_pooled_mu(panels):
    Xs, ys = [], []
    for full, n_tr, *_ in panels.values():
        act = np.abs(full['net_mark'].to_numpy()) > EPS; m = act.copy(); m[n_tr:] = False
        X = full[FEATS].to_numpy()[m]; Xs.append(X); ys.append(full['eps'].to_numpy()[m])
    X = np.vstack(Xs); y = np.concatenate(ys)
    fill = np.nanmedian(X, 0); X = np.where(np.isnan(X), fill, X)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    r = Ridge(alpha=5.0).fit((X - mu) / sd, y)
    return r, mu, sd, fill


def mix_resid(full, n_tr, mm):
    act = np.abs(full['net_mark'].to_numpy()) > EPS; m = act.copy(); m[n_tr:] = False
    e0 = full['eps'].to_numpy()[m] - v1d.mu_of(full[FEATS].to_numpy()[m], *mm)
    return v1d._mix_from_e0(e0)


def sim(i, full, net, p0, mm, W, ca, rng, collect=False):
    B = float(np.exp(full['logB'].to_numpy()[i]))
    fr_a = {c: float(full[c].to_numpy()[i]) for c in ['proto_logTVL', 'log_age', 'incentive_apr', 'btc_vol_24h_log']}
    frm = {c: float(full[c].to_numpy()[i]) for c in FROZEN_IN_SIM}
    borrow_apr0 = float(full['borrow_apr'].to_numpy()[i])
    aave0 = float(full['supply_apy'].to_numpy()[i] - full['spread'].to_numpy()[i])
    buf = np.tile(net[max(0, i + 1 - W):i + 1].astype(float), (K, 1))
    logS = np.full(K, full['logS'].to_numpy()[i]); cum = np.zeros(K); capB = B > 0; hist = []
    for _ in range(H):
        psi = v1a.buf_scale(buf)
        S = np.exp(logS); U = B / np.maximum(S, 1e-12); U_hi = np.maximum(U - 0.9, 0.0)
        spread = borrow_apr0 * U - aave0
        eps_lag1 = buf[:, -1] / psi; nm6 = buf[:, -6:].sum(axis=1) / psi
        act24 = (np.abs(buf[:, -24:]) > EPS).mean(axis=1)
        fa = {'proto_logTVL': np.full(K, fr_a['proto_logTVL']), 'log_age': np.full(K, fr_a['log_age']),
              'spread': spread, 'incentive_apr': np.full(K, fr_a['incentive_apr']),
              'btc_vol_24h_log': np.full(K, fr_a['btc_vol_24h_log']), 'U': U, 'act_24h': act24}
        pa = v1b.p_active_of(np.column_stack([fa[c] for c in v1b.FEATS]), *ca)
        fm = {'eps_lag1': eps_lag1, 'nm6_norm': nm6, 'spread': spread, 'incentive_apr': np.full(K, frm['incentive_apr']),
              'U': U, 'U_hi': U_hi, 'ln_rt': np.full(K, frm['ln_rt']), 'log_age': np.full(K, frm['log_age']),
              'proto_logTVL': np.full(K, frm['proto_logTVL']), 'proto_act_168h': np.full(K, frm['proto_act_168h']),
              'btc_vol_24h_log': np.full(K, frm['btc_vol_24h_log']), 'dd_7d': np.full(K, frm['dd_7d'])}
        mu_e = v1d.mu_of(np.column_stack([fm[c] for c in FEATS]), *mm)
        act = rng.random(K) < pa; up = rng.random(K) < p0['p_up']
        tu = rng.random(K) < p0['p_tail_up']; td = rng.random(K) < p0['p_tail_dn']
        e0 = v1a.draw_eps(p0, act, up, tu, td, rng)
        mark = np.where(act, psi * (mu_e + e0), 0.0)
        if capB:
            with np.errstate(divide='ignore', invalid='ignore'):
                fl = np.log(B / np.exp(logS))
            mark = np.maximum(mark, np.minimum(np.nan_to_num(fl, nan=0.0, posinf=0.0), 0.0))
        logS += mark; cum += mark
        buf = np.concatenate([buf[:, 1:], mark[:, None]], axis=1)
        if collect:
            hist.append(mark.copy())
    return (cum, np.array(hist).T) if collect else cum


def battery(per):
    df = pd.DataFrame(per); pit = df['pit'].to_numpy()
    return dict(crps=df['crps'].mean(), cov50=df['c50'].mean(), cov80=df['c80'].mean(), cov90=df['c90'].mean(),
                ci_half=df['ci'].mean(), bias_pct=df['bias'].mean(), winkler90=df['wink'].mean(),
                pit_ks=float(kstest(pit, 'uniform').pvalue),
                crps_p05=df['crps'].quantile(.05), crps_med=df['crps'].median(), crps_p95=df['crps'].quantile(.95))


def run_24h(full, n_tr, net, p0, mm, W, ca, v1b_marks, rng):
    logB = full['logB'].to_numpy(); origins = list(range(n_tr, len(full) - H, STEP))
    per, cc, cb, svr = [], [], [], []
    for k, i in enumerate(origins):
        y = float(net[i + 1:i + 1 + H].sum()); collect = (k % 5 == 0)
        out = sim(i, full, net, p0, mm, W, ca, rng, collect=collect)
        cum = out[0] if collect else out
        if collect:
            svr.append(np.var(cum) / (H * np.var(out[1]) + 1e-30))
        lo90, hi90 = np.quantile(cum, [.05, .95])
        per.append(dict(crps=v0.crps(cum, y), c50=np.quantile(cum, .25) <= y <= np.quantile(cum, .75),
                        c80=np.quantile(cum, .10) <= y <= np.quantile(cum, .90), c90=lo90 <= y <= hi90,
                        ci=(hi90 - lo90) / 2, bias=(np.expm1(np.median(cum)) - np.expm1(y)) * 100,
                        wink=v0.winkler(cum, y), pit=(cum <= y).mean()))
        cum_b = v1b.sim_v1b(i, full, v1b_marks, W, *ca, rng)
        cc.append(per[-1]['crps']); cb.append(v0.crps(cum_b, y))
    d = np.array(cb) - np.array(cc)
    dm_p = 2 * (1 - tdist.cdf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)), len(d) - 1))
    return battery(per), dict(mean_d=d.mean(), dm_p=dm_p), np.mean(svr)


def main():
    panels = {mid: prep(mid) for mid in DENSE}
    mm = fit_pooled_mu(panels)
    coef = dict(zip(FEATS, mm[0].coef_))
    L = ['# v1d3 — GENERAL pooled conditional-mean mu (one model, market-context features)', '',
         '## Methodology', '',
         'ONE pooled Ridge mu fit across all dense markets on eps=net/psi, feats DYN+CTX; applied per-market in '
         'closed loop (DYN recomputed per-path/hr, ln_rt+CTX frozen). Residual mixture/scale/p_active per-market. '
         'Single architecture, no per-market feature sets, linear (GBT did not beat Ridge). DM vs v1b.', '',
         '## Pooled mu coefficients (standardized): ' + ', '.join(f'{k}={v:+.2f}' for k, v in
                                                                  sorted(coef.items(), key=lambda kv: -abs(kv[1]))[:6]), '',
         '| market | CRPS (v1b / v1d-Lmin) | cov50/80/90 | CI½ | bias% | Wink90 | PIT-KS | DM Δ(v1b−v1d3) | DM p | simVR (real) |',
         '|---|---|---|---|---|---|---|---|---|---|']
    det = {}
    for mid, nm in DENSE.items():
        full, n_tr, W, net, psi = prep(mid)
        tr = v0.load_full(mid)[0]
        ca = v1b.fit_active(full, n_tr, 0.3 if nm != 'WBTC/USDC' else 1.0)
        v1b_marks = v1a.fit_v1a(tr, W)
        p0 = mix_resid(full, n_tr, mm)
        rng = np.random.default_rng(SEED)
        b24, dm, svr = run_24h(full, n_tr, net, p0, mm, W, ca, v1b_marks, rng)
        det[nm] = (b24, dm, svr)
        b = b24
        L.append(f"| {nm} | {b['crps']:.4f} ({V1B_REF[nm]:.4f}/{V1D_LMIN[nm]:.4f}) | "
                 f"{b['cov50']:.2f}/{b['cov80']:.2f}/{b['cov90']:.2f} | {b['ci_half']:.4f} | {b['bias_pct']:+.2f} | "
                 f"{b['winkler90']:.4f} | {b['pit_ks']:.3f} | {dm['mean_d']:+.5f} | {dm['dm_p']:.3f} | {svr:.2f} ({REAL_VR[nm]}) |")
        print(f"{nm}: CRPS={b['crps']:.4f} (v1b {V1B_REF[nm]:.4f} / Lmin {V1D_LMIN[nm]:.4f}) cov90={b['cov90']:.2f} "
              f"PITks={b['pit_ks']:.3f} DMp={dm['dm_p']:.3f} simVR={svr:.2f}", flush=True)
    L += ['', '## Per-origin distribution (variance floor)', '| market | CRPS p05/med/p95 |', '|---|---|']
    for nm in [DENSE[m] for m in DENSE]:
        b = det[nm][0]
        L.append(f"| {nm} | {b['crps_p05']:.4f}/{b['crps_med']:.4f}/{b['crps_p95']:.4f} |")
    (RESULTS / 'v1d3_report.md').write_text('\n'.join(L))
    print('\nWrote', RESULTS / 'v1d3_report.md')


if __name__ == '__main__':
    main()
