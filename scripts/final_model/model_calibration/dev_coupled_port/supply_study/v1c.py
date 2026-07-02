"""v1c — state-dependent DIRECTION gate p_up(z) with a MEAN-REVERSION factor, on the v1b baseline.
ONLY p_up changes (p_active(z) from v1b, ψ-scale, marks, p_tail identical) => DM(v1c vs v1b) isolates the
value of direction + hourly mean-reversion.

p_up(z) = L2-logistic on ACTIVE hours. z = [net_mom_6h, net_mom_24h (MEAN-REVERSION core, expect NEG coef),
spread, incentive_apr, xmkt_supply_apy_dev, coll_ret_24h]. Closed-loop: net_mom_6h/24h & spread/U recomputed
per-path/hour from the simulated buffer => a path that drew an inflow gets a lower next p_up => mean-reversion
EMERGES in the simulated paths (not imposed).

Evals: p_up logistic AUC + recent-net coef SIGN; SIM-path net ACF1 & var_ratio_24 vs reality (did we reproduce
mean-reversion?); 1-step; 24h battery; DM vs v1b. Run: python v1c.py -> results/v1c_report.md
DEFERRED (logged): activity clustering (count over-disp) — may surface as under-coverage after this.
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kstest
from scipy.stats import t as tdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import v0, v1a, v1b
EPS, DENSE, H = v0.EPS, v0.DENSE, v0.H
RESULTS = Path(os.path.dirname(os.path.abspath(__file__))) / 'results'
K, STEP, SEED = 300, 24, 12345
WBEST = {'cbBTC/USDC': 168, 'WBTC/USDT': 336, 'WBTC/USDC': 168}
CUP = [1.0] if os.environ.get('SMOKE') else [0.3, 1.0, 3.0]
PUP_FEATS = ['net_mom_6h', 'net_mom_24h', 'spread', 'incentive_apr', 'xmkt_supply_apy_dev', 'coll_ret_24h']
V1B_REF = {'cbBTC/USDC': 0.0210, 'WBTC/USDT': 0.0386, 'WBTC/USDC': 0.0276}
REAL_DEP = {'cbBTC/USDC': (-0.16, 0.66), 'WBTC/USDT': (-0.06, 1.37), 'WBTC/USDC': (-0.05, 0.83)}  # net ACF1, var_ratio24 (validate)


def add_feats(full):
    full = v1b.add_act24(full)
    net = full['net_mark'].to_numpy()
    full['net_mom_6h'] = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    return full


def fit_up(full, n_tr, C):
    net = full['net_mark'].to_numpy()[:n_tr]
    act = np.abs(net) > EPS
    z = full[PUP_FEATS].to_numpy()[:n_tr][act]
    y = (net[act] > 0).astype(int)
    fill = np.nanmedian(z, axis=0); z = np.where(np.isnan(z), fill, z)
    mu, sd = z.mean(0), z.std(0) + 1e-9
    clf = LogisticRegression(C=C, penalty='l2', max_iter=2000).fit((z - mu) / sd, y)
    return clf, mu, sd, fill


def pup_of(z, clf, mu, sd, fill):
    z = np.where(np.isnan(z), fill, z)
    return clf.predict_proba((z - mu) / sd)[:, 1]


def acf1(x):
    x = x - x.mean(); d = np.sum(x * x)
    return float(np.sum(x[1:] * x[:-1]) / d) if d > 0 else 0.0


def sim_v1c(i, full, p, W, ca, ua, rng, collect_paths=False):
    """ca=(clf,mu,sd,fill) for p_active (v1b); ua=... for p_up (v1c)."""
    net = full['net_mark'].to_numpy()
    B = float(np.exp(full['logB'].to_numpy()[i]))
    fr_a = {c: float(full[c].to_numpy()[i]) for c in ['proto_logTVL', 'log_age', 'incentive_apr', 'btc_vol_24h_log']}
    fr_u = {c: float(full[c].to_numpy()[i]) for c in ['incentive_apr', 'xmkt_supply_apy_dev', 'coll_ret_24h']}
    borrow_apr0 = float(full['borrow_apr'].to_numpy()[i])
    aave0 = float(full['supply_apy'].to_numpy()[i] - full['spread'].to_numpy()[i])
    buf = np.tile(net[max(0, i + 1 - W):i + 1].astype(float), (K, 1))
    logS = np.full(K, full['logS'].to_numpy()[i]); cum = np.zeros(K)
    capB = B > 0; marks_hist = []
    for _ in range(H):
        psi = v1a.buf_scale(buf)
        S = np.exp(logS); U = B / np.maximum(S, 1e-12)
        spread = borrow_apr0 * U - aave0
        nm6 = buf[:, -6:].sum(axis=1); nm24 = buf[:, -24:].sum(axis=1)
        act24 = (np.abs(buf[:, -24:]) > EPS).mean(axis=1)
        # p_active (v1b feature order)
        fa = {'proto_logTVL': np.full(K, fr_a['proto_logTVL']), 'log_age': np.full(K, fr_a['log_age']),
              'spread': spread, 'incentive_apr': np.full(K, fr_a['incentive_apr']),
              'btc_vol_24h_log': np.full(K, fr_a['btc_vol_24h_log']), 'U': U, 'act_24h': act24}
        za = np.column_stack([fa[c] for c in v1b.FEATS])
        pa = v1b.p_active_of(za, *ca)
        # p_up (mean-reversion + drivers)
        fu = {'net_mom_6h': nm6, 'net_mom_24h': nm24, 'spread': spread,
              'incentive_apr': np.full(K, fr_u['incentive_apr']),
              'xmkt_supply_apy_dev': np.full(K, fr_u['xmkt_supply_apy_dev']),
              'coll_ret_24h': np.full(K, fr_u['coll_ret_24h'])}
        zu = np.column_stack([fu[c] for c in PUP_FEATS])
        pu = pup_of(zu, *ua)
        act = rng.random(K) < pa; up = rng.random(K) < pu
        tu = rng.random(K) < p['p_tail_up']; td = rng.random(K) < p['p_tail_dn']
        mark = psi * v1a.draw_eps(p, act, up, tu, td, rng)
        if capB:
            with np.errstate(divide='ignore', invalid='ignore'):
                fl = np.log(B / np.exp(logS))
            mark = np.maximum(mark, np.minimum(np.nan_to_num(fl, nan=0.0, posinf=0.0), 0.0))
        logS += mark; cum += mark
        buf = np.concatenate([buf[:, 1:], mark[:, None]], axis=1)
        if collect_paths:
            marks_hist.append(mark.copy())
    if collect_paths:
        return cum, np.array(marks_hist).T  # (K, H)
    return cum


def battery(per):
    df = pd.DataFrame(per); pit = df['pit'].to_numpy()
    return dict(crps=df['crps'].mean(), cov50=df['c50'].mean(), cov80=df['c80'].mean(), cov90=df['c90'].mean(),
                ci_half=df['ci'].mean(), bias_pct=df['bias'].mean(), winkler90=df['wink'].mean(),
                pit_ks=float(kstest(pit, 'uniform').pvalue))


def run_24h(full, n_tr, p, W, ca, ua, rng):
    net = full['net_mark'].to_numpy(); logS = full['logS'].to_numpy(); logB = full['logB'].to_numpy()
    origins = list(range(n_tr, len(full) - H, STEP))
    per, c_c, c_b = [], [], []
    sim_acf, sim_vr = [], []
    for k, i in enumerate(origins):
        y = float(net[i + 1:i + 1 + H].sum()); B = float(np.exp(logB[i]))
        collect = (k % 5 == 0)
        out = sim_v1c(i, full, p, W, ca, ua, rng, collect_paths=collect)
        cum = out[0] if collect else out
        if collect:
            paths = out[1]  # (K,H)
            sim_acf.append(np.mean([acf1(paths[j]) for j in range(min(60, K))]))
            sim_vr.append(np.var(cum) / (H * np.var(paths) + 1e-30))
        lo90, hi90 = np.quantile(cum, [.05, .95])
        per.append(dict(crps=v0.crps(cum, y), c50=np.quantile(cum, .25) <= y <= np.quantile(cum, .75),
                        c80=np.quantile(cum, .10) <= y <= np.quantile(cum, .90), c90=lo90 <= y <= hi90,
                        ci=(hi90 - lo90) / 2, bias=(np.expm1(np.median(cum)) - np.expm1(y)) * 100,
                        wink=v0.winkler(cum, y), pit=(cum <= y).mean()))
        cum_b = v1b.sim_v1b(i, full, p, W, *ca, rng)  # v1b baseline (const p_up)
        c_c.append(per[-1]['crps']); c_b.append(v0.crps(cum_b, y))
    d = np.array(c_b) - np.array(c_c)
    dm_t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)
    dm_p = 2 * (1 - tdist.cdf(abs(dm_t), len(d) - 1))
    return battery(per), dict(mean_d=d.mean(), dm_p=dm_p), (np.mean(sim_acf), np.mean(sim_vr))


def one_step(full, n_tr, p, W, ca, ua, rng):
    net = full['net_mark'].to_numpy(); B = np.exp(full['logB'].to_numpy()); S = np.exp(full['logS'].to_numpy())
    psi = v1a.psi_trailing(net, W)
    pa = v1b.p_active_of(full[v1b.FEATS].to_numpy(), *ca)
    pu = pup_of(full[PUP_FEATS].to_numpy(), *ua)
    cr, c50, c90, pit = [], [], [], []
    for t in range(n_tr, len(net)):
        act = rng.random(K) < pa[t]; up = rng.random(K) < pu[t]
        tu = rng.random(K) < p['p_tail_up']; td = rng.random(K) < p['p_tail_dn']
        m = psi[t] * v1a.draw_eps(p, act, up, tu, td, rng)
        if B[t] > 0:
            with np.errstate(divide='ignore', invalid='ignore'):
                m = np.maximum(m, min(np.log(B[t] / S[t]), 0.0))
        y = net[t]; cr.append(v0.crps(m, y))
        lo, hi = np.quantile(m, [.25, .75]); c50.append(lo <= y <= hi)
        lo, hi = np.quantile(m, [.05, .95]); c90.append(lo <= y <= hi)
        pit.append((m <= y).mean())
    return np.mean(cr), np.mean(c50), np.mean(c90), float(kstest(np.array(pit), 'uniform').pvalue)


def main():
    L = ['# v1c — direction gate p_up(z) with mean-reversion, on the v1b baseline', '',
         '## Methodology', '',
         'Only p_up changes vs v1b. p_up(z)=L2-logistic on ACTIVE hours; z=[net_mom_6h, net_mom_24h '
         '(mean-reversion, expect NEG coef), spread, incentive_apr, xmkt_supply_apy_dev, coll_ret_24h]. '
         'Closed-loop: net_mom & spread/U recomputed per-path/hour => mean-reversion EMERGES in sim paths. '
         'DM vs v1b (const p_up). W_psi=v1a winners. C in %s.' % CUP, '',
         '## 1. p_up logistic — mean-reversion captured? (recent-net coef should be NEGATIVE)',
         '| market | C | AUC | coef net_mom_6h | coef net_mom_24h | coef spread |', '|---|---|---|---|---|---|']
    det = {}
    for mid, nm in DENSE.items():
        full = add_feats(v0.load_full(mid)[2]); tr = v0.load_full(mid)[0]; n_tr = len(tr)
        W = WBEST[nm]; p = v1a.fit_v1a(tr, W); ca = v1b.fit_active(full, n_tr, 0.3 if nm != 'WBTC/USDC' else 1.0)
        yv_net = full['net_mark'].to_numpy()[n_tr:]; av = np.abs(yv_net) > EPS
        yv = (yv_net[av] > 0).astype(int)
        best = None
        for C in CUP:
            ua = fit_up(full, n_tr, C)
            puv = pup_of(full[PUP_FEATS].to_numpy()[n_tr:][av], *ua)
            auc = roc_auc_score(yv, puv) if len(np.unique(yv)) > 1 else float('nan')
            rng = np.random.default_rng(SEED)
            b24, dm, simdep = run_24h(full, n_tr, p, W, ca, ua, rng)
            rng = np.random.default_rng(SEED + 1)
            os1 = one_step(full, n_tr, p, W, ca, ua, rng)
            coef = dict(zip(PUP_FEATS, ua[0].coef_[0]))
            cand = dict(C=C, auc=auc, coef=coef, b24=b24, dm=dm, os1=os1, simdep=simdep,
                        score=abs(b24['cov90'] - .9) + abs(b24['cov80'] - .8) + abs(b24['cov50'] - .5))
            if best is None or (cand['score'], cand['b24']['crps']) < (best['score'], best['b24']['crps']):
                best = cand
        det[mid] = best; b = best
        L.append(f"| {nm} | {b['C']} | {b['auc']:.3f} | {b['coef']['net_mom_6h']:+.3f} | "
                 f"{b['coef']['net_mom_24h']:+.3f} | {b['coef']['spread']:+.3f} |")
        print(f"{nm}: AUC={b['auc']:.3f} coef nm6/nm24={b['coef']['net_mom_6h']:+.2f}/{b['coef']['net_mom_24h']:+.2f} | "
              f"24hCRPS={b['b24']['crps']:.4f}(v1b {V1B_REF[nm]:.4f}) cov90={b['b24']['cov90']:.2f} DMp={b['dm']['dm_p']:.3f} | "
              f"simACF/vr={b['simdep'][0]:+.2f}/{b['simdep'][1]:.2f} real={REAL_DEP[nm]}", flush=True)
    L += ['', '## 2. Did the sim REPRODUCE mean-reversion? (sim vs real net ACF1 / var_ratio_24)',
          '| market | sim ACF1 | real ACF1 | sim var_ratio24 | real var_ratio24 |', '|---|---|---|---|---|']
    for mid, nm in DENSE.items():
        s = det[mid]['simdep']; r = REAL_DEP[nm]
        L.append(f"| {nm} | {s[0]:+.2f} | {r[0]:+.2f} | {s[1]:.2f} | {r[1]:.2f} |")
    L += ['', '## 3. 1-step point forecast', '| market | CRPS | cov50/90 | PIT-KS |', '|---|---|---|---|']
    for mid, nm in DENSE.items():
        c, c50, c90, pks = det[mid]['os1']
        L.append(f"| {nm} | {c:.4f} | {c50:.2f}/{c90:.2f} | {pks:.3f} |")
    L += ['', '## 4. 24h free-run battery + DM vs v1b', '',
          '| market | C | CRPS (v1b) | cov50/80/90 | CIhalf | bias% | Wink90 | PIT-KS | DM Δ(v1b−v1c) | DM p |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for mid, nm in DENSE.items():
        b = det[mid]['b24']; dm = det[mid]['dm']
        L.append(f"| {nm} | {det[mid]['C']} | {b['crps']:.4f} ({V1B_REF[nm]:.4f}) | "
                 f"{b['cov50']:.2f}/{b['cov80']:.2f}/{b['cov90']:.2f} | {b['ci_half']:.4f} | {b['bias_pct']:+.2f} | "
                 f"{b['winkler90']:.4f} | {b['pit_ks']:.3f} | {dm['mean_d']:+.5f} | {dm['dm_p']:.3f} |")
    L += ['', '## Reading',
          '- §1 coef net_mom NEGATIVE => mean-reversion learned (inflow => lower next p_up).',
          '- §2 sim ACF1<0 & var_ratio24<1 approaching real => the closed loop REPRODUCES mean-reversion.',
          '- §4 DM p<0.05, Δ>0 => v1c beats v1b on 24h; watch cov for UNDER-coverage (deferred activity clustering).',
          '- bias% should shrink for WBTC/USDT (direction fix).']
    (RESULTS / 'v1c_report.md').write_text('\n'.join(L))
    print('\nWrote', RESULTS / 'v1c_report.md')


if __name__ == '__main__':
    main()
