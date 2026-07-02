"""v1d — magnitude MEAN-REVERSION via an additive conditional-mean (location), on the v1b baseline.
Architecture: net_active = psi_t * (mu_eps(z) + eps0).  Two-stage fit:
  (1) MEAN: mu_eps(z) = Ridge regression of eps=net/psi on z (active hrs). Mean-reversion = NEG recent-eps coef.
  (2) INNOVATION: residual eps0 = eps - mu_eps; fit the EXISTING 4-dist mixture (p_up' const + up/down x
      body/tail, asymmetric) on eps0. Shapes describe the residual; asymmetry preserved.
Sim: recompute mu_eps(z) per-path/hr from simulated net (closed-loop), draw eps0 from the mixture, add on top.
mu does NOT pick the side (orthogonal); side stays symmetric residual gate.

Variants: L-min (mu on [eps_lag1] only) ; L-full (mu on [eps_lag1, nm6_norm, spread, incentive, U, xmkt_apy_dev])
          S-reg (CONTROL: state-regressed scale psi(z) instead of trailing, mu=0 — should NOT reproduce MR).
p_active(z) = v1b (kept, closed-loop). DM vs v1b. Validation gate: does SIM var_ratio_24 drop ~0.96->~0.79?
Run: python v1d.py -> results/v1d_report.md
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kstest
from scipy.stats import t as tdist
from sklearn.linear_model import Ridge
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import v0, v1a, v1b, v1c
EPS, DENSE, H = v0.EPS, v0.DENSE, v0.H
RESULTS = Path(os.path.dirname(os.path.abspath(__file__))) / 'results'
K, STEP, SEED = 300, 24, 12345
WBEST = {'cbBTC/USDC': 168, 'WBTC/USDT': 336, 'WBTC/USDC': 168}
LMIN = ['eps_lag1']
LFULL = ['eps_lag1', 'nm6_norm', 'spread', 'incentive_apr', 'U', 'xmkt_supply_apy_dev']
V1B_REF = {'cbBTC/USDC': 0.0210, 'WBTC/USDT': 0.0386, 'WBTC/USDC': 0.0276}
REAL_VR = {'cbBTC/USDC': 0.66, 'WBTC/USDT': 1.37, 'WBTC/USDC': 0.83}


def prep(mid):
    full = v1c.add_feats(v0.load_full(mid)[2]); tr = v0.load_full(mid)[0]; n_tr = len(tr); W = WBEST[DENSE[mid]]
    net = full['net_mark'].to_numpy(); psi = v1a.psi_trailing(net, W)
    full['psi'] = psi
    full['eps'] = net / psi
    full['eps_lag1'] = full['eps'].shift(1).fillna(0).to_numpy()
    full['nm6_norm'] = full['net_mom_6h'].to_numpy() / psi
    return full, n_tr, W, net, psi


def fit_mu(full, n_tr, feats):
    net = full['net_mark'].to_numpy(); act = np.abs(net) > EPS
    m = act.copy(); m[n_tr:] = False
    X = full[feats].to_numpy()[m]; y = full['eps'].to_numpy()[m]
    fill = np.nanmedian(X, 0); X = np.where(np.isnan(X), fill, X)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    r = Ridge(alpha=1.0).fit((X - mu) / sd, y)
    return r, mu, sd, fill


def mu_of(X, r, mu, sd, fill):
    X = np.where(np.isnan(X), fill, X)
    return r.predict((X - mu) / sd)


def _mix_from_e0(e0):
    up = e0 > 0
    up_mag, dn_mag = e0[up], -e0[~up]
    QSTAR = v0.QSTAR
    u_up = np.quantile(up_mag, QSTAR) if len(up_mag) >= 30 else np.inf
    u_dn = np.quantile(dn_mag, QSTAR) if len(dn_mag) >= 30 else np.inf
    p = dict(p_up=float(up.mean()), u_up=float(u_up), u_dn=float(u_dn))
    p['p_tail_up'] = float((up_mag > u_up).mean()) if np.isfinite(u_up) else 0.0
    p['p_tail_dn'] = float((dn_mag > u_dn).mean()) if np.isfinite(u_dn) else 0.0
    from scipy.stats import genpareto
    for d, mag, u in [('up', up_mag, u_up), ('dn', dn_mag, u_dn)]:
        exc = mag[mag > u] - u if np.isfinite(u) else np.array([])
        if len(exc) >= 15:
            xi, _, b = genpareto.fit(exc, floc=0.0)
        else:
            xi, b = 0.3, (np.mean(exc) if len(exc) else 0.5)
        p[f'xi_{d}'] = float(xi); p[f'b_{d}'] = float(max(b, 1e-6))
    p['body_up'] = e0[up & (e0 <= u_up)] if np.isfinite(u_up) else e0[up]
    p['body_dn'] = e0[~up & (-e0 <= u_dn)] if np.isfinite(u_dn) else e0[~up]
    return p


def sim(i, full, net, p0, feats, mm, W, ca, rng, collect=False):
    B = float(np.exp(full['logB'].to_numpy()[i]))
    fr_a = {c: float(full[c].to_numpy()[i]) for c in ['proto_logTVL', 'log_age', 'incentive_apr', 'btc_vol_24h_log']}
    fr_mu = {c: float(full[c].to_numpy()[i]) for c in ['incentive_apr', 'xmkt_supply_apy_dev']}
    borrow_apr0 = float(full['borrow_apr'].to_numpy()[i])
    aave0 = float(full['supply_apy'].to_numpy()[i] - full['spread'].to_numpy()[i])
    buf = np.tile(net[max(0, i + 1 - W):i + 1].astype(float), (K, 1))
    logS = np.full(K, full['logS'].to_numpy()[i]); cum = np.zeros(K)
    capB = B > 0; hist = []
    for _ in range(H):
        psi = v1a.buf_scale(buf)
        S = np.exp(logS); U = B / np.maximum(S, 1e-12)
        spread = borrow_apr0 * U - aave0
        eps_lag1 = buf[:, -1] / psi
        nm6_norm = buf[:, -6:].sum(axis=1) / psi
        act24 = (np.abs(buf[:, -24:]) > EPS).mean(axis=1)
        # p_active (v1b)
        fa = {'proto_logTVL': np.full(K, fr_a['proto_logTVL']), 'log_age': np.full(K, fr_a['log_age']),
              'spread': spread, 'incentive_apr': np.full(K, fr_a['incentive_apr']),
              'btc_vol_24h_log': np.full(K, fr_a['btc_vol_24h_log']), 'U': U, 'act_24h': act24}
        pa = v1b.p_active_of(np.column_stack([fa[c] for c in v1b.FEATS]), *ca)
        # mu_eps(z)
        fm = {'eps_lag1': eps_lag1, 'nm6_norm': nm6_norm, 'spread': spread,
              'incentive_apr': np.full(K, fr_mu['incentive_apr']), 'U': U,
              'xmkt_supply_apy_dev': np.full(K, fr_mu['xmkt_supply_apy_dev'])}
        mu_e = mu_of(np.column_stack([fm[c] for c in feats]), *mm)
        act = rng.random(K) < pa
        up = rng.random(K) < p0['p_up']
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
    if collect:
        return cum, np.array(hist).T
    return cum


def acf1(x):
    x = x - x.mean(); d = np.sum(x * x)
    return float(np.sum(x[1:] * x[:-1]) / d) if d > 0 else 0.0


def battery(per):
    df = pd.DataFrame(per); pit = df['pit'].to_numpy()
    return dict(crps=df['crps'].mean(), cov50=df['c50'].mean(), cov80=df['c80'].mean(), cov90=df['c90'].mean(),
                ci_half=df['ci'].mean(), bias_pct=df['bias'].mean(), winkler90=df['wink'].mean(),
                pit_ks=float(kstest(pit, 'uniform').pvalue))


def run_24h(full, n_tr, net, p0, feats, mm, W, ca, v1b_marks, rng):
    logS = full['logS'].to_numpy(); logB = full['logB'].to_numpy()
    origins = list(range(n_tr, len(full) - H, STEP))
    per, cc, cb = [], [], []
    svr, sacf = [], []
    for k, i in enumerate(origins):
        y = float(net[i + 1:i + 1 + H].sum())
        collect = (k % 5 == 0)
        out = sim(i, full, net, p0, feats, mm, W, ca, rng, collect=collect)
        cum = out[0] if collect else out
        if collect:
            paths = out[1]
            sacf.append(np.mean([acf1(paths[j]) for j in range(min(60, K))]))
            svr.append(np.var(cum) / (H * np.var(paths) + 1e-30))
        lo90, hi90 = np.quantile(cum, [.05, .95])
        per.append(dict(crps=v0.crps(cum, y), c50=np.quantile(cum, .25) <= y <= np.quantile(cum, .75),
                        c80=np.quantile(cum, .10) <= y <= np.quantile(cum, .90), c90=lo90 <= y <= hi90,
                        ci=(hi90 - lo90) / 2, bias=(np.expm1(np.median(cum)) - np.expm1(y)) * 100,
                        wink=v0.winkler(cum, y), pit=(cum <= y).mean()))
        cum_b = v1b.sim_v1b(i, full, v1b_marks, W, *ca, rng)
        cc.append(per[-1]['crps']); cb.append(v0.crps(cum_b, y))
    d = np.array(cb) - np.array(cc)
    dm_t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)
    dm_p = 2 * (1 - tdist.cdf(abs(dm_t), len(d) - 1))
    return battery(per), dict(mean_d=d.mean(), dm_p=dm_p), (np.mean(sacf), np.mean(svr))


def one_step(full, n_tr, net, p0, feats, mm, W, ca, rng):
    B = np.exp(full['logB'].to_numpy()); S = np.exp(full['logS'].to_numpy()); psi = full['psi'].to_numpy()
    pa = v1b.p_active_of(full[v1b.FEATS].to_numpy(), *ca)
    mu_e = mu_of(full[feats].to_numpy(), *mm)
    cr, c50, c90, pit = [], [], [], []
    for t in range(n_tr, len(net)):
        act = rng.random(K) < pa[t]; up = rng.random(K) < p0['p_up']
        tu = rng.random(K) < p0['p_tail_up']; td = rng.random(K) < p0['p_tail_dn']
        e0 = v1a.draw_eps(p0, act, up, tu, td, rng)
        m = np.where(act, psi[t] * (mu_e[t] + e0), 0.0)
        if B[t] > 0:
            with np.errstate(divide='ignore', invalid='ignore'):
                m = np.maximum(m, min(np.log(B[t] / S[t]), 0.0))
        y = net[t]; cr.append(v0.crps(m, y))
        lo, hi = np.quantile(m, [.25, .75]); c50.append(lo <= y <= hi)
        lo, hi = np.quantile(m, [.05, .95]); c90.append(lo <= y <= hi)
        pit.append((m <= y).mean())
    return np.mean(cr), np.mean(c50), np.mean(c90), float(kstest(np.array(pit), 'uniform').pvalue)


def main():
    L = ['# v1d — additive conditional-mean (mean-reversion) on the v1b baseline', '',
         '## Methodology', '',
         'net_active = psi*(mu_eps(z)+eps0). Two-stage: (1) Ridge mu_eps(z) on eps=net/psi (active); '
         '(2) fit the 4-dist asymmetric mixture on residual eps0=eps-mu_eps. Sim: recompute mu_eps per-path/hr '
         '(closed loop), draw eps0, net=psi*(mu_eps+eps0). p_active(z)=v1b kept. mu does NOT pick the side. '
         'Variants L-min[eps_lag1], L-full[+state]. DM vs v1b. Validation: sim var_ratio_24 -> real?', '',
         '## 1. mu_eps fit — mean-reversion coefficient (expect NEG on eps_lag1)',
         '| market | variant | coef eps_lag1 | other notable coef | resid p_up\' |', '|---|---|---|---|---|']
    det = {}
    for mid, nm in DENSE.items():
        full, n_tr, W, net, psi = prep(mid)
        tr = v0.load_full(mid)[0]
        ca = v1b.fit_active(full, n_tr, 0.3 if nm != 'WBTC/USDC' else 1.0)
        v1b_marks = v1a.fit_v1a(tr, W)
        det[nm] = {}
        for vname, feats in [('L-min', LMIN), ('L-full', LFULL)]:
            mm = fit_mu(full, n_tr, feats)
            p0 = _mix_from_e0_train(full, n_tr, feats, mm)
            rng = np.random.default_rng(SEED)
            b24, dm, simdep = run_24h(full, n_tr, net, p0, feats, mm, W, ca, v1b_marks, rng)
            rng = np.random.default_rng(SEED + 1)
            os1 = one_step(full, n_tr, net, p0, feats, mm, W, ca, rng)
            coef = dict(zip(feats, mm[0].coef_))
            det[nm][vname] = dict(b24=b24, dm=dm, simdep=simdep, os1=os1, coef=coef, p_up=p0['p_up'])
            other = max([(abs(v), k, v) for k, v in coef.items() if k != 'eps_lag1'], default=(0, '-', 0))
            L.append(f"| {nm} | {vname} | {coef.get('eps_lag1', float('nan')):+.3f} | {other[1]}={other[2]:+.3f} | {p0['p_up']:.2f} |")
            print(f"{nm} {vname}: coef_lag1={coef.get('eps_lag1',0):+.3f} | 24hCRPS={b24['crps']:.4f}(v1b {V1B_REF[nm]:.4f}) "
                  f"cov90={b24['cov90']:.2f} PITks={b24['pit_ks']:.3f} DMp={dm['dm_p']:.3f} | simVR={simdep[1]:.2f} realVR={REAL_VR[nm]} 1stepPIT={os1[3]:.3f}", flush=True)
    L += ['', '## 2. Did sim REPRODUCE mean-reversion? sim var_ratio_24 (v1c was ~0.96) vs real',
          '| market | variant | sim ACF1 | sim var_ratio24 | real var_ratio24 |', '|---|---|---|---|---|']
    for nm in [DENSE[m] for m in DENSE]:
        for vname in ('L-min', 'L-full'):
            s = det[nm][vname]['simdep']
            L.append(f"| {nm} | {vname} | {s[0]:+.2f} | {s[1]:.2f} | {REAL_VR[nm]} |")
    L += ['', '## 3. 1-step point forecast (was PIT 0.000 in v1a/b/c)',
          '| market | variant | CRPS | cov50/90 | PIT-KS |', '|---|---|---|---|---|']
    for nm in [DENSE[m] for m in DENSE]:
        for vname in ('L-min', 'L-full'):
            c, c50, c90, pks = det[nm][vname]['os1']
            L.append(f"| {nm} | {vname} | {c:.4f} | {c50:.2f}/{c90:.2f} | {pks:.3f} |")
    L += ['', '## 4. 24h battery + DM vs v1b',
          '| market | variant | CRPS (v1b) | cov50/80/90 | CIhalf | bias% | PIT-KS | DM Δ(v1b−v1d) | DM p |',
          '|---|---|---|---|---|---|---|---|---|']
    for nm in [DENSE[m] for m in DENSE]:
        for vname in ('L-min', 'L-full'):
            b = det[nm][vname]['b24']; dm = det[nm][vname]['dm']
            L.append(f"| {nm} | {vname} | {b['crps']:.4f} ({V1B_REF[nm]:.4f}) | {b['cov50']:.2f}/{b['cov80']:.2f}/{b['cov90']:.2f} | "
                     f"{b['ci_half']:.4f} | {b['bias_pct']:+.2f} | {b['pit_ks']:.3f} | {dm['mean_d']:+.5f} | {dm['dm_p']:.3f} |")
    (RESULTS / 'v1d_report.md').write_text('\n'.join(L))
    print('\nWrote', RESULTS / 'v1d_report.md')


def _mix_from_e0_train(full, n_tr, feats, mm):
    net = full['net_mark'].to_numpy(); act = np.abs(net) > EPS
    m = act.copy(); m[n_tr:] = False
    e0 = full['eps'].to_numpy()[m] - mu_of(full[feats].to_numpy()[m], *mm)
    return _mix_from_e0(e0)


if __name__ == '__main__':
    main()
