"""v1a — SCALE-NORMALIZATION (the dominant v0 defect). net = psi_t * eps:
  psi_t  = trailing robust scale = median(|net| over active hours in the past W_psi), past-only, per path.
  eps    = TRAIN-FIXED unit-shape: body eps-pool (per dir) + GPD on eps exceedances (per dir).
  abs tail threshold u_t = psi_t * u_eps adapts automatically (trailing threshold falls out for free).
Gates p_active/p_up/p_tail stay STATE-BLIND train constants (v1b/v1c add state) — v1a isolates SCALE.

Free-run: psi_t recomputed EACH hour from a per-path buffer (observed warm-start then SIMULATED net) —
no future leakage, never stale. Liquidity cap log(B/S) as before.

Evaluations (vs v0 baseline = best 'one', W_body=336, paired on same origins):
  1) eps-space stationarity (did normalization work?): KS train-eps vs validate-eps body; tail obs/exp in eps.
  2) 1-step point forecast: CRPS / cov50,90 / PIT-KS.
  3) 24h free-run battery: CRPS, cov50/80/90, CIhalf, bias%, Winkler90, PIT-KS + per-origin dists.
  4) Diebold-Mariano v1a vs v0 on per-origin 24h CRPS.
Grid: W_psi in {168,336,672}. Run: python v1a.py -> results/v1a_report.md
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import genpareto, ks_2samp, kstest
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import v0
EPS, QSTAR, DENSE, H = v0.EPS, v0.QSTAR, v0.DENSE, v0.H
RESULTS = Path(os.path.dirname(os.path.abspath(__file__))) / 'results'
K, STEP, SEED = 300, 24, 12345
W_PSI = [168] if os.environ.get('SMOKE') else [168, 336, 672]
PSI_FLOOR = 1e-3
V0CFG = dict(mode='one', w_body=336, ct_w=0, w_up=0)
V0_REF_CRPS = {'cbBTC/USDC': 0.0228, 'WBTC/USDT': 0.0380, 'WBTC/USDC': 0.0254}


def psi_trailing(net, W):
    """past-only trailing median of active |net| over W; pandas (used for fit / 1-step / stationarity)."""
    a = np.where(np.abs(net) > EPS, np.abs(net), np.nan)
    s = pd.Series(a).rolling(W, min_periods=10).median().shift(1)
    g = np.nanmedian(a) if np.isfinite(a).any() else PSI_FLOOR
    return np.maximum(s.fillna(g).to_numpy(), PSI_FLOOR)


def fit_v1a(tr, W):
    net = tr['net_mark'].to_numpy()
    psi = psi_trailing(net, W)
    eps = net / psi
    act = np.abs(net) > EPS
    e = eps[act]; up = e > 0
    up_mag, dn_mag = e[up], -e[~up]
    u_up = np.quantile(up_mag, QSTAR) if len(up_mag) >= 30 else np.inf
    u_dn = np.quantile(dn_mag, QSTAR) if len(dn_mag) >= 30 else np.inf
    p = dict(p_active=float(act.mean()), p_up=float(up.mean()), u_up=float(u_up), u_dn=float(u_dn),
             psi_global=float(np.nanmedian(np.abs(net[act]))))
    p['p_tail_up'] = float((up_mag > u_up).mean()) if np.isfinite(u_up) else 0.0
    p['p_tail_dn'] = float((dn_mag > u_dn).mean()) if np.isfinite(u_dn) else 0.0
    for d, mag, u in [('up', up_mag, u_up), ('dn', dn_mag, u_dn)]:
        exc = mag[mag > u] - u if np.isfinite(u) else np.array([])
        if len(exc) >= 15:
            xi, _, b = genpareto.fit(exc, floc=0.0)
        else:
            xi, b = 0.3, (np.mean(exc) if len(exc) else 0.5)
        p[f'xi_{d}'] = float(xi); p[f'b_{d}'] = float(max(b, 1e-6))
    p['body_up'] = e[up & (e <= u_up)] if np.isfinite(u_up) else e[up]
    p['body_dn'] = e[~up & (-e <= u_dn)] if np.isfinite(u_dn) else e[~up]
    return p


def draw_eps(p, act, up, tu, td, rng):
    e = np.zeros(len(act))
    m = act & up & ~tu
    if m.any(): e[m] = rng.choice(p['body_up'], size=int(m.sum()))
    m = act & up & tu
    if m.any(): e[m] = p['u_up'] + genpareto.ppf(rng.random(int(m.sum())), p['xi_up'], scale=p['b_up'])
    m = act & ~up & ~td
    if m.any(): e[m] = rng.choice(p['body_dn'], size=int(m.sum()))
    m = act & ~up & td
    if m.any(): e[m] = -(p['u_dn'] + genpareto.ppf(rng.random(int(m.sum())), p['xi_dn'], scale=p['b_dn']))
    return e


def buf_scale(buf):
    ab = np.abs(buf)
    ab[ab <= EPS] = np.nan
    with np.errstate(all='ignore'):
        psi = np.nanmedian(ab, axis=1)
    return np.where(np.isfinite(psi) & (psi > PSI_FLOOR), psi, PSI_FLOOR)


def sim_v1a(i, net, logS0, B, p, W, rng):
    buf = np.tile(net[max(0, i + 1 - W):i + 1].astype(float), (K, 1))  # observed warm-start, per path
    logS = np.full(K, logS0); cum = np.zeros(K)
    capB = B > 0
    for _ in range(H):
        psi = buf_scale(buf)
        act = rng.random(K) < p['p_active']; up = rng.random(K) < p['p_up']
        tu = rng.random(K) < p['p_tail_up']; td = rng.random(K) < p['p_tail_dn']
        mark = psi * draw_eps(p, act, up, tu, td, rng)
        if capB:
            with np.errstate(divide='ignore', invalid='ignore'):
                fl = np.log(B / np.exp(logS))
            mark = np.maximum(mark, np.minimum(np.nan_to_num(fl, nan=0.0, posinf=0.0), 0.0))
        logS += mark; cum += mark
        buf = np.concatenate([buf[:, 1:], mark[:, None]], axis=1)
    return cum


def one_step_v1a(va, full, n_tr, p, W, rng):
    net = full['net_mark'].to_numpy(); B = np.exp(full['logB'].to_numpy()); S = np.exp(full['logS'].to_numpy())
    psi = psi_trailing(net, W)
    crps_l, c50, c90, pit = [], [], [], []
    for t in range(n_tr, len(net)):
        act = rng.random(K) < p['p_active']; up = rng.random(K) < p['p_up']
        tu = rng.random(K) < p['p_tail_up']; td = rng.random(K) < p['p_tail_dn']
        m = psi[t] * draw_eps(p, act, up, tu, td, rng)
        if B[t] > 0:
            with np.errstate(divide='ignore', invalid='ignore'):
                m = np.maximum(m, min(np.log(B[t] / S[t]), 0.0))
        y = net[t]
        crps_l.append(v0.crps(m, y))
        lo, hi = np.quantile(m, [.25, .75]); c50.append(lo <= y <= hi)
        lo, hi = np.quantile(m, [.05, .95]); c90.append(lo <= y <= hi)
        pit.append((m <= y).mean())
    return np.mean(crps_l), np.mean(c50), np.mean(c90), float(kstest(np.array(pit), 'uniform').pvalue)


def battery(per):
    df = pd.DataFrame(per); pit = df['pit'].to_numpy()
    return dict(n=len(df), crps=df['crps'].mean(), cov50=df['c50'].mean(), cov80=df['c80'].mean(),
                cov90=df['c90'].mean(), ci_half=df['ci'].mean(), bias_pct=df['bias'].mean(),
                winkler90=df['wink'].mean(), pit_ks=float(kstest(pit, 'uniform').pvalue),
                crps_p05=df['crps'].quantile(.05), crps_med=df['crps'].median(), crps_p95=df['crps'].quantile(.95),
                cih_med=df['ci'].median(), cih_p95=df['ci'].quantile(.95))


def run_24h(mid, tr, va, full, p, W, rng, baseline_p):
    net = full['net_mark'].to_numpy(); logS = full['logS'].to_numpy(); logB = full['logB'].to_numpy()
    n_tr = len(tr); origins = list(range(n_tr, len(full) - H, STEP))
    v1, v0r = [], []
    crps_v1, crps_v0 = [], []
    for i in origins:
        y = float(net[i + 1:i + 1 + H].sum()); B = float(np.exp(logB[i]))
        cum = sim_v1a(i, net, logS[i], B, p, W, rng)
        lo90, hi90 = np.quantile(cum, [.05, .95])
        v1.append(dict(crps=v0.crps(cum, y),
                       c50=np.quantile(cum, .25) <= y <= np.quantile(cum, .75),
                       c80=np.quantile(cum, .10) <= y <= np.quantile(cum, .90),
                       c90=lo90 <= y <= hi90, ci=(hi90 - lo90) / 2,
                       bias=(np.expm1(np.median(cum)) - np.expm1(y)) * 100, wink=v0.winkler(cum, y),
                       pit=(cum <= y).mean()))
        cum0, _ = v0.simulate_origin(i, net, logS[i], B, baseline_p, V0CFG, rng)
        crps_v1.append(v1[-1]['crps']); crps_v0.append(v0.crps(cum0, y))
    # Diebold-Mariano (loss = CRPS): d = v0 - v1a ; positive => v1a better
    d = np.array(crps_v0) - np.array(crps_v1)
    dm_t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)
    from scipy.stats import t as tdist
    dm_p = 2 * (1 - tdist.cdf(abs(dm_t), len(d) - 1))
    return battery(v1), dict(mean_d=d.mean(), dm_t=dm_t, dm_p=dm_p, crps_v0=np.mean(crps_v0))


def eps_stationarity(tr, va, p, W):
    """did normalization stationarize the shape? KS train-eps vs validate-eps body; validate tail obs/exp."""
    out = {}
    for nm, df in [('tr', tr), ('va', va)]:
        net = df['net_mark'].to_numpy(); e = net / psi_trailing(net, W)
        a = e[np.abs(net) > EPS]; up = a > 0
        out[nm] = dict(up=a[up], dn=-a[~up])
    ks_up = ks_2samp(out['tr']['up'][out['tr']['up'] <= p['u_up']],
                     out['va']['up'][out['va']['up'] <= p['u_up']]).pvalue
    ks_dn = ks_2samp(out['tr']['dn'][out['tr']['dn'] <= p['u_dn']],
                     out['va']['dn'][out['va']['dn'] <= p['u_dn']]).pvalue
    tor_up = (out['va']['up'] > p['u_up']).mean() / (1 - QSTAR)
    tor_dn = (out['va']['dn'] > p['u_dn']).mean() / (1 - QSTAR)
    return ks_up, ks_dn, tor_up, tor_dn


def main():
    L = ['# v1a — scale-normalization (net = psi_t * eps; train-fixed unit-shape, trailing per-path scale)', '',
         '## Methodology', '',
         'Isolates the dominant v0 defect (magnitude collapse / stale tail). psi_t = trailing median of active '
         '|net| over W_psi (past-only, recomputed per path each free-run hour from observed-then-simulated net). '
         'eps = net/psi modeled with a TRAIN-FIXED shape (body eps-pool + GPD on eps); abs tail threshold '
         'psi_t*u_eps adapts. Gates stay state-blind constants (v1b/c add state). Baseline = v0 best `one` '
         '(W_body 336). Paired rolling-origin (step %dh, K=%d). DM loss = per-origin 24h CRPS.' % (STEP, K), '',
         '## 1. eps-space stationarity — did normalization work? (vs v0: body KS was 0.000, tail obs/exp 0.07-0.36)',
         '| market | W_psi | body KS p up/dn | validate tail obs/exp up/dn |', '|---|---|---|---|']
    detail = {}
    for mid, nm in DENSE.items():
        tr, va, full = v0.load_full(mid)
        bp = v0.fit(tr)
        best = None
        for W in W_PSI:
            p = fit_v1a(tr, W)
            rng = np.random.default_rng(SEED)
            b24, dm = run_24h(mid, tr, va, full, p, W, rng, bp)
            rng = np.random.default_rng(SEED + 1)
            os1 = one_step_v1a(va, full, len(tr), p, W, rng)
            ks_up, ks_dn, tor_up, tor_dn = eps_stationarity(tr, va, p, W)
            cand = dict(W=W, p=p, b24=b24, dm=dm, os1=os1, ks_up=ks_up, ks_dn=ks_dn, tor_up=tor_up, tor_dn=tor_dn,
                        score=abs(b24['cov90'] - .9) + abs(b24['cov80'] - .8) + abs(b24['cov50'] - .5))
            if best is None or (cand['score'], cand['b24']['crps']) < (best['score'], best['b24']['crps']):
                best = cand
        detail[mid] = best
        L.append(f"| {nm} | {best['W']} | {best['ks_up']:.3f}/{best['ks_dn']:.3f} | {best['tor_up']:.2f}/{best['tor_dn']:.2f} |")
        print(f"{nm}: Wpsi={best['W']} 24hCRPS={best['b24']['crps']:.4f}(v0 {V0_REF_CRPS[nm]:.4f}) cov90={best['b24']['cov90']:.2f} "
              f"PITks={best['b24']['pit_ks']:.3f} DMp={best['dm']['dm_p']:.3f} epsKS={best['ks_up']:.2f}/{best['ks_dn']:.2f}", flush=True)
    L += ['', '## 2. 1-step point forecast (v1a)', '| market | CRPS | cov50/90 | PIT-KS |', '|---|---|---|---|']
    for mid, nm in DENSE.items():
        c, c50, c90, pks = detail[mid]['os1']
        L.append(f"| {nm} | {c:.4f} | {c50:.2f}/{c90:.2f} | {pks:.3f} |")
    L += ['', '## 3. 24h free-run battery + Diebold-Mariano vs v0', '',
          '| market | W_psi | CRPS (v0) | cov50/80/90 | CIhalf | bias% | Wink90 | PIT-KS | DM Δ(v0−v1a) | DM p |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for mid, nm in DENSE.items():
        b = detail[mid]['b24']; dm = detail[mid]['dm']
        L.append(f"| {nm} | {detail[mid]['W']} | {b['crps']:.4f} ({V0_REF_CRPS[nm]:.4f}) | "
                 f"{b['cov50']:.2f}/{b['cov80']:.2f}/{b['cov90']:.2f} | {b['ci_half']:.4f} | {b['bias_pct']:+.2f} | "
                 f"{b['winkler90']:.4f} | {b['pit_ks']:.3f} | {dm['mean_d']:+.4f} | {dm['dm_p']:.3f} |")
    L += ['', '## 4. Per-origin distribution (variance floor)', '| market | CRPS p05/med/p95 | CIhalf med/p95 |', '|---|---|---|']
    for mid, nm in DENSE.items():
        b = detail[mid]['b24']
        L.append(f"| {nm} | {b['crps_p05']:.4f}/{b['crps_med']:.4f}/{b['crps_p95']:.4f} | {b['cih_med']:.4f}/{b['cih_p95']:.4f} |")
    L += ['', '## Reading',
          '- §1: body KS p>0.05 + tail obs/exp~1 (vs v0 KS 0.000 / obs-exp 0.07-0.36) => normalization '
          'STATIONARIZED the shape => scale was the defect.',
          '- §3: DM p<0.05 with Δ>0 => v1a significantly beats v0 on 24h CRPS; check coverage/PIT improved too.',
          '- Gates still state-blind => residual mis-fit (activity ramp, direction drift) is the v1b/v1c target.']
    (RESULTS / 'v1a_report.md').write_text('\n'.join(L))
    print('\nWrote', RESULTS / 'v1a_report.md')


if __name__ == '__main__':
    main()
