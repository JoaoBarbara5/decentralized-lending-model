"""v1e — ACTIVITY CLUSTERING via a per-path latent activity factor (Cox/random-effect), on the v1d3 general
model. Diagnostic showed sim 24h count over-disp 1.8-2.3x vs real 3.7-8.5x => clustering under-modeled and we
over-narrow the net-sum. Minimal fix (not full Hawkes): draw m_path ~ LogNormal(-s^2/2, s) once per path at
origin (mean 1), held over 24h; p_active_eff = clip(p_active(z)*m_path). s injects count over-dispersion
(between-path activity heterogeneity = clustering for the 24h-sum). Grid s; DM vs v1d3. Run: python v1e.py
"""
import os, sys
from pathlib import Path
import numpy as np
from scipy.stats import kstest
from scipy.stats import t as tdist
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import v0, v1a, v1b, v1d, v1d3
EPS, DENSE, H, K, STEP, SEED = v0.EPS, v0.DENSE, v0.H, 300, 24, 12345
S_GRID = [0.0] if os.environ.get('SMOKE') else [0.0, 0.4, 0.8, 1.2]
V1D3_REF = {'cbBTC/USDC': 0.0211, 'WBTC/USDT': 0.0382, 'WBTC/USDC': 0.0245}
REAL_VR = {'cbBTC/USDC': 0.66, 'WBTC/USDT': 1.37, 'WBTC/USDC': 0.83}


# --- Adopted forecast-level drift re-anchor (SUPPLY_ENGINE.md §8.2): a pure LOCATION shift of the
# 24h-cum distribution onto the recently-realized drift (past-only). Width-invariant; fixes the val->test
# drift-regime non-stationarity. Single config across markets: WD=168h (1 week), lambda=1.0 (full re-center). ---
WD_ANCHOR, LAM_ANCHOR, CLIP_ANCHOR = 168, 1.0, 0.08

# --- Adopted CHURN overlay (SUPPLY_ENGINE.md §8.3): negative serial-correlation in the emitted flow,
# mark += rho * prev_mark, to compress the over-stated 24h-cumulative variance toward realized (VR~0.5).
# Per-market rho SELECTED ON VAL (fires only where the over-width is structural, i.e. present in-sample;
# 0 where the val set declines it => no regime-forcing). USDT is the structural beneficiary. ---
RHO_CHURN = {'cbBTC/USDC': 0.0, 'WBTC/USDT': -0.4, 'WBTC/USDC': 0.0}


def drift_reanchor(cum, net, i, wd=WD_ANCHOR, lam=LAM_ANCHOR, clip=CLIP_ANCHOR):
    c_drift = float(np.mean(net[max(0, i - wd):i])) * H        # recent realized 24h drift, observed past only
    return cum + np.clip(lam * (c_drift - np.median(cum)), -clip, clip)


def sim(i, full, net, p0, mm, W, ca, s, rng, collect=False, rho=0.0):
    B = float(np.exp(full['logB'].to_numpy()[i]))
    fr_a = {c: float(full[c].to_numpy()[i]) for c in ['proto_logTVL', 'log_age', 'incentive_apr', 'btc_vol_24h_log']}
    frm = {c: float(full[c].to_numpy()[i]) for c in v1d3.FROZEN_IN_SIM}
    borrow_apr0 = float(full['borrow_apr'].to_numpy()[i]); aave0 = float(full['supply_apy'].to_numpy()[i] - full['spread'].to_numpy()[i])
    buf = np.tile(net[max(0, i + 1 - W):i + 1].astype(float), (K, 1))
    logS = np.full(K, full['logS'].to_numpy()[i]); cum = np.zeros(K); capB = B > 0; hist = []
    m_path = rng.lognormal(-s * s / 2, s, K) if s > 0 else np.ones(K)   # latent activity factor, held over 24h
    prev = np.zeros(K)                                                  # last hour's mark (churn overlay state)
    for _ in range(H):
        psi = v1a.buf_scale(buf); Sv = np.exp(logS); U = B / np.maximum(Sv, 1e-12); U_hi = np.maximum(U - 0.9, 0.0)
        spread = borrow_apr0 * U - aave0
        eps_lag1 = buf[:, -1] / psi; nm6 = buf[:, -6:].sum(axis=1) / psi
        act24 = (np.abs(buf[:, -24:]) > EPS).mean(axis=1)
        fa = {'proto_logTVL': np.full(K, fr_a['proto_logTVL']), 'log_age': np.full(K, fr_a['log_age']),
              'spread': spread, 'incentive_apr': np.full(K, fr_a['incentive_apr']),
              'btc_vol_24h_log': np.full(K, fr_a['btc_vol_24h_log']), 'U': U, 'act_24h': act24}
        pa = v1b.p_active_of(np.column_stack([fa[c] for c in v1b.FEATS]), *ca)
        pa = np.clip(pa * m_path, 1e-4, 0.999)
        fm = {'eps_lag1': eps_lag1, 'nm6_norm': nm6, 'spread': spread, 'incentive_apr': np.full(K, frm['incentive_apr']),
              'U': U, 'U_hi': U_hi, 'ln_rt': np.full(K, frm['ln_rt']), 'log_age': np.full(K, frm['log_age']),
              'proto_logTVL': np.full(K, frm['proto_logTVL']), 'proto_act_168h': np.full(K, frm['proto_act_168h']),
              'btc_vol_24h_log': np.full(K, frm['btc_vol_24h_log']), 'dd_7d': np.full(K, frm['dd_7d'])}
        for c in v1d3.FEATS:                                # extra mu features (e.g. cross-market): frozen at origin
            if c not in fm:
                fm[c] = np.full(K, float(full[c].to_numpy()[i]))
        mu_e = v1d.mu_of(np.column_stack([fm[c] for c in v1d3.FEATS]), *mm)
        act = rng.random(K) < pa; up = rng.random(K) < p0['p_up']
        tu = rng.random(K) < p0['p_tail_up']; td = rng.random(K) < p0['p_tail_dn']
        e0 = v1a.draw_eps(p0, act, up, tu, td, rng)
        mark = np.where(act, psi * (mu_e + e0), 0.0) + rho * prev      # churn overlay (neg. serial-corr)
        if capB:
            with np.errstate(divide='ignore', invalid='ignore'):
                fl = np.log(B / np.exp(logS))
            mark = np.maximum(mark, np.minimum(np.nan_to_num(fl, nan=0.0, posinf=0.0), 0.0))
        logS += mark; cum += mark; prev = mark
        buf = np.concatenate([buf[:, 1:], mark[:, None]], axis=1)
        if collect:
            hist.append(act.astype(float))
    return (cum, np.array(hist).T) if collect else cum


def run(full, n_tr, net, p0, mm, W, ca, s, v1b_marks, rng):
    logB = full['logB'].to_numpy(); origins = list(range(n_tr, len(full) - H, STEP)); per, cc, cb, od = [], [], [], []
    for k, i in enumerate(origins):
        y = float(net[i + 1:i + 1 + H].sum()); collect = (k % 5 == 0)
        out = sim(i, full, net, p0, mm, W, ca, s, rng, collect=collect)
        cum = out[0] if collect else out
        if collect:
            cnt = out[1].sum(axis=1); pbar = out[1].mean()
            od.append(np.var(cnt) / (H * pbar * (1 - pbar) + 1e-9))
        lo90, hi90 = np.quantile(cum, [.05, .95])
        per.append(dict(crps=v0.crps(cum, y), c50=np.quantile(cum, .25) <= y <= np.quantile(cum, .75),
                        c80=np.quantile(cum, .10) <= y <= np.quantile(cum, .90), c90=lo90 <= y <= hi90,
                        ci=(hi90 - lo90) / 2, bias=(np.expm1(np.median(cum)) - np.expm1(y)) * 100, pit=(cum <= y).mean()))
        cum_b = sim(i, full, net, p0, mm, W, ca, 0.0, rng)  # v1d3 (s=0) same origin
        cc.append(per[-1]['crps']); cb.append(v0.crps(cum_b, y))
    import pandas as pd
    df = pd.DataFrame(per); d = np.array(cb) - np.array(cc)
    dm_p = 2 * (1 - tdist.cdf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)), len(d) - 1))
    return dict(crps=df.crps.mean(), cov50=df.c50.mean(), cov80=df.c80.mean(), cov90=df.c90.mean(),
                ci=df.ci.mean(), bias=df.bias.mean(), pit_ks=float(kstest(df.pit.to_numpy(), 'uniform').pvalue),
                od=np.mean(od), dm_d=d.mean(), dm_p=dm_p)


def main():
    panels = {mid: v1d3.prep(mid) for mid in DENSE}; mm = v1d3.fit_pooled_mu(panels)
    L = ['# v1e — activity clustering via per-path latent factor (Cox/random-effect) on v1d3', '',
         'p_active_eff = clip(p_active(z)*m_path), m_path~LogNormal(mean1) held over 24h; s injects count '
         'over-dispersion (sim was 1.8-2.3x vs real 3.7-8.5x). Grid s, best by validate calibration. DM vs v1d3(s=0).', '',
         '| market | best s | sim count overdisp (real) | CRPS (v1d3) | cov50/80/90 | CI½ | PIT-KS | DM Δ(v1d3−v1e) | DM p |',
         '|---|---|---|---|---|---|---|---|---|']
    for mid, nm in DENSE.items():
        full, n_tr, W, net, psi = v1d3.prep(mid)
        ca = v1b.fit_active(full, n_tr, 0.3 if nm != 'WBTC/USDC' else 1.0)
        v1b_marks = v1a.fit_v1a(v0.load_full(mid)[0], W); p0 = v1d3.mix_resid(full, n_tr, mm)
        best = None
        for s in S_GRID:
            rng = np.random.default_rng(SEED)
            r = run(full, n_tr, net, p0, mm, W, ca, s, v1b_marks, rng)
            r['s'] = s; sc = abs(r['cov90'] - .9) + abs(r['cov80'] - .8) + abs(r['cov50'] - .5)
            if best is None or sc < best[1]:
                best = (r, sc)
        r = best[0]
        L.append(f"| {nm} | {r['s']:.1f} | {r['od']:.1f} ({REAL_VR[nm]} vr) | {r['crps']:.4f} ({V1D3_REF[nm]:.4f}) | "
                 f"{r['cov50']:.2f}/{r['cov80']:.2f}/{r['cov90']:.2f} | {r['ci']:.4f} | {r['pit_ks']:.3f} | {r['dm_d']:+.5f} | {r['dm_p']:.3f} |")
        print(f"{nm}: best s={r['s']:.1f} count_od={r['od']:.1f} CRPS={r['crps']:.4f}(v1d3 {V1D3_REF[nm]:.4f}) "
              f"cov90={r['cov90']:.2f} PITks={r['pit_ks']:.3f} DMp={r['dm_p']:.3f}", flush=True)
    (Path(os.path.dirname(os.path.abspath(__file__))) / 'results' / 'v1e_report.md').write_text('\n'.join(L))
    print('\nWrote v1e_report.md')


if __name__ == '__main__':
    main()
