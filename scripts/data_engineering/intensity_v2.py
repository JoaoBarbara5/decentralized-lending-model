"""Approach 2 — Step 3b: intensity attribution + free-run path generation.

Addresses:
  (B) verify the cbBTC corr=1.00 (is it real / what drives it).
  (C) ablation of the autoregressive memory feature:
        EXOG  = exogenous+state only (no memory)
        COUNT = EXOG + trailing-24h JUMP COUNT (original M2)
        MOVE  = EXOG + trailing-24h |xi| sum (log-movement memory; sees recent big moves)
  (D) window evaluation at BOTH 24h and 48h.
  (E) FREE-RUN (self-feeding) path generation: simulate the count path where the
        trailing-count feature is fed by the model's OWN generated jumps (Monte-Carlo),
        and check window-count coverage/calibration vs observed. (Partial free-run: exog/state
        features are observed forcing; only the AR memory self-feeds — full free-run needs the
        assembled plant. This isolates the feedback the user flagged.)

Poisson GLM, log-link. Supply per-market (dev shown), borrow pooled+FE. 70/30 time split.
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from load_marks import build_marks  # noqa: E402

RESULTS = Path(HERE) / 'results'
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA = PROJECT_DIR / 'data'
FEATURES_DIR = DATA / 'market_hourly_filtered'
Q = 0.97; TRAIN_FRAC = 0.70; U_TARGET, KD, SPY = 0.9, 4.0, 31_536_000.0; L2 = 1e-3
DEV = '0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64'
DENSE = {DEV: 'cbBTC/USDC',
         '0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99': 'WBTC/USDT',
         '0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49': 'WBTC/USDC'}

BASE = ['logB', 'logS', 'U', 'dist_kink', 'regime', 'avail_liq', 'ln_rt', 'borrow_apr', 'supply_apy',
        'btc_vol_24h', 'gas_avg', 'gas_stress', 'coll_ret_1h', 'coll_ret_4h', 'coll_ret_24h',
        'oracle_div', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
LOG_FEATS = {'btc_vol_24h', 'gas_avg', 'trail_cnt', 'trail_absmove'}
RAW_FEATS = {'regime', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos'}
VARIANTS = {'EXOG': BASE, 'COUNT': BASE + ['trail_cnt'], 'MOVE': BASE + ['trail_absmove']}


def curve(u):
    err = np.where(u > U_TARGET, (u - U_TARGET) / (1 - U_TARGET), (u - U_TARGET) / U_TARGET)
    return np.where(u > U_TARGET, (KD - 1) * err + 1, (1 - 1 / KD) * err + 1)


def build_features(mid):
    f = pd.read_parquet(FEATURES_DIR / f'{mid}.parquet').copy()
    f['hour'] = (f['hour_ts'] // 3600 * 3600).astype('int64'); f = f.sort_values('hour').reset_index(drop=True)
    B = f['borrow'].astype(float); S = f['supply'].astype(float)
    f['logB'] = np.log(np.maximum(B, 1)); f['logS'] = np.log(np.maximum(S, 1)); f['U'] = B / S
    f['ln_rt'] = np.log(f['rt'].astype(float) / 1e18)
    f['dist_kink'] = (f['U'] - U_TARGET).abs(); f['regime'] = (f['U'] > U_TARGET).astype(float)
    f['avail_liq'] = 1.0 - f['U']
    f['borrow_apr'] = np.exp(f['ln_rt']) * curve(f['U'].to_numpy()) * SPY; f['supply_apy'] = f['borrow_apr'] * f['U']
    lp = np.log(f['collateral_proxy_usd'].astype(float))
    f['coll_ret_1h'] = lp.diff(1); f['coll_ret_4h'] = lp.diff(4); f['coll_ret_24h'] = lp.diff(24)
    f['btc_vol_24h'] = np.sqrt(f['collateral_proxy_rv'].rolling(24, min_periods=24).sum())
    f['gas_avg'] = f['gas_gwei_avg'].astype(float); f['gas_stress'] = f['gas_gwei_p90'].astype(float) - f['gas_gwei_avg'].astype(float)
    f['oracle_div'] = lp - np.log(f['oracle_usd'].astype(float))
    hod = (f['hour'] % 86400) / 3600.0; dow = (f['hour'] // 86400) % 7
    f['hour_sin'] = np.sin(2*np.pi*hod/24); f['hour_cos'] = np.cos(2*np.pi*hod/24)
    f['dow_sin'] = np.sin(2*np.pi*dow/7); f['dow_cos'] = np.cos(2*np.pi*dow/7)
    return f


def channel_series(mid, ch, hours, train_n):
    fe, _ = build_marks(mid); d = fe[fe['channel'] == ch]
    x = np.abs(d['xi'].to_numpy()); hr = d['hour'].to_numpy()
    htr = set(hours[:train_n].tolist()); m = np.array([h in htr for h in hr])
    u = float(np.quantile(x[m], Q)) if m.sum() > 50 else float(np.quantile(x, Q))
    isj = (x > u).astype(int)
    cnt = pd.Series(isj, index=hr).groupby(level=0).sum().reindex(hours, fill_value=0).to_numpy()
    amv = pd.Series(x, index=hr).groupby(level=0).sum().reindex(hours, fill_value=0.0).to_numpy()
    return cnt, amv, u


def norm_params(df, cols, tr):
    P = {}
    for c in cols:
        x = df[c].to_numpy(float)
        if c in LOG_FEATS: x = np.log1p(np.maximum(x, 0))
        if c in RAW_FEATS: P[c] = ('raw', 0.0, 1.0)
        else: P[c] = ('z', float(np.nanmean(x[tr])), float(np.nanstd(x[tr]) + 1e-9))
    return P


def design(df, cols, P, extra=None):
    Z = []
    for c in cols:
        x = df[c].to_numpy(float)
        if c in LOG_FEATS: x = np.log1p(np.maximum(x, 0))
        t, mu, sd = P[c]; Z.append(x if t == 'raw' else (x - mu) / sd)
    Z = np.column_stack(Z) if Z else np.zeros((len(df), 0))
    cols_all = []
    if extra is not None: Z = np.column_stack([extra, Z])
    return np.column_stack([np.ones(len(df)), Z])


def fit_glm(X, n, tr):
    idx = np.where(tr)[0]
    def f(b):
        eta = np.clip(X[idx] @ b, -30, 30); lam = np.exp(eta)
        g = X[idx].T @ (lam - n[idx]); g[1:] += L2 * b[1:]
        return np.sum(lam - n[idx] * eta) + 0.5 * L2 * np.sum(b[1:] ** 2), g
    r = minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 500})
    return r.x, np.exp(np.clip(X @ r.x, -30, 30))


def win_eval(n, lam, te, WIN):
    idx = np.where(te)[0]; P, O = [], []
    for s in range(0, len(idx) - WIN + 1, WIN):
        w = idx[s:s+WIN]; P.append(lam[w].sum()); O.append(n[w].sum())
    P, O = np.array(P), np.array(O)
    if len(P) < 3: return {'nw': len(P)}
    return {'nw': len(P), 'corr': float(np.corrcoef(P, O)[0,1]) if P.std()>0 else float('nan'),
            'cal': float(O.mean()/(P.mean()+1e-9))}


def assemble(mid, ch):
    f = build_features(mid); hrs = f['hour'].to_numpy(); T = len(hrs); tn = int(T*TRAIN_FRAC)
    cnt, amv, u = channel_series(mid, ch, hrs, tn)
    f['cnt'] = cnt; f['amv'] = amv
    f['trail_cnt'] = pd.Series(cnt).rolling(24, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    f['trail_absmove'] = pd.Series(amv).rolling(24, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    ok = np.isfinite(f[BASE].to_numpy(float)).all(axis=1)
    f = f[ok].reset_index(drop=True); T = len(f); tn = int(T*TRAIN_FRAC)
    tr = np.arange(T) < tn; return f, tr, ~tr, u


def freerun_count(f, tr, te, P, beta_count, cols_count, K=300, seed=0, WIN=48):
    """MC free-run of the COUNT model self-feeding trailing jump count over the test span."""
    rng = np.random.default_rng(seed)
    # eta_base = everything except trail_cnt (the last design col)
    X = design(f, cols_count, P)                         # [1, ...BASE..., trail_cnt]
    eta_base = X[:, :-1] @ beta_count[:-1]               # observed-feature contribution
    b_tc = beta_count[-1]; t_tf, mu_tc, sd_tc = P['trail_cnt']
    idx = np.where(te)[0]
    cnt = f['cnt'].to_numpy()
    # init 24h ring buffer from observed counts just before test start
    start = idx[0]; buf = np.tile(cnt[max(0, start-24):start][-24:], (K, 1)).astype(float)
    if buf.shape[1] < 24: buf = np.pad(buf, ((0,0),(24-buf.shape[1],0)))
    sim_counts = np.zeros((K, len(idx)))
    for j, t in enumerate(idx):
        tc = buf.sum(axis=1)
        ztc = (np.log1p(np.maximum(tc, 0)) - mu_tc) / sd_tc
        lam = np.exp(np.clip(eta_base[t] + b_tc * ztc, -30, 30))
        n = rng.poisson(lam)
        sim_counts[:, j] = n
        buf = np.column_stack([buf[:, 1:], n])
    # window coverage vs observed
    obs = cnt[idx]
    res = {}
    for W in ([WIN] if isinstance(WIN, int) else WIN):
        cov, cals = [], []
        Pm = []
        for s in range(0, len(idx) - W + 1, W):
            sw = sim_counts[:, s:s+W].sum(axis=1); ow = obs[s:s+W].sum()
            lo, hi = np.percentile(sw, [5, 95])
            cov.append(lo <= ow <= hi); Pm.append(sw.mean()); cals.append(ow)
        if Pm:
            res[W] = {'nw': len(Pm), 'coverage_90': float(np.mean(cov)),
                      'sim_mean': float(np.mean(Pm)), 'obs_mean': float(np.mean(cals)),
                      'cal': float(np.mean(cals)/(np.mean(Pm)+1e-9))}
    return res


def main():
    L = ['# Step 3b — intensity attribution + free-run path generation', '',
         '- variants: EXOG (no memory) / COUNT (+trailing jump count) / MOVE (+trailing |xi| sum)',
         '- window eval at 24h and 48h; free-run = MC self-feeding the trailing count (count path).', '']

    # ---- (B)+(C)+(D): teacher-forced ablation, dev supply + pooled borrow, 24h & 48h ----
    L += ['## Teacher-forced window metrics (corr | cal) by variant', '',
          '| panel | ch | WIN | EXOG corr | COUNT corr | MOVE corr | EXOG cal | COUNT cal | MOVE cal |',
          '|---|---|---|---|---|---|---|---|---|']
    dev_count_model = {}
    for ch in ['S+', 'S-']:
        f, tr, te, u = assemble(DEV, ch); cnt = f['cnt'].to_numpy()
        for W in [24, 48]:
            row = {}
            for v, cols in VARIANTS.items():
                P = norm_params(f, cols, tr); X = design(f, cols, P)
                b, lam = fit_glm(X, cnt, tr); row[v] = win_eval(cnt, lam, te, W)
                if v == 'COUNT' and W == 48: dev_count_model[ch] = (f, tr, te, P, b, cols)
            L.append(f"| cbBTC | {ch} | {W} | {row['EXOG'].get('corr',float('nan')):.2f} | "
                     f"{row['COUNT'].get('corr',float('nan')):.2f} | {row['MOVE'].get('corr',float('nan')):.2f} | "
                     f"{row['EXOG'].get('cal',float('nan')):.2f} | {row['COUNT'].get('cal',float('nan')):.2f} | "
                     f"{row['MOVE'].get('cal',float('nan')):.2f} |")

    # pooled borrow
    for ch in ['B+', 'B-']:
        frames = []
        for k, mid in enumerate(DENSE):
            f, tr, te, u = assemble(mid, ch); f['mkt'] = k; f['tr'] = tr; frames.append(f)
        df = pd.concat(frames, ignore_index=True); cnt = df['cnt'].to_numpy(); tr = df['tr'].to_numpy(); te = ~tr
        dum = np.column_stack([(df['mkt'] == k).astype(float) for k in [1, 2]])
        for W in [24, 48]:
            row = {}
            for v, cols in VARIANTS.items():
                P = norm_params(df, cols, tr); X = design(df, cols, P, extra=dum)
                b, lam = fit_glm(X, cnt, tr); row[v] = win_eval(cnt, lam, te, W)
            L.append(f"| POOLED | {ch} | {W} | {row['EXOG'].get('corr',float('nan')):.2f} | "
                     f"{row['COUNT'].get('corr',float('nan')):.2f} | {row['MOVE'].get('corr',float('nan')):.2f} | "
                     f"{row['EXOG'].get('cal',float('nan')):.2f} | {row['COUNT'].get('cal',float('nan')):.2f} | "
                     f"{row['MOVE'].get('cal',float('nan')):.2f} |")
    L.append('')

    # ---- (B) cbBTC verification ----
    L += ['## (B) cbBTC S+ corr verification (COUNT, 48h, teacher-forced)', '']
    f, tr, te, P, b, cols = dev_count_model['S+']; cnt = f['cnt'].to_numpy()
    X = design(f, cols, P); lam = np.exp(np.clip(X @ b, -30, 30))
    idx = np.where(te)[0]; Pm, O = [], []
    for s in range(0, len(idx)-48+1, 48):
        w = idx[s:s+48]; Pm.append(lam[w].sum()); O.append(cnt[w].sum())
    Pm, O = np.array(Pm), np.array(O)
    corr_all = float(np.corrcoef(Pm, O)[0,1])
    top = np.argmax(O); keep = np.arange(len(O)) != top
    corr_droptop = float(np.corrcoef(Pm[keep], O[keep])[0,1])
    # EXOG-only corr for comparison
    Pe = norm_params(f, BASE, tr); Xe = design(f, BASE, Pe); be, lame = fit_glm(Xe, cnt, tr)
    Po = [lame[idx[s:s+48]].sum() for s in range(0, len(idx)-48+1, 48)]
    corr_exog = float(np.corrcoef(np.array(Po), O)[0,1])
    L += [f"- n_windows={len(O)}, obs window counts: min={O.min()}, max={O.max()}, mean={O.mean():.1f}",
          f"- COUNT corr (all) = {corr_all:.3f}; **drop-top-window corr = {corr_droptop:.3f}**; EXOG-only corr = {corr_exog:.3f}",
          f"- → {'corr is driven by 1-2 high-count windows + the trailing-count feature' if corr_droptop < 0.8 or corr_exog < 0.5 else 'corr robust'}",
          '']

    # ---- (E) free-run path generation ----
    L += ['## (E) Free-run (self-feeding trailing count) — window coverage vs observed', '',
          '| panel | ch | WIN | n_win | 90% coverage | sim_mean | obs_mean | cal |',
          '|---|---|---|---|---|---|---|---|']
    for ch in ['S+', 'S-']:
        f, tr, te, P, b, cols = dev_count_model[ch]
        fr = freerun_count(f, tr, te, P, b, cols, WIN=[24, 48])
        for W in [24, 48]:
            r = fr.get(W, {})
            L.append(f"| cbBTC | {ch} | {W} | {r.get('nw','')} | {r.get('coverage_90',float('nan')):.0%} | "
                     f"{r.get('sim_mean',float('nan')):.2f} | {r.get('obs_mean',float('nan')):.2f} | {r.get('cal',float('nan')):.2f} |")
    # pooled borrow free-run (fit COUNT pooled, free-run per market then average — simplified: dev market borrow)
    for ch in ['B+', 'B-']:
        f, tr, te, u = assemble(DEV, ch); cnt = f['cnt'].to_numpy()
        cols = VARIANTS['COUNT']; P = norm_params(f, cols, tr); X = design(f, cols, P); b, _ = fit_glm(X, cnt, tr)
        fr = freerun_count(f, tr, te, P, b, cols, WIN=[24, 48])
        for W in [24, 48]:
            r = fr.get(W, {})
            L.append(f"| cbBTC(borrow) | {ch} | {W} | {r.get('nw','')} | {r.get('coverage_90',float('nan')):.0%} | "
                     f"{r.get('sim_mean',float('nan')):.2f} | {r.get('obs_mean',float('nan')):.2f} | {r.get('cal',float('nan')):.2f} |")
    L.append('')
    with open(RESULTS / 'intensity_v2_report.md', 'w') as fh:
        fh.write('\n'.join(L))
    print('\n'.join(L))
    print(f'\nWrote {RESULTS/"intensity_v2_report.md"}')


if __name__ == '__main__':
    main()
