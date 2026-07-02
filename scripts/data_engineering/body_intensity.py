"""Approach 2 — Step 2d: BODY intensity (count of body events |xi|<u per hour, per channel).

Separate, state-conditioned count process for the BODY (partitioned from the validated tail
process). Mirrors the tail intensity methodology (Poisson GLM, BASE + clustering feature,
pooled-FE borrow, 70/30) but on BODY-only counts, which are OVER-DISPERSED (var/mean 1.8 / 8.9).

Tests, per borrow channel (pooled over 3 dense markets):
  (1) Poisson GLM fit (+ clustering feature trail_cnt). Report Pearson dispersion (train/test):
      does the clustering feature absorb the over-dispersion, or is residual dispersion >>1?
  (2) Negative-Binomial dispersion r (MLE given the Poisson mean): var = lam + lam^2/r.
  (3) Free-run count coverage at 24h/48h: Poisson vs NB self-feeding the trailing count.
      Decision: which count law reaches ~90% window coverage (Poisson under-disperses if r small).
Dev market used for the free-run (representative), like intensity_v2.
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(HERE)
from intensity_v2 import (build_features, BASE, norm_params, design, fit_glm, win_eval,
                          DENSE, DEV, Q, TRAIN_FRAC)  # noqa: E402
from load_marks import build_marks  # noqa: E402

RESULTS = Path(HERE) / 'results'
COLS = BASE + ['trail_cnt']
K = 300


def body_counts(mid, ch, hours, tn):
    fe, _ = build_marks(mid); d = fe[fe['channel'] == ch]
    x = np.abs(d['xi'].to_numpy()); hr = d['hour'].to_numpy()
    htr = set(hours[:tn].tolist()); m = np.array([h in htr for h in hr])
    u = float(np.quantile(x[m], Q)) if m.sum() > 50 else float(np.quantile(x, Q))
    isb = ((x > 0) & (x < u)).astype(int)
    cnt = pd.Series(isb, index=hr).groupby(level=0).sum().reindex(hours, fill_value=0).to_numpy()
    return cnt, u


def assemble_body(mid, ch):
    f = build_features(mid); hrs = f['hour'].to_numpy(); T = len(hrs); tn = int(T * TRAIN_FRAC)
    cnt, u = body_counts(mid, ch, hrs, tn)
    f['cnt'] = cnt
    f['trail_cnt'] = pd.Series(cnt).rolling(24, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    ok = np.isfinite(f[BASE].to_numpy(float)).all(axis=1)
    f = f[ok].reset_index(drop=True); T = len(f); tn = int(T * TRAIN_FRAC)
    return f, np.arange(T) < tn, np.arange(T) >= tn, u


def pearson_disp(n, lam, mask):
    i = np.where(mask)[0]
    return float(np.sum((n[i] - lam[i]) ** 2 / (lam[i] + 1e-9)) / max(len(i) - len(COLS) - 1, 1))


def nb_r_mle(n, lam, mask):
    i = np.where(mask)[0]; ni = n[i].astype(float); li = np.maximum(lam[i], 1e-9)

    def nll(logr):
        r = np.exp(logr)
        return -np.sum(gammaln(ni + r) - gammaln(r) - gammaln(ni + 1)
                       + r * np.log(r / (r + li)) + ni * np.log(li / (r + li) + 1e-300))
    res = minimize_scalar(nll, bounds=(-2, 9), method='bounded')
    return float(np.exp(res.x))


WREC = 672  # 4wk rolling-origin rate re-anchoring (matches validated tail intensity)
WGRID = [('3d', 72), ('1wk', 168), ('2wk', 336), ('4wk', 672)]


def adaptive_c(f, P, b, wrec=WREC):
    """c_t = trailing-wrec observed/predicted count ratio (shifted), clipped. Rolling re-anchor."""
    X = design(f, COLS, P); lam_tf = np.exp(np.clip(X @ b, -30, 30)); cnt = f['cnt'].to_numpy()
    mp = min(48, wrec)
    so = pd.Series(cnt).rolling(wrec, min_periods=mp).sum().shift(1)
    sp = pd.Series(lam_tf).rolling(wrec, min_periods=mp).sum().shift(1)
    return (so / (sp + 1e-9)).fillna(1.0).clip(0.1, 10).to_numpy()


def freerun(f, tr, te, P, b, r, seed=0, WIN=(24, 48), c=None):
    """Self-feed trailing body count; counts ~ Poisson(lam) if r is None else NB(mean lam, size r).
    If c is given, multiply lam by the rolling-origin re-anchor factor c_t (rate drift correction)."""
    rng = np.random.default_rng(seed)
    X = design(f, COLS, P); eta_base = X[:, :-1] @ b[:-1]; b_tc = b[-1]
    _, mu_tc, sd_tc = P['trail_cnt']; idx = np.where(te)[0]; cnt = f['cnt'].to_numpy()
    start = idx[0]; buf = np.tile(cnt[max(0, start-24):start][-24:], (K, 1)).astype(float)
    if buf.shape[1] < 24:
        buf = np.pad(buf, ((0, 0), (24-buf.shape[1], 0)))
    sim = np.zeros((K, len(idx)))
    for j, t in enumerate(idx):
        z = (np.log1p(np.maximum(buf.sum(1), 0)) - mu_tc) / sd_tc
        ct = 1.0 if c is None else c[t]
        lam = np.exp(np.clip(eta_base[t] + b_tc * z + np.log(ct), -30, 30))
        n = rng.poisson(lam) if r is None else rng.negative_binomial(r, r/(r+lam))
        sim[:, j] = n; buf = np.column_stack([buf[:, 1:], n])
    obs = cnt[idx]; res = {}
    for W in WIN:
        cov = []
        for s in range(0, len(idx)-W+1, W):
            sw = sim[:, s:s+W].sum(1); ow = obs[s:s+W].sum()
            lo, hi = np.percentile(sw, [5, 95]); cov.append(lo <= ow <= hi)
        res[W] = float(np.mean(cov)) if cov else float('nan')
    return res


def main():
    L = ['# Step 2d — BODY intensity (over-dispersed count, body events |xi|<u)', '',
         '- pooled-FE borrow (3 dense markets); BASE + trailing-count clustering; 70/30.',
         '- Poisson vs Negative-Binomial; free-run coverage on dev market.', '',
         '## (1)+(2) dispersion & NB fit (pooled borrow)', '',
         '| ch | %active | mean cnt | train Pearson disp | test Pearson disp | NB r̂ | implied var/mean @mean |',
         '|---|---|---|---|---|---|---|']
    dev_models = {}
    for ch in ['B+', 'B-']:
        frames = []
        for k, mid in enumerate(DENSE):
            f, tr, te, u = assemble_body(mid, ch); f['mkt'] = k; f['tr'] = tr; frames.append(f)
        df = pd.concat(frames, ignore_index=True); cnt = df['cnt'].to_numpy()
        tr = df['tr'].to_numpy(); te = ~tr
        dum = np.column_stack([(df['mkt'] == k).astype(float) for k in [1, 2]])
        P = norm_params(df, COLS, tr); X = design(df, COLS, P, extra=dum)
        b, lam = fit_glm(X, cnt, tr)
        dtr = pearson_disp(cnt, lam, tr); dte = pearson_disp(cnt, lam, te)
        r = nb_r_mle(cnt, lam, tr); mc = cnt[tr].mean()
        vm = 1 + mc / r
        L.append(f"| {ch} | {(cnt>0).mean()*100:.1f}% | {mc:.3f} | {dtr:.2f} | {dte:.2f} | {r:.2f} | {vm:.2f} |")
        # dev model for free-run (refit on dev alone for clean self-feed)
        fd, trd, ted, ud = assemble_body(DEV, ch); cd = fd['cnt'].to_numpy()
        Pd = norm_params(fd, COLS, trd); Xd = design(fd, COLS, Pd); bd, lamd = fit_glm(Xd, cd, trd)
        rd = nb_r_mle(cd, lamd, trd)
        dev_models[ch] = (fd, trd, ted, Pd, bd, rd)
    L.append('')

    # (3) free-run coverage grid: {Poisson,NB} x {no-reanchor, 2wk, 4wk, 8wk} (dev)
    L += ['## (3) Free-run count coverage grid (dev): law x re-anchor window (24h/48h)', '',
          '| ch | law | none | 3d | 1wk | 2wk | 4wk |', '|---|---|---|---|---|---|---|']
    for ch in ['B+', 'B-']:
        fd, trd, ted, Pd, bd, rd = dev_models[ch]
        for law, r in [('Poisson', None), ('NB', rd)]:
            cells = []
            cn = freerun(fd, trd, ted, Pd, bd, r=r, seed=3)         # none
            cells.append(f"{cn[24]:.0%}/{cn[48]:.0%}")
            for _, wrec in WGRID:
                c = adaptive_c(fd, Pd, bd, wrec=wrec)
                cr = freerun(fd, trd, ted, Pd, bd, r=r, seed=3, c=c)
                cells.append(f"{cr[24]:.0%}/{cr[48]:.0%}")
            L.append(f"| {ch} | {law}{' (r='+format(rd,'.2f')+')' if r else ''} | "
                     + " | ".join(cells) + " |")
    L += ['', '## Reading',
          '- Pearson disp >>1 (esp. test) => Poisson under-disperses; clustering feature alone insufficient.',
          '- B- test disp ~hundreds = RATE drift (GLM predicts ~0 where events occur), not just spread.',
          '- re-anchor fixes the rate LEVEL (helps both laws); NB fixes the SPREAD (caps Poisson below NB).',
          '- pick the re-anchor window maximising coverage; expect NB to dominate Poisson at every window.',
          '- B- sparse/bursty: see if a different window rescues it, else escalate (heavier r / net-B).']
    with open(RESULTS / 'body_intensity.md', 'w') as fh:
        fh.write('\n'.join(L))
    print('\n'.join(L)); print(f'\nWrote {RESULTS/"body_intensity.md"}')


if __name__ == '__main__':
    main()
