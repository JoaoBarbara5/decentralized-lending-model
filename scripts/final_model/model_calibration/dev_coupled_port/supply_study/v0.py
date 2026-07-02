"""v0 — state-blind, trailing-anchored baseline for the net-supply hurdle (SUPPLY_DESIGN.md).
3 dense markets. Driven ONLY by data/supply_features panels (fit on train, eval rolling-origin on validate).

MODEL (no state covariates — this is the DM baseline):
  active ~ Bern(p_active);  if active: up ~ Bern(p_up);  tail ~ Bern(p_tail[dir]) (threshold-pinned)
  mark = body-bootstrap(dir)  OR  sign*(u_dir + GPD_dir exceedance)   ; down-mark capped at log(B/S)
  net_t = mark ; logS += mark ; cumulative 24h net DlogS is the forecast target (event-flow, no accrual).
Modes:  'one'  = pure train constants (cleanest baseline);
        'frozen' = p_active*c_t(origin) + trailing up-rate(origin), held over the 24h (non-stationarity adapt).
Body  = TRAILING-window empirical pool (window grid). Tail = per-market per-dir GPD (train-fit, frozen).

GRID (windows we are uncertain about): W_body{168,336,672,1344}h; c_t window{72,168,336}h; W_up{168,336,672}h.
Eval: CRPS, coverage@50/80/90, CI-half(90), PIT-KS, bias%, Winkler90 on 24h-cumulative + per-origin dists;
      Brier/reliability for p_active (net-hourly replacement for the point-process time-rescaling check).

Run:  python v0.py            (full grid + report -> results/v0_report.md)
      SMOKE=1 python v0.py     (1 market, tiny grid, few origins)
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import genpareto, kstest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = Path(HERE).parent / 'data' / 'supply_features'
RESULTS = Path(HERE) / 'results'; RESULTS.mkdir(parents=True, exist_ok=True)
DENSE = {'0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64': 'cbBTC/USDC',
         '0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99': 'WBTC/USDT',
         '0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49': 'WBTC/USDC'}
EPS = 1e-4
QSTAR = 0.975
H = 24                # forecast horizon (hours)
SMOKE = os.environ.get('SMOKE')
K = 200 if SMOKE else 300
STEP = 48 if SMOKE else 24
SEED = 12345

W_BODY = [336] if SMOKE else [168, 336, 672, 1344]
CT_W = [168] if SMOKE else [72, 168, 336]
W_UP = [336] if SMOKE else [168, 336, 672]


def configs():
    cfgs = [dict(mode='one', w_body=wb, ct_w=0, w_up=0) for wb in W_BODY]
    for wb in W_BODY:
        for cw in CT_W:
            for wu in W_UP:
                cfgs.append(dict(mode='frozen', w_body=wb, ct_w=cw, w_up=wu))
    return cfgs


def load_full(mid):
    tr = pd.read_csv(DATA / 'train' / f'{mid}.csv')
    va = pd.read_csv(DATA / 'validate' / f'{mid}.csv')
    full = pd.concat([tr, va], ignore_index=True)
    return tr, va, full


def fit(tr):
    """state-blind params from TRAIN only."""
    net = tr['net_mark'].to_numpy()
    act = np.abs(net) > EPS
    a = net[act]
    up = a > 0
    up_mag = a[up]; dn_mag = -a[~up]
    u_up = np.quantile(up_mag, QSTAR) if len(up_mag) >= 30 else np.inf
    u_dn = np.quantile(dn_mag, QSTAR) if len(dn_mag) >= 30 else np.inf
    p = dict(p_active=float(act.mean()), p_up=float(up.mean()), u_up=float(u_up), u_dn=float(u_dn))
    # threshold-pinned tail probs (per direction, among active in that direction)
    p['p_tail_up'] = float((up_mag > u_up).mean()) if np.isfinite(u_up) else 0.0
    p['p_tail_dn'] = float((dn_mag > u_dn).mean()) if np.isfinite(u_dn) else 0.0
    # per-direction GPD on train exceedances (frozen)
    for d, mag, u in [('up', up_mag, u_up), ('dn', dn_mag, u_dn)]:
        exc = mag[mag > u] - u if np.isfinite(u) else np.array([])
        if len(exc) >= 15:
            xi, _, b = genpareto.fit(exc, floc=0.0)
        else:
            xi, b = 0.3, (np.mean(exc) if len(exc) else 0.02)
        p[f'xi_{d}'] = float(xi); p[f'b_{d}'] = float(max(b, 1e-6))
    # train body pools (fallback when trailing window is thin)
    p['body_up'] = a[up & (a <= u_up)] if np.isfinite(u_up) else a[up]
    p['body_dn'] = a[~up & (-a <= u_dn)] if np.isfinite(u_dn) else a[~up]
    return p


def trailing_window(net, i, w):
    """observed net_mark over the w hours ending at (and including) index i."""
    return net[max(0, i + 1 - w):i + 1]


def simulate_origin(i, full_net, logS0, B, p, cfg, rng):
    """K-path 24h free-run; returns (cum_array[K], p_active_used)."""
    if cfg['mode'] == 'one':
        c_t = 1.0; p_up = p['p_up']
    else:
        w = cfg['ct_w']; win = trailing_window(full_net, i, w)
        realized = float((np.abs(win) > EPS).mean()) if len(win) else p['p_active']
        c_t = float(np.clip(realized / max(p['p_active'], 1e-6), 0.1, 10.0))
        wu = trailing_window(full_net, i, cfg['w_up']); am = np.abs(wu) > EPS
        p_up = float((wu[am] > 0).mean()) if am.sum() >= 10 else p['p_up']
    p_act = float(np.clip(p['p_active'] * c_t, 1e-4, 0.999))
    # trailing body pools (classified by train thresholds)
    bw = trailing_window(full_net, i, cfg['w_body'])
    bm = np.abs(bw) > EPS
    body_up = bw[bm & (bw > 0) & (bw <= p['u_up'])]
    body_dn = bw[bm & (bw < 0) & (-bw <= p['u_dn'])]
    if len(body_up) < 20:
        body_up = p['body_up']
    if len(body_dn) < 20:
        body_dn = p['body_dn']
    logS = np.full(K, logS0)
    cum = np.zeros(K)
    capB = (B > 0)
    for _ in range(H):
        act = rng.random(K) < p_act
        up = rng.random(K) < p_up
        tu = rng.random(K) < p['p_tail_up']
        td = rng.random(K) < p['p_tail_dn']
        mark = np.zeros(K)
        m = act & up & ~tu
        if m.any():
            mark[m] = rng.choice(body_up, size=int(m.sum()))
        m = act & up & tu
        if m.any():
            mark[m] = p['u_up'] + genpareto.ppf(rng.random(int(m.sum())), p['xi_up'], scale=p['b_up'])
        m = act & ~up & ~td
        if m.any():
            mark[m] = rng.choice(body_dn, size=int(m.sum()))
        m = act & ~up & td
        if m.any():
            mark[m] = -(p['u_dn'] + genpareto.ppf(rng.random(int(m.sum())), p['xi_dn'], scale=p['b_dn']))
        if capB:
            with np.errstate(divide='ignore', invalid='ignore'):
                floor = np.log(B / np.exp(logS))      # withdraw floor: cannot take S below borrowed B
            floor = np.minimum(np.nan_to_num(floor, nan=0.0, posinf=0.0), 0.0)  # restrict withdrawals only
            mark = np.maximum(mark, floor)
        logS = logS + mark
        cum = cum + mark
    return cum, p_act


# ---------------- metrics ----------------
def crps(samp, y):
    """empirical CRPS = E|X-y| - 0.5 E|X-X'|; second term via sorted Gini."""
    s = np.sort(samp); n = len(s)
    e1 = np.abs(s - y).mean()
    i = np.arange(1, n + 1)
    half_gini = np.sum((2 * i - n - 1) * s) / (n * n)   # = 0.5 * E|X-X'|
    return float(e1 - half_gini)


def winkler(samp, y, alpha=0.10):
    lo, hi = np.quantile(samp, alpha / 2), np.quantile(samp, 1 - alpha / 2)
    s = hi - lo
    if y < lo:
        s += 2 / alpha * (lo - y)
    elif y > hi:
        s += 2 / alpha * (y - hi)
    return float(s)


def evaluate(mid, tr, va, full, p, cfg, rng):
    net = full['net_mark'].to_numpy()
    logS = full['logS'].to_numpy(); logB = full['logB'].to_numpy()
    n_tr = len(tr); n = len(full)
    origins = list(range(n_tr, n - H, STEP))
    rows = []  # per-origin metrics
    pit = []
    brier_num = 0.0; brier_den = 0
    act_pred_sum = 0.0; act_obs_sum = 0.0
    for i in origins:
        y = float(net[i + 1:i + 1 + H].sum())
        B = float(np.exp(logB[i]))
        cum, p_act = simulate_origin(i, net, logS[i], B, p, cfg, rng)
        lo50, hi50 = np.quantile(cum, [.25, .75])
        lo80, hi80 = np.quantile(cum, [.10, .90])
        lo90, hi90 = np.quantile(cum, [.05, .95])
        med = float(np.median(cum))
        rows.append(dict(
            crps=crps(cum, y),
            c50=lo50 <= y <= hi50, c80=lo80 <= y <= hi80, c90=lo90 <= y <= hi90,
            ci_half=(hi90 - lo90) / 2,
            bias_pct=(np.expm1(med) - np.expm1(y)) * 100,
            wink=winkler(cum, y)))
        pit.append(float((cum <= y).mean()))
        # brier for p_active over this block's hours
        ah = (np.abs(net[i + 1:i + 1 + H]) > EPS).astype(float)
        brier_num += np.sum((p_act - ah) ** 2); brier_den += len(ah)
        act_pred_sum += p_act * len(ah); act_obs_sum += ah.sum()
    df = pd.DataFrame(rows)
    pit = np.array(pit)
    pit_ks = float(kstest(pit, 'uniform').pvalue)
    return dict(
        n_orig=len(origins),
        crps=df['crps'].mean(),
        cov50=df['c50'].mean(), cov80=df['c80'].mean(), cov90=df['c90'].mean(),
        ci_half=df['ci_half'].mean(),
        bias_pct=df['bias_pct'].mean(),
        winkler90=df['wink'].mean(),
        pit_ks=pit_ks,
        brier=brier_num / max(brier_den, 1),
        act_pred=act_pred_sum / max(brier_den, 1), act_obs=act_obs_sum / max(brier_den, 1),
        # per-origin distributions (the variance floor view)
        crps_p05=df['crps'].quantile(.05), crps_med=df['crps'].median(), crps_p95=df['crps'].quantile(.95),
        cihalf_med=df['ci_half'].median(), cihalf_p95=df['ci_half'].quantile(.95),
        absbias_med=df['bias_pct'].abs().median(), absbias_p95=df['bias_pct'].abs().quantile(.95),
    )


def calib_score(m):
    """rank configs: calibration first (|cov90-.9|+|cov80-.8|+|cov50-.5|), then CRPS."""
    return abs(m['cov90'] - .9) + abs(m['cov80'] - .8) + abs(m['cov50'] - .5)


def main():
    mkts = list(DENSE)[:1] if SMOKE else list(DENSE)
    L = ['# v0 — state-blind trailing-anchored baseline (3 dense markets)', '',
         '## Methodology', '',
         'Net-supply hurdle with NO state covariates (the DM reference). active~Bern(p_active); if active '
         'up~Bern(p_up); tail~Bern(p_tail[dir]) pinned at the q0.975 per-direction exceedance rate; '
         'mark = trailing-window empirical body OR sign*(u_dir + per-market GPD exceedance); down-marks capped '
         'at log(B/S) (cannot withdraw below borrowed). Forecast object = 24h-cumulative net DlogS (event-flow, '
         'no interest accrual). Fit on TRAIN, evaluate rolling-origin (step %dh, K=%d paths) on VALIDATE.' % (STEP, K), '',
         'Modes: **one** = pure train constants; **frozen** = p_active*c_t(origin) [c_t = trailing realized/'
         'expected activity, clipped 0.1-10] + trailing up-rate, held over the 24h. Body window, c_t window and '
         'up-rate window are gridded (the spans we are uncertain about); tail threshold fixed at q0.975 '
         '(EVT-stable region, net_evt.md). Ranking: calibration (|cov-nominal|) then CRPS.', '',
         '| market | mode | W_body | ct_w | W_up | n_orig | CRPS | cov50 | cov80 | cov90 | CIhalf | bias% | Wink90 | PIT-KS | Brier(pred/obs) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    best = {}
    for mid in mkts:
        tr, va, full = load_full(mid)
        p = fit(tr)
        rng = np.random.default_rng(SEED)
        res = []
        for cfg in configs():
            m = evaluate(mid, tr, va, full, p, cfg, rng)
            res.append((cfg, m))
        res.sort(key=lambda cm: (calib_score(cm[1]), cm[1]['crps']))
        bcfg, bm = res[0]
        best[mid] = (p, bcfg, bm, res)
        for cfg, m in res:
            star = ' **' if (cfg, m) == (bcfg, bm) else ''
            L.append(f"| {DENSE[mid]}{star} | {cfg['mode']} | {cfg['w_body']} | {cfg['ct_w']} | {cfg['w_up']} | "
                     f"{m['n_orig']} | {m['crps']:.4f} | {m['cov50']:.2f} | {m['cov80']:.2f} | {m['cov90']:.2f} | "
                     f"{m['ci_half']:.4f} | {m['bias_pct']:+.2f} | {m['winkler90']:.4f} | {m['pit_ks']:.3f} | "
                     f"{m['act_pred']:.2f}/{m['act_obs']:.2f} |")
        print(f"{DENSE[mid]}: best mode={bcfg['mode']} Wb={bcfg['w_body']} ctw={bcfg['ct_w']} Wup={bcfg['w_up']} "
              f"CRPS={bm['crps']:.4f} cov90={bm['cov90']:.2f} CIhalf={bm['ci_half']:.4f} PITks={bm['pit_ks']:.3f}", flush=True)
    # best-config detail + per-origin distributions
    L += ['', '## Best config per market — calibration, sharpness, per-origin distribution', '',
          '| market | mode/Wb/ctw/Wup | CRPS (p05/med/p95) | CIhalf (med/p95) | |bias%| (med/p95) | cov50/80/90 | PIT-KS | Brier |',
          '|---|---|---|---|---|---|---|---|']
    for mid in mkts:
        p, bcfg, bm, _ = best[mid]
        L.append(f"| {DENSE[mid]} | {bcfg['mode']}/{bcfg['w_body']}/{bcfg['ct_w']}/{bcfg['w_up']} | "
                 f"{bm['crps_p05']:.4f}/{bm['crps_med']:.4f}/{bm['crps_p95']:.4f} | "
                 f"{bm['cihalf_med']:.4f}/{bm['cihalf_p95']:.4f} | {bm['absbias_med']:.2f}/{bm['absbias_p95']:.2f} | "
                 f"{bm['cov50']:.2f}/{bm['cov80']:.2f}/{bm['cov90']:.2f} | {bm['pit_ks']:.3f} | {bm['brier']:.4f} |")
    L += ['', '## Reading',
          '- PIT-KS p>0.05 => 24h-cumulative calibrated; coverage near nominal => intervals honest.',
          '- Brier pred≈obs => p_active base rate calibrated on validate (the net-hourly hurdle check).',
          '- Right-skewed per-origin CRPS/CIhalf (p95>>med) => process-variance floor (expected, as on borrow).',
          '- This v0 is the STATE-BLIND baseline; v1 (state gates) is judged by DM vs these numbers.']
    (RESULTS / ('v0_smoke.md' if SMOKE else 'v0_report.md')).write_text('\n'.join(L))
    print('\nWrote', RESULTS / ('v0_smoke.md' if SMOKE else 'v0_report.md'))


if __name__ == '__main__':
    main()
