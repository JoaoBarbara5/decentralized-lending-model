"""borrow_jumps — linear-GLM hyperparameter grid + 24h path A/B (frozen vs counterfactual).

Clean test harness for the borrow-side jump model. Reads the engineered panels in
../data/borrow_features (build_borrow_features.py), fits the LINEAR Poisson-GLM body & tail
intensities under three structural configs, sweeps a hyperparameter grid, and free-runs the 24h
net-borrow path under both c_t modes. The body and tail point-fits are independent, so each config
is just a (body-fit) x (tail-fit) pairing.

THREE CONFIGS (never pool outside the 3 dense markets — their dynamics are established as similar):
  C1  pooled_pooled        body GLM pooled over 3 markets (+market FE); tail GLM pooled (+FE).
  C2  permarket_pooled     body GLM fit PER market (no FE);            tail GLM pooled (+FE).
  C3  pooled_nonreg        body GLM pooled (+FE);                      tail = NON-regression:
                           pooled mean rate (intercept only) re-anchored to the market's 4-week
                           realized/predicted ratio, ALWAYS (never counterfactual, even in `one`).

c_t MODES (the A/B):
  frozen  c_t held at the forecast origin over the 24h horizon (honest forecast).
  one     c_t = 1 (pure structural / counterfactual) for the BODY (and pooled tail).
For C3 the tail is always re-anchored (frozen) regardless of the body mode.

NEW vs power_jump/path_validate.py (flagged so results differ intentionally):
  1. B+ liquidity cap WITH feedback: after each hour the borrow path is clipped to U in
     [1e-3, 0.999] and written back to logB, so B+ can't exceed available liquidity (B+ <= S-B).
     (B- <= B is already automatic: marks are multiplicative in log space, B*e^-mv > 0.)
  2. Body mark pool FROZEN at the forecast origin (not rolling within the horizon) — removes a
     small within-horizon mark leak and makes both frozen & one use only origin-available marks.
  3. The 5 slow structural features are in the GLM feature sets.

Reused, frozen, validated components imported from power_jump/: build_marks, EmpiricalBody,
gpd_params (tail GPD: pooled xi + per-market beta/threshold), nb_r_mle.

Artifacts -> results/: leaderboard.{csv,md}, per_market.csv, fit_quality.csv, FEATURES.md,
best_summary.md.  Env SMOKE=1 shrinks grid/K/origins/markets for an end-to-end check.
"""
import os, sys, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import genpareto, kstest

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(HERE)
PJ = Path(HERE).parent / 'power_jump'; sys.path.append(str(PJ))
BF = Path('/Users/joao.barbara/decentralized-lending-model/data/borrow_features')
RESULTS = Path(HERE) / 'results'; RESULTS.mkdir(parents=True, exist_ok=True)
DIAG_DIR = Path(HERE).parent / 'diagnostics'
DIAG_DIR.mkdir(parents=True, exist_ok=True)
_FIT_SEQ = 0


def _append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode='a', header=not path.exists(), index=False)


def _dump_borrow_glm(M, ch, target, alpha, nobs, y_sum):
    global _FIT_SEQ
    _FIT_SEQ += 1
    mu_full = {c: 0.0 for c in M['cols']}
    sd_full = {c: 1.0 for c in M['cols']}
    for pos, idx in enumerate(M['sidx']):
        mu_full[M['cols'][idx]] = float(M['sc'].mean_[pos])
        sd_full[M['cols'][idx]] = float(M['sc'].scale_[pos])
    rows = []
    for feature, coef in zip(M['cols'], M['mdl'].coef_):
        rows.append(dict(
            fit_seq=_FIT_SEQ, target=target, channel=ch, alpha=float(alpha), fe=bool(M['fe']),
            nobs=int(nobs), y_sum=float(y_sum), r=float(M['r']) if M.get('r') is not None else np.nan,
            intercept=float(M['mdl'].intercept_), feature=feature, coef_scaled=float(coef),
            scaler_mean=float(mu_full[feature]), scaler_scale=float(sd_full[feature]),
        ))
    _append_csv(DIAG_DIR / 'borrow_glm_coefficients.csv', rows)
    print(f"[DIAG] borrow GLM fit_seq={_FIT_SEQ} target={target} ch={ch} alpha={alpha} nobs={nobs} y_sum={y_sum:.0f} r={M.get('r')} -> {DIAG_DIR/'borrow_glm_coefficients.csv'}", flush=True)
from load_marks import build_marks                       # noqa: E402
from body_sampler import EmpiricalBody, gpd_params        # noqa: E402
from body_intensity import nb_r_mle                       # noqa: E402
from sklearn.linear_model import PoissonRegressor         # noqa: E402
from sklearn.preprocessing import StandardScaler          # noqa: E402

SMOKE = os.environ.get('SMOKE', '0') == '1'

DENSE = ['0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64',
         '0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99',
         '0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49']
NAME = {DENSE[0]: 'cbBTC/USDC', DENSE[1]: 'WBTC/USDT', DENSE[2]: 'WBTC/USDC'}

# ---- feature groups (logical blocks; see FEATURES.md) ----
EXOG = ['coll_ret_1h', 'coll_ret_4h', 'coll_ret_24h', 'abs_ret_24h', 'dd_7d', 'btc_vol_24h_log',
        'oracle_div', 'gas_avg_log', 'gas_stress']
STATE = ['U', 'U_hi', 'U_lo', 'avail_liq', 'ln_rt', 'dist_kink', 'regime']
STRUCT = ['logS', 'log_age', 'xmkt_U_dev', 'xmkt_apr_dev', 'n_peers']
TIME = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
SLOW = ['dlogS_7d', 'dlogS_30d', 'proto_logTVL', 'proto_act_168h']        # NEW shared slow drivers
WINSOR = ['coll_ret_1h', 'coll_ret_4h', 'coll_ret_24h', 'abs_ret_24h']
NOSCALE = set(['U_hi', 'U_lo', 'regime', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'mkt1', 'mkt2'])
SELFX_L = [1, 6, 24, 168]


def selfx_cols(ch): return [f'selfx_{ch}_{L}h' for L in SELFX_L]
def body_feats(ch): return EXOG + selfx_cols(ch) + STATE + STRUCT + TIME + SLOW + [f'own_act_30d_{ch}']
def tail_feats(ch): return [f'selfx_{ch}_24h', 'U', 'ln_rt', 'coll_ret_24h', 'dd_7d'] + SLOW + [f'own_act_30d_{ch}']


GP = gpd_params(); SPEED = 50.0; DT = 1 / 8760.0; SPY = 31_536_000.0
U_TARGET, KD = 0.9, 4.0                       # IRM kink target + jump multiplier (matches intensity_v2.curve)
CT_BODY = 168; CT_TAIL = 672                 # body 1wk / tail 4wk realized/predicted re-anchor windows
MARK_W = 336                                 # 2wk trailing pool for empirical body marks (frozen at origin)
# state-derived features recomputed from the SIMULATED state each hour (closed-loop feedback).
# Everything else (EXOG, logS/dlogS, proto_*, n_peers, TIME, log_age, own_act_30d) stays teacher-forced.
STATE_DYN = ['U', 'U_hi', 'U_lo', 'avail_liq', 'dist_kink', 'regime', 'ln_rt', 'xmkt_U_dev', 'xmkt_apr_dev']
VERIFY = os.environ.get('VERIFY', '0') == '1'


def curve(u):
    err = np.where(u > U_TARGET, (u - U_TARGET) / (1 - U_TARGET), (u - U_TARGET) / U_TARGET)
    return np.where(u > U_TARGET, (KD - 1) * err + 1, (1 - 1 / KD) * err + 1)
K = 20 if SMOKE else 150                     # MC paths
H = 24                                       # forecast horizon (hours)
MAX_ORIG = 4 if SMOKE else None              # cap origins in smoke mode
DENSE_RUN = DENSE[:1] if SMOKE else DENSE

CONFIGS = {
    'C1_pooled_pooled':    dict(body='pooled',    tail='pooled'),
    'C2_permarket_pooled': dict(body='permarket', tail='pooled'),
    'C3_pooled_nonreg':    dict(body='pooled',    tail='nonreg'),
}
# hyperparameter grid (L2 alpha for body & tail GLM; NB dispersion multiplier on B-)
GRID_ALPHA_BODY = [0.01] if SMOKE else [0.003, 0.01, 0.03]
GRID_ALPHA_TAIL = [0.1] if SMOKE else [0.03, 0.1, 0.3]
GRID_RBM = [1.0] if SMOKE else [1.0, 1.6]
MODES = ['frozen', 'one']


# ============================ data ============================
def load(sub): return {m: pd.read_csv(BF / sub / f'{m}.csv') for m in DENSE}


def winsor_bounds(tr):
    cat = pd.concat([tr[m] for m in DENSE], ignore_index=True)
    return {c: (cat[c].quantile(0.001), cat[c].quantile(0.999)) for c in WINSOR}


def prep(d, bnds):
    d = d.copy()
    for c in WINSOR:
        d[c] = d[c].clip(*bnds[c])
    return d


# ============================ GLM fit ============================
def _fit_glm(frames, ch, feats, target, alpha, fe):
    cols = feats + (['mkt1', 'mkt2'] if fe else [])
    TR = pd.concat(frames, ignore_index=True).dropna(subset=feats + [target])
    X = TR[cols].to_numpy(float); y = TR[target].to_numpy()
    sidx = [j for j, c in enumerate(cols) if c not in NOSCALE]
    sc = StandardScaler().fit(X[:, sidx]); Xs = X.copy(); Xs[:, sidx] = sc.transform(X[:, sidx])
    mdl = PoissonRegressor(alpha=alpha, max_iter=800).fit(Xs, y)
    lam = np.maximum(mdl.predict(Xs), 1e-9); r = nb_r_mle(y, lam, np.ones(len(y), bool))
    M = dict(kind='glm', mdl=mdl, sc=sc, sidx=sidx, cols=cols, feats=feats, fe=fe, r=r)
    M['sx_max'] = TR[selfx_cols(ch)].max().to_numpy(float)   # self-ex saturation bounds (used for body)
    _dump_borrow_glm(M, ch, target, alpha, len(TR), float(np.sum(y)))
    return M


def _fit_const(frames, target):
    TR = pd.concat(frames, ignore_index=True).dropna(subset=[target])
    return dict(kind='const', rate=max(float(TR[target].mean()), 1e-9), feats=[], cols=[], fe=False, r=None)


def fit_body(tr, ch, bnds, alpha, mode, mid=None):
    feats, target = body_feats(ch), f'body_cnt_{ch}'
    if mode == 'pooled':
        frames = []
        for i, m in enumerate(DENSE):
            d = prep(tr[m], bnds).copy(); d['mkt1'] = float(i == 1); d['mkt2'] = float(i == 2); frames.append(d)
        return _fit_glm(frames, ch, feats, target, alpha, fe=True)
    return _fit_glm([prep(tr[mid], bnds).copy()], ch, feats, target, alpha, fe=False)


def fit_tail(tr, ch, bnds, alpha, mode):
    target = f'tail_cnt_{ch}'
    if mode == 'nonreg':
        return _fit_const([prep(tr[m], bnds) for m in DENSE], target)
    feats = tail_feats(ch); frames = []
    for i, m in enumerate(DENSE):
        d = prep(tr[m], bnds).copy(); d['mkt1'] = float(i == 1); d['mkt2'] = float(i == 2); frames.append(d)
    return _fit_glm(frames, ch, feats, target, alpha, fe=True)


# ============================ GLM helpers ============================
def design_rows(panel, M, mkt_i):
    X = panel[M['feats']].copy()
    if M['fe']:
        X['mkt1'] = float(mkt_i == 1); X['mkt2'] = float(mkt_i == 2)
    return X[M['cols']].to_numpy(float)


def scaled(M, Xraw):
    X = Xraw.copy(); X[:, M['sidx']] = M['sc'].transform(X[:, M['sidx']]); return X


def predict_lam(M, Xraw):
    return np.maximum(M['mdl'].predict(scaled(M, Xraw)), 1e-9)


def mu_sd_full(M):
    nc = len(M['cols']); mu = np.zeros(nc); sd = np.ones(nc)
    mu[M['sidx']] = M['sc'].mean_; sd[M['sidx']] = M['sc'].scale_
    return mu, sd


def decompose(M, ch, val, mkt_i):
    """Split a glm intensity into eta_static (teacher-forced part) + a DYNAMIC block (self-excitation
    + state-derived features) that is recomputed from the simulated state each hour.
      eta(t) = eta_static[t] + sum_dyn coef_d * (raw_sim_d - mu_d) / sd_d
    Returns eta_static[T], the ordered dyn names, and aligned coef/mu/sd arrays."""
    Xs = scaled(M, design_rows(val, M, mkt_i))
    full = Xs @ M['mdl'].coef_ + M['mdl'].intercept_
    dyn = [c for c in selfx_cols(ch) + STATE_DYN if c in M['cols']]
    idx = [M['cols'].index(c) for c in dyn]
    mu, sd = mu_sd_full(M)
    eta_static = full - Xs[:, idx] @ M['mdl'].coef_[idx]
    return dict(eta_static=eta_static, dyn=dyn, coef=M['mdl'].coef_[idx], mu=mu[idx], sd=sd[idx], full=full)


def build_Z(dyn, state_raw, selfx_raw):
    """(K, ndyn) raw simulated values for a model's dyn list, in order."""
    return np.column_stack([state_raw[c] if c in state_raw else selfx_raw[c] for c in dyn])


def ct_series(panel, M, mkt_i, cnt_col, W):
    if M['kind'] == 'const':
        lam = np.full(len(panel), M['rate'])
    else:
        lam = predict_lam(M, design_rows(panel, M, mkt_i))
    cnt = panel[cnt_col].to_numpy()
    so = pd.Series(cnt).rolling(W, min_periods=48).sum().shift(1)
    sp = pd.Series(lam).rolling(W, min_periods=48).sum().shift(1)
    return (so / (sp + 1e-9)).fillna(1.0).clip(0.1, 10).to_numpy(), lam


def poisson_deviance(y, lam):
    lam = np.maximum(lam, 1e-9)
    with np.errstate(divide='ignore', invalid='ignore'):
        term = np.where(y > 0, y * np.log(y / lam), 0.0)
    return float(2 * np.sum(term - (y - lam)) / len(y))


# ============================ free-run ============================
def crps(y, s):
    return float(np.mean(np.abs(s - y)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :])))


_MARKS = {}
def marks_for(mid):
    if mid not in _MARKS:
        _MARKS[mid] = build_marks(mid)[0]
    return _MARKS[mid]


def simulate(mid, mkt_i, BM, TM, val, bnds, body_ct, tail_ct, r_mult, rng, label='', clip=True, closed_loop=True, origin_lo=168):
    """Rolling-origin 24h free-run for one market. BM/TM are the body/tail model dicts for `mid`.
    body_ct / tail_ct in {frozen, one}. r_mult scales the NB body dispersion per channel.
    clip=True winsorizes the feature inputs at simulation time (matches the fit); clip=False feeds
    RAW features (the GLM still FIT on clipped data — robust betas — but the counterfactual then sees
    the true extreme inputs). Returns (obs[W], sim[W,K]) net Dlog B over 24h."""
    if clip:
        val = prep(val, bnds)
    n = len(val)
    logB = val['logB'].to_numpy(); S = np.exp(val['logS'].to_numpy()); lnrt = val['ln_rt'].to_numpy()
    cntBp = val['cnt_Bp'].to_numpy(); cntBm = val['cnt_Bm'].to_numpy()
    ctb = {ch: ct_series(val, BM[ch], mkt_i, f'body_cnt_{ch}', CT_BODY)[0] for ch in ['Bp', 'Bm']}
    ctt = {ch: ct_series(val, TM[ch], mkt_i, f'tail_cnt_{ch}', CT_TAIL)[0] for ch in ['Bp', 'Bm']}
    # marks (empirical body pool + GPD tail), frozen-at-origin pool resolved inside the loop
    eb = {}; gpd = {}
    for ch, csig in [('Bp', 'B+'), ('Bm', 'B-')]:
        d = marks_for(mid); d = d[d['channel'] == csig].sort_values('hour')
        evh = d['hour'].to_numpy(); mag = np.abs(d['xi'].to_numpy())
        u = GP['borrow'][csig]['markets'][NAME[mid]]['u']
        eb[ch] = EmpiricalBody(evh, mag, mag < u)
        beta = GP['borrow'][csig]['markets'][NAME[mid]]['beta']; xi = GP['borrow'][csig]['pooled_xi']
        cap = 1.2 * mag[evh < val['hour'].to_numpy()[0]].max() if (evh < val['hour'].to_numpy()[0]).any() else 1.2 * mag.max()
        gpd[ch] = dict(u=u, beta=beta, xi=xi, cap=cap)
    # closed-loop decomposition: eta = eta_static (forced) + dynamic block (selfx + state-derived),
    # the dynamic block recomputed from the SIMULATED state each hour. Body glm; tail glm or const.
    decB = {ch: decompose(BM[ch], ch, val, mkt_i) for ch in ['Bp', 'Bm']}
    tail_glm = {ch: TM[ch]['kind'] == 'glm' for ch in ['Bp', 'Bm']}
    decT = {ch: (decompose(TM[ch], ch, val, mkt_i) if tail_glm[ch] else None) for ch in ['Bp', 'Bm']}
    tconst = {ch: (0.0 if tail_glm[ch] else float(np.log(TM[ch]['rate']))) for ch in ['Bp', 'Bm']}
    rbody = {ch: BM[ch]['r'] * r_mult.get(ch, 1.0) for ch in ['Bp', 'Bm']}
    sxmax = {ch: BM[ch].get('sx_max', np.full(len(SELFX_L), np.inf)) for ch in ['Bp', 'Bm']}
    # peer means for cross-market features (forced) recovered from observed dev = self - peer
    peerU = val['U'].to_numpy() - val['xmkt_U_dev'].to_numpy()
    peerA = val['borrow_apr'].to_numpy() - val['xmkt_apr_dev'].to_numpy()
    val_state = {c: val[c].to_numpy() for c in STATE_DYN}     # observed values for open-loop (A/B)
    LAM_CAP = 1e3; maxlam = 0.0; cap_hits = 0; cap_tot = 0

    out_obs, out_sim = [], []
    origins = list(range(max(168, origin_lo), n - H, H))   # origin_lo>168 scores only later origins
    if MAX_ORIG:
        origins = origins[:MAX_ORIG]
    for oo, o in enumerate(origins):
        o_hour = int(val['hour'].to_numpy()[o])
        pool0 = {ch: eb[ch].pool(o_hour, MARK_W) for ch in ['Bp', 'Bm']}            # FROZEN at origin
        for ch in ['Bp', 'Bm']:
            if pool0[ch].size == 0:
                pool0[ch] = np.array([0.0])
        buf = {ch: np.tile((cntBp if ch == 'Bp' else cntBm)[o - 168:o], (K, 1)).astype(float) for ch in ['Bp', 'Bm']}
        lb = np.full(K, float(logB[o])); rt = np.full(K, float(lnrt[o]))
        cbfix = {ch: (1.0 if body_ct == 'one' else ctb[ch][o]) for ch in ['Bp', 'Bm']}
        ctfix = {ch: (1.0 if tail_ct == 'one' else ctt[ch][o]) for ch in ['Bp', 'Bm']}
        for h in range(H):
            t = o + h
            # --- state-derived features: from the SIMULATED state (closed loop) or observed (open) ---
            if closed_loop:
                U = np.clip(np.exp(lb) / S[t], 1e-6, None)
                apr_sim = np.exp(rt) * curve(U) * SPY
                state_raw = {'U': U, 'U_hi': np.maximum(U - 0.9, 0.0), 'U_lo': np.maximum(0.9 - U, 0.0),
                             'avail_liq': 1.0 - U, 'dist_kink': np.abs(U - 0.9),
                             'regime': (U > 0.9).astype(float), 'ln_rt': rt,
                             'xmkt_U_dev': U - peerU[t], 'xmkt_apr_dev': apr_sim - peerA[t]}
                accr = apr_sim * DT
            else:
                state_raw = {c: np.full(K, val_state[c][t]) for c in STATE_DYN}
                accr = 0.0
            netmove = np.zeros(K)
            for ch in ['Bp', 'Bm']:
                raw_sx = np.column_stack([buf[ch][:, -1], buf[ch][:, -6:].sum(1),
                                          buf[ch][:, -24:].sum(1), buf[ch][:, -168:].sum(1)])
                sx = np.minimum(np.log1p(raw_sx), sxmax[ch])
                selfx_raw = {f'selfx_{ch}_{L}h': sx[:, j] for j, L in enumerate(SELFX_L)}
                Zb = build_Z(decB[ch]['dyn'], state_raw, selfx_raw)
                etab = decB[ch]['eta_static'][t] + ((Zb - decB[ch]['mu']) / decB[ch]['sd']) @ decB[ch]['coef']
                if VERIFY and oo == 0 and h == 0:
                    ref = decB[ch]['full'][o]
                    print(f"      [VERIFY] {label} {ch} h0: eta_sim={etab[0]:.6f} eta_obs={ref:.6f} "
                          f"|diff|={abs(etab[0] - ref):.2e}", flush=True)
                lamb = np.minimum(np.exp(np.clip(etab, -30, 30)) * cbfix[ch], LAM_CAP)
                maxlam = max(maxlam, float(lamb.max()))
                nb = rng.negative_binomial(rbody[ch], rbody[ch] / (rbody[ch] + lamb))
                if tail_glm[ch]:
                    Zt = build_Z(decT[ch]['dyn'], state_raw, selfx_raw)
                    etat = decT[ch]['eta_static'][t] + ((Zt - decT[ch]['mu']) / decT[ch]['sd']) @ decT[ch]['coef']
                    lamt = np.minimum(np.exp(np.clip(etat, -30, 30)) * ctfix[ch], LAM_CAP)
                    nt = rng.poisson(lamt)
                else:
                    lamt = min(np.exp(tconst[ch]) * ctfix[ch], LAM_CAP)
                    nt = rng.poisson(lamt, size=K)
                # marks: body bootstrap (frozen origin pool) + GPD tail, summed in log space
                mv = np.zeros(K)
                totb = int(nb.sum())
                if totb:
                    db = rng.choice(pool0[ch], size=totb); parts = np.split(db, np.cumsum(nb)[:-1])
                    mv += np.array([p.sum() for p in parts])
                tott = int(nt.sum())
                if tott:
                    dt = np.minimum(gpd[ch]['u'] + genpareto.rvs(gpd[ch]['xi'], 0, gpd[ch]['beta'], size=tott, random_state=rng), gpd[ch]['cap'])
                    parts = np.split(dt, np.cumsum(nt)[:-1]); mv += np.array([p.sum() for p in parts])
                netmove = netmove + mv if ch == 'Bp' else netmove - mv     # B+ adds, B- subtracts
                buf[ch] = np.column_stack([buf[ch][:, 1:], (nb + nt)])
            # deterministic interest ACCRUAL (borrow grows at the current borrow APR) + net events
            lb = lb + netmove + accr
            # B+ liquidity cap WITH feedback: B in (1e-3 S, 0.999 S) -> B+ <= S-B, U in [1e-3,0.999]
            lo = np.log(1e-3 * S[t]); hi = np.log(0.999 * S[t])
            cap_hits += int(np.sum(lb > hi)); cap_tot += K
            lb = np.clip(lb, lo, hi)
            # update the base rate for the NEXT hour via the white-box adaptive-curve controller
            Un = np.exp(lb) / S[t]
            err = np.where(Un > 0.9, (Un - 0.9) / 0.1, (Un - 0.9) / 0.9)
            rt = np.clip(rt + SPEED * err * DT, lnrt.min() - 0.5, lnrt.max() + 0.5)
        out_sim.append(lb - logB[o]); out_obs.append(logB[o + H] - logB[o])
    return np.array(out_obs), np.array(out_sim), dict(maxlam=maxlam, cap_frac=cap_hits / max(cap_tot, 1))


def evaluate(obs, sim):
    W = len(obs); pit = []; covs = {50: [], 80: [], 90: []}; crpss = []; halfs = []
    biases = []; winks = []; A = 0.10
    for i in range(W):
        s = sim[i]; y = obs[i]
        crpss.append(crps(y, s)); pit.append((s < y).mean())
        # bias as % of B: (predicted 24h fractional B-change) - (realized), in percentage points of B0
        biases.append((np.expm1(np.median(s)) - np.expm1(y)) * 100)   # >0 => forecast B too high
        for lv, (lo, hi) in {50: (25, 75), 80: (10, 90), 90: (5, 95)}.items():
            a, b = np.percentile(s, [lo, hi]); covs[lv].append(a <= y <= b)
        lo90, hi90 = np.percentile(s, [5, 95])                # 90% Winkler interval score (proper; lower better)
        w = (hi90 - lo90) + (2 / A) * (max(lo90 - y, 0) + max(y - hi90, 0)); winks.append(w)
        p5, p95 = np.percentile(np.expm1(s), [5, 95]); halfs.append((p95 - p5) / 2 * 100)
    ks = kstest(pit, 'uniform').pvalue if W > 5 else float('nan')
    return dict(crps=float(np.mean(crpss)), cov50=float(np.mean(covs[50])), cov80=float(np.mean(covs[80])),
                cov90=float(np.mean(covs[90])), ci_half=float(np.mean(halfs)), pit_ks=float(ks),
                bias_pct=float(np.mean(biases)), winkler90=float(np.mean(winks)), nw=W)


# ============================ driver ============================
def main():
    tr, va = load('train'), load('validate'); bnds = winsor_bounds(tr)
    print(f"SMOKE={SMOKE}  K={K}  origins_cap={MAX_ORIG}  markets={[NAME[m] for m in DENSE_RUN]}", flush=True)

    rows = []; permkt = []; fitq = []
    for cname, cfg in CONFIGS.items():
        # non-regression tail ignores alpha_tail -> don't sweep it (avoids duplicate runs)
        tail_alphas = [GRID_ALPHA_TAIL[0]] if cfg['tail'] == 'nonreg' else GRID_ALPHA_TAIL
        for a_b, a_t in itertools.product(GRID_ALPHA_BODY, tail_alphas):
            # fit body & tail per config (keyed by market id so simulate() is config-agnostic)
            if cfg['body'] == 'pooled':
                bm = {ch: fit_body(tr, ch, bnds, a_b, 'pooled') for ch in ['Bp', 'Bm']}
                BM = {m: bm for m in DENSE}
            else:
                BM = {m: {ch: fit_body(tr, ch, bnds, a_b, 'permarket', mid=m) for ch in ['Bp', 'Bm']} for m in DENSE}
            tm = {ch: fit_tail(tr, ch, bnds, a_t, cfg['tail']) for ch in ['Bp', 'Bm']}
            TM = {m: tm for m in DENSE}
            # point-level fit quality on validation (teacher-forced), per channel/process
            for ch in ['Bp', 'Bm']:
                for proc, Mset, col in [('body', BM, f'body_cnt_{ch}'), ('tail', TM, f'tail_cnt_{ch}')]:
                    for i, m in enumerate(DENSE_RUN):
                        M = Mset[m][ch]; vp = prep(va[m], bnds)
                        lam = np.full(len(vp), M['rate']) if M['kind'] == 'const' else predict_lam(M, design_rows(vp, M, i))
                        y = vp[col].to_numpy()
                        ok = np.isfinite(lam)
                        fitq.append(dict(config=cname, alpha_body=a_b, alpha_tail=a_t, process=proc, ch=ch,
                                         market=NAME[m], val_pois_dev=poisson_deviance(y[ok], lam[ok]),
                                         r=(M['r'] if M['r'] else np.nan)))
            for r_bm in GRID_RBM:
                r_mult = {'Bp': 1.0, 'Bm': r_bm}
                for mode in MODES:
                    body_ct = mode
                    tail_ct = 'frozen' if cfg['tail'] == 'nonreg' else mode
                    agg = {k: [] for k in ['crps', 'cov50', 'cov80', 'cov90', 'ci_half', 'pit_ks',
                                           'bias_pct', 'winkler90']}
                    for i, m in enumerate(DENSE_RUN):
                        obs, sim, dg = simulate(m, i, BM[m], TM[m], va[m], bnds, body_ct, tail_ct,
                                                r_mult, np.random.default_rng(7), label=NAME[m], clip=False)
                        e = evaluate(obs, sim)
                        permkt.append(dict(config=cname, alpha_body=a_b, alpha_tail=a_t, r_bm=r_bm, mode=mode,
                                           market=NAME[m], **e, cap_frac=dg['cap_frac'], maxlam=dg['maxlam']))
                        for k in agg:
                            agg[k].append(e[k])
                    mrow = dict(config=cname, alpha_body=a_b, alpha_tail=a_t, r_bm=r_bm, mode=mode,
                                **{k: float(np.mean(v)) for k, v in agg.items()})
                    rows.append(mrow)
                    print(f"  {cname} aB={a_b} aT={a_t} rBm={r_bm} {mode}: "
                          f"CRPS={mrow['crps']:.4f} cov90={mrow['cov90']:.0%} CI±{mrow['ci_half']:.2f}% "
                          f"PIT={mrow['pit_ks']:.2f}", flush=True)

    lb = pd.DataFrame(rows); lb.to_csv(RESULTS / 'leaderboard.csv', index=False)
    pd.DataFrame(permkt).to_csv(RESULTS / 'per_market.csv', index=False)
    pd.DataFrame(fitq).to_csv(RESULTS / 'fit_quality.csv', index=False)
    write_features_md(); write_leaderboard_md(lb); write_best_summary(lb)
    print(f"\nWrote artifacts to {RESULTS}/", flush=True)


def write_features_md():
    L = ['# Features used by the linear GLM (borrow_jumps)', '',
         'Panels: ../data/borrow_features/{train,validate,test}/<market_id>.csv. Winsorized at fit time',
         f'(0.1/99.9 pct on train) for {WINSOR}; z-scored at fit time on train (except {sorted(NOSCALE)}).', '',
         '## Body intensity GLM  (target: body_cnt_{Bp,Bm})', '',
         f'- EXOG ({len(EXOG)}): {EXOG}',
         f'- self-excitation (4): {selfx_cols("{ch}")}  [self-feeds in free-run]',
         f'- STATE ({len(STATE)}): {STATE}',
         f'- STRUCT ({len(STRUCT)}): {STRUCT}',
         f'- TIME ({len(TIME)}): {TIME}',
         f'- SLOW ({len(SLOW)}): {SLOW}   own_act_30d_{{ch}} (1)  [NEW]',
         f'- + market FE mkt1,mkt2 when pooled.   Total per channel: {len(body_feats("Bp"))} (+2 FE).', '',
         '## Tail intensity GLM  (target: tail_cnt_{Bp,Bm})  [C1/C2 only]', '',
         f'- {tail_feats("Bp")}   (+2 FE when pooled). Total: {len(tail_feats("Bp"))} (+2 FE).',
         '- C3 tail: NO regression — pooled mean rate x per-market 4wk re-anchor.', '',
         '## Marks (not fit here; reused frozen from power_jump)', '',
         '- body: empirical bootstrap from a 2wk pool FROZEN at the forecast origin.',
         '- tail: GPD (pooled xi, per-market beta/threshold) capped at 1.2x in-sample max |xi|.']
    (RESULTS / 'FEATURES.md').write_text('\n'.join(L))


def write_leaderboard_md(lb):
    L = ['# borrow_jumps leaderboard — 24h net-borrow path (validation)', '',
         f'- SMOKE={SMOKE}; K={K}; markets={[NAME[m] for m in DENSE_RUN]}.',
         '- guardrail (frozen): cov90 >= ~87%, CI <= ~5.1%, PIT>0.05. target (one): tighten CI, cov90->~90%.', '']
    for cname in CONFIGS:
        L += [f'## {cname}', '',
              '| aB | aT | rBm | mode | CRPS | cov50 | cov80 | cov90 | CI±half | PIT | bias% | Wink90 |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
        sub = lb[lb.config == cname].sort_values(['mode', 'crps'])
        for _, r in sub.iterrows():
            L.append(f"| {r.alpha_body} | {r.alpha_tail} | {r.r_bm} | {r['mode']} | {r.crps:.4f} | "
                     f"{r.cov50:.0%} | {r.cov80:.0%} | {r.cov90:.0%} | ±{r.ci_half:.2f}% | {r.pit_ks:.2f} | "
                     f"{r.bias_pct:+.2f} | {r.winkler90:.4f} |")
        L.append('')
    (RESULTS / 'leaderboard.md').write_text('\n'.join(L))


def write_best_summary(lb):
    L = ['# Best-config summary', '',
         'Per config: best `frozen` by CRPS subject to cov90>=0.85, and its matched `one` row.', '']
    for cname in CONFIGS:
        fr = lb[(lb.config == cname) & (lb['mode'] == 'frozen')]
        ok = fr[fr.cov90 >= 0.85]
        pick = (ok if len(ok) else fr).sort_values('crps').head(1)
        if not len(pick):
            continue
        p = pick.iloc[0]
        one = lb[(lb.config == cname) & (lb['mode'] == 'one') & (lb.alpha_body == p.alpha_body)
                 & (lb.alpha_tail == p.alpha_tail) & (lb.r_bm == p.r_bm)]
        L.append(f"- **{cname}** @ aB={p.alpha_body}, aT={p.alpha_tail}, rBm={p.r_bm}:")
        L.append(f"    - frozen: CRPS={p.crps:.4f} cov90={p.cov90:.0%} CI±{p.ci_half:.2f}% PIT={p.pit_ks:.2f}")
        if len(one):
            o = one.iloc[0]
            L.append(f"    - one:    CRPS={o.crps:.4f} cov90={o.cov90:.0%} CI±{o.ci_half:.2f}% PIT={o.pit_ks:.2f}")
    (RESULTS / 'best_summary.md').write_text('\n'.join(L))


if __name__ == '__main__':
    main()
