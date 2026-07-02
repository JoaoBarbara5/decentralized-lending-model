"""FIRST JOIN: co-simulate borrow (B) and supply (S) through one shared U=B_sim/S_sim and the white-box IRM
rate loop. Each plant uses its OWN best standalone components (NO joint retrain): supply = v1e (mu pooled +
p_active + body/GPD marks + churn rho + drift re-anchor on the S cumulative); borrow = run_grid C1_pooled_pooled
/frozen (NB body + Poisson tail GLMs + c_t + empirical/GPD marks + accrual + B-cap). The ONLY change vs standalone
is the coupling: U, spread/apr and the rate rt are recomputed each hour from the JOINTLY simulated B and S (supply
no longer freezes B; borrow no longer teacher-forces S). Evaluate B, S, and U=B/S on val (fit train) and test
(refit train+val). Run: python joint_sim.py
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import kstest, genpareto
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHERE = os.path.join(ROOT, 'supply_study'); BHERE = os.path.join(ROOT, 'borrow_jumps'); PHERE = os.path.join(ROOT, 'power_jump')
sys.path.insert(0, SHERE); sys.path.insert(0, BHERE); sys.path.insert(0, PHERE)
import v0, v1a, v1b, v1d, v1d3, v1e            # supply
import test_eval as TE                          # supply harness
import run_grid as G                            # borrow
from body_sampler import EmpiricalBody          # noqa

EPS, H, K = v0.EPS, 24, 150
DENSE = list(TE.DENSE)              # same ids/order as borrow G.DENSE
LAM_CAP = 1e3


def battery(obs, sim):
    """log-space 24h-move battery for one series (sim: list of K-arrays, obs: scalars)."""
    cr, c50, c80, c90, ci, bias, pit = [], [], [], [], [], [], []
    for s, y in zip(sim, obs):
        q = np.quantile(s, [.05, .10, .25, .75, .90, .95]); med = np.median(s)
        cr.append(v0.crps(s, y)); c50.append(q[2] <= y <= q[3]); c80.append(q[1] <= y <= q[4])
        c90.append(q[0] <= y <= q[5]); ci.append((q[5] - q[0]) / 2)
        bias.append((np.expm1(med) - np.expm1(y)) * 100); pit.append((s <= y).mean())
    return dict(n=len(obs), crps=np.mean(cr), cov50=np.mean(c50), cov80=np.mean(c80), cov90=np.mean(c90),
                ci=np.mean(ci), bias=np.mean(bias), pit_ks=float(kstest(np.array(pit), 'uniform').pvalue))


def vr_of(sim_paths_1h_std, sim_paths_24h_std):
    return sim_paths_24h_std / (np.sqrt(H) * sim_paths_1h_std + 1e-12)


# ---------------- borrow setup (mirror borrow_jumps/test_eval) ----------------
def borrow_fit(fit_dict):
    lb = pd.read_csv(G.RESULTS / 'leaderboard.csv')
    fr = lb[(lb.config == 'C1_pooled_pooled') & (lb['mode'] == 'frozen') & (lb.pit_ks > 0.05)]
    if not len(fr):
        fr = lb[(lb.config == 'C1_pooled_pooled') & (lb['mode'] == 'frozen')]
    b = fr.sort_values('winkler90').head(1).iloc[0]
    aB, aT, rBm = float(b.alpha_body), float(b.alpha_tail), float(b.r_bm)
    bnds = G.winsor_bounds(fit_dict)
    bm = {ch: G.fit_body(fit_dict, ch, bnds, aB, 'pooled') for ch in ['Bp', 'Bm']}
    tm = {ch: G.fit_tail(fit_dict, ch, bnds, aT, 'pooled') for ch in ['Bp', 'Bm']}
    return bm, tm, rBm, bnds


def borrow_market(mid, mkt_i, bm, tm, bfull):
    """precompute per-market borrow objects on the full aligned panel."""
    decB = {ch: G.decompose(bm[ch], ch, bfull, mkt_i) for ch in ['Bp', 'Bm']}
    tail_glm = {ch: tm[ch]['kind'] == 'glm' for ch in ['Bp', 'Bm']}
    decT = {ch: (G.decompose(tm[ch], ch, bfull, mkt_i) if tail_glm[ch] else None) for ch in ['Bp', 'Bm']}
    tconst = {ch: (0.0 if tail_glm[ch] else float(np.log(tm[ch]['rate']))) for ch in ['Bp', 'Bm']}
    ctb = {ch: G.ct_series(bfull, bm[ch], mkt_i, f'body_cnt_{ch}', G.CT_BODY)[0] for ch in ['Bp', 'Bm']}
    ctt = {ch: G.ct_series(bfull, tm[ch], mkt_i, f'tail_cnt_{ch}', G.CT_TAIL)[0] for ch in ['Bp', 'Bm']}
    eb, gpd = {}, {}
    for ch, csig in [('Bp', 'B+'), ('Bm', 'B-')]:
        d = G.marks_for(mid); d = d[d['channel'] == csig].sort_values('hour')
        evh = d['hour'].to_numpy(); mag = np.abs(d['xi'].to_numpy())
        u = G.GP['borrow'][csig]['markets'][G.NAME[mid]]['u']
        eb[ch] = EmpiricalBody(evh, mag, mag < u)
        beta = G.GP['borrow'][csig]['markets'][G.NAME[mid]]['beta']; xi = G.GP['borrow'][csig]['pooled_xi']
        cap = 1.2 * mag.max()
        gpd[ch] = dict(u=u, beta=beta, xi=xi, cap=cap)
    sxmax = {ch: bm[ch].get('sx_max', np.full(len(G.SELFX_L), np.inf)) for ch in ['Bp', 'Bm']}
    peerU = bfull['U'].to_numpy() - bfull['xmkt_U_dev'].to_numpy()
    peerA = bfull['borrow_apr'].to_numpy() - bfull['xmkt_apr_dev'].to_numpy()
    return dict(decB=decB, decT=decT, tail_glm=tail_glm, tconst=tconst, ctb=ctb, ctt=ctt, eb=eb, gpd=gpd,
                sxmax=sxmax, peerU=peerU, peerA=peerA)


def joint_origin(o, sup, bor, BO, rBm, s_clust, rho, net, full, bfull, rng, collect=False, rho_bs=0.0, g_borrow=1.0):
    """one rolling-origin joint 24h free-run. Returns (dlogB[K], dlogS[K]); if collect also the per-hour
    stochastic increments netB_hist[H,K] (borrow jumps, ex-accrual) and markS_hist[H,K] (supply flow)."""
    nbh, msh = [], []
    Wn = sup['W']
    logB = np.full(K, float(full['logB'].to_numpy()[o])); logS = np.full(K, float(full['logS'].to_numpy()[o]))
    rt = np.full(K, float(full['ln_rt'].to_numpy()[o]))
    aave0 = float(full['supply_apy'].to_numpy()[o] - full['spread'].to_numpy()[o])
    # supply frozen-at-origin features + buffer + churn state
    frz = {c: float(full[c].to_numpy()[o]) for c in ['proto_logTVL', 'log_age', 'incentive_apr',
           'btc_vol_24h_log', 'proto_act_168h', 'dd_7d']}
    bufS = np.tile(net[max(0, o + 1 - Wn):o + 1].astype(float), (K, 1))
    m_path = rng.lognormal(-s_clust * s_clust / 2, s_clust, K) if s_clust > 0 else np.ones(K)
    prevS = np.zeros(K)
    p0 = sup['p0']
    # borrow buffers + c_t fixes + frozen-origin mark pools
    cntB = {ch: bfull[f'cnt_Bp' if ch == 'Bp' else 'cnt_Bm'].to_numpy() for ch in ['Bp', 'Bm']}
    bufB = {ch: np.tile(cntB[ch][o - 168:o], (K, 1)).astype(float) for ch in ['Bp', 'Bm']}
    o_hour = int(bfull['hour'].to_numpy()[o])
    pool0 = {ch: (bor['eb'][ch].pool(o_hour, G.MARK_W) if bor['eb'][ch].pool(o_hour, G.MARK_W).size else np.array([0.0]))
             for ch in ['Bp', 'Bm']}
    cbfix = {ch: bor['ctb'][ch][o] for ch in ['Bp', 'Bm']}; ctfix = {ch: bor['ctt'][ch][o] for ch in ['Bp', 'Bm']}
    rbody = {ch: bm_r(BO, ch) * (rBm if ch == 'Bm' else 1.0) * g_borrow for ch in ['Bp', 'Bm']}   # g<1 ⇒ lower NB r ⇒ more over-disp ⇒ WIDER B (lift under-coverage)
    for h in range(H):
        t = o + h
        Sv = np.exp(logS); Bv = np.exp(logB); U = np.clip(Bv / np.maximum(Sv, 1e-12), 1e-6, None)
        U_hi = np.maximum(U - 0.9, 0.0); apr = np.exp(rt) * G.curve(U) * G.SPY
        # ---- BORROW move (shared U/apr/rt) ----
        st = {'U': U, 'U_hi': U_hi, 'U_lo': np.maximum(0.9 - U, 0.0), 'avail_liq': 1.0 - U,
              'dist_kink': np.abs(U - 0.9), 'regime': (U > 0.9).astype(float), 'ln_rt': rt,
              'xmkt_U_dev': U - bor['peerU'][t], 'xmkt_apr_dev': apr - bor['peerA'][t]}
        netB = np.zeros(K)
        for ch in ['Bp', 'Bm']:
            rsx = np.column_stack([bufB[ch][:, -1], bufB[ch][:, -6:].sum(1), bufB[ch][:, -24:].sum(1), bufB[ch][:, -168:].sum(1)])
            sx = np.minimum(np.log1p(rsx), bor['sxmax'][ch]); sfx = {f'selfx_{ch}_{L}h': sx[:, j] for j, L in enumerate(G.SELFX_L)}
            d = bor['decB'][ch]; eta = d['eta_static'][t] + ((G.build_Z(d['dyn'], st, sfx) - d['mu']) / d['sd']) @ d['coef']
            lamb = np.minimum(np.exp(np.clip(eta, -30, 30)) * cbfix[ch], LAM_CAP)
            nb = rng.negative_binomial(rbody[ch], rbody[ch] / (rbody[ch] + lamb))
            if bor['tail_glm'][ch]:
                dt = bor['decT'][ch]; etat = dt['eta_static'][t] + ((G.build_Z(dt['dyn'], st, sfx) - dt['mu']) / dt['sd']) @ dt['coef']
                nt = rng.poisson(np.minimum(np.exp(np.clip(etat, -30, 30)) * ctfix[ch], LAM_CAP))
            else:
                nt = rng.poisson(min(np.exp(bor['tconst'][ch]) * ctfix[ch], LAM_CAP), size=K)
            mv = np.zeros(K); tb = int(nb.sum())
            if tb:
                db = rng.choice(pool0[ch], size=tb); mv += np.array([p.sum() for p in np.split(db, np.cumsum(nb)[:-1])])
            tt = int(nt.sum())
            if tt:
                dd = np.minimum(bor['gpd'][ch]['u'] + genpareto.rvs(bor['gpd'][ch]['xi'], 0, bor['gpd'][ch]['beta'], size=tt, random_state=rng), bor['gpd'][ch]['cap'])
                mv += np.array([p.sum() for p in np.split(dd, np.cumsum(nt)[:-1])])
            netB = netB + mv if ch == 'Bp' else netB - mv
            bufB[ch] = np.column_stack([bufB[ch][:, 1:], (nb + nt)])
        accr = apr * G.DT
        # ---- SUPPLY move (shared U/apr/rt) ----
        psi = v1a.buf_scale(bufS); eps_lag1 = bufS[:, -1] / psi; nm6 = bufS[:, -6:].sum(axis=1) / psi
        act24 = (np.abs(bufS[:, -24:]) > EPS).mean(axis=1); spread = apr * U - aave0
        fa = {'proto_logTVL': np.full(K, frz['proto_logTVL']), 'log_age': np.full(K, frz['log_age']),
              'spread': spread, 'incentive_apr': np.full(K, frz['incentive_apr']),
              'btc_vol_24h_log': np.full(K, frz['btc_vol_24h_log']), 'U': U, 'act_24h': act24}
        pa = np.clip(v1b.p_active_of(np.column_stack([fa[c] for c in v1b.FEATS]), *sup['ca']) * m_path, 1e-4, 0.999)
        fm = {'eps_lag1': eps_lag1, 'nm6_norm': nm6, 'spread': spread, 'incentive_apr': np.full(K, frz['incentive_apr']),
              'U': U, 'U_hi': U_hi, 'ln_rt': rt, 'log_age': np.full(K, frz['log_age']),
              'proto_logTVL': np.full(K, frz['proto_logTVL']), 'proto_act_168h': np.full(K, frz['proto_act_168h']),
              'btc_vol_24h_log': np.full(K, frz['btc_vol_24h_log']), 'dd_7d': np.full(K, frz['dd_7d'])}
        mu_e = v1d.mu_of(np.column_stack([fm[c] for c in v1d3.FEATS]), *sup['mm'])
        act = rng.random(K) < pa; up = rng.random(K) < p0['p_up']
        tu = rng.random(K) < p0['p_tail_up']; td = rng.random(K) < p0['p_tail_dn']
        e0 = v1a.draw_eps(p0, act, up, tu, td, rng)
        markS = np.where(act, psi * (mu_e + e0), 0.0) + rho * prevS
        if np.any(rho_bs != 0.0):                          # contemporaneous B->S copula (Cholesky, var-preserving)
            sB = netB.std(); sS = markS.std()              # rho_bs: scalar (point est) OR length-K array (drawn)
            if sB > 1e-12 and sS > 1e-12:
                markS = np.sqrt(1 - np.asarray(rho_bs) ** 2) * markS + rho_bs * (sS / sB) * (netB - netB.mean())
        with np.errstate(divide='ignore', invalid='ignore'):
            fl = np.log(Bv / np.exp(logS))                 # withdraw cap: S cannot drop below simulated B
        markS = np.maximum(markS, np.minimum(np.nan_to_num(fl, nan=0.0, posinf=0.0), 0.0))
        prevS = markS
        # ---- joint update + IRM rate loop ----
        logS = logS + markS
        logB = logB + netB + accr
        Snew = np.exp(logS); logB = np.clip(logB, np.log(1e-3 * Snew), np.log(0.999 * Snew))
        Un = np.exp(logB) / Snew; err = np.where(Un > 0.9, (Un - 0.9) / 0.1, (Un - 0.9) / 0.9)
        rt = np.clip(rt + G.SPEED * err * G.DT, sup['rtmin'], sup['rtmax'])
        bufS = np.concatenate([bufS[:, 1:], markS[:, None]], axis=1)
        if collect:
            nbh.append(netB.copy()); msh.append(markS.copy())     # borrow jumps (ex-accrual), supply flow
    dlogB = logB - float(full['logB'].to_numpy()[o]); dlogS = logS - float(full['logS'].to_numpy()[o])
    dlogS = v1e.drift_reanchor(dlogS, net, o)              # adopted supply post-step (location)
    if collect:
        return dlogB, dlogS, np.array(nbh), np.array(msh)
    return dlogB, dlogS


def bm_r(BO, ch):
    return BO[ch]['r']


def run_split(panels_S, mm, bm, tm, rBm, lo_key, eval_lo, eval_hi, bfull_all, seed):
    rows = {'B': [], 'S': [], 'U': []}
    for i, mid in enumerate(DENSE):
        full, n_tr, n_val, net, psi, W = panels_S[mid]
        ca = v1b.fit_active(full, lo_key[mid], TE.CA_C[TE.DENSE[mid]])
        p0 = v1d3.mix_resid(full, lo_key[mid], mm)
        sup = dict(W=W, mm=mm, ca=ca, p0=p0, rtmin=float(full['ln_rt'].min()) - 0.5, rtmax=float(full['ln_rt'].max()) + 0.5)
        bor = borrow_market(mid, i, bm, tm, bfull_all[mid])
        BO = bm
        s_clust = TE.S_BEST[TE.DENSE[mid]]; rho = v1e.RHO_CHURN[TE.DENSE[mid]]
        rng = np.random.default_rng(seed + i)
        oB = {'B': [], 'S': [], 'U': []}; sB = {'B': [], 'S': [], 'U': []}
        for o in range(eval_lo[mid], eval_hi[mid] - H, H):
            dB, dS = joint_origin(o, sup, bor, BO, rBm, s_clust, rho, net, full, bfull_all[mid], rng)
            yB = float(full['logB'].to_numpy()[o + H] - full['logB'].to_numpy()[o])
            yS = float(full['logS'].to_numpy()[o + H] - full['logS'].to_numpy()[o])
            sB['B'].append(dB); oB['B'].append(yB); sB['S'].append(dS); oB['S'].append(yS)
            sB['U'].append(dB - dS); oB['U'].append(yB - yS)
        for k in ['B', 'S', 'U']:
            r = battery(oB[k], sB[k]); r['market'] = TE.DENSE[mid]; rows[k].append(r)
    return rows


def show(tag, rows):
    print(f"\n==== {tag} ====")
    for k in ['B', 'S', 'U']:
        print(f"-- {k} (Δlog {k}) --")
        for r in rows[k]:
            print(f"  {r['market']:11s} n={r['n']:3d} CRPS {r['crps']:.4f} cov50/80/90 {r['cov50']:.2f}/{r['cov80']:.2f}/{r['cov90']:.2f} "
                  f"CI½ {r['ci']:.4f} bias {r['bias']:+.2f} PIT {r['pit_ks']:.3f}", flush=True)


def main():
    panels_S = {mid: TE.prep_all(mid) for mid in DENSE}
    mm_tr = TE.fit_pooled_mu_at(panels_S, {mid: panels_S[mid][1] for mid in DENSE})   # train
    mm_tv = TE.fit_pooled_mu_at(panels_S, {mid: panels_S[mid][2] for mid in DENSE})   # train+val
    tr, va, te = G.load('train'), G.load('validate'), G.load('test')
    bfull = {mid: pd.concat([tr[mid], va[mid], te[mid]], ignore_index=True).sort_values('hour').reset_index(drop=True) for mid in DENSE}
    for mid in DENSE:                                # ffill cold-start NaNs in derived features (early rows
        num = bfull[mid].select_dtypes(include=[np.number]).columns   # never used by the sim; lets the GLM
        bfull[mid][num] = bfull[mid][num].ffill().fillna(0.0)         # design/ct_series evaluate over the panel)
    n_tr = {mid: panels_S[mid][1] for mid in DENSE}; n_val = {mid: panels_S[mid][2] for mid in DENSE}
    N = {mid: len(panels_S[mid][0]) for mid in DENSE}

    print(f"FIRST JOIN (no joint retrain). K={K}. Coupling: U=B_sim/S_sim, shared IRM rate.")
    # VAL: supply mu/ca/p0 fit on train; borrow fit on train; eval val-region origins
    bm_v, tm_v, rBm, _ = borrow_fit(tr)
    rows_v = run_split(panels_S, mm_tr, bm_v, tm_v, rBm, n_tr, n_tr, n_val, bfull, 7)
    show('VALIDATION (fit train)', rows_v)
    # TEST: refit on train+val; eval test-region origins
    trv = {mid: pd.concat([tr[mid], va[mid]], ignore_index=True).sort_values('hour').reset_index(drop=True) for mid in DENSE}
    bm_t, tm_t, rBm, _ = borrow_fit(trv)
    rows_t = run_split(panels_S, mm_tv, bm_t, tm_t, rBm, n_val, n_val, N, bfull, 99)
    show('TEST (refit train+val)', rows_t)


if __name__ == '__main__':
    main()
