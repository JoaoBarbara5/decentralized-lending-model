"""Joint model WITH the adaptive trailing-rho B<->S coupling (contemporaneous, generic).
rho_t = trailing realized corr(dB_t, dS_t) over a SHARED window W_rho (one hyperparameter for all markets;
per-market value emerges from data — cbBTC ~0.1, USDT/USDC ~0; tracks non-stationarity). Injected as a
variance-preserving Cholesky coupling of supply onto the contemporaneous borrow move (joint_sim.joint_origin
rho_bs). Compares to the un-coupled first join. Reports B/S/U val & test; U is the focus. Run: python joint_coupled.py
"""
import os, sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'joint_model'))
sys.path.insert(0, os.path.join(ROOT, 'supply_study'))
sys.path.insert(0, os.path.join(ROOT, 'borrow_jumps'))
sys.path.insert(0, os.path.join(ROOT, 'power_jump'))
import joint_sim as J
import test_eval as TE
import run_grid as G
import v1b, v1d3, v1e
DT_H = 1.0 / 8760.0


def rho_series(full, bfull, W):
    logB = full['logB'].to_numpy(); apr = bfull['borrow_apr'].to_numpy()
    dB = np.diff(logB) - apr[1:] * DT_H; dS = full['net_mark'].to_numpy()[1:]
    rs = pd.Series(dB).rolling(W, min_periods=W // 2).corr(pd.Series(dS)).to_numpy()
    arr = np.zeros(len(full))                              # arr[o] uses dB,dS up to panel index o (causal)
    arr[1:] = np.nan_to_num(np.clip(rs, -0.9, 0.9), nan=0.0)
    return arr


def run(panels, mm, bm, tm, rBm, lo_key, eval_lo, eval_hi, bfull, W_rho, seed):
    rows = {'B': [], 'S': [], 'U': []}
    for i, mid in enumerate(J.DENSE):
        full, n_tr, n_val, net, psi, W = panels[mid]
        sup = dict(W=W, mm=mm, ca=v1b.fit_active(full, lo_key[mid], TE.CA_C[TE.DENSE[mid]]),
                   p0=v1d3.mix_resid(full, lo_key[mid], mm),
                   rtmin=float(full['ln_rt'].min()) - 0.5, rtmax=float(full['ln_rt'].max()) + 0.5)
        bor = J.borrow_market(mid, i, bm, tm, bfull[mid]); s_clust = TE.S_BEST[TE.DENSE[mid]]; rho = v1e.RHO_CHURN[TE.DENSE[mid]]
        ra = rho_series(full, bfull[mid], W_rho) if W_rho else np.zeros(len(full))
        rng = np.random.default_rng(seed + i)
        oB = {'B': [], 'S': [], 'U': []}; sB = {'B': [], 'S': [], 'U': []}; rused = []
        for o in range(eval_lo[mid], eval_hi[mid] - J.H, J.H):
            dB, dS = J.joint_origin(o, sup, bor, bm, rBm, s_clust, rho, net, full, bfull[mid], rng, rho_bs=float(ra[o]))
            yB = float(full['logB'].to_numpy()[o + J.H] - full['logB'].to_numpy()[o])
            yS = float(full['logS'].to_numpy()[o + J.H] - full['logS'].to_numpy()[o])
            sB['B'].append(dB); oB['B'].append(yB); sB['S'].append(dS); oB['S'].append(yS)
            sB['U'].append(dB - dS); oB['U'].append(yB - yS); rused.append(float(ra[o]))
        for k in ['B', 'S', 'U']:
            r = J.battery(oB[k], sB[k]); r['market'] = TE.DENSE[mid]; r['rho_used'] = np.mean(rused); rows[k].append(r)
    return rows


def show(tag, rows):
    print(f"\n==== {tag} ====")
    for k in ['U', 'S', 'B']:
        print(f"-- {k} --")
        for r in rows[k]:
            extra = f" rho_avg {r['rho_used']:+.3f}" if k == 'U' else ""
            print(f"  {r['market']:11s} CRPS {r['crps']:.4f} cov50/80/90 {r['cov50']:.2f}/{r['cov80']:.2f}/{r['cov90']:.2f} "
                  f"CI {r['ci']:.4f} bias {r['bias']:+.2f} PIT {r['pit_ks']:.3f}{extra}", flush=True)


def main():
    panels = {mid: TE.prep_all(mid) for mid in J.DENSE}
    mm_tr = TE.fit_pooled_mu_at(panels, {mid: panels[mid][1] for mid in J.DENSE})
    mm_tv = TE.fit_pooled_mu_at(panels, {mid: panels[mid][2] for mid in J.DENSE})
    tr, va, te = G.load('train'), G.load('validate'), G.load('test')
    bfull = {mid: pd.concat([tr[mid], va[mid], te[mid]], ignore_index=True).sort_values('hour').reset_index(drop=True) for mid in J.DENSE}
    for mid in J.DENSE:
        num = bfull[mid].select_dtypes(include=[np.number]).columns; bfull[mid][num] = bfull[mid][num].ffill().fillna(0.0)
    n_tr = {mid: panels[mid][1] for mid in J.DENSE}; n_val = {mid: panels[mid][2] for mid in J.DENSE}; N = {mid: len(panels[mid][0]) for mid in J.DENSE}
    bm_v, tm_v, rBmv, _ = J.borrow_fit(tr)
    trv = {mid: pd.concat([tr[mid], va[mid]], ignore_index=True) for mid in J.DENSE}
    bm_t, tm_t, rBmt, _ = J.borrow_fit(trv)

    for W_rho in [0, 168, 720]:
        tag = "NO COUPLING (baseline)" if W_rho == 0 else f"trailing-rho W={W_rho}"
        print(f"\n############### {tag} ###############")
        show(f"VAL ({tag})", run(panels, mm_tr, bm_v, tm_v, rBmv, n_tr, n_tr, n_val, bfull, W_rho, 7))
        show(f"TEST ({tag})", run(panels, mm_tv, bm_t, tm_t, rBmt, n_val, n_val, N, bfull, W_rho, 99))


if __name__ == '__main__':
    main()
