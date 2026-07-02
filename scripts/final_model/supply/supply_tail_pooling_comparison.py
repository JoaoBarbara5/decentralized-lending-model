"""Supply tail GPD pooling comparison.

Compares directional supply residual tail GPD specifications:
  A: common xi, common beta within direction across markets
  B: common xi, market-specific beta within direction
  C: market-specific xi, market-specific beta

Uses train exceedances from residual innovations after scale and pooled mu. Test untouched.
Artifacts written to supply_tail_pooling_out/.
"""
from __future__ import annotations

import json
from pathlib import Path
import importlib.util
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import genpareto, chi2

HERE = Path(__file__).resolve().parent
OUT = HERE / "supply_tail_pooling_out"
BASE_SCRIPT = HERE / "supply_innovation_law_diagnostics.py"
MC_B = 10000
SEED = 12345


def load_base():
    spec = importlib.util.spec_from_file_location("supply_innovation_law_diagnostics", BASE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def ad_uniform_stat(p: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12))
    n = len(x)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(x) + np.log(1 - x[::-1]))))


def ad_mc_p(p: np.ndarray, B: int = MC_B, seed: int = SEED):
    p = np.asarray(p, float); p = p[np.isfinite(p)]
    obs = ad_uniform_stat(p)
    rng = np.random.default_rng(seed)
    sims = np.array([ad_uniform_stat(rng.random(len(p))) for _ in range(B)])
    return obs, float((np.sum(sims >= obs) + 1) / (B + 1))


def gpd_nll(excesses: list[np.ndarray], xi: float, betas: list[float]) -> float:
    if any(b <= 0 or not np.isfinite(b) for b in betas) or not np.isfinite(xi):
        return np.inf
    total = 0.0
    for e, beta in zip(excesses, betas):
        e = np.asarray(e, float)
        if len(e) == 0:
            continue
        z = 1 + xi * e / beta
        if np.any(z <= 0):
            return np.inf
        if abs(xi) < 1e-8:
            ll = -np.log(beta) - e / beta
        else:
            ll = -np.log(beta) - (1 / xi + 1) * np.log(z)
        total -= float(np.sum(ll))
    return total


def fit_common_xi_common_beta(excesses):
    all_e = np.concatenate(excesses)
    xi0, _, b0 = genpareto.fit(all_e, floc=0.0)
    def obj(theta):
        xi = theta[0]
        beta = np.exp(theta[1])
        return gpd_nll(excesses, xi, [beta] * len(excesses))
    res = minimize(obj, [xi0, np.log(max(b0, 1e-6))], method="Nelder-Mead", options={"maxiter": 20000})
    xi = float(res.x[0]); beta = float(np.exp(res.x[1]))
    return xi, [beta] * len(excesses), -float(res.fun), bool(res.success)


def fit_common_xi_market_beta(excesses):
    all_e = np.concatenate(excesses)
    xi0, _, b0 = genpareto.fit(all_e, floc=0.0)
    b_starts = []
    for e in excesses:
        try:
            _, _, b = genpareto.fit(e, floc=0.0)
        except Exception:
            b = np.mean(e)
        b_starts.append(max(float(b), 1e-6))
    def obj(theta):
        xi = theta[0]
        betas = list(np.exp(theta[1:]))
        return gpd_nll(excesses, xi, betas)
    res = minimize(obj, [xi0] + list(np.log(b_starts)), method="Nelder-Mead", options={"maxiter": 40000})
    xi = float(res.x[0]); betas = list(np.exp(res.x[1:]))
    return xi, [float(b) for b in betas], -float(res.fun), bool(res.success)


def fit_market_xi_market_beta(excesses):
    xis=[]; betas=[]; ll=0.0; ok=True
    for e in excesses:
        xi, _, beta = genpareto.fit(e, floc=0.0)
        xis.append(float(xi)); betas.append(float(beta))
        nll = gpd_nll([e], xi, [beta])
        ll += -nll
    return xis, betas, float(ll), ok


def pit_for_model(excesses, xis, betas):
    pits=[]
    if np.isscalar(xis):
        xis=[float(xis)]*len(excesses)
    for e, xi, beta in zip(excesses, xis, betas):
        pits.extend(genpareto.cdf(e, xi, loc=0.0, scale=beta))
    return np.clip(np.array(pits), 1e-12, 1-1e-12)


def simple_latex(df):
    lines=[r"\begin{tabular}{llrrrrrr}",r"\toprule",
           r"Direction & Model & logLik & LR p vs A & LR p vs B & AD $A^2$ & AD $p$ & $n$ \\",r"\midrule"]
    for _,r in df.iterrows():
        pA='' if pd.isna(r['lr_p_vs_A']) else ('<0.001' if r['lr_p_vs_A']<0.001 else f"{r['lr_p_vs_A']:.3f}")
        pB='' if pd.isna(r['lr_p_vs_B']) else ('<0.001' if r['lr_p_vs_B']<0.001 else f"{r['lr_p_vs_B']:.3f}")
        lines.append(f"{r['direction']} & {r['model']} & {r['loglik']:.2f} & {pA} & {pB} & {r['ad_A2']:.3f} & {r['ad_p']:.3f} & {int(r['n'])} \\")
    lines += [r"\bottomrule",r"\end{tabular}",""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_base()
    panels = base.build_panels()

    rows=[]; param_rows=[]
    for direction in ['+', '-']:
        markets=[]; excesses=[]; thresholds=[]
        for market,d in panels.items():
            train_n=d['train_n']; active=d['active']; eps0=d['eps0']
            train_active=active.copy(); train_active[train_n:]=False
            u_up,u_dn=base.classify_thresholds(eps0[train_active])
            if direction=='+':
                vals=eps0[train_active & (eps0>0)]; u=u_up
            else:
                vals=-eps0[train_active & (eps0<0)]; u=u_dn
            e=vals[vals>u]-u
            markets.append(market); excesses.append(np.asarray(e,float)); thresholds.append(u)

        xiA,bA,llA,okA=fit_common_xi_common_beta(excesses)
        xiB,bB,llB,okB=fit_common_xi_market_beta(excesses)
        xiC,bC,llC,okC=fit_market_xi_market_beta(excesses)
        specs=[('A_common_xi_common_beta', xiA, bA, llA, okA), ('B_common_xi_market_beta', xiB, bB, llB, okB), ('C_market_xi_market_beta', xiC, bC, llC, okC)]
        lr_AB=2*(llB-llA); p_AB=chi2.sf(lr_AB, df=len(markets)-1)
        lr_BC=2*(llC-llB); p_BC=chi2.sf(lr_BC, df=len(markets)-1)
        for name,xi,betas,ll,ok in specs:
            pits=pit_for_model(excesses, xi, betas)
            A2,pad=ad_mc_p(pits, seed=SEED + len(rows))
            rows.append({
                'direction': f'S{direction}', 'model': name, 'loglik': ll,
                'lr_AB': lr_AB if name=='B_common_xi_market_beta' else np.nan,
                'lr_p_vs_A': p_AB if name=='B_common_xi_market_beta' else np.nan,
                'lr_BC': lr_BC if name=='C_market_xi_market_beta' else np.nan,
                'lr_p_vs_B': p_BC if name=='C_market_xi_market_beta' else np.nan,
                'ad_A2': A2, 'ad_p': pad, 'n': len(pits), 'success': ok,
            })
            xis=[xi]*len(markets) if np.isscalar(xi) else xi
            for m,u,e,xx,bb in zip(markets,thresholds,excesses,xis,betas):
                param_rows.append({'direction':f'S{direction}','model':name,'market':m,'u':u,'n_tail':len(e),'xi':xx,'beta':bb})

    res=pd.DataFrame(rows); params=pd.DataFrame(param_rows)
    res.to_csv(OUT/'supply_tail_pooling_model_comparison.csv',index=False)
    params.to_csv(OUT/'supply_tail_pooling_parameters.csv',index=False)
    (OUT/'supply_tail_pooling_model_comparison_latex.tex').write_text(simple_latex(res),encoding='utf-8')
    config={'fit_split':'train only','tail_quantile':base.Q_TAIL,'models':{'A':'common xi/common beta per direction','B':'common xi/per-market beta per direction','C':'per-market xi/per-market beta'},'lr_tests':'A vs B tests shared beta; B vs C tests shared xi given market beta','mc_B':MC_B}
    (OUT/'supply_tail_pooling_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Wrote',OUT)
    print('\nMODEL COMPARISON')
    print(res.to_string(index=False))
    print('\nPARAMETERS')
    print(params.to_string(index=False))

if __name__=='__main__':
    main()
