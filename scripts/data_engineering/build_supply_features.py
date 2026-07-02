"""Generate the SUPPLY-side feature/state panels -> data/supply_features/{train,validate,test}/<mid>.csv

Mirrors build_borrow_features.py (same upstream helpers, same per-market chronological 60/20/20 split,
same leakage controls) but the TARGET is the hourly NET log-supply move and the feature set is
expanded for the net-supply hurdle model (SUPPLY_DESIGN.md).

TARGET / DECOMPOSITION (what the model fits):
  net_mark   = sum signed xi over S+/S- in the hour (net Delta log S; telescoping approx)
  active     = 1[ |net_mark| > 1e-4 ]
  up         = 1[ net_mark > 0 ]   (defined on active hours; 0 elsewhere)
  is_tail    = 1[ |net_mark| > u_dir ], u_dir = q0.975 of TRAIN active |net| in that direction (leak-safe)

SUPPLY-SPECIFIC FEATURES added on top of the borrow state set:
  aave_apy, spread (= supply_apy - aave_apy, both fractions), d_spread_24h   <- top direction signal
  cnt_Sp/Sm, body_cnt_Sp/Sm, tail_cnt_Sp/Sm                                  <- supply txn activity / whales
  selfx_Sp/Sm_{1,6,24,168}h, own_act_30d_Sp/Sm                               <- supply self-excitation
  net_mom_24h, net_mom_168h                                                  <- own net-supply momentum (endo)
  xmkt_supply_apy_dev                                                        <- cross-market supply-yield dev
  (borrow channel counts cnt_Bp/Bm + selfx kept as cross-channel drivers: borrow pressure -> U -> supply)

TEST-ONLY (prefix xtest_, NOT for the free-run state — collateral size is endogenous and would need a
collateral generator out of scope; included so a regression test CAN be run, then excluded from the model):
  xtest_coll_usd_log, xtest_dcoll_24h

Leakage controls identical to borrow builder: train-only thresholds; rolling+shift(1) memory; backward
lags only; no winsor/zscore (done at model time on train stats); all rolling computed pre-split on the
full per-market timeline so val/test draw lags from their own real past.

Row alignment: every series is reindexed onto build_features' hour grid (unix-hour). aave is joined by
unix-hour key (aave Timestamp -> //3600*3600 unix), forward-filled within its native hourly cadence only.
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(HERE)
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA = PROJECT_DIR / 'data'
from intensity_v2 import build_features, channel_series  # noqa: E402
from body_intensity import body_counts  # noqa: E402
from load_marks import build_marks  # noqa: E402

OUT = DATA / 'supply_features'
FILTERED = DATA / 'market_hourly_filtered'
DECODED = DATA / 'decoded_data' / 'decoded_markets'
MARKETS = [f.replace('.parquet', '') for f in os.listdir(FILTERED) if f.endswith('.parquet')]
DENSE = {'0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64': 'cbBTC/USDC',
         '0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99': 'WBTC/USDT',
         '0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49': 'WBTC/USDC'}
LAGS = [1, 6, 24, 168]
ACT_30D = 720
PROTO_ACT_W = 168
SPLIT = (0.60, 0.20)
EPS = 1e-4
QSTAR = 0.975

# --- Aave external lending rate per LOAN TOKEN, aligned by unix-hour (DeFiLlama hourly; validated
# vs Aave-official daily: correct level, just noisier/more reactive — corr .90 USDC / .84 USDT). ---
def _load_aave(fname):
    d = pd.read_csv(fname); d.columns = ['ts', 'pct']
    d['hour'] = (pd.to_datetime(d['ts'], utc=True).astype('int64') // 10**9 // 3600 * 3600).astype('int64')
    d['pct'] = pd.to_numeric(d['pct'], errors='coerce')
    return (d.dropna(subset=['pct']).drop_duplicates('hour', keep='last').set_index('hour')['pct'] / 100.0)


AAVE_DIR = DATA / 'decoded_data' / 'aave_apy'
AAVE = {'USDC': _load_aave(AAVE_DIR / 'aave_apy_usdc.csv'),
        'USDT': _load_aave(AAVE_DIR / 'aave_apy_usdt.csv')}
USDC_ADDR = '0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48'
USDT_ADDR = '0xdac17f958d2ee523a2206206994597c13d831ec7'


def loan_key(mid):
    """USDC/USDT external-rate benchmark by the market's loan token (Ethereum mainnet)."""
    f = DECODED / f'{mid}.parquet'
    if not f.exists():
        return 'USDC'
    d = pd.read_parquet(f, columns=['event_name', 'loanToken_market'])
    cm = d[d['event_name'] == 'CreateMarket']
    addr = (str(cm['loanToken_market'].iloc[0]) if len(cm) else '').lower()
    return 'USDT' if addr == USDT_ADDR else 'USDC'  # USDC for USDC + other-stable fallback

# --- Morpho INCENTIVE APR (reward component only = api_net - api_native, from the FETCH; same granularity).
# Added as its own feature; native supply_apy is NOT modified/substituted. ---
INC_DIR = DATA / 'decoded_data' / 'market_incentives'


def load_incentive(mid, hrs):
    fp = INC_DIR / f'{mid}.csv'
    if not fp.exists():
        return np.zeros(len(hrs))
    d = pd.read_csv(fp)
    d['hour'] = (d['hour'] // 3600 * 3600).astype('int64')
    s = d.drop_duplicates('hour', keep='last').set_index('hour')['incentive_apr']
    # reward level is step-like/smooth: ffill across artifact-NaN gaps; leading (pre-program) -> 0
    return s.reindex(hrs).ffill().fillna(0.0).to_numpy()


def inception(mid):
    f = DECODED / f'{mid}.parquet'
    if not f.exists():
        return None
    d = pd.read_parquet(f, columns=['event_name', 'timestamp_unix'])
    cm = d[d['event_name'] == 'CreateMarket']
    return float(cm['timestamp_unix'].iloc[0]) if len(cm) else float(d['timestamp_unix'].min())


def net_series(mid, hrs):
    """hourly NET signed log-mark (sum over S+/S-) + per-channel signed sums, aligned to hrs."""
    fe, _ = build_marks(mid)
    out = {}
    for ch in ['S+', 'S-']:
        d = fe[fe['channel'] == ch]
        s = pd.Series(d['xi'].to_numpy(), index=d['hour'].to_numpy()).groupby(level=0).sum()
        out[ch] = s.reindex(hrs, fill_value=0.0).to_numpy()
    return out['S+'] + out['S-'], out['S+'], out['S-']


def base_panel(mid, inc_ts):
    f = build_features(mid); hrs = f['hour'].to_numpy(); T = len(hrs); tn = int(T * SPLIT[0])
    p = pd.DataFrame({'hour': hrs})
    # --- shared state set (same as borrow) ---
    for c in ['logB', 'logS', 'U', 'ln_rt', 'dist_kink', 'regime', 'avail_liq', 'borrow_apr',
              'supply_apy', 'oracle_div', 'coll_ret_1h', 'coll_ret_4h', 'coll_ret_24h']:
        p[c] = f[c].to_numpy()
    p['U_hi'] = np.maximum(f['U'] - 0.9, 0.0); p['U_lo'] = np.maximum(0.9 - f['U'], 0.0)
    p['abs_ret_24h'] = f['coll_ret_24h'].abs().to_numpy()
    lp = np.log(f['collateral_proxy_usd'].astype(float))
    p['dd_7d'] = (lp - lp.rolling(168, min_periods=1).max()).to_numpy()
    p['btc_vol_24h_log'] = np.log1p(f['btc_vol_24h'].to_numpy())
    p['gas_avg_log'] = np.log1p(f['gas_avg'].to_numpy()); p['gas_stress'] = f['gas_stress'].to_numpy()
    for c in ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']:
        p[c] = f[c].to_numpy()
    p['log_age'] = np.log1p(np.maximum(hrs - (inc_ts if inc_ts else hrs.min()), 0) / 3600.0)
    # --- cross-venue spread (top supply signal), benchmark = market's loan-token Aave rate ---
    lk = loan_key(mid)
    av = AAVE[lk].reindex(hrs).ffill().bfill().to_numpy()
    p['aave_apy'] = av
    p['aave_loan'] = lk
    p['spread'] = p['supply_apy'].to_numpy() - av
    p['d_spread_24h'] = pd.Series(p['spread']).diff(24).to_numpy()
    # incentive-only component of supply yield (reward APR); native supply_apy untouched
    p['incentive_apr'] = load_incentive(mid, hrs)
    # --- TARGET: net Delta log S + decomposition (train-only direction thresholds) ---
    net, sp, sm = net_series(mid, hrs)
    p['s_plus'] = sp; p['s_minus'] = sm; p['net_mark'] = net
    act = np.abs(net) > EPS
    up = net > 0
    net_tr = net[:tn]; act_tr = np.abs(net_tr) > EPS
    up_mag_tr = net_tr[act_tr & (net_tr > 0)]
    dn_mag_tr = -net_tr[act_tr & (net_tr < 0)]
    u_up = np.quantile(up_mag_tr, QSTAR) if len(up_mag_tr) >= 30 else np.inf
    u_dn = np.quantile(dn_mag_tr, QSTAR) if len(dn_mag_tr) >= 30 else np.inf
    is_tail = (act & up & (net > u_up)) | (act & ~up & (-net > u_dn))
    p['active'] = act.astype(int)
    p['up'] = np.where(act, up.astype(int), 0)
    p['is_tail'] = is_tail.astype(int)
    # --- own net-supply momentum (endogenous; recompute in sim) ---
    ns = pd.Series(net)
    p['net_mom_24h'] = ns.rolling(24, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    p['net_mom_168h'] = ns.rolling(168, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    # --- per-channel counts (body/tail) + self-excitation: SUPPLY and BORROW channels ---
    fe, _ = build_marks(mid)
    for ch, tag in [('S+', 'Sp'), ('S-', 'Sm'), ('B+', 'Bp'), ('B-', 'Bm')]:
        bcnt, _ = body_counts(mid, ch, hrs, tn)
        tcnt, _, _ = channel_series(mid, ch, hrs, tn)
        p[f'body_cnt_{tag}'] = bcnt.astype(int); p[f'tail_cnt_{tag}'] = tcnt.astype(int)
        allc = pd.Series(1, index=fe[fe['channel'] == ch]['hour'].to_numpy()).groupby(level=0).sum() \
                 .reindex(hrs, fill_value=0).to_numpy()
        p[f'cnt_{tag}'] = allc.astype(int)
        s = pd.Series(allc)
        for L in LAGS:
            p[f'selfx_{tag}_{L}h'] = np.log1p(s.rolling(L, min_periods=1).sum().shift(1).fillna(0).to_numpy())
        p[f'own_act_30d_{tag}'] = np.log1p(s.rolling(ACT_30D, min_periods=48).sum().shift(1).to_numpy())
    # --- own-market slow log-TVL growth ---
    logS_s = p['logS']
    p['dlogS_7d'] = (logS_s - logS_s.shift(168)).to_numpy()
    p['dlogS_30d'] = (logS_s - logS_s.shift(ACT_30D)).to_numpy()
    # --- TEST-ONLY collateral (endogenous; NOT a free-run state feature) ---
    coll_usd = (f['collateral'].astype(float) * f['collateral_proxy_usd'].astype(float))
    p['xtest_coll_usd_log'] = np.log1p(coll_usd.to_numpy())
    p['xtest_dcoll_24h'] = pd.Series(np.log1p(coll_usd)).diff(24).to_numpy()
    return p


def main():
    incs = {m: inception(m) for m in MARKETS}
    panels = {m: base_panel(m, incs[m]) for m in MARKETS}
    allhours = sorted(set().union(*[set(p['hour']) for p in panels.values()]))
    U_wide = pd.DataFrame(index=allhours); SA_wide = pd.DataFrame(index=allhours)
    TVL_wide = pd.DataFrame(index=allhours); ACT_wide = pd.DataFrame(index=allhours)
    for m, p in panels.items():
        pi = p.set_index('hour')
        U_wide[m] = pi['U'].reindex(allhours)
        SA_wide[m] = pi['supply_apy'].reindex(allhours)
        TVL_wide[m] = np.exp(pi['logS']).reindex(allhours)
        ACT_wide[m] = (pi['cnt_Sp'] + pi['cnt_Sm']).reindex(allhours)
    Usum = U_wide.sum(axis=1, skipna=True); Ucnt = U_wide.notna().sum(axis=1)
    SAsum = SA_wide.sum(axis=1, skipna=True)
    proto_logTVL = np.log(TVL_wide.sum(axis=1, skipna=True).replace(0, np.nan))
    proto_act_168h = np.log1p(ACT_wide.sum(axis=1, skipna=True)
                              .rolling(PROTO_ACT_W, min_periods=24).sum().shift(1))
    for m, p in panels.items():
        idx = p['hour'].to_numpy()
        n_peers = (Ucnt.reindex(idx).to_numpy() - 1)
        u_others = (Usum.reindex(idx).to_numpy() - p['U'].to_numpy()) / np.maximum(n_peers, 1)
        sa_others = (SAsum.reindex(idx).to_numpy() - p['supply_apy'].to_numpy()) / np.maximum(n_peers, 1)
        p['n_peers'] = n_peers.astype(int)
        p['xmkt_U_dev'] = np.where(n_peers > 0, p['U'].to_numpy() - u_others, 0.0)
        p['xmkt_supply_apy_dev'] = np.where(n_peers > 0, p['supply_apy'].to_numpy() - sa_others, 0.0)
        p['proto_logTVL'] = proto_logTVL.reindex(idx).to_numpy()
        p['proto_act_168h'] = proto_act_168h.reindex(idx).to_numpy()
        p['datetime'] = pd.to_datetime(idx, unit='s')
    for sub in ['train', 'validate', 'test']:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    report = []
    for m, p in panels.items():
        p = p.sort_values('hour').reset_index(drop=True); n = len(p)
        n_tr = int(n * SPLIT[0]); n_va = int(n * (SPLIT[0] + SPLIT[1]))
        segs = {'train': p.iloc[:n_tr], 'validate': p.iloc[n_tr:n_va], 'test': p.iloc[n_va:]}
        for sub, seg in segs.items():
            seg.to_csv(OUT / sub / f'{m}.csv', index=False)
        nm = DENSE.get(m, 'other')
        report.append((nm, m[:10], n, n_tr, n_va - n_tr, n - n_va,
                       int(p['active'].sum()), f"{p['active'].mean():.0%}",
                       int(p['is_tail'].sum()), int(p['cnt_Sp'].sum()), int(p['cnt_Sm'].sum())))
    cols = list(panels[MARKETS[0]].columns)
    man = ['# supply_features panels — manifest', '',
           f'- {len(MARKETS)} markets; split 60/20/20 per-market chronological (train/validate/test).',
           f'- {len(cols)} columns. Transforms applied, NOT z-scored/winsorized (done at model time on train).',
           '- TARGET = net_mark (net Delta log S); decomposition active/up/is_tail (train-only dir thresholds).',
           '- aave/spread aligned by unix-hour; xtest_* = collateral (endogenous, TEST-ONLY, not free-run state).', '',
           '## columns', '', ', '.join(cols), '',
           '## per-market rows / activity',
           '| market | id | rows | train | val | test | n_active | %act | n_tail | n_Sp evt | n_Sm evt |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in report:
        man.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    man += ['', 'Dense supply targets: cbBTC/USDC, WBTC/USDC, WBTC/USDT (+ bf02d6c6, e4cfbee9 viable). '
            'ba3ba077, 461da967 sparse. aave_apy = loan-token Aave rate (USDC or USDT per aave_loan), '
            'DeFiLlama hourly (validated vs Aave-official daily: correct, noisier). incentive_apr = Morpho '
            'reward-only APR (net-native from API fetch); native supply_apy unchanged. All Ethereum mainnet.']
    with open(OUT / 'MANIFEST.md', 'w') as fh:
        fh.write('\n'.join(man))
    print('\n'.join(man[:6])); print('\ncolumns:', len(cols)); print('\n'.join(man[man.index('| market | id | rows | train | val | test | n_active | %act | n_tail | n_Sp evt | n_Sm evt |'):]))
    print(f'\nWrote panels to {OUT}/(train|validate|test)/ and MANIFEST.md')


if __name__ == '__main__':
    main()
