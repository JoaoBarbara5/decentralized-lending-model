"""Generate the borrow-side feature/state panels -> data/borrow_features/{train,validate,test}/<mid>.csv

Superset of build_panel.py: identical EXISTING features (same upstream helpers) PLUS 5 slow
structural drivers that target the train->val borrow-level drift the post-hoc c_t currently patches:
    dlogS_7d, dlogS_30d                 (own-market log-TVL growth, 7d / 30d)
    own_act_30d_Bp, own_act_30d_Bm      (own-market trailing-30d per-channel activity, log1p)
    proto_logTVL                        (log total TVL across all 7 markets, contemporaneous)
    proto_act_168h                      (log1p total trailing-168h borrow activity across markets)

Split: per-market chronological 60/20/20 (train/validate/test), one CSV per market id, separate dirs.

Leakage controls (the point of "use proper intervals"):
  - body/tail threshold u = Q=0.97 quantile of |xi| computed on the TRAIN fraction of the hour grid
    ONLY (tn = int(T*0.60)); identical for body_counts and channel_series so u_count == u_mark.
  - every memory feature (selfx_*, own_act_30d_*, proto_act_168h) is a rolling sum then .shift(1)
    => strictly PAST; the current hour's own count never enters its own feature.
  - returns / drawdown / dlogS_* use backward diffs/lags only (.diff / .shift(+k)).
  - NO winsorization and NO z-scoring here: raw transformed values are stored. Both are applied at
    MODEL fit time on TRAIN-only stats (path_validate.winsor_bounds + StandardScaler). Keeping them
    out of the panel is what makes the panel reusable across train windows without re-leaking.
  - all rolling/lag features are computed on the FULL per-market timeline BEFORE the split, so
    validation/test rows draw their lags from their own real past (the train tail) -> no future
    leakage and no cold-start gaps at the split boundary.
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

OUT = DATA / 'borrow_features'
FILTERED = DATA / 'market_hourly_filtered'
DECODED = DATA / 'decoded_data' / 'decoded_markets'
MARKETS = [f.replace('.parquet', '') for f in os.listdir(FILTERED) if f.endswith('.parquet')]
DENSE = {'0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64': 'cbBTC/USDC',
         '0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99': 'WBTC/USDT',
         '0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49': 'WBTC/USDC'}
LAGS = [1, 6, 24, 168]
ACT_30D = 720      # 30d trailing-activity window (own_act_30d)
PROTO_ACT_W = 168  # 7d trailing protocol-activity window (proto_act_168h)
SPLIT = (0.60, 0.20)  # train, validate; rest test


def inception(mid):
    f = DECODED / f'{mid}.parquet'
    if not f.exists():
        return None
    d = pd.read_parquet(f, columns=['event_name', 'timestamp_unix'])
    cm = d[d['event_name'] == 'CreateMarket']
    return float(cm['timestamp_unix'].iloc[0]) if len(cm) else float(d['timestamp_unix'].min())


def base_panel(mid, inc_ts):
    """Hourly engineered features (no cross-market yet) + per-channel counts, self-excitation,
    and the own-market slow structural drivers. Computed on the full timeline (pre-split)."""
    f = build_features(mid); hrs = f['hour'].to_numpy(); T = len(hrs); tn = int(T * SPLIT[0])
    p = pd.DataFrame({'hour': hrs})
    # size / state (straight from build_features)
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
    # per-channel counts (body/tail) + self-excitation from ALL events
    fe, _ = build_marks(mid)
    for ch, tag in [('B+', 'Bp'), ('B-', 'Bm')]:
        bcnt, u = body_counts(mid, ch, hrs, tn)
        tcnt, _, _ = channel_series(mid, ch, hrs, tn)
        p[f'body_cnt_{tag}'] = bcnt.astype(int); p[f'tail_cnt_{tag}'] = tcnt.astype(int)
        allc = pd.Series(1, index=fe[fe['channel'] == ch]['hour'].to_numpy()).groupby(level=0).sum() \
                 .reindex(hrs, fill_value=0).to_numpy()
        p[f'cnt_{tag}'] = allc.astype(int)
        s = pd.Series(allc)
        for L in LAGS:
            p[f'selfx_{tag}_{L}h'] = np.log1p(s.rolling(L, min_periods=1).sum().shift(1).fillna(0).to_numpy())
        # slow per-channel activity level (30d), strictly past
        p[f'own_act_30d_{tag}'] = np.log1p(s.rolling(ACT_30D, min_periods=48).sum().shift(1).to_numpy())
    # own-market log-TVL growth (state-vs-lagged-state; backward only)
    logS_s = p['logS']
    p['dlogS_7d'] = (logS_s - logS_s.shift(168)).to_numpy()
    p['dlogS_30d'] = (logS_s - logS_s.shift(ACT_30D)).to_numpy()
    return p


def main():
    incs = {m: inception(m) for m in MARKETS}
    panels = {m: base_panel(m, incs[m]) for m in MARKETS}
    allhours = sorted(set().union(*[set(p['hour']) for p in panels.values()]))
    # cross-market peer deviations: contemporaneous peer mean (excl self)
    U_wide = pd.DataFrame(index=allhours); A_wide = pd.DataFrame(index=allhours)
    # protocol-wide slow drivers: total TVL and trailing-168h activity across ALL markets
    TVL_wide = pd.DataFrame(index=allhours); ACT_wide = pd.DataFrame(index=allhours)
    for m, p in panels.items():
        pi = p.set_index('hour')
        U_wide[m] = pi['U'].reindex(allhours)
        A_wide[m] = pi['borrow_apr'].reindex(allhours)
        TVL_wide[m] = np.exp(pi['logS']).reindex(allhours)
        ACT_wide[m] = (pi['cnt_Bp'] + pi['cnt_Bm']).reindex(allhours)
    Usum = U_wide.sum(axis=1, skipna=True); Ucnt = U_wide.notna().sum(axis=1)
    Asum = A_wide.sum(axis=1, skipna=True); Acnt = A_wide.notna().sum(axis=1)
    proto_logTVL = np.log(TVL_wide.sum(axis=1, skipna=True).replace(0, np.nan))
    proto_act_168h = np.log1p(ACT_wide.sum(axis=1, skipna=True)
                              .rolling(PROTO_ACT_W, min_periods=24).sum().shift(1))
    for m, p in panels.items():
        idx = p['hour'].to_numpy()
        n_peers = (Ucnt.reindex(idx).to_numpy() - 1)
        u_others = (Usum.reindex(idx).to_numpy() - p['U'].to_numpy()) / np.maximum(n_peers, 1)
        a_others = (Asum.reindex(idx).to_numpy() - p['borrow_apr'].to_numpy()) / np.maximum(n_peers, 1)
        p['n_peers'] = n_peers.astype(int)
        p['xmkt_U_dev'] = np.where(n_peers > 0, p['U'].to_numpy() - u_others, 0.0)
        p['xmkt_apr_dev'] = np.where(n_peers > 0, p['borrow_apr'].to_numpy() - a_others, 0.0)
        p['proto_logTVL'] = proto_logTVL.reindex(idx).to_numpy()
        p['proto_act_168h'] = proto_act_168h.reindex(idx).to_numpy()
        p['datetime'] = pd.to_datetime(idx, unit='s')
    # split + save
    for sub in ['train', 'validate', 'test']:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    report = []
    for m, p in panels.items():
        p = p.sort_values('hour').reset_index(drop=True); n = len(p)
        n_tr = int(n * SPLIT[0]); n_va = int(n * (SPLIT[0] + SPLIT[1]))
        segs = {'train': p.iloc[:n_tr], 'validate': p.iloc[n_tr:n_va], 'test': p.iloc[n_va:]}
        for sub, seg in segs.items():
            seg.to_csv(OUT / sub / f'{m}.csv', index=False)
        nm = DENSE.get(m, 'other'); inc = pd.to_datetime(incs[m], unit='s').date() if incs[m] else '?'
        report.append((nm, m[:10], n, n_tr, n_va - n_tr, n - n_va, str(inc),
                       int(p['cnt_Bp'].sum()), int(p['cnt_Bm'].sum())))
    cols = list(panels[MARKETS[0]].columns)
    man = ['# borrow_features panels — manifest', '',
           f'- {len(MARKETS)} markets; split 60/20/20 per-market chronological (train/validate/test).',
           f'- {len(cols)} columns. Transforms applied, NOT z-scored/winsorized (do that at model time on train).',
           '- Superset of borrow_final: adds dlogS_7d, dlogS_30d, own_act_30d_{Bp,Bm}, proto_logTVL, proto_act_168h.', '',
           '## columns', '', ', '.join(cols), '',
           '## per-market rows & inception', '',
           '| market | id | rows | train | val | test | inception | n_Bp evt | n_Bm evt |',
           '|---|---|---|---|---|---|---|---|---|']
    for r in report:
        man.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    man += ['', 'Dense (primary borrow targets): cbBTC/USDC, WBTC/USDT, WBTC/USDC. Others = cross-market reference / sparse-borrow.']
    (OUT).mkdir(parents=True, exist_ok=True)
    with open(OUT / 'MANIFEST.md', 'w') as fh:
        fh.write('\n'.join(man))
    print('\n'.join(man)); print(f'\nWrote panels to {OUT}/(train|validate|test)/ and MANIFEST.md')


if __name__ == '__main__':
    main()
