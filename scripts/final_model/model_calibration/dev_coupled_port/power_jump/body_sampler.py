"""Approach 2 — Step 2c: EMPIRICAL body mark sampler (semiparametric, McNeil-Frey POT).

The body of the per-event log-mark |xi| (below the EVT threshold u=q0.97) is sampled DIRECTLY
from observed marks — no parametric law (body_fit.py rejected lognormal/gamma/Weibull, KS p=0).
Tail (>=u) stays parametric GPD (gpd_fit.json: pooled shape + per-market scale).

This module exposes the sampler + per-channel data; body_sampler_test.py runs the OOS check.

Sampler = inverse-ECDF / bootstrap from a TRAILING WINDOW of observed body marks (rolling
re-calibration handles non-stationarity; the empirical body re-anchors for free). If the
trailing pool is thin (<MIN_POOL), it expands backward (uses all marks up to t).
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(HERE)
from intensity_v2 import build_features, DENSE, DEV, Q, TRAIN_FRAC  # noqa: E402
from load_marks import build_marks  # noqa: E402

RESULTS = Path(HERE) / 'results'
MIN_POOL = 40
SIGN = {'B+': +1, 'B-': -1, 'S+': +1, 'S-': -1}


def gpd_params():
    with open(RESULTS / 'gpd_fit.json') as f:
        return json.load(f)


def channel_data(mid, ch):
    """Per-event marks + per-hour observed counts/sums on the feature hour-grid.

    Returns dict:
      hours        : full hour grid (int64, sorted)
      tn           : train cutoff index on the grid (70%)
      u            : train q0.97 threshold on |xi|
      ev_h, ev_mag : per-event hour + |xi| (sorted by hour), ALL events
      ev_body      : boolean (|xi|<u) per event
      n_body,n_tail: per-hour body/tail counts on the grid
      obs_body,obs_tail,obs_tot : per-hour signed sums (body / tail / total)
    """
    f = build_features(mid); hours = f['hour'].to_numpy()
    T = len(hours); tn = int(T * TRAIN_FRAC)
    fe, _ = build_marks(mid); d = fe[fe['channel'] == ch].sort_values('hour')
    ev_h = d['hour'].to_numpy(); xi = d['xi'].to_numpy(); mag = np.abs(xi)
    htr = set(hours[:tn].tolist()); m_tr = np.array([h in htr for h in ev_h])
    u = float(np.quantile(mag[m_tr], Q)) if m_tr.sum() > 50 else float(np.quantile(mag, Q))
    is_body = mag < u
    sgn = SIGN[ch]

    def per_hour(mask_vals, agg='sum'):
        s = pd.Series(mask_vals, index=ev_h).groupby(level=0)
        s = s.sum() if agg == 'sum' else s.count()
        return s.reindex(hours, fill_value=0.0).to_numpy()

    n_body = per_hour(is_body.astype(float))
    n_tail = per_hour((~is_body).astype(float))
    obs_body = per_hour(np.where(is_body, sgn * mag, 0.0))
    obs_tail = per_hour(np.where(~is_body, sgn * mag, 0.0))
    obs_tot = obs_body + obs_tail
    return dict(hours=hours, tn=tn, u=u, ev_h=ev_h, ev_mag=mag, ev_body=is_body,
                n_body=n_body.astype(int), n_tail=n_tail.astype(int),
                obs_body=obs_body, obs_tail=obs_tail, obs_tot=obs_tot, sign=sgn)


class EmpiricalBody:
    """Trailing-window bootstrap sampler of body magnitudes (|xi|<u)."""

    def __init__(self, ev_h, ev_mag, ev_body):
        keep = ev_body
        self.h = ev_h[keep]                 # sorted by hour (ev_* already sorted)
        self.mag = ev_mag[keep]

    def pool(self, t, W):
        """Body magnitudes observed in [t-W, t). W in HOURS; grid t in epoch seconds.
        Expands backward if < MIN_POOL."""
        hi = np.searchsorted(self.h, t, side='left')
        if W is None:                       # static: all marks strictly before t
            lo = 0
        else:
            lo = np.searchsorted(self.h, t - W * 3600, side='left')
        if hi - lo < MIN_POOL:              # expand backward
            lo = max(0, hi - MIN_POOL * 4)
        return self.mag[lo:hi]

    def sample(self, t, W, n, K, rng):
        """Return (K, n) magnitudes bootstrapped from the trailing pool at t."""
        if n == 0:
            return np.zeros((K, 0))
        p = self.pool(t, W)
        if len(p) == 0:
            p = self.mag[:1] if len(self.mag) else np.array([0.0])
        return rng.choice(p, size=(K, n), replace=True)
