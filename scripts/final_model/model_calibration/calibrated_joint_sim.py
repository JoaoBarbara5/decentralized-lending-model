#!/usr/bin/env python3
"""Premature joint borrow+supply simulator.

This joins the current standalone borrow and supply specifications before the
path-level corrections are introduced/refit. It is intentionally explicit about
which features are self-fed and which are teacher-forced from the known future
feature path.

Default mode is a dry-run/audit. Use --run to actually simulate.

Important scope:
  * Borrow: B+/B- body NB-GLM + 4w c_t; tail Poisson pooled + 4w c_t;
    body empirical rolling pool frozen at forecast origin; pooled-xi GPD tails.
  * Supply: Bernoulli activity GLM; active scale psi from trailing active median;
    pooled Ridge conditional location; trailing direction probability; empirical
    body residual pool frozen at forecast origin; market/direction-specific GPD
    tails; supply accrual is added in the market-state update.
  * Not included here: supply path corrections (latent clustering multiplier,
    churn rho, drift re-anchor, borrow/supply coupling correction). Those belong
    to the later path-calibrated model.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import genpareto, nbinom, kstest
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
DATA = REPO / "data"
OUT = SCRIPT_DIR / "path_level_calibration_out"
OUT.mkdir(exist_ok=True)

MARKETS = [
    "0x64d65c9a2d91c36d56fbc42d69e979335320169b3df63bf92789e2c8883fcc64",  # CBBTC/USDC
    "0xa921ef34e2fc7a27ccc50ae7e4b154e16c9799d3387076c421423ef52ac4df99",  # WBTC/USDT
    "0x3a85e619751152991742810df6ec69ce473daef99e28a64ab2340d7b7ccfee49",  # WBTC/USDC
]
ORDER = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]

# Morpho adaptive-curve constants used throughout the study.
U_TARGET = 0.90
KD = 4.0
SPEED = 50.0
DT = 1.0 / 8760.0
SPY = 31_536_000.0
RT_MIN, RT_MAX = np.log(1e-16), np.log(1e-4)
EPS = 1e-12
# Dev supply model treats tiny net marks as inactive/noise when defining activity, scale, and residual pools.
# Keep EPS for numerical guards only; use SUPPLY_ACTIVE_EPS for supply event/activity logic.
SUPPLY_ACTIVE_EPS = 1e-4

# Current premature-join windows.
H = 24
K = 150
BORROW_CT_BODY_W = 672       # 4 weeks
BORROW_CT_TAIL_W = 672       # 4 weeks
BORROW_BODY_MARK_W = 336     # current borrow body mark window used in dev/final borrow
SUPPLY_SCALE_W = 168         # default scale window
SUPPLY_SCALE_W_BY_MARKET: dict[str, int] | None = {"CBBTC/USDC": 168, "WBTC/USDT": 336, "WBTC/USDC": 168}
SUPPLY_DIRECTION_W = 72      # current direct-validation winner retained for now
SUPPLY_BODY_MARK_W = 72      # current direct-validation winner retained for now
SUPPLY_TAIL_Q = 0.975
PCLIP = 1e-5
BORROW_EVENTS_CACHE = None
MAX_BORROW_COUNT_MEAN = 1_000.0  # dev-equivalent intensity cap
MAX_BORROW_COUNT_SAMPLE = 1_000_000
BORROW_BODY_ALPHA = 0.01
BORROW_TAIL_ALPHA = 0.10
BORROW_R_BM = 1.0
BORROW_USE_TAIL_GLM = False
INCLUDE_SUPPLY_ACCRUAL = True

# Borrow feature groups. This mirrors the corrected borrow script (borrow_features only).
EXOG_B = ["coll_ret_1h", "coll_ret_4h", "coll_ret_24h", "abs_ret_24h", "dd_7d", "btc_vol_24h_log",
          "oracle_div", "gas_avg_log", "gas_stress"]
STATE_B = ["U", "U_hi", "U_lo", "avail_liq", "ln_rt", "dist_kink", "regime"]
STRUCT_B = ["logS", "log_age", "xmkt_U_dev", "xmkt_apr_dev", "n_peers"]
TIME = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
SLOW_B = ["dlogS_7d", "dlogS_30d", "proto_logTVL", "proto_act_168h"]
SELFX_LAGS = [1, 6, 24, 168]
NOSCALE_B = {"U_hi", "U_lo", "regime", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "mkt1", "mkt2"}
WINSOR_B = ["coll_ret_1h", "coll_ret_4h", "coll_ret_24h", "abs_ret_24h"]

# Supply standalone specification.
SUPPLY_GATE_FEATURES = ["proto_logTVL", "log_age", "spread", "incentive_apr", "btc_vol_24h_log", "U", "act_24h"]
SUPPLY_GATE_C = {"CBBTC/USDC": 0.3, "WBTC/USDT": 0.3, "WBTC/USDC": 1.0}
SUPPLY_MU_FEATURES = [
    "eps_lag1", "nm6_norm", "spread", "incentive_apr", "U", "U_hi", "ln_rt",
    "log_age", "proto_logTVL", "proto_act_168h", "btc_vol_24h_log", "dd_7d",
]
SUPPLY_RIDGE_ALPHA = 5.0

# These are the columns that are dynamically overwritten during simulation.
RECOMPUTED_FEATURES = {
    "shared_state": ["logB", "logS", "U", "U_hi", "U_lo", "avail_liq", "dist_kink", "regime", "ln_rt", "borrow_apr", "supply_apy"],
    "irm_accounting": ["borrow_accrual", "supply_accrual", "rt_next"],
    "borrow_only": [
        "xmkt_U_dev", "xmkt_apr_dev", "selfx_Bp_1h", "selfx_Bp_6h", "selfx_Bp_24h", "selfx_Bp_168h",
        "selfx_Bm_1h", "selfx_Bm_6h", "selfx_Bm_24h", "selfx_Bm_168h", "own_act_30d_Bp", "own_act_30d_Bm",
        "dlogS_7d", "dlogS_30d",
    ],
    "supply_only": ["spread", "act_24h", "psi", "eps_lag1", "nm6_norm", "p_up_trailing"],
}
TEACHER_FORCED_FEATURES = {
    "exogenous_market_paths": [
        "oracle_div", "coll_ret_1h", "coll_ret_4h", "coll_ret_24h", "abs_ret_24h", "dd_7d", "btc_vol_24h_log",
        "gas_avg_log", "gas_stress", "aave_apy", "aave_loan", "incentive_apr", "proto_logTVL", "proto_act_168h",
        "log_age", "n_peers", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    ],
    "frozen_origin_components": [
        "borrow body empirical mark pools", "supply residual body empirical pools", "borrow/supply GPD parameters",
        "tail/body thresholds", "outside Aave leg used in spread baseline",
    ],
}


def selfx_cols(ch: str) -> list[str]:
    return [f"selfx_{ch}_{lag}h" for lag in SELFX_LAGS]


def borrow_body_features(ch: str) -> list[str]:
    return EXOG_B + selfx_cols(ch) + STATE_B + STRUCT_B + TIME + SLOW_B + [f"own_act_30d_{ch}"]


def borrow_tail_features(ch: str) -> list[str]:
    return [f"selfx_{ch}_24h", "U", "ln_rt", "coll_ret_24h", "dd_7d"] + SLOW_B + [f"own_act_30d_{ch}"]


def irm_curve(u: np.ndarray | float) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    err = np.where(u > U_TARGET, (u - U_TARGET) / (1 - U_TARGET), (u - U_TARGET) / U_TARGET)
    return np.where(u > U_TARGET, (KD - 1) * err + 1.0, (1.0 - 1.0 / KD) * err + 1.0)


def market_maps() -> tuple[dict[str, str], dict[str, str]]:
    meta = pd.read_csv(DATA / "decoded_data" / "market_metadata.csv")
    id_to_name = dict(zip(meta.market_id, meta.market_name))
    name_to_id = {v: k for k, v in id_to_name.items()}
    return id_to_name, name_to_id


def read_split(kind: str, split: str, mid: str) -> pd.DataFrame:
    p = DATA / kind / split / f"{mid}.csv"
    df = pd.read_csv(p)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").astype("int64")
    return df.sort_values("hour").reset_index(drop=True)


def concat_splits(kind: str, mid: str, splits: Iterable[str]) -> tuple[pd.DataFrame, dict[str, slice]]:
    parts = []
    spans = {}
    start = 0
    for sp in splits:
        d = read_split(kind, sp, mid)
        parts.append(d)
        spans[sp] = slice(start, start + len(d))
        start += len(d)
    return pd.concat(parts, ignore_index=True), spans


def fit_nb_r(y: np.ndarray, mu: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)

    def obj(log_r: float) -> float:
        r = np.exp(log_r)
        ll = gammaln(y + r) - gammaln(r) - gammaln(y + 1.0) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu) + 1e-300)
        return -float(np.sum(ll))

    res = minimize_scalar(obj, bounds=(-10, 12), method="bounded", options={"xatol": 1e-9})
    return float(np.exp(res.x))


@dataclass
class BorrowCountModel:
    channel: str
    model: PoissonRegressor
    scaler: StandardScaler
    scaled_idx: list[int]
    cols: list[str]
    feats: list[str]
    r: float
    winsor: dict[str, tuple[float, float]]
    sx_max: np.ndarray | None = None

    def predict(self, d: pd.DataFrame, market_i: int) -> np.ndarray:
        x = apply_borrow_winsor(d[self.feats].copy(), self.winsor)
        x["mkt1"] = float(market_i == 1)
        x["mkt2"] = float(market_i == 2)
        arr = x[self.cols].to_numpy(float)
        out = np.full(len(d), np.nan)
        ok = np.isfinite(arr).all(axis=1)
        if ok.any():
            arr2 = arr[ok].copy()
            arr2[:, self.scaled_idx] = self.scaler.transform(arr2[:, self.scaled_idx])
            out[ok] = np.maximum(self.model.predict(arr2), 1e-9)
        return out

    def predict_from_feature_dict(self, feat: dict[str, np.ndarray], market_i: int) -> np.ndarray:
        n = len(next(iter(feat.values())))
        X = np.empty((n, len(self.cols)), dtype=float)
        for j, c in enumerate(self.cols):
            if c == "mkt1":
                X[:, j] = float(market_i == 1)
            elif c == "mkt2":
                X[:, j] = float(market_i == 2)
            else:
                v = feat.get(c)
                if v is None:
                    X[:, j] = np.nan
                else:
                    X[:, j] = np.asarray(v, dtype=float)
                if c in self.winsor:
                    lo, hi = self.winsor[c]
                    X[:, j] = np.clip(X[:, j], lo, hi)
        out = np.full(n, np.nan)
        ok = np.isfinite(X).all(axis=1)
        if ok.any():
            Xs = X[ok].copy()
            Xs[:, self.scaled_idx] = self.scaler.transform(Xs[:, self.scaled_idx])
            out[ok] = np.maximum(self.model.predict(Xs), 1e-9)
        return out



@dataclass
class Calibration:
    id_to_name: dict[str, str]
    b_models: dict[str, BorrowCountModel]
    b_tail_models: dict[str, BorrowCountModel] | None
    tail_rates: dict[str, float]
    b_gpd: dict[tuple[str, str], dict[str, float]]
    s_gate: dict[str, tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray, list[str]]]
    s_mu: tuple[Ridge, np.ndarray, np.ndarray, np.ndarray, float, dict[str, float]]
    fallback_psi: dict[str, float]
    supply_scale_w: dict[str, int]
    s_gpd: dict[tuple[str, str], dict[str, float]]
    s_resid_mix: dict[str, dict[str, object]]


@dataclass(frozen=True)
class PathCalibration:
    """Validation-selected path-level corrections layered on train-fitted components."""

    activity_s: float = 0.0
    churn_rho: float = 0.0
    drift_strength: float = 0.0
    drift_window: int = 168
    drift_clip: float = 0.08
    bs_coupling: bool = False
    bs_window: int = 720
    dev_coupling_formula: bool = False
    constant_supply_direction: bool = False
    # --- borrow-side path correctors (default off => delivered behaviour unchanged) ---
    # Mirror the supply layer, adapted to borrow being PER-CHANNEL: a per-path lognormal
    # multiplier on each channel's count intensity (activity clustering), and a cumulative
    # Δlog B drift re-anchor onto recent realized borrow drift.
    borrow_activity_s: float = 0.0
    borrow_drift_strength: float = 0.0
    borrow_drift_window: int = 168
    borrow_drift_clip: float = 0.08
    # coupling STRENGTH multiplier on the estimated rho_bs (default 1.0 => unchanged). Scales the
    # data-estimated B<->S correlation to tighten U via cancellation while preserving marginals.
    coupling_strength: float = 1.0


def fit_calibration_once() -> Calibration:
    id_to_name, _ = market_maps()
    s_mu = fit_supply_mu(id_to_name)
    return Calibration(
        id_to_name=id_to_name,
        b_models=fit_borrow_count_models(id_to_name),
        b_tail_models=fit_borrow_tail_models(id_to_name) if BORROW_USE_TAIL_GLM else None,
        tail_rates=train_tail_rates(),
        b_gpd=load_borrow_gpd(id_to_name),
        s_gate=fit_supply_gate_models(id_to_name),
        s_mu=s_mu,
        fallback_psi=s_mu[-1],
        supply_scale_w=supply_scale_windows(id_to_name),
        s_gpd=load_supply_tail_params(),
        s_resid_mix=fit_supply_residual_mixtures(id_to_name, s_mu),
    )

def apply_borrow_winsor(d: pd.DataFrame, winsor: dict[str, tuple[float, float]]) -> pd.DataFrame:
    out = d.copy()
    for c, (lo, hi) in winsor.items():
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").clip(lo, hi)
    return out


def fit_borrow_count_models(id_to_name: dict[str, str]) -> dict[str, BorrowCountModel]:
    train = {m: read_split("borrow_features", "train", m) for m in MARKETS}
    cat = pd.concat(train.values(), ignore_index=True)
    winsor = {c: (float(cat[c].quantile(0.001)), float(cat[c].quantile(0.999))) for c in WINSOR_B}
    models = {}
    for ch in ["Bp", "Bm"]:
        feats = borrow_body_features(ch)
        cols = feats + ["mkt1", "mkt2"]
        target = f"body_cnt_{ch}"
        frames = []
        for i, m in enumerate(MARKETS):
            d = apply_borrow_winsor(train[m], winsor)
            d = d.copy()
            d["mkt1"] = float(i == 1)
            d["mkt2"] = float(i == 2)
            frames.append(d)
        tr = pd.concat(frames, ignore_index=True).dropna(subset=feats + [target])
        X = tr[cols].to_numpy(float)
        y = tr[target].to_numpy(float)
        scaled_idx = [j for j, c in enumerate(cols) if c not in NOSCALE_B]
        sc = StandardScaler().fit(X[:, scaled_idx])
        Xs = X.copy()
        Xs[:, scaled_idx] = sc.transform(X[:, scaled_idx])
        mdl = PoissonRegressor(alpha=BORROW_BODY_ALPHA, max_iter=1000).fit(Xs, y)
        mu = np.maximum(mdl.predict(Xs), 1e-9)
        r = fit_nb_r(y, mu)
        if ch == "Bm":
            r *= float(BORROW_R_BM)
        sx = tr[selfx_cols(ch)].max().to_numpy(float)
        models[ch] = BorrowCountModel(ch, mdl, sc, scaled_idx, cols, feats, r, winsor, sx_max=sx)
    return models


def fit_borrow_tail_models(id_to_name: dict[str, str]) -> dict[str, BorrowCountModel]:
    train = {m: read_split("borrow_features", "train", m) for m in MARKETS}
    cat = pd.concat(train.values(), ignore_index=True)
    winsor = {c: (float(cat[c].quantile(0.001)), float(cat[c].quantile(0.999))) for c in WINSOR_B}
    models = {}
    for ch in ["Bp", "Bm"]:
        feats = borrow_tail_features(ch)
        cols = feats + ["mkt1", "mkt2"]
        target = f"tail_cnt_{ch}"
        frames = []
        for i, m in enumerate(MARKETS):
            d = apply_borrow_winsor(train[m], winsor)
            d = d.copy()
            d["mkt1"] = float(i == 1)
            d["mkt2"] = float(i == 2)
            frames.append(d)
        tr = pd.concat(frames, ignore_index=True).dropna(subset=feats + [target])
        X = tr[cols].to_numpy(float)
        y = tr[target].to_numpy(float)
        scaled_idx = [j for j, c in enumerate(cols) if c not in NOSCALE_B]
        sc = StandardScaler().fit(X[:, scaled_idx])
        Xs = X.copy()
        Xs[:, scaled_idx] = sc.transform(X[:, scaled_idx])
        mdl = PoissonRegressor(alpha=BORROW_TAIL_ALPHA, max_iter=1000).fit(Xs, y)
        sx = tr[[c for c in selfx_cols(ch) if c in tr.columns]].max().to_numpy(float)
        models[ch] = BorrowCountModel(ch, mdl, sc, scaled_idx, cols, feats, r=0.0, winsor=winsor, sx_max=sx)
    return models


def supply_scale_windows(id_to_name: dict[str, str]) -> dict[str, int]:
    if SUPPLY_SCALE_W_BY_MARKET is not None:
        return {id_to_name[m]: int(SUPPLY_SCALE_W_BY_MARKET.get(id_to_name[m], SUPPLY_SCALE_W)) for m in MARKETS}
    return {id_to_name[m]: int(SUPPLY_SCALE_W) for m in MARKETS}


def trailing_ratio(obs: np.ndarray, pred: np.ndarray, idx: int, W: int) -> float:
    lo = max(0, idx - W)
    if idx <= lo + 47:
        return 1.0
    so = float(np.sum(obs[lo:idx]))
    sp = float(np.sum(pred[lo:idx]))
    return float(np.clip(so / (sp + 1e-9), 0.1, 10.0))


def train_tail_rates() -> dict[str, float]:
    rates = {}
    for ch in ["Bp", "Bm"]:
        total = 0.0
        n = 0
        for m in MARKETS:
            d = read_split("borrow_features", "train", m)
            total += float(d[f"tail_cnt_{ch}"].fillna(0).sum())
            n += len(d)
        rates[ch] = total / max(n, 1)
    return rates


def load_borrow_gpd(id_to_name: dict[str, str]) -> dict[tuple[str, str], dict[str, float]]:
    p = SCRIPT_DIR.parent / "borrow" / "borrow_tail_gpd_gof_out" / "borrow_tail_gpd_pit_by_group.csv"
    d = pd.read_csv(p)
    # The numerical tail cap is part of the fitted simulation law. Estimate it
    # from training data only so validation and test extremes cannot influence
    # their own simulated distributions.
    train_events = SCRIPT_DIR.parent / "borrow" / "borrow_log_increments_train.csv"
    ev = None
    if train_events.exists():
        ev = pd.read_csv(train_events)
        ev["abs_xi"] = pd.to_numeric(ev["log_increment"], errors="coerce").abs()
    out = {}
    for _, r in d.iterrows():
        ch = "Bp" if r["channel"] == "B+" else "Bm"
        market = str(r["market"])
        cap = np.inf
        if ev is not None:
            lab = "B+" if ch == "Bp" else "B-"
            vals = ev[(ev["market"] == market) & (ev["channel"] == lab)]["abs_xi"].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                cap = 1.2 * float(np.max(vals))
        out[(market, ch)] = {"u": float(r["u_log"]), "xi": float(r["xi"]), "beta": float(r["beta"]), "cap": cap}
    return out


def fit_supply_gate_models(id_to_name: dict[str, str]) -> dict[str, tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray, list[str]]]:
    out = {}
    for m in MARKETS:
        name = id_to_name[m]
        tr = read_split("supply_features", "train", m).copy()
        # Recompute activity with the dev threshold instead of trusting any pre-existing CSV column.
        tr["active"] = (tr["net_mark"].abs() > SUPPLY_ACTIVE_EPS).astype(int)
        a = tr["active"].astype(float)
        tr["act_24h"] = a.rolling(24, min_periods=1).mean().shift(1).fillna(float(a.mean())).to_numpy()
        feats = [f for f in SUPPLY_GATE_FEATURES if f in tr.columns]
        X = tr[feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        y = tr["active"].to_numpy(int)
        fill = np.nanmedian(X, axis=0)
        fill = np.where(np.isfinite(fill), fill, 0.0)
        X = np.where(np.isfinite(X), X, fill)
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        clf = LogisticRegression(C=SUPPLY_GATE_C.get(name, 0.3), penalty="l2", solver="lbfgs", max_iter=2000)
        clf.fit((X - mu) / sd, y)
        out[name] = (clf, fill, mu, sd, feats)
    return out


def predict_supply_gate_many(model_tuple, rows: pd.DataFrame) -> np.ndarray:
    clf, fill, mu, sd, feats = model_tuple
    X = rows[feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = np.where(np.isfinite(X), X, fill)
    p = clf.predict_proba((X - mu) / sd)[:, 1]
    return np.clip(p, PCLIP, 1.0 - PCLIP)


def predict_supply_gate_from_feature_dict(model_tuple, feat: dict[str, np.ndarray]) -> np.ndarray:
    clf, fill, mu, sd, feats = model_tuple
    n = len(next(iter(feat.values())))
    X = np.empty((n, len(feats)), dtype=float)
    for j, c in enumerate(feats):
        X[:, j] = np.asarray(feat.get(c, np.full(n, np.nan)), dtype=float)
    X = np.where(np.isfinite(X), X, fill)
    p = clf.predict_proba((X - mu) / sd)[:, 1]
    return np.clip(p, PCLIP, 1.0 - PCLIP)


def predict_supply_gate(model_tuple, row: pd.DataFrame) -> float:
    return float(predict_supply_gate_many(model_tuple, row)[0])


def psi_trailing(net_hist: np.ndarray, W: int, fallback: float) -> float:
    x = np.asarray(net_hist[-W:], float)
    x = np.abs(x[np.abs(x) > SUPPLY_ACTIVE_EPS])
    if len(x) < 10:
        return max(float(fallback), 1e-3)
    return max(float(np.median(x)), 1e-3)


def fit_supply_mu(id_to_name: dict[str, str]) -> tuple[Ridge, np.ndarray, np.ndarray, np.ndarray, float, dict[str, float]]:
    Xs, ys = [], []
    fallback_psi = {}
    scale_ws = supply_scale_windows(id_to_name)
    for m in MARKETS:
        name = id_to_name[m]
        tr = read_split("supply_features", "train", m).copy()
        net = tr["net_mark"].to_numpy(float)
        active = np.abs(net) > SUPPLY_ACTIVE_EPS
        fallback = float(np.nanmedian(np.abs(net[active]))) if active.any() else 1e-3
        fallback_psi[name] = fallback
        psi = np.zeros(len(tr))
        for i in range(len(tr)):
            psi[i] = psi_trailing(net[:i], scale_ws[name], fallback)
        eps = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)
        tr["eps_lag1"] = pd.Series(eps).shift(1).fillna(0.0).to_numpy()
        nm6 = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
        tr["nm6_norm"] = np.divide(nm6, psi, out=np.zeros_like(nm6), where=psi > 0)
        tr["U_hi"] = np.maximum(tr["U"].to_numpy(float) - U_TARGET, 0.0)
        X = tr[SUPPLY_MU_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)[active]
        y = eps[active]
        Xs.append(X)
        ys.append(y)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    fill = np.nanmedian(X, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    X = np.where(np.isfinite(X), X, fill)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    mdl = Ridge(alpha=SUPPLY_RIDGE_ALPHA).fit((X - mu) / sd, y)
    return mdl, fill, mu, sd, SUPPLY_RIDGE_ALPHA, fallback_psi


def predict_supply_mu_many(mu_tuple, rows: pd.DataFrame) -> np.ndarray:
    mdl, fill, mu, sd, _, _ = mu_tuple
    X = rows[SUPPLY_MU_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = np.where(np.isfinite(X), X, fill)
    return mdl.predict((X - mu) / sd)


def predict_supply_mu_from_feature_dict(mu_tuple, feat: dict[str, np.ndarray]) -> np.ndarray:
    mdl, fill, mu, sd, _, _ = mu_tuple
    n = len(next(iter(feat.values())))
    X = np.empty((n, len(SUPPLY_MU_FEATURES)), dtype=float)
    for j, c in enumerate(SUPPLY_MU_FEATURES):
        X[:, j] = np.asarray(feat.get(c, np.full(n, np.nan)), dtype=float)
    X = np.where(np.isfinite(X), X, fill)
    return mdl.predict((X - mu) / sd)


def predict_supply_mu(mu_tuple, row: pd.DataFrame) -> float:
    return float(predict_supply_mu_many(mu_tuple, row)[0])



def fit_supply_residual_mixtures(
    id_to_name: dict[str, str],
    mu_tuple: tuple[Ridge, np.ndarray, np.ndarray, np.ndarray, float, dict[str, float]],
) -> dict[str, dict[str, object]]:
    """Train-origin supply innovation law, frozen like the dev joint model."""
    out: dict[str, dict[str, object]] = {}
    scale_ws = supply_scale_windows(id_to_name)
    for market_id in MARKETS:
        market = id_to_name[market_id]
        tr = read_split("supply_features", "train", market_id).copy()
        net = tr["net_mark"].fillna(0.0).to_numpy(float)
        active = np.abs(net) > SUPPLY_ACTIVE_EPS
        fallback = float(np.nanmedian(np.abs(net[active]))) if np.any(active) else 1e-3
        if not np.isfinite(fallback) or fallback <= 0:
            fallback = 1e-3

        psi = np.empty(len(tr), dtype=float)
        w = int(scale_ws[market])
        for i in range(len(tr)):
            psi[i] = psi_trailing(net[:i], w, fallback)
        psi = np.maximum(psi, 1e-12)

        eps = net / psi
        tr["eps_lag1"] = pd.Series(eps).shift(1).fillna(0.0).to_numpy(float)
        nm6 = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy(float)
        tr["nm6_norm"] = nm6 / psi
        tr["U_hi"] = np.maximum(tr["U"].to_numpy(float) - U_TARGET, 0.0)

        muhat = predict_supply_mu_many(mu_tuple, tr)
        e0 = eps[active] - muhat[active]
        if len(e0) == 0:
            e0 = np.array([0.0])

        up = e0[e0 > 0]
        dn = -e0[e0 < 0]
        if len(up) == 0:
            up = np.array([1e-6])
        if len(dn) == 0:
            dn = np.array([1e-6])

        u_up = float(np.quantile(up, SUPPLY_TAIL_Q)) if len(up) >= 30 else np.inf
        u_dn = float(np.quantile(dn, SUPPLY_TAIL_Q)) if len(dn) >= 30 else np.inf
        body_up = up[up <= u_up] if np.isfinite(u_up) else up
        body_dn = dn[dn <= u_dn] if np.isfinite(u_dn) else dn
        if len(body_up) == 0:
            body_up = up
        if len(body_dn) == 0:
            body_dn = dn

        out[market] = {
            "p_up": float(np.mean(e0 > 0)),
            "p_tail_up": float(np.mean(up > u_up)) if np.isfinite(u_up) else 0.0,
            "p_tail_dn": float(np.mean(dn > u_dn)) if np.isfinite(u_dn) else 0.0,
            "body_up": np.asarray(body_up, dtype=float),
            "body_dn": np.asarray(body_dn, dtype=float),
        }
    return out


def load_supply_tail_params() -> dict[tuple[str, str], dict[str, float]]:
    p = SCRIPT_DIR.parent / "supply" / "supply_innovation_law_out" / "supply_tail_gpd_parameters_pit.csv"
    d = pd.read_csv(p)
    out = {}
    for _, r in d.iterrows():
        out[(str(r["market"]), str(r["channel"]))] = {"u": float(r["u"]), "xi": float(r["xi"]), "beta": float(r["beta"])}
    return out


def crps_sample(sample: np.ndarray, y: float) -> float:
    x = np.sort(np.asarray(sample, float))
    n = len(x)
    if n == 0:
        return np.nan
    term1 = np.mean(np.abs(x - y))
    coeff = np.arange(1, n + 1)
    term2 = (2.0 / (n * n)) * np.sum((2 * coeff - n - 1) * x)
    return float(term1 - 0.5 * term2)


def battery(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    obs = np.asarray(obs, float)
    sim = np.asarray(sim, float)
    pits, crps, cov50, cov80, cov90, ci, bias = [], [], [], [], [], [], []
    for y, s in zip(obs, sim):
        q05, q10, q25, q50, q75, q90, q95 = np.quantile(s, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        crps.append(crps_sample(s, y))
        cov50.append(q25 <= y <= q75)
        cov80.append(q10 <= y <= q90)
        cov90.append(q05 <= y <= q95)
        ci.append((q95 - q05) / 2.0)
        bias.append((np.expm1(q50) - np.expm1(y)) * 100.0)
        pits.append(np.mean(s <= y))
    return {
        "n": int(len(obs)),
        "crps": float(np.nanmean(crps)),
        "cov50": float(np.mean(cov50)),
        "cov80": float(np.mean(cov80)),
        "cov90": float(np.mean(cov90)),
        "ci": float(np.nanmean(ci)),
        "bias_pct": float(np.nanmean(bias)),
        "pit_ks_p": float(kstest(np.asarray(pits), "uniform").pvalue) if len(pits) > 3 else np.nan,
    }


def make_dynamic_row(base: pd.Series, logB: np.ndarray, logS: np.ndarray, rt: np.ndarray,
                     peerU: float, peerApr: float, aave_apy: float,
                     bcnt_hist: dict[str, np.ndarray], smark_hist: np.ndarray,
                     eps_hist: np.ndarray, logS_history: np.ndarray, t_global: int) -> pd.DataFrame:
    """Create one per-path feature row. base is the known path row for this hour."""
    Kp = len(logB)
    row = pd.DataFrame([base.to_dict()] * Kp)
    B = np.exp(logB)
    S = np.exp(logS)
    U = np.clip(B / np.maximum(S, EPS), 1e-6, 0.999)
    apr = np.exp(rt) * irm_curve(U) * SPY
    supply_apy = U * apr
    row["logB"] = logB
    row["logS"] = logS
    row["U"] = U
    row["U_hi"] = np.maximum(U - U_TARGET, 0.0)
    row["U_lo"] = np.maximum(U_TARGET - U, 0.0)
    row["avail_liq"] = np.maximum(1.0 - U, 0.0)
    row["dist_kink"] = np.abs(U - U_TARGET)
    row["regime"] = (U > U_TARGET).astype(float)
    row["ln_rt"] = rt
    row["borrow_apr"] = apr
    row["supply_apy"] = supply_apy
    row["xmkt_U_dev"] = U - peerU
    row["xmkt_apr_dev"] = apr - peerApr
    # Spread = in-protocol supply yield minus frozen outside/Aave yield from known path.
    row["spread"] = supply_apy - aave_apy
    for ch in ["Bp", "Bm"]:
        h = bcnt_hist[ch]
        for L in SELFX_LAGS:
            row[f"selfx_{ch}_{L}h"] = np.log1p(np.maximum(h[:, -L:].sum(axis=1), 0.0))
        # own_act_30d_* is teacher-forced from borrow_features, matching the dev borrow GLM.
    row["act_24h"] = (np.abs(smark_hist[:, -24:]) > SUPPLY_ACTIVE_EPS).mean(axis=1)
    Wpsi = int(base.get("_psi_window", SUPPLY_SCALE_W))
    psi = np.array([psi_trailing(smark_hist[i], Wpsi, float(base.get("_psi_fallback", 1e-3))) for i in range(Kp)])
    row["psi"] = psi
    row["eps_lag1"] = np.divide(smark_hist[:, -1], psi, out=np.zeros(Kp), where=psi > 0)
    row["nm6_norm"] = np.divide(smark_hist[:, -6:].sum(axis=1), psi, out=np.zeros(Kp), where=psi > 0)
    # Long S momentum is recomputed against known historical lag levels where available.
    if t_global >= 168 and len(logS_history) > t_global - 168:
        row["dlogS_7d"] = logS - logS_history[t_global - 168]
    if t_global >= 720 and len(logS_history) > t_global - 720:
        row["dlogS_30d"] = logS - logS_history[t_global - 720]
    return row


def buf_scale_many(buf: np.ndarray, fallback: float, W: int = SUPPLY_SCALE_W) -> np.ndarray:
    x = np.abs(buf[:, -W:]).copy()
    x[x <= SUPPLY_ACTIVE_EPS] = np.nan
    with np.errstate(all="ignore"):
        psi = np.nanmedian(x, axis=1)
    return np.where(np.isfinite(psi), np.maximum(psi, 1e-3), max(float(fallback), 1e-3))


RETURN_COLS = {"coll_ret_1h", "coll_ret_4h", "coll_ret_24h"}  # signed returns: no-info value is ~0


def make_dynamic_features_numpy(static: dict[str, np.ndarray], t: int, logB: np.ndarray, logS: np.ndarray,
                                rt: np.ndarray, peerU: float, peerApr: float, aave_apy: float,
                                bcnt_hist: dict[str, np.ndarray], smark_hist: np.ndarray,
                                logS_history: np.ndarray, fallback_psi: float,
                                supply_scale_w: int = SUPPLY_SCALE_W,
                                sx_caps: dict[str, np.ndarray] | None = None,
                                freeze_exog: bool = False, origin: int | None = None,
                                exog_override: dict | None = None) -> dict[str, np.ndarray]:
    Kp = len(logB)
    if exog_override is not None:
        # scenario / reverse-stress: prescribe named exogenous columns' forward path; freeze the rest
        # at the origin (like the forecasting test), advance calendar. Endogenous state still live.
        step = 0 if origin is None else t - origin
        feat = {}
        for c, v in static.items():
            if c in exog_override:
                arr = np.asarray(exog_override[c], dtype=float)
                feat[c] = np.full(Kp, float(arr[min(max(step, 0), len(arr) - 1)]), dtype=float)
            elif c in TIME:
                feat[c] = np.full(Kp, v[t], dtype=float)
            else:
                feat[c] = np.full(Kp, v[origin], dtype=float)
    elif freeze_exog:
        # forecasting test: exogenous drivers are NOT known ahead. Freeze level covariates at the
        # origin (persistence), zero signed returns (no-info mean), and let calendar advance (known).
        feat = {}
        for c, v in static.items():
            if c in TIME:
                feat[c] = np.full(Kp, v[t], dtype=float)
            elif c in RETURN_COLS:
                feat[c] = np.zeros(Kp, dtype=float)
            else:
                feat[c] = np.full(Kp, v[origin], dtype=float)
    else:
        feat = {c: np.full(Kp, v[t], dtype=float) for c, v in static.items()}
    B = np.exp(logB)
    S = np.exp(logS)
    U = np.clip(B / np.maximum(S, EPS), 1e-6, 0.999)
    apr = np.exp(rt) * irm_curve(U) * SPY
    supply_apy = U * apr
    feat.update({
        "logB": logB,
        "logS": logS,
        "U": U,
        "U_hi": np.maximum(U - U_TARGET, 0.0),
        "U_lo": np.maximum(U_TARGET - U, 0.0),
        "avail_liq": np.maximum(1.0 - U, 0.0),
        "dist_kink": np.abs(U - U_TARGET),
        "regime": (U > U_TARGET).astype(float),
        "ln_rt": rt,
        "borrow_apr": apr,
        "supply_apy": supply_apy,
        "xmkt_U_dev": U - peerU,
        "xmkt_apr_dev": apr - peerApr,
        "spread": supply_apy - aave_apy,
    })
    for ch in ["Bp", "Bm"]:
        h = bcnt_hist[ch]
        raw_sx = np.column_stack([h[:, -L:].sum(axis=1) for L in SELFX_LAGS])
        sx = np.log1p(np.maximum(raw_sx, 0.0))
        if sx_caps is not None and ch in sx_caps and sx_caps[ch] is not None:
            cap = np.asarray(sx_caps[ch], dtype=float)
            if cap.size == sx.shape[1]:
                sx = np.minimum(sx, cap)
        for j, L in enumerate(SELFX_LAGS):
            feat[f"selfx_{ch}_{L}h"] = sx[:, j]
        # own_act_30d_* is teacher-forced from borrow_features, matching the dev borrow GLM.
    psi = buf_scale_many(smark_hist, fallback_psi, W=int(supply_scale_w))
    feat["act_24h"] = (np.abs(smark_hist[:, -24:]) > SUPPLY_ACTIVE_EPS).mean(axis=1)
    feat["psi"] = psi
    feat["eps_lag1"] = np.divide(smark_hist[:, -1], psi, out=np.zeros(Kp), where=psi > 0)
    feat["nm6_norm"] = np.divide(smark_hist[:, -6:].sum(axis=1), psi, out=np.zeros(Kp), where=psi > 0)
    if t >= 168 and len(logS_history) > t - 168:
        feat["dlogS_7d"] = logS - logS_history[t - 168]
    if t >= 720 and len(logS_history) > t - 720:
        feat["dlogS_30d"] = logS - logS_history[t - 720]
    return feat


def sample_borrow_counts(rng, lam_body, r_body, lam_tail):
    lam_body = np.clip(np.asarray(lam_body, float), 1e-12, MAX_BORROW_COUNT_MEAN)
    lam_tail = np.clip(np.asarray(lam_tail, float), 1e-12, MAX_BORROW_COUNT_MEAN)
    r_body = float(np.clip(r_body, 1e-6, 1e6))
    nb_p = np.clip(r_body / (r_body + lam_body), 1e-9, 1.0 - 1e-12)
    n_body = rng.negative_binomial(r_body, nb_p)
    n_tail = rng.poisson(lam_tail)
    # Prevent a single numerical runaway path from contaminating self-excitation buffers.
    n_body = np.minimum(n_body, MAX_BORROW_COUNT_SAMPLE)
    n_tail = np.minimum(n_tail, MAX_BORROW_COUNT_SAMPLE)
    return n_body.astype(int), n_tail.astype(int)


def sample_from_pool(rng, pool: np.ndarray, n: int) -> np.ndarray:
    pool = np.asarray(pool, float)
    pool = pool[np.isfinite(pool)]
    if n <= 0 or len(pool) == 0:
        return np.zeros(0)
    return rng.choice(pool, size=n, replace=True)


def get_borrow_events() -> pd.DataFrame:
    global BORROW_EVENTS_CACHE
    if BORROW_EVENTS_CACHE is None:
        paths = [
            SCRIPT_DIR.parent / "borrow" / f"borrow_log_increments_{split}.csv"
            for split in ("train", "validate", "test")
        ]
        ev = pd.concat([pd.read_csv(path) for path in paths if path.exists()], ignore_index=True)
        ev["model_hour"] = pd.to_numeric(ev["model_hour"], errors="coerce")
        ev["abs_xi"] = ev["log_increment"].abs()
        BORROW_EVENTS_CACHE = ev
    return BORROW_EVENTS_CACHE


def origin_borrow_pools(market: str, ch: str, tail_params: dict, origin_hour: int) -> np.ndarray:
    """Borrow body empirical pool frozen at forecast origin, strictly past-only.

    Uses all marks observed strictly before ``origin_hour``, including earlier
    observations from the evaluation split. If the recent origin-window body
    pool is too small, it falls back to past marks only; future marks never enter.
    """
    events = get_borrow_events()
    lab = "B+" if ch == "Bp" else "B-"
    ev = events[(events["market"] == market) & (events["channel"] == lab)].copy()
    ev = ev[ev["model_hour"] < origin_hour]
    u = tail_params[(market, ch)]["u"]
    body = ev[(ev["abs_xi"] > 0) & (ev["abs_xi"] <= u)].copy()
    recent = body[body["model_hour"] >= origin_hour - BORROW_BODY_MARK_W * 3600]
    pool = recent if len(recent) >= 40 else body.tail(160)
    if len(pool) == 0:
        return np.array([0.0])
    return pool["abs_xi"].to_numpy(float)



def precompute_supply_residual_series(sfull: pd.DataFrame, train_n: int, mu_tuple, fallback_psi: float,
                                      supply_scale_w: int = SUPPLY_SCALE_W) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Causal supply residual series over train+eval path, computed once per market.

    psi_t uses only net marks strictly before t. Thresholds are train-only.
    During each forecast origin we still slice strictly before origin, so no future
    validation residuals enter the body/direction pools.
    """
    hist = sfull.copy()
    net = hist["net_mark"].fillna(0.0).to_numpy(float)
    psi = np.zeros(len(hist))
    for i in range(len(hist)):
        psi[i] = psi_trailing(net[:i], supply_scale_w, fallback_psi)
    eps = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)
    hist["eps_lag1"] = pd.Series(eps).shift(1).fillna(0.0).to_numpy()
    nm6 = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
    hist["nm6_norm"] = np.divide(nm6, psi, out=np.zeros_like(nm6), where=psi > 0)
    hist["U_hi"] = np.maximum(hist["U"].to_numpy(float) - U_TARGET, 0.0)
    mdl, fill, xmu, xsd, _, _ = mu_tuple
    X = hist[SUPPLY_MU_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = np.where(np.isfinite(X), X, fill)
    muhat = mdl.predict((X - xmu) / xsd)
    eps0 = eps - np.asarray(muhat)
    active = np.abs(net) > SUPPLY_ACTIVE_EPS
    e_train = eps0[:train_n][active[:train_n]]
    up = e_train[e_train > 0]
    dn = -e_train[e_train < 0]
    u_up = float(np.quantile(up, SUPPLY_TAIL_Q)) if len(up) else np.inf
    u_dn = float(np.quantile(dn, SUPPLY_TAIL_Q)) if len(dn) else np.inf
    return eps0, active, u_up, u_dn

def build_supply_residual_history(market: str, train: pd.DataFrame, val_prefix: pd.DataFrame, mu_tuple, fallback_psi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    hist = pd.concat([train, val_prefix], ignore_index=True).copy()
    net = hist["net_mark"].to_numpy(float)
    psi = np.zeros(len(hist))
    for i in range(len(hist)):
        psi[i] = psi_trailing(net[:i], SUPPLY_SCALE_W, fallback_psi)
    eps = np.divide(net, psi, out=np.zeros_like(net), where=psi > 0)
    hist["eps_lag1"] = pd.Series(eps).shift(1).fillna(0.0).to_numpy()
    nm6 = pd.Series(net).rolling(6, min_periods=1).sum().shift(1).fillna(0.0).to_numpy()
    hist["nm6_norm"] = np.divide(nm6, psi, out=np.zeros_like(nm6), where=psi > 0)
    hist["U_hi"] = np.maximum(hist["U"].to_numpy(float) - U_TARGET, 0.0)
    mdl, fill, xmu, xsd, _, _ = mu_tuple
    X = hist[SUPPLY_MU_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = np.where(np.isfinite(X), X, fill)
    muhat = mdl.predict((X - xmu) / xsd)
    eps0 = eps - np.asarray(muhat)
    active = np.abs(net) > SUPPLY_ACTIVE_EPS
    train_active = active[:len(train)]
    e_train = eps0[:len(train)][train_active]
    up = e_train[e_train > 0]
    dn = -e_train[e_train < 0]
    u_up = float(np.quantile(up, SUPPLY_TAIL_Q)) if len(up) else np.inf
    u_dn = float(np.quantile(dn, SUPPLY_TAIL_Q)) if len(dn) else np.inf
    return net, eps0, active, u_up, u_dn


def simulate_one_market(mid: str, split: str, seed: int, cal: Calibration, n_origins: int | None = None,
                        stride: int = 6, progress: bool = False,
                        path_cal: PathCalibration | None = None,
                        panel_splits: list[str] | None = None, train_boundary: int | None = None,
                        origins_override: list[int] | None = None, freeze_exog: bool = False,
                        path_sink: list | None = None, supply_perturb_raw: float = 0.0,
                        exog_override: dict | None = None) -> pd.DataFrame:
    # Walk-forward extension (backward compatible): when panel_splits/origins_override are supplied the
    # full train+val+test panel is loaded and an explicit list of GLOBAL origin indices is used, so a
    # rolling re-calibration harness can select on past windows that span the val/test boundary.
    if path_cal is None:
        path_cal = PathCalibration()
    id_to_name = cal.id_to_name
    market = id_to_name[mid]
    market_i = MARKETS.index(mid)
    rng = np.random.default_rng(seed)
    b_models = cal.b_models
    tail_rates = cal.tail_rates
    b_gpd = cal.b_gpd
    s_gate = cal.s_gate
    s_mu = cal.s_mu
    fallback_psi = cal.fallback_psi
    s_gpd = cal.s_gpd
    s_resid_mix = cal.s_resid_mix

    # Full known feature paths. Combined is used for targets/known exogenous context.
    splits = panel_splits if panel_splits is not None else ["train", split]
    bfull, bspans = concat_splits("borrow_features", mid, splits)
    sfull, sspans = concat_splits("supply_features", mid, splits)
    cfull, cspans = concat_splits("combined_features", mid, splits)
    if panel_splits is not None:
        start = int(train_boundary)          # train boundary => train-only EVT thresholds
        stop = len(cfull)
    else:
        target_slice = bspans[split]
        start = target_slice.start
        stop = target_slice.stop
    # Peer baselines are known/frozen outside paths implied by observed panel.
    peerU = bfull["U"].to_numpy(float) - bfull["xmkt_U_dev"].to_numpy(float)
    peerApr = bfull["borrow_apr"].to_numpy(float) - bfull["xmkt_apr_dev"].to_numpy(float)
    aave = sfull["aave_apy"].to_numpy(float) if "aave_apy" in sfull.columns else np.zeros(len(sfull))
    eps0_full, active_full, u_up_train, u_dn_train = precompute_supply_residual_series(
        sfull, start, s_mu, fallback_psi[market], cal.supply_scale_w[market]
    )
    borrow_static_extra = [f"own_act_30d_{ch}" for ch in ["Bp", "Bm"]]
    static_cols = sorted(
        (
            set(EXOG_B + STRUCT_B + TIME + SLOW_B + SUPPLY_GATE_FEATURES + SUPPLY_MU_FEATURES + ["aave_apy"])
            - set(RECOMPUTED_FEATURES["shared_state"])
            - set(RECOMPUTED_FEATURES["borrow_only"])
            - set(RECOMPUTED_FEATURES["supply_only"])
        ) | set(borrow_static_extra)
    )
    static = {}
    borrow_static_source = set(EXOG_B + STRUCT_B + TIME + SLOW_B + borrow_static_extra)
    for c in static_cols:
        # Borrow GLMs were fit on borrow_features. For overlapping names (notably proto_act_168h),
        # use borrow_features so the simulation feature vector matches the fitted dev model.
        if c in borrow_static_source and c in bfull.columns:
            static[c] = pd.to_numeric(bfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in sfull.columns:
            static[c] = pd.to_numeric(sfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in cfull.columns:
            static[c] = pd.to_numeric(cfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in bfull.columns:
            static[c] = pd.to_numeric(bfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)

    # Precompute observed/predicted counts for c_t ratios over known history.
    b_train_pred = {}
    bt_train_pred = {}
    b_obs = {}
    bt_obs = {}
    for ch in ["Bp", "Bm"]:
        pred = b_models[ch].predict(bfull, market_i)
        b_train_pred[ch] = np.where(np.isfinite(pred), pred, np.nanmean(pred[:start]))
        b_obs[ch] = bfull[f"body_cnt_{ch}"].fillna(0).to_numpy(float)
        if cal.b_tail_models is not None:
            tpred = cal.b_tail_models[ch].predict(bfull, market_i)
            bt_train_pred[ch] = np.where(np.isfinite(tpred), tpred, np.nanmean(tpred[:start]))
        else:
            bt_train_pred[ch] = np.full(len(bfull), tail_rates[ch])
        bt_obs[ch] = bfull[f"tail_cnt_{ch}"].fillna(0).to_numpy(float)

    if origins_override is not None:
        origins = [int(o) for o in origins_override]
    else:
        origins = list(range(start, stop - H, stride))
        if n_origins is not None:
            origins = origins[:n_origins]

    rows = []
    logS_known = cfull["logS"].to_numpy(float)
    n_orig = len(origins)
    for oi, o in enumerate(origins, start=1):
        if progress:
            print(f"[{market}] origin {oi}/{n_orig} hour={int(cfull.loc[o, 'hour'])} paths={K}", flush=True)
        # Warm-start histories from actual data strictly before origin.
        logB = np.full(K, float(cfull.loc[o, "logB"]))
        logS0 = float(cfull.loc[o, "logS"])
        if supply_perturb_raw:   # deposit adds to initial supply (raw on-chain units); dilutes U0 = B/(S+a)
            logS0 = float(np.log(np.exp(logS0) + supply_perturb_raw))
        logS = np.full(K, logS0)
        rt = np.full(K, float(cfull.loc[o, "ln_rt"]))
        bcnt_hist = {}
        for ch in ["Bp", "Bm"]:
            hist = bfull[f"cnt_{ch}"].fillna(0).to_numpy(float)[:o]
            if len(hist) < 720:
                hist = np.pad(hist, (720 - len(hist), 0))
            bcnt_hist[ch] = np.tile(hist[-720:], (K, 1))
        s_hist = sfull["net_mark"].fillna(0.0).to_numpy(float)[:o]
        if len(s_hist) < 720:
            s_hist = np.pad(s_hist, (720 - len(s_hist), 0))
        smark_hist = np.tile(s_hist[-720:], (K, 1))

        # Supply residual history for direction/body pools at this origin: strictly past-only slice.
        eps_hist = eps0_full[:o]
        active_hist = active_full[:o]
        active_eps = eps_hist[active_hist]
        body_up_pool = active_eps[(active_eps > 0) & (active_eps <= u_up_train)]
        body_dn_pool = -active_eps[(active_eps < 0) & (-active_eps <= u_dn_train)]
        if len(body_up_pool) < 30:
            body_up_pool = active_eps[active_eps > 0]
        if len(body_dn_pool) < 30:
            body_dn_pool = -active_eps[active_eps < 0]
        p_tail_up = float(np.mean(active_eps[active_eps > 0] > u_up_train)) if np.any(active_eps > 0) else 0.025
        p_tail_dn = float(np.mean((-active_eps[active_eps < 0]) > u_dn_train)) if np.any(active_eps < 0) else 0.025
        p_up_fallback = float(np.mean(active_eps > 0)) if len(active_eps) else 0.5
        up_base = np.where((eps_hist[-720:] > 0) & active_hist[-720:], 1.0, 0.0) if len(eps_hist) else np.zeros(0)
        act_base = active_hist[-720:].astype(float) if len(active_hist) else np.zeros(0)
        eps_up_hist = np.tile(up_base, (K, 1))
        eps_active_hist = np.tile(act_base, (K, 1))
        if eps_up_hist.shape[1] < 720:
            pad = 720 - eps_up_hist.shape[1]
            eps_up_hist = np.pad(eps_up_hist, ((0, 0), (pad, 0)))
            eps_active_hist = np.pad(eps_active_hist, ((0, 0), (pad, 0)))

        if path_cal.constant_supply_direction:
            mix0 = s_resid_mix[market]
            body_up_pool = np.asarray(mix0["body_up"], dtype=float)
            body_dn_pool = np.asarray(mix0["body_dn"], dtype=float)
            p_tail_up = float(mix0["p_tail_up"])
            p_tail_dn = float(mix0["p_tail_dn"])
            p_up_fallback = float(mix0["p_up"])

        b_pools = {ch: origin_borrow_pools(market, ch, b_gpd, int(cfull.loc[o, "hour"])) for ch in ["Bp", "Bm"]}
        # Forecast-origin re-anchor ratios: strictly past-only and then frozen over the 24h path.
        c_body_origin = {ch: trailing_ratio(b_obs[ch], b_train_pred[ch], o, BORROW_CT_BODY_W) for ch in ["Bp", "Bm"]}
        c_tail_origin = {
            ch: trailing_ratio(bt_obs[ch], bt_train_pred[ch], o, BORROW_CT_TAIL_W)
            for ch in ["Bp", "Bm"]
        }
        if path_cal.activity_s > 0:
            activity_mult = rng.lognormal(
                mean=-0.5 * path_cal.activity_s ** 2,
                sigma=path_cal.activity_s,
                size=K,
            )
        else:
            activity_mult = np.ones(K)

        rho_bs = 0.0
        if path_cal.bs_coupling:
            w = int(path_cal.bs_window)
            lo = max(1, o - w)
            b_level = cfull["logB"].to_numpy(float)
            b_apr_path = pd.to_numeric(cfull["borrow_apr"], errors="coerce").ffill().fillna(0.0).to_numpy(float)
            b_innov = np.diff(b_level[lo - 1:o]) - b_apr_path[lo:o] * DT
            s_innov = sfull["net_mark"].fillna(0.0).to_numpy(float)[lo:o]
            ok = np.isfinite(b_innov) & np.isfinite(s_innov)
            if ok.sum() >= 48 and np.std(b_innov[ok]) > EPS and np.std(s_innov[ok]) > EPS:
                rho_bs = float(np.corrcoef(b_innov[ok], s_innov[ok])[0, 1])
            rho_bs = float(np.clip(rho_bs, -0.8, 0.8))                       # data-estimated correlation
            rho_bs = float(np.clip(path_cal.coupling_strength * rho_bs, -0.98, 0.98))  # imposed strength

        if path_cal.drift_strength > 0:
            w = int(path_cal.drift_window)
            recent = sfull["net_mark"].fillna(0.0).to_numpy(float)[max(0, o - w):o]
            drift_ref = float(np.mean(recent) * H) if len(recent) else 0.0
        else:
            drift_ref = 0.0

        # borrow per-channel path clustering multiplier (held over the 24h path), and the
        # borrow cumulative drift reference (recent realized hourly Δlog B, scaled to 24h).
        if path_cal.borrow_activity_s > 0:
            borrow_mult = {ch: rng.lognormal(-0.5 * path_cal.borrow_activity_s ** 2,
                                             path_cal.borrow_activity_s, K) for ch in ["Bp", "Bm"]}
        else:
            borrow_mult = {ch: np.ones(K) for ch in ["Bp", "Bm"]}
        if path_cal.borrow_drift_strength > 0:
            wb = int(path_cal.borrow_drift_window)
            b_recent = np.diff(cfull["logB"].to_numpy(float)[max(0, o - wb):o + 1])
            borrow_drift_ref = float(np.mean(b_recent) * H) if len(b_recent) else 0.0
        else:
            borrow_drift_ref = 0.0

        simB = np.zeros((K, H + 1)); simS = np.zeros((K, H + 1)); simR = np.zeros((K, H + 1))
        simB[:, 0] = logB; simS[:, 0] = logS; simR[:, 0] = rt
        for h in range(H):
            t = o + h
            xt = o if freeze_exog else t   # peer/aave levels frozen at origin under the forecasting test
            feat = make_dynamic_features_numpy(static, t, logB, logS, rt, float(peerU[xt]), float(peerApr[xt]),
                                               float(aave[xt]), bcnt_hist, smark_hist, logS_known,
                                               fallback_psi[market], cal.supply_scale_w[market],
                                               sx_caps={ch: b_models[ch].sx_max for ch in ["Bp", "Bm"]},
                                               freeze_exog=freeze_exog, origin=o, exog_override=exog_override)
            U = np.asarray(feat["U"], dtype=float)
            apr = np.asarray(feat["borrow_apr"], dtype=float)
            borrow_accr = apr * DT
            # No-fee accounting correction: all borrower interest is credited to suppliers.
            # The original dev joint_sim.py omitted this term; keep it switchable so the
            # repo can reproduce both dev-exact and corrected accounting runs.
            if INCLUDE_SUPPLY_ACCRUAL:
                supply_accr = np.log1p(U * np.expm1(borrow_accr))
            else:
                supply_accr = 0.0

            # Borrow body/tail counts and marks.
            netB = np.zeros(K)
            new_counts = {}
            for ch, sign in [("Bp", 1.0), ("Bm", -1.0)]:
                lam_body = b_models[ch].predict_from_feature_dict(feat, market_i)
                fallback_lam = float(np.nanmean(b_train_pred[ch][:max(o, 1)]))
                if not np.isfinite(fallback_lam) or fallback_lam <= 0:
                    fallback_lam = float(np.nanmean(b_obs[ch][:max(o, 1)]))
                if not np.isfinite(fallback_lam) or fallback_lam <= 0:
                    fallback_lam = 1e-6
                lam_body = np.where(np.isfinite(lam_body), lam_body, fallback_lam)
                lam_body = np.maximum(lam_body, 1e-12) * c_body_origin[ch] * borrow_mult[ch]
                if cal.b_tail_models is not None:
                    lam_tail = cal.b_tail_models[ch].predict_from_feature_dict(feat, market_i)
                    fallback_tail = float(tail_rates[ch])
                    lam_tail = np.where(np.isfinite(lam_tail), lam_tail, fallback_tail)
                    lam_tail = np.maximum(lam_tail, 1e-12) * c_tail_origin[ch] * borrow_mult[ch]
                else:
                    lam_tail = tail_rates[ch] * c_tail_origin[ch] * borrow_mult[ch]
                nb, nt = sample_borrow_counts(rng, lam_body, b_models[ch].r, lam_tail)
                sums = np.zeros(K)
                tp = b_gpd[(market, ch)]
                for k in range(K):
                    body_draw = sample_from_pool(rng, b_pools[ch], int(nb[k])).sum()
                    if nt[k] > 0:
                        draws = tp["u"] + genpareto.rvs(tp["xi"], loc=0.0, scale=tp["beta"], size=int(nt[k]), random_state=rng)
                        tail_draw = np.minimum(draws, tp.get("cap", np.inf)).sum()
                    else:
                        tail_draw = 0.0
                    sums[k] = body_draw + tail_draw
                netB += sign * sums
                new_counts[ch] = nb + nt

            # Supply activity, scale, location, direction, body/tail residual.
            pA = predict_supply_gate_from_feature_dict(s_gate[market], feat)
            pA = np.clip(pA * activity_mult, PCLIP, 1.0 - PCLIP)
            A = rng.random(K) < pA
            psi = feat["psi"]
            mu = predict_supply_mu_from_feature_dict(s_mu, feat)
            recent_act = eps_active_hist[:, -SUPPLY_DIRECTION_W:].sum(axis=1)
            recent_up = eps_up_hist[:, -SUPPLY_DIRECTION_W:].sum(axis=1)
            p_up = np.divide(recent_up, recent_act, out=np.full(K, p_up_fallback), where=recent_act >= 10)
            if path_cal.constant_supply_direction:
                p_up = np.full(K, p_up_fallback)
            p_up = np.clip(p_up, PCLIP, 1.0 - PCLIP)
            is_up = rng.random(K) < p_up
            eps0_new = np.zeros(K)
            for k in range(K):
                if not A[k]:
                    continue
                if is_up[k]:
                    if rng.random() < p_tail_up:
                        tp = s_gpd[(market, "S+")]
                        eps0_new[k] = tp["u"] + genpareto.rvs(tp["xi"], loc=0.0, scale=tp["beta"], random_state=rng)
                    else:
                        eps0_new[k] = sample_from_pool(rng, body_up_pool, 1)[0]
                else:
                    if rng.random() < p_tail_dn:
                        tp = s_gpd[(market, "S-")]
                        eps0_new[k] = -(tp["u"] + genpareto.rvs(tp["xi"], loc=0.0, scale=tp["beta"], random_state=rng))
                    else:
                        eps0_new[k] = -sample_from_pool(rng, body_dn_pool, 1)[0]
            markS = A.astype(float) * psi * (mu + eps0_new)
            if path_cal.churn_rho != 0.0:
                markS = markS + float(path_cal.churn_rho) * smark_hist[:, -1]
            if path_cal.bs_coupling and rho_bs != 0.0:
                # Variance-preserving Gaussian-copula style dependence injection.
                # Borrow is kept unchanged; supply is rotated toward centered borrow
                # innovations so the calibrated borrow marginal remains intact.
                b_center = netB - float(np.mean(netB))
                s_mean = float(np.mean(markS))
                s_center = markS - s_mean
                sd_b = float(np.std(b_center))
                sd_s = float(np.std(s_center))
                if sd_b > EPS and sd_s > EPS:
                    if path_cal.dev_coupling_formula:
                        markS = (
                            np.sqrt(max(0.0, 1.0 - rho_bs ** 2)) * markS
                            + rho_bs * (sd_s / sd_b) * b_center
                        )
                    else:
                        markS = (
                            np.sqrt(max(0.0, 1.0 - rho_bs ** 2)) * s_center
                            + rho_bs * (sd_s / sd_b) * b_center
                            + s_mean
                        )
            # Current-cap convention: stochastic withdrawal cannot push supply below current borrow.
            cap = np.minimum(logB - logS, 0.0)
            markS = np.maximum(markS, cap)

            logB = logB + netB + borrow_accr
            logS = logS + markS + supply_accr
            # Hard state safety: keep B within feasible [0.001S, 0.999S].
            logB = np.minimum(logB, logS + np.log(0.999))
            logB = np.maximum(logB, logS + np.log(0.001))
            Un = np.clip(np.exp(logB - logS), 1e-6, 0.999)
            err = np.where(Un > U_TARGET, (Un - U_TARGET) / (1 - U_TARGET), (Un - U_TARGET) / U_TARGET)
            rt = np.clip(rt + SPEED * err * DT, RT_MIN, RT_MAX)

            for ch in ["Bp", "Bm"]:
                bcnt_hist[ch] = np.column_stack([bcnt_hist[ch][:, 1:], new_counts[ch]])
            smark_hist = np.column_stack([smark_hist[:, 1:], markS])
            eps_up_hist = np.column_stack([eps_up_hist[:, 1:], ((eps0_new > 0) & A).astype(float)])
            eps_active_hist = np.column_stack([eps_active_hist[:, 1:], A.astype(float)])
            simB[:, h + 1] = logB
            simS[:, h + 1] = logS
            simR[:, h + 1] = rt

        if path_sink is not None:   # dump hourly K-paths for this origin (plotting)
            path_sink.append(dict(origin=int(o), origin_hour=int(cfull.loc[o, "hour"]),
                                  logB=simB.copy(), logS=simS.copy(), rt=simR.copy()))

        obsB = float(cfull.loc[o + H, "logB"] - cfull.loc[o, "logB"])
        obsS = float(cfull.loc[o + H, "logS"] - cfull.loc[o, "logS"])
        sim_dB = simB[:, -1] - simB[:, 0]
        sim_dS = simS[:, -1] - simS[:, 0]
        if path_cal.drift_strength > 0:
            shift = float(path_cal.drift_strength) * (drift_ref - float(np.median(sim_dS)))
            shift = float(np.clip(shift, -float(path_cal.drift_clip), float(path_cal.drift_clip)))
            sim_dS = sim_dS + shift
        if path_cal.borrow_drift_strength > 0:
            shiftB = float(path_cal.borrow_drift_strength) * (borrow_drift_ref - float(np.median(sim_dB)))
            shiftB = float(np.clip(shiftB, -float(path_cal.borrow_drift_clip), float(path_cal.borrow_drift_clip)))
            sim_dB = sim_dB + shiftB

        for series, obs, sim in [("B", obsB, sim_dB), ("S", obsS, sim_dS), ("U", obsB - obsS, sim_dB - sim_dS)]:
            q = np.quantile(sim, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
            rows.append({
                "market": market, "origin_hour": int(cfull.loc[o, "hour"]), "series": series,
                "obs": obs, "q05": q[0], "q10": q[1], "q25": q[2], "q50": q[3],
                "q75": q[4], "q90": q[5], "q95": q[6],
                "origin_crps": crps_sample(sim, obs),
                "origin_pit": float(np.mean(sim <= obs)),
                "origin_cov50": bool(q[2] <= obs <= q[4]),
                "origin_cov80": bool(q[1] <= obs <= q[5]),
                "origin_cov90": bool(q[0] <= obs <= q[6]),
                "origin_ci90_half_width": float((q[6] - q[0]) / 2.0),
                "origin_bias_pct": float((np.expm1(q[3]) - np.expm1(obs)) * 100.0),
            })
    return pd.DataFrame(rows)


def run(split: str, n_origins: int | None, seed: int, stride: int, progress: bool = False,
        path_cals: dict[str, PathCalibration] | None = None, out_dir: Path | None = None,
        label: str = "calibrated_joint") -> pd.DataFrame:
    cal = fit_calibration_once()
    out_dir = OUT if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for i, mid in enumerate(MARKETS):
        market = cal.id_to_name[mid]
        pc = PathCalibration() if path_cals is None else path_cals.get(market, PathCalibration())
        all_rows.append(simulate_one_market(mid, split=split, seed=seed + i * 1000, cal=cal,
                                            n_origins=n_origins, stride=stride, progress=progress,
                                            path_cal=pc))
    detail = pd.concat(all_rows, ignore_index=True)
    detail.to_csv(out_dir / f"{label}_origin_predictions_{split}.csv", index=False)
    metrics = []
    for (market, series), g in detail.groupby(["market", "series"]):
        pit = g["origin_pit"].to_numpy(float)
        metrics.append({
            "market": market, "series": series, "n": int(len(g)),
            "crps": float(g["origin_crps"].mean()),
            "cov50": float(g["origin_cov50"].mean()),
            "cov80": float(g["origin_cov80"].mean()),
            "cov90": float(g["origin_cov90"].mean()),
            "ci90_half_width": float(g["origin_ci90_half_width"].mean()),
            "median_bias_pct": float(g["origin_bias_pct"].mean()),
            "pit_ks_p": float(kstest(pit, "uniform").pvalue) if len(pit) > 3 else np.nan,
        })
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out_dir / f"{label}_metrics_{split}.csv", index=False)
    return metrics


def compare_numpy_vs_pandas(seed: int = 123) -> None:
    """Smoke-test the numpy feature path against the original pandas feature builder for one origin/hour.

    This checks the risky part of the speed rewrite: dynamic feature construction and model predictions.
    Sampling is not compared here because the draw order changes once the implementation is vectorized.
    """
    cal = fit_calibration_once()
    id_to_name = cal.id_to_name
    mid = MARKETS[0]
    market = id_to_name[mid]
    market_i = 0
    bfull, bspans = concat_splits("borrow_features", mid, ["train", "validate"])
    sfull, _ = concat_splits("supply_features", mid, ["train", "validate"])
    cfull, _ = concat_splits("combined_features", mid, ["train", "validate"])
    o = bspans["validate"].start
    Ktest = min(K, 25)
    rng = np.random.default_rng(seed)
    logB = np.full(Ktest, float(cfull.loc[o, "logB"])) + rng.normal(0, 1e-4, Ktest)
    logS = np.full(Ktest, float(cfull.loc[o, "logS"])) + rng.normal(0, 1e-4, Ktest)
    rt = np.full(Ktest, float(cfull.loc[o, "ln_rt"])) + rng.normal(0, 1e-6, Ktest)
    bcnt_hist = {}
    for ch in ["Bp", "Bm"]:
        hist = bfull[f"cnt_{ch}"].fillna(0).to_numpy(float)[:o]
        hist = np.pad(hist, (max(0, 720 - len(hist)), 0))[-720:]
        bcnt_hist[ch] = np.tile(hist, (Ktest, 1))
    smark_hist = sfull["net_mark"].fillna(0).to_numpy(float)[:o]
    smark_hist = np.pad(smark_hist, (max(0, 720 - len(smark_hist)), 0))[-720:]
    smark_hist = np.tile(smark_hist, (Ktest, 1))
    eps_hist = np.zeros_like(smark_hist)
    logS_known = cfull["logS"].to_numpy(float)
    peerU = bfull["U"].to_numpy(float) - bfull["xmkt_U_dev"].to_numpy(float)
    peerApr = bfull["borrow_apr"].to_numpy(float) - bfull["xmkt_apr_dev"].to_numpy(float)
    aave = sfull["aave_apy"].to_numpy(float) if "aave_apy" in sfull.columns else np.zeros(len(sfull))

    base = cfull.iloc[o].copy()
    base["_psi_fallback"] = cal.fallback_psi[market]
    pandas_feat = make_dynamic_row(base, logB, logS, rt, float(peerU[o]), float(peerApr[o]), float(aave[o]),
                                   bcnt_hist, smark_hist, eps_hist, logS_known, o)

    borrow_static_extra = [f"own_act_30d_{ch}" for ch in ["Bp", "Bm"]]
    static_cols = sorted(
        (
            set(EXOG_B + STRUCT_B + TIME + SLOW_B + SUPPLY_GATE_FEATURES + SUPPLY_MU_FEATURES + ["aave_apy"])
            - set(RECOMPUTED_FEATURES["shared_state"])
            - set(RECOMPUTED_FEATURES["borrow_only"])
            - set(RECOMPUTED_FEATURES["supply_only"])
        ) | set(borrow_static_extra)
    )
    static = {}
    borrow_static_source = set(EXOG_B + STRUCT_B + TIME + SLOW_B + borrow_static_extra)
    for c in static_cols:
        # Borrow GLMs were fit on borrow_features. For overlapping names (notably proto_act_168h),
        # use borrow_features so the simulation feature vector matches the fitted dev model.
        if c in borrow_static_source and c in bfull.columns:
            static[c] = pd.to_numeric(bfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in sfull.columns:
            static[c] = pd.to_numeric(sfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in cfull.columns:
            static[c] = pd.to_numeric(cfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in bfull.columns:
            static[c] = pd.to_numeric(bfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
    numpy_feat = make_dynamic_features_numpy(static, o, logB, logS, rt, float(peerU[o]), float(peerApr[o]),
                                             float(aave[o]), bcnt_hist, smark_hist, logS_known,
                                             cal.fallback_psi[market])

    check_cols = sorted(
        set(["U", "borrow_apr", "supply_apy", "spread", "psi", "eps_lag1", "nm6_norm", "dlogS_7d", "dlogS_30d"])
        | set(borrow_body_features("Bp"))
        | set(SUPPLY_GATE_FEATURES)
        | set(SUPPLY_MU_FEATURES)
    )
    max_diff = 0.0
    worst = None
    for c in check_cols:
        if c in pandas_feat.columns and c in numpy_feat:
            a = pd.to_numeric(pandas_feat[c], errors="coerce").to_numpy(float)
            b = np.asarray(numpy_feat[c], dtype=float)
            d = float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
            if d > max_diff:
                max_diff = d
                worst = c
    pred_checks = {}
    for ch in ["Bp", "Bm"]:
        p_pd = cal.b_models[ch].predict(pandas_feat, market_i)
        p_np = cal.b_models[ch].predict_from_feature_dict(numpy_feat, market_i)
        pred_checks[f"borrow_{ch}_maxdiff"] = float(np.nanmax(np.abs(p_pd - p_np)))
    pg_pd = predict_supply_gate_many(cal.s_gate[market], pandas_feat)
    pg_np = predict_supply_gate_from_feature_dict(cal.s_gate[market], numpy_feat)
    pm_pd = predict_supply_mu_many(cal.s_mu, pandas_feat)
    pm_np = predict_supply_mu_from_feature_dict(cal.s_mu, numpy_feat)
    pred_checks["supply_gate_maxdiff"] = float(np.nanmax(np.abs(pg_pd - pg_np)))
    pred_checks["supply_mu_maxdiff"] = float(np.nanmax(np.abs(pm_pd - pm_np)))
    print(json.dumps({"feature_maxdiff": max_diff, "worst_feature": worst, **pred_checks}, indent=2))
    tol = 1e-8
    if max_diff > tol or any(v > tol for v in pred_checks.values()):
        raise SystemExit("numpy-vs-pandas comparison failed")


def write_audit() -> None:
    feature_sources = []
    for comp, feats in [
        ("borrow_body_Bp", borrow_body_features("Bp")),
        ("borrow_body_Bm", borrow_body_features("Bm")),
        ("supply_activity_gate", SUPPLY_GATE_FEATURES),
        ("supply_conditional_mean", SUPPLY_MU_FEATURES),
    ]:
        for f in feats:
            if f in RECOMPUTED_FEATURES["shared_state"]:
                src = "simulated shared state"
            elif f in RECOMPUTED_FEATURES["borrow_only"]:
                src = "simulated borrow/supply history"
            elif f in RECOMPUTED_FEATURES["supply_only"]:
                src = "simulated supply history"
            elif f in TEACHER_FORCED_FEATURES["exogenous_market_paths"]:
                src = "known exogenous path / origin context"
            else:
                src = "static feature path"
            feature_sources.append({"component": comp, "feature": f, "source": src})
    pd.DataFrame(feature_sources).to_csv(OUT / "component_feature_sources.csv", index=False)
    audit = {
        "scope": "premature join of current standalone borrow and supply plants before supply path corrections/refits",
        "horizon_hours": H,
        "paths": K,
        "default_origin_stride_hours": 6,
        "recomputed_features": RECOMPUTED_FEATURES,
        "teacher_forced_or_frozen_features": TEACHER_FORCED_FEATURES,
        "important_assumptions": [
            "Supply accrual is added with exact no-fee level accounting: log(1 + U_t * (exp(borrow_apr_t * DT) - 1)).",
            "Borrow accrual is added as borrow_apr_t * DT in logB.",
            "Spread is recomputed as simulated in-protocol supply APY minus the known/frozen Aave APY path.",
            "Borrow logS, dlogS_7d, and dlogS_30d are recomputed from simulated logS where possible; long lags use known pre-origin history.",
            "Borrow and supply empirical body pools are frozen at forecast origin to avoid using future held-out marks.",
            "This copied calibration simulator can enable supply path-level corrections m_k, churn rho, drift re-anchor and borrow-supply coupling through PathCalibration.",
            "The simulator streams origin-level CRPS, interval coverage, median bias, interval width, and PIT values into the output metric table.",
            "Borrow intensity is capped at the dev-equivalent lambda cap of 1000 for numerical safety.",
        ],
        "component_feature_sources_csv": str(OUT / "component_feature_sources.csv"),
    }
    (OUT / "feature_recompute_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validate", choices=["validate", "test"])
    ap.add_argument("--origins", type=int, default=None, help="limit number of origins per market for smoke tests")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--stride", type=int, default=6, help="origin stride in hours; default 6")
    ap.add_argument("--paths", type=int, default=150, help="Monte Carlo paths per origin")
    ap.add_argument("--run", action="store_true", help="actually run the simulator; default only writes/prints audit")
    ap.add_argument("--progress", action="store_true", help="print one progress line per market/origin")
    ap.add_argument("--compare-pandas", action="store_true", help="smoke-test numpy feature path against original pandas feature builder")
    ap.add_argument("--activity-s", type=float, default=0.0)
    ap.add_argument("--churn-rho", type=float, default=0.0)
    ap.add_argument("--drift-strength", type=float, default=0.0)
    ap.add_argument("--drift-window", type=int, default=168)
    ap.add_argument("--drift-clip", type=float, default=0.08)
    ap.add_argument("--bs-coupling", action="store_true")
    ap.add_argument("--bs-window", type=int, default=720)
    ap.add_argument("--dev-coupling-formula", action="store_true")
    ap.add_argument("--constant-supply-direction", action="store_true")
    args = ap.parse_args()
    global K
    K = int(args.paths)
    write_audit()
    if args.compare_pandas:
        compare_numpy_vs_pandas(args.seed)
        if not args.run:
            return
    if not args.run:
        print("\nDry-run/audit only. Re-run with --run after reviewing the feature map.")
        return
    pc = PathCalibration(
        activity_s=args.activity_s,
        churn_rho=args.churn_rho,
        drift_strength=args.drift_strength,
        drift_window=args.drift_window,
        drift_clip=args.drift_clip,
        bs_coupling=args.bs_coupling,
        bs_window=args.bs_window,
        dev_coupling_formula=args.dev_coupling_formula,
        constant_supply_direction=args.constant_supply_direction,
    )
    id_to_name, _ = market_maps()
    metrics = run(
        args.split,
        args.origins,
        args.seed,
        args.stride,
        progress=args.progress,
        path_cals={id_to_name[m]: pc for m in MARKETS},
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
