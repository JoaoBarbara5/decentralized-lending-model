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
OUT = SCRIPT_DIR / "out"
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

# Current premature-join windows.
H = 24
K = 150
BORROW_CT_BODY_W = 672       # 4 weeks
BORROW_CT_TAIL_W = 672       # 4 weeks
BORROW_BODY_MARK_W = 336     # current borrow body mark window used in dev/final borrow
SUPPLY_SCALE_W = 168         # current justified common scale window
SUPPLY_DIRECTION_W = 72      # current direct-validation winner retained for now
SUPPLY_BODY_MARK_W = 72      # current direct-validation winner retained for now
SUPPLY_TAIL_Q = 0.975
PCLIP = 1e-5
BORROW_EVENTS_CACHE = None
MAX_BORROW_COUNT_MEAN = 20.0  # numerical safety cap; train hourly max body counts are <=13
MAX_BORROW_COUNT_SAMPLE = 30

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
    tail_rates: dict[str, float]
    b_gpd: dict[tuple[str, str], dict[str, float]]
    s_gate: dict[str, tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray, list[str]]]
    s_mu: tuple[Ridge, np.ndarray, np.ndarray, np.ndarray, float, dict[str, float]]
    fallback_psi: dict[str, float]
    s_gpd: dict[tuple[str, str], dict[str, float]]


def fit_calibration_once() -> Calibration:
    id_to_name, _ = market_maps()
    s_mu = fit_supply_mu(id_to_name)
    return Calibration(
        id_to_name=id_to_name,
        b_models=fit_borrow_count_models(id_to_name),
        tail_rates=train_tail_rates(),
        b_gpd=load_borrow_gpd(id_to_name),
        s_gate=fit_supply_gate_models(id_to_name),
        s_mu=s_mu,
        fallback_psi=s_mu[-1],
        s_gpd=load_supply_tail_params(),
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
        mdl = PoissonRegressor(alpha=0.01, max_iter=1000).fit(Xs, y)
        mu = np.maximum(mdl.predict(Xs), 1e-9)
        models[ch] = BorrowCountModel(ch, mdl, sc, scaled_idx, cols, feats, fit_nb_r(y, mu), winsor)
    return models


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
    out = {}
    for _, r in d.iterrows():
        ch = "Bp" if r["channel"] == "B+" else "Bm"
        out[(str(r["market"]), ch)] = {"u": float(r["u_log"]), "xi": float(r["xi"]), "beta": float(r["beta"])}
    return out


def fit_supply_gate_models(id_to_name: dict[str, str]) -> dict[str, tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray, list[str]]]:
    out = {}
    for m in MARKETS:
        name = id_to_name[m]
        tr = read_split("supply_features", "train", m).copy()
        if "active" not in tr.columns:
            tr["active"] = (tr["net_mark"].abs() > EPS).astype(int)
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
    x = np.abs(x[np.abs(x) > EPS])
    if len(x) < 10:
        return max(float(fallback), 1e-3)
    return max(float(np.median(x)), 1e-3)


def fit_supply_mu(id_to_name: dict[str, str]) -> tuple[Ridge, np.ndarray, np.ndarray, np.ndarray, float, dict[str, float]]:
    Xs, ys = [], []
    fallback_psi = {}
    for m in MARKETS:
        name = id_to_name[m]
        tr = read_split("supply_features", "train", m).copy()
        net = tr["net_mark"].to_numpy(float)
        active = np.abs(net) > EPS
        fallback = float(np.nanmedian(np.abs(net[active]))) if active.any() else 1e-3
        fallback_psi[name] = fallback
        psi = np.zeros(len(tr))
        for i in range(len(tr)):
            psi[i] = psi_trailing(net[:i], SUPPLY_SCALE_W, fallback)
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
            row[f"selfx_{ch}_{L}h"] = h[:, -L:].sum(axis=1)
        row[f"own_act_30d_{ch}"] = (h[:, -720:].sum(axis=1) > 0).astype(float) if h.shape[1] >= 720 else (h.sum(axis=1) > 0).astype(float)
    row["act_24h"] = (np.abs(smark_hist[:, -24:]) > EPS).mean(axis=1)
    psi = np.array([psi_trailing(smark_hist[i], SUPPLY_SCALE_W, float(base.get("_psi_fallback", 1e-3))) for i in range(Kp)])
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
    x[x <= EPS] = np.nan
    with np.errstate(all="ignore"):
        psi = np.nanmedian(x, axis=1)
    return np.where(np.isfinite(psi), np.maximum(psi, 1e-3), max(float(fallback), 1e-3))


def make_dynamic_features_numpy(static: dict[str, np.ndarray], t: int, logB: np.ndarray, logS: np.ndarray,
                                rt: np.ndarray, peerU: float, peerApr: float, aave_apy: float,
                                bcnt_hist: dict[str, np.ndarray], smark_hist: np.ndarray,
                                logS_history: np.ndarray, fallback_psi: float) -> dict[str, np.ndarray]:
    Kp = len(logB)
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
        for L in SELFX_LAGS:
            feat[f"selfx_{ch}_{L}h"] = h[:, -L:].sum(axis=1)
        feat[f"own_act_30d_{ch}"] = (h[:, -720:].sum(axis=1) > 0).astype(float)
    psi = buf_scale_many(smark_hist, fallback_psi)
    feat["act_24h"] = (np.abs(smark_hist[:, -24:]) > EPS).mean(axis=1)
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
        p_train = SCRIPT_DIR.parent / "borrow" / "borrow_log_increments_train.csv"
        p_val = SCRIPT_DIR.parent / "borrow" / "borrow_log_increments_validate.csv"
        ev = pd.concat([pd.read_csv(p_train), pd.read_csv(p_val)], ignore_index=True)
        ev["model_hour"] = pd.to_numeric(ev["model_hour"], errors="coerce")
        ev["abs_xi"] = ev["log_increment"].abs()
        BORROW_EVENTS_CACHE = ev
    return BORROW_EVENTS_CACHE


def origin_borrow_pools(market: str, ch: str, tail_params: dict, origin_hour: int) -> np.ndarray:
    """Borrow body empirical pool frozen at forecast origin, strictly past-only.

    Uses train marks plus validation marks before origin_hour. If the recent origin-window
    body pool is too small, falls back to all past body marks, never future marks.
    """
    events = get_borrow_events()
    lab = "B+" if ch == "Bp" else "B-"
    ev = events[(events["market"] == market) & (events["channel"] == lab)].copy()
    ev = ev[ev["model_hour"] < origin_hour]
    u = tail_params[(market, ch)]["u"]
    body = ev[(ev["abs_xi"] > 0) & (ev["abs_xi"] <= u)].copy()
    recent = body[body["model_hour"] >= origin_hour - BORROW_BODY_MARK_W * 3600]
    pool = recent if len(recent) >= 30 else body
    if len(pool) == 0:
        return np.array([0.0])
    return pool["abs_xi"].to_numpy(float)



def precompute_supply_residual_series(sfull: pd.DataFrame, train_n: int, mu_tuple, fallback_psi: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Causal supply residual series over train+eval path, computed once per market.

    psi_t uses only net marks strictly before t. Thresholds are train-only.
    During each forecast origin we still slice strictly before origin, so no future
    validation residuals enter the body/direction pools.
    """
    hist = sfull.copy()
    net = hist["net_mark"].fillna(0.0).to_numpy(float)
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
    active = np.abs(net) > EPS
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
    active = np.abs(net) > EPS
    train_active = active[:len(train)]
    e_train = eps0[:len(train)][train_active]
    up = e_train[e_train > 0]
    dn = -e_train[e_train < 0]
    u_up = float(np.quantile(up, SUPPLY_TAIL_Q)) if len(up) else np.inf
    u_dn = float(np.quantile(dn, SUPPLY_TAIL_Q)) if len(dn) else np.inf
    return net, eps0, active, u_up, u_dn


def simulate_one_market(mid: str, split: str, seed: int, cal: Calibration, n_origins: int | None = None,
                        stride: int = 6, progress: bool = False) -> pd.DataFrame:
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

    # Full known feature paths. Combined is used for targets/known exogenous context.
    bfull, bspans = concat_splits("borrow_features", mid, ["train", split])
    sfull, sspans = concat_splits("supply_features", mid, ["train", split])
    cfull, cspans = concat_splits("combined_features", mid, ["train", split])
    target_slice = bspans[split]
    start = target_slice.start
    stop = target_slice.stop
    # Peer baselines are known/frozen outside paths implied by observed panel.
    peerU = bfull["U"].to_numpy(float) - bfull["xmkt_U_dev"].to_numpy(float)
    peerApr = bfull["borrow_apr"].to_numpy(float) - bfull["xmkt_apr_dev"].to_numpy(float)
    aave = sfull["aave_apy"].to_numpy(float) if "aave_apy" in sfull.columns else np.zeros(len(sfull))
    eps0_full, active_full, u_up_train, u_dn_train = precompute_supply_residual_series(
        sfull, start, s_mu, fallback_psi[market]
    )
    static_cols = sorted(
        set(EXOG_B + STRUCT_B + TIME + SLOW_B + SUPPLY_GATE_FEATURES + SUPPLY_MU_FEATURES + ["aave_apy"])
        - set(RECOMPUTED_FEATURES["shared_state"])
        - set(RECOMPUTED_FEATURES["borrow_only"])
        - set(RECOMPUTED_FEATURES["supply_only"])
    )
    static = {}
    for c in static_cols:
        if c in cfull.columns:
            static[c] = pd.to_numeric(cfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in bfull.columns:
            static[c] = pd.to_numeric(bfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in sfull.columns:
            static[c] = pd.to_numeric(sfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)

    # Precompute observed/predicted counts for c_t ratios over known history.
    b_train_pred = {}
    b_obs = {}
    for ch in ["Bp", "Bm"]:
        pred = b_models[ch].predict(bfull, market_i)
        b_train_pred[ch] = np.where(np.isfinite(pred), pred, np.nanmean(pred[:start]))
        b_obs[ch] = bfull[f"body_cnt_{ch}"].fillna(0).to_numpy(float)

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
        logS = np.full(K, float(cfull.loc[o, "logS"]))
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

        b_pools = {ch: origin_borrow_pools(market, ch, b_gpd, int(cfull.loc[o, "hour"])) for ch in ["Bp", "Bm"]}
        # Forecast-origin re-anchor ratios: strictly past-only and then frozen over the 24h path.
        c_body_origin = {ch: trailing_ratio(b_obs[ch], b_train_pred[ch], o, BORROW_CT_BODY_W) for ch in ["Bp", "Bm"]}
        c_tail_origin = {
            ch: trailing_ratio(
                bfull[f"tail_cnt_{ch}"].fillna(0).to_numpy(float),
                np.full(len(bfull), tail_rates[ch]),
                o,
                BORROW_CT_TAIL_W,
            )
            for ch in ["Bp", "Bm"]
        }

        simB = np.zeros((K, H + 1)); simS = np.zeros((K, H + 1))
        simB[:, 0] = logB; simS[:, 0] = logS
        for h in range(H):
            t = o + h
            feat = make_dynamic_features_numpy(static, t, logB, logS, rt, float(peerU[t]), float(peerApr[t]),
                                               float(aave[t]), bcnt_hist, smark_hist, logS_known,
                                               fallback_psi[market])
            U = np.asarray(feat["U"], dtype=float)
            apr = np.asarray(feat["borrow_apr"], dtype=float)
            borrow_accr = apr * DT
            # No-fee accounting: all interest accrued by borrowers is credited to suppliers.
            # In levels: ΔS = B * (exp(borrow_accr) - 1). Since U=B/S, the exact log-S
            # increment is log(1 + U * (exp(borrow_accr) - 1)). The approximation would be
            # U * borrow_accr, but the exact form keeps the accounting identity explicit.
            supply_accr = np.log1p(U * np.expm1(borrow_accr))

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
                lam_body = np.maximum(lam_body, 1e-12) * c_body_origin[ch]
                lam_tail = np.full(K, tail_rates[ch] * c_tail_origin[ch])
                nb, nt = sample_borrow_counts(rng, lam_body, b_models[ch].r, lam_tail)
                sums = np.zeros(K)
                tp = b_gpd[(market, ch)]
                for k in range(K):
                    body_draw = sample_from_pool(rng, b_pools[ch], int(nb[k])).sum()
                    if nt[k] > 0:
                        tail_draw = (tp["u"] + genpareto.rvs(tp["xi"], loc=0.0, scale=tp["beta"], size=int(nt[k]), random_state=rng)).sum()
                    else:
                        tail_draw = 0.0
                    sums[k] = body_draw + tail_draw
                netB += sign * sums
                new_counts[ch] = nb + nt

            # Supply activity, scale, location, direction, body/tail residual.
            pA = predict_supply_gate_from_feature_dict(s_gate[market], feat)
            A = rng.random(K) < pA
            psi = feat["psi"]
            mu = predict_supply_mu_from_feature_dict(s_mu, feat)
            recent_act = eps_active_hist[:, -SUPPLY_DIRECTION_W:].sum(axis=1)
            recent_up = eps_up_hist[:, -SUPPLY_DIRECTION_W:].sum(axis=1)
            p_up = np.divide(recent_up, recent_act, out=np.full(K, p_up_fallback), where=recent_act >= 10)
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

        obsB = float(cfull.loc[o + H, "logB"] - cfull.loc[o, "logB"])
        obsS = float(cfull.loc[o + H, "logS"] - cfull.loc[o, "logS"])
        sim_dB = simB[:, -1] - simB[:, 0]
        sim_dS = simS[:, -1] - simS[:, 0]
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


def run(split: str, n_origins: int | None, seed: int, stride: int, progress: bool = False) -> pd.DataFrame:
    cal = fit_calibration_once()
    all_rows = []
    for i, mid in enumerate(MARKETS):
        all_rows.append(simulate_one_market(mid, split=split, seed=seed + i * 1000, cal=cal,
                                            n_origins=n_origins, stride=stride, progress=progress))
    detail = pd.concat(all_rows, ignore_index=True)
    detail.to_csv(OUT / f"premature_joint_origin_predictions_{split}.csv", index=False)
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
    metrics.to_csv(OUT / f"premature_joint_metrics_{split}.csv", index=False)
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

    static_cols = sorted(
        set(EXOG_B + STRUCT_B + TIME + SLOW_B + SUPPLY_GATE_FEATURES + SUPPLY_MU_FEATURES + ["aave_apy"])
        - set(RECOMPUTED_FEATURES["shared_state"])
        - set(RECOMPUTED_FEATURES["borrow_only"])
        - set(RECOMPUTED_FEATURES["supply_only"])
    )
    static = {}
    for c in static_cols:
        if c in cfull.columns:
            static[c] = pd.to_numeric(cfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in bfull.columns:
            static[c] = pd.to_numeric(bfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
        elif c in sfull.columns:
            static[c] = pd.to_numeric(sfull[c], errors="coerce").ffill().fillna(0.0).to_numpy(float)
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
            "Supply path-level corrections m_k, churn rho, drift re-anchor and borrow-supply coupling are intentionally absent in this premature join.",
            "The simulator streams origin-level CRPS, interval coverage, median bias, interval width, and PIT values into the output metric table.",
            "Borrow count sampling uses a numerical safety cap on extreme self-fed NB means in this premature join; remove/refit this once final path calibration is done.",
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
    metrics = run(args.split, args.origins, args.seed, args.stride, progress=args.progress)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
