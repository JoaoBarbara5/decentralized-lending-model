"""
build_hourly_market_states.py

For each decoded Morpho Blue market in this repository, build a per-market hourly panel
that represents "what you would see if you queried the market and accrued interest
at that exact hour boundary".

State-anchoring logic
---------------------
Every Morpho user action (Supply, Borrow, Repay, Withdraw, Liquidate) calls
_accrueInterest first, then mutates principal balances in the same transaction:

  tx N:  AccrueInterest  → updates B, Sm by interest; emits R0, avgBorrowRate
         Supply          → updates Sm, totalSupplyShares; emits final balances

merge_comulative already contains all event rows in order.  The correct base for
forward accrual to a grid point t_k is therefore the LAST event row of ANY type
at or before t_k — which carries the final post-action balances.  The IRM state
(R0 = rateAtTarget) is carried forward from the preceding AccrueInterest event
via forward-fill, because it is only set on AccrueInterest rows.

What this script does
  1. Load ALL events per market; sort by (block_number, log_index).
  2. Forward-fill rateAtTarget_irm and avgBorrowRate_irm from each AccrueInterest
     row to all subsequent event rows until the next AccrueInterest.
  3. Build a shared UTC hourly grid across all kept markets.
  4. For each grid point t_k in each market's active life:
       a. Find the last event row (any type) at or before t_k.  This row gives
          the ground-truth post-action balances: B, Sm, Sh, Col.
       b. Read R0 from that row's forward-filled rateAtTarget_irm.
       c. Compute elapsed = t_k - row.timestamp_unix.
       d. Propagate R0 forward and compute the trapezoidal-average borrow rate
          (AdaptiveCurveIrm.sol lines 119-127):
            err       = (U − U0) / (1−U0)  if U > U0
                        (U − U0) / U0       otherwise
            lin_adapt = KP_SEC × err × elapsed
            R0_end    = clip(R0 × exp(lin_adapt),       MIN_R0, MAX_R0)
            R0_mid    = clip(R0 × exp(lin_adapt / 2),   MIN_R0, MAX_R0)
            avg_R0    = (R0 + R0_end + 2×R0_mid) / 4
            borrow_rate = avg_R0 × c(U)
       e. Synthetic accrual — Morpho.sol wTaylorCompounded (3rd order):
            r_dt     = borrow_rate × elapsed
            interest = B × (r_dt + r_dt²/2 + r_dt³/6)
            B_synth  = B + interest          (phi = 0, confirmed all 31 markets)
            Sm_synth = Sm + interest

Fallback for NaN R0 (if any early blocks predate IRM coverage):
  Use forward-filled avgBorrowRate_irm as a constant borrow rate; no propagation.
  Recorded in has_R0 = False.

Grid
----
Shared UTC hourly grid across all kept markets:
  start = ceil(min first-live-event timestamp / 3600) × 3600
  end   = floor(max last-event timestamp      / 3600) × 3600
Each per-market file starts at the market's first hour with live supply (Sm > 0).

Output
------
hourly_market_states/{market_id}.parquet  — one file per market
Columns (float64 unless noted):
  hour                     UTC datetime of the grid point
  hour_ts                  Unix timestamp of the grid point
  market_id                full 66-char market ID (str)
  totalBorrowAssets        B_synth  — B from anchor row + synthetic interest
  totalSupplyAssets_synth  Sm_synth — Sm from anchor row + synthetic interest
  totalSupplyShares        frozen from anchor row (shares unchanged by accrual)
  totalCollateral          frozen from anchor row
  U                        B_synth / Sm_synth
  R0                       rateAtTarget propagated to t_k (per-second WAD)
  borrow_rate              avg_R0 × c(U) (per-second WAD)
  borrow_rate_apy          borrow_rate / WAD × SPY × 100  (percent)
  supply_apy               borrow_rate_apy × U  (percent, phi=0)
  supply_exchange_rate     Sm_synth / totalSupplyShares
  available_liquidity      Sm_synth − B_synth
  n_ai_events              AccrueInterest events in (t_k−3600, t_k]  (int32)
  last_event_ts            Unix ts of last event (any type) ≤ t_k
  elapsed_since_event      t_k − last_event_ts  (seconds)
  has_R0                   True = full IRM propagation; False = fallback  (bool)

IRM constants (ConstantsLib / AdaptiveCurveIrm.sol)
  kP  = 50 / year  →  KP_SEC ≈ 1.585e-6 / s
  kd  = 4  (curve steepness)
  U0  = 0.9  (target utilization)
  phi = 0    (validate from ETH merge_comulative before relying on it)
"""

import math
import pathlib
import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# ── paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
MC_DIR      = PROJECT_DIR / "data" / "decoded_data" / "decoded_markets"
OUT_DIR     = PROJECT_DIR / "data" / "market_hourly_grid"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── IRM / protocol constants ───────────────────────────────────────────────────
WAD    = 1e18
SPY    = 365 * 24 * 3600
KP_SEC = 50.0 / SPY               # ≈ 1.585e-6 per second
U0     = 0.9
KD     = 4.0
PHI    = 0.0                       # confirmed zero across all 31 markets
HOUR   = 3600


# ── vectorised IRM helpers ─────────────────────────────────────────────────────

def _irm_err_vec(U: np.ndarray) -> np.ndarray:
    return np.where(U > U0, (U - U0) / (1.0 - U0), (U - U0) / U0)


def _c_of_U_vec(U: np.ndarray) -> np.ndarray:
    """c(0)=1/kd, c(U0)=1, c(1)=kd — AdaptiveCurveIrm.sol piecewise linear."""
    return np.where(
        U <= U0,
        1.0 / KD + (1.0 - 1.0 / KD) * U / U0,
        1.0 + (KD - 1.0) * (U - U0) / (1.0 - U0),
    )


def _taylor3_vec(x: np.ndarray) -> np.ndarray:
    """exp(x)−1 Taylor 3rd order — Morpho.sol wTaylorCompounded."""
    return x + x * x / 2.0 + x * x * x / 6.0


# ── data loading ───────────────────────────────────────────────────────────────

def load_all_events(market_id: str) -> pd.DataFrame:
    """
    Load ALL events for one market, sorted by (block_number, log_index).

    Forward-fills rateAtTarget_irm and avgBorrowRate_irm from each AccrueInterest
    row to all subsequent event rows until the next AccrueInterest.  This attaches
    the IRM state to every post-action event (Supply, Borrow, etc.) in the same
    transaction, enabling correct state anchoring.
    """
    path = MC_DIR / f"{market_id}.parquet"
    df   = pd.read_parquet(path)

    # Sort by on-chain order: block first, then position within the block
    df = df.sort_values(["block_number", "log_index"]).reset_index(drop=True)

    # Large-integer object columns → float64
    for col in ["totalBorrowAssets", "totalSupplyAssets",
                "totalSupplyShares", "totalBorrowShares", "totalCollateral"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Forward-fill IRM state from AccrueInterest to all subsequent event rows
    df["rateAtTarget_irm"]  = df["rateAtTarget_irm"].ffill()
    df["avgBorrowRate_irm"] = df["avgBorrowRate_irm"].ffill()

    return df


# ── hourly grid ────────────────────────────────────────────────────────────────

def make_global_grid(t_start: float, t_end: float) -> np.ndarray:
    h_start = int(math.ceil(t_start / HOUR)) * HOUR
    h_end   = int(math.floor(t_end   / HOUR)) * HOUR
    return np.arange(h_start, h_end + 1, HOUR, dtype=np.float64)


# ── per-market panel ───────────────────────────────────────────────────────────

def build_market_panel(market_id: str,
                       df: pd.DataFrame,
                       global_grid: np.ndarray) -> pd.DataFrame:
    """
    Construct the hourly panel for one market.

    Parameters
    ----------
    market_id   : full 66-char Morpho market ID
    df          : all events sorted by (block_number, log_index),
                  with rateAtTarget_irm and avgBorrowRate_irm forward-filled
    global_grid : shared Unix hourly timestamps (float64 array)

    Returns
    -------
    pd.DataFrame with one row per live hour, or empty if no live data.
    """
    if len(df) == 0:
        return pd.DataFrame()

    # ── Anchor arrays (ALL events) ────────────────────────────────────────────
    # Sort is already (block_number, log_index).  Multiple events in the same
    # block share the same timestamp_unix, so searchsorted on timestamp_unix
    # with side='right' correctly returns the last event in the last block ≤ t_k.
    all_ts  = df["timestamp_unix"].values.astype(np.float64)
    all_B   = df["totalBorrowAssets"].values.astype(np.float64)
    all_Sm  = df["totalSupplyAssets"].values.astype(np.float64)
    all_Sh  = df["totalSupplyShares"].values.astype(np.float64)
    all_Col = df["totalCollateral"].values.astype(np.float64)
    all_R0  = df["rateAtTarget_irm"].values.astype(np.float64)   # ffilled
    all_ABR = df["avgBorrowRate_irm"].values.astype(np.float64)  # ffilled

    # ── AccrueInterest timestamps (for n_ai_events count AND elapsed anchor) ──
    ai_ts = df.loc[df["event_name"] == "AccrueInterest",
                   "timestamp_unix"].values.astype(np.float64)

    # First live moment: first event where Sm > 0
    live = all_Sm > 0
    if not live.any():
        return pd.DataFrame()
    first_live_ts = float(all_ts[live][0])

    # Restrict grid to this market's active life
    grid = global_grid[global_grid >= first_live_ts]
    if len(grid) == 0:
        return pd.DataFrame()

    N = len(grid)

    # ── Step 1: last event index (any type) for each grid point ───────────────
    ev_idx = np.searchsorted(all_ts, grid, side="right") - 1  # (N,)
    valid  = ev_idx >= 0

    safe = np.maximum(ev_idx, 0)   # clamp -1 for safe indexing before masking

    # ── Step 2: gather anchor state ───────────────────────────────────────────
    B_anchor   = all_B[safe]
    Sm_anchor  = all_Sm[safe]
    Sh_anchor  = all_Sh[safe]
    Col_anchor = all_Col[safe]
    t_anchor   = all_ts[safe]
    R0_anchor  = all_R0[safe]    # forward-filled from last AccrueInterest
    ABR_anchor = all_ABR[safe]   # forward-filled fallback

    # ── IRM elapsed: Morpho only updates market.lastUpdate inside _accrueInterest.
    # SupplyCollateral/WithdrawCollateral do NOT call _accrueInterest, so they
    # do not reset the IRM clock.  Elapsed for both IRM propagation and Taylor
    # accrual must therefore run from the last AccrueInterest, not the last event.
    if len(ai_ts) > 0:
        ai_ev_idx   = np.searchsorted(ai_ts, grid, side="right") - 1
        ai_safe     = np.maximum(ai_ev_idx, 0)
        t_ai_anchor = np.where(ai_ev_idx >= 0, ai_ts[ai_safe], np.nan)
    else:
        t_ai_anchor = np.full(N, np.nan)
    elapsed = grid - t_ai_anchor   # seconds since last AccrueInterest

    # Extend validity: anchor must have live supply and valid shares
    valid &= (Sm_anchor > 0) & ~np.isnan(Sm_anchor)
    valid &= (Sh_anchor > 0) & ~np.isnan(Sh_anchor)

    # ── Step 3: frozen utilisation (at anchor event) for IRM propagation ─────
    # The IRM propagation uses the utilisation as it was when R0 was last set
    # (the AccrueInterest event) — identical to the anchor row's U when the
    # anchor is that AccrueInterest, and to the post-action U otherwise.
    U_anchor = np.where(Sm_anchor > 0, B_anchor / Sm_anchor, 0.0)

    # ── Step 4: IRM propagation (vectorised) ──────────────────────────────────
    # _newRateAtTarget clamps both endRateAtTarget and midRateAtTarget to
    # [MIN_RATE_AT_TARGET, MAX_RATE_AT_TARGET] before computing avg_R0.
    # AdaptiveCurveIrm.sol lines 122-124 + _newRateAtTarget lines 145-148.
    MIN_R0 = 0.001 * WAD / SPY   # 0.001 ether / 365 days ≈ 3.17e7  (0.1% APY)
    MAX_R0 = 2.0   * WAD / SPY   # 2.0 ether  / 365 days ≈ 6.34e10 (200% APY)

    err       = _irm_err_vec(U_anchor)
    lin_adapt = KP_SEC * err * elapsed
    R0_end    = np.clip(R0_anchor * np.exp(lin_adapt),       MIN_R0, MAX_R0)
    R0_mid    = np.clip(R0_anchor * np.exp(lin_adapt / 2.0), MIN_R0, MAX_R0)
    avg_R0    = (R0_anchor + R0_end + 2.0 * R0_mid) / 4.0
    c_U       = _c_of_U_vec(U_anchor)

    borrow_rate_irm = avg_R0 * c_U
    R0_prop         = R0_end   # propagated rateAtTarget at t_k (clamped)

    # ── Step 5: fallback for rows where R0 was still NaN after ffill ─────────
    has_R0      = valid & ~np.isnan(R0_anchor) & (R0_anchor > 0)
    borrow_rate = np.where(has_R0, borrow_rate_irm, ABR_anchor)
    R0_out      = np.where(has_R0, R0_prop,
                           np.where(c_U > 0, ABR_anchor / c_U, ABR_anchor))

    # ── Step 6: synthetic accrual — phi = 0 (Morpho wTaylorCompounded) ───────
    r_dt     = borrow_rate / WAD * elapsed
    interest = B_anchor * _taylor3_vec(r_dt)
    B_synth  = B_anchor  + interest
    Sm_synth = Sm_anchor + interest

    # ── Step 7: derived quantities at t_k ────────────────────────────────────
    U_synth  = np.where(Sm_synth > 0, B_synth / Sm_synth, 0.0)
    ser      = np.where(Sh_anchor > 0, Sm_synth / Sh_anchor, np.nan)
    avail    = np.maximum(0.0, Sm_synth - B_synth)
    br_apy   = borrow_rate / WAD * SPY * 100
    su_apy   = br_apy * U_synth   # phi = 0

    # ── Step 8: AccrueInterest event count per hour window (t_k−3600, t_k] ──
    if len(ai_ts) > 0:
        lo_idx = np.searchsorted(ai_ts, grid - HOUR, side="right")
        hi_idx = np.searchsorted(ai_ts, grid,         side="right")
        n_ev   = (hi_idx - lo_idx).astype(np.int32)
    else:
        n_ev = np.zeros(N, dtype=np.int32)

    # ── Step 9: mask out invalid (pre-launch) hours ───────────────────────────
    def _mask(arr):
        out = arr.copy().astype(np.float64)
        out[~valid] = np.nan
        return out

    hours_utc = pd.to_datetime(grid, unit="s", utc=True)

    df_out = pd.DataFrame({
        "hour":                    hours_utc,
        "hour_ts":                 grid,
        "market_id":               market_id,
        "totalBorrowAssets":       _mask(B_synth),
        "totalSupplyAssets_synth": _mask(Sm_synth),
        "totalSupplyShares":       _mask(Sh_anchor),
        "totalCollateral":         _mask(Col_anchor),
        "U":                       _mask(U_synth),
        "R0":                      _mask(R0_out),
        "borrow_rate":             _mask(borrow_rate),
        "borrow_rate_apy":         _mask(br_apy),
        "supply_apy":              _mask(su_apy),
        "supply_exchange_rate":    _mask(ser),
        "available_liquidity":     _mask(avail),
        "n_ai_events":             n_ev,
        "last_event_ts":           _mask(t_anchor),
        "elapsed_since_event":     _mask(grid - t_anchor),
        "has_R0":                  has_R0,
    })

    # Keep only rows where the market was live
    df_out = df_out[valid].reset_index(drop=True)
    return df_out


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    markets = sorted(f.replace(".parquet", "")
                     for f in os.listdir(MC_DIR) if f.endswith(".parquet"))
    print(f"Building hourly panels for {len(markets)} markets …\n")

    # Phase 1: determine global grid bounds
    print("Phase 1/3  Scanning markets for global grid bounds …")
    global_t_start =  math.inf
    global_t_end   = -math.inf

    market_dfs = {}
    for market_id in tqdm(markets, unit="market", desc="  Loading"):
        df = load_all_events(market_id)
        market_dfs[market_id] = df
        if len(df) == 0:
            continue
        live = df[df["totalSupplyAssets"] > 0]
        if len(live) == 0:
            continue
        t0 = float(live["timestamp_unix"].iloc[0])
        t1 = float(df["timestamp_unix"].iloc[-1])
        global_t_start = min(global_t_start, t0)
        global_t_end   = max(global_t_end,   t1)

    global_grid = make_global_grid(global_t_start, global_t_end)
    start_dt    = pd.Timestamp(global_grid[0],  unit="s", tz="UTC")
    end_dt      = pd.Timestamp(global_grid[-1], unit="s", tz="UTC")
    print(f"\n  Global grid : {start_dt:%Y-%m-%d %H:%M} → {end_dt:%Y-%m-%d %H:%M} UTC")
    print(f"  Grid points : {len(global_grid):,} hours\n")

    # Phase 2: build per-market panels
    print("Phase 2/3  Building per-market hourly panels …")
    stats = []

    for market_id in tqdm(markets, unit="market", desc="  Building"):
        df    = market_dfs[market_id]
        panel = build_market_panel(market_id, df, global_grid)

        if len(panel) == 0:
            tqdm.write(f"  SKIP {market_id[:16]}: no live data")
            continue

        # Drop the startup NaN window (before IRM events were available)
        panel = panel[panel["has_R0"]].reset_index(drop=True)
        if len(panel) == 0:
            tqdm.write(f"  SKIP {market_id[:16]}: no has_R0 rows after NaN filter")
            continue

        out_path = OUT_DIR / f"{market_id}.parquet"
        pq.write_table(
            pa.Table.from_pandas(panel, preserve_index=False),
            out_path,
            compression="snappy",
        )

        n_fallback = int((~panel["has_R0"]).sum())
        stats.append({
            "market":          market_id[:16],
            "hours":           len(panel),
            "fallback":        n_fallback,
            "pct_fallback":    n_fallback / len(panel) * 100 if len(panel) else 0,
            "mean_U":          round(float(panel["U"].mean()), 4),
            "mean_borrow_apy": round(float(panel["borrow_rate_apy"].mean()), 2),
            "mean_supply_apy": round(float(panel["supply_apy"].mean()), 2),
            "ts_start":        str(panel["hour"].iloc[0])[:10],
            "ts_end":          str(panel["hour"].iloc[-1])[:10],
        })

    # Phase 3: summary
    print("\nPhase 3/3  Summary\n")
    df_stats = pd.DataFrame(stats)
    print(df_stats.to_string(index=False))

    total_hours    = df_stats["hours"].sum()
    total_fallback = df_stats["fallback"].sum()
    print(f"\n  Total hourly rows  : {total_hours:,}")
    print(f"  Fallback rows      : {total_fallback:,}  "
          f"({total_fallback / total_hours * 100:.2f}%  — no R0, constant-rate fill)")
    print(f"\n  Output directory   : {OUT_DIR}/")


if __name__ == "__main__":
    import os
    os.chdir(SCRIPT_DIR)
    main()
