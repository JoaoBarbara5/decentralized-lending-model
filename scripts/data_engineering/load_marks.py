"""Self-contained per-event log-mark loader from the CURATED intrahour parquets
(which now carry accrual-aware borrow_before/supply_before and are already
stabilization-windowed). No dependency on merge_comulative.

Per-event log-mark:  xi = log(1 + signedΔ / pre_balance)
  channel: Borrow=B+, Repay/Liquidate=B-, Supply=S+, Withdraw=S-
  pre: borrow_before for B-channels, supply_before for S-channels
  loan_movement and *_before are raw units (same), so xi is unit-free.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA = PROJECT_DIR / 'data'
EVENTS_DIR = DATA / 'market_events_hourly'

FLOW_SIGN = {'Borrow': +1, 'Repay': -1, 'Liquidate': -1, 'Supply': +1, 'Withdraw': -1}
CHANNEL = {'Borrow': 'B+', 'Repay': 'B-', 'Liquidate': 'B-', 'Supply': 'S+', 'Withdraw': 'S-'}
B_EVENTS = {'Borrow', 'Repay', 'Liquidate'}


def build_marks(mid):
    df = pd.read_parquet(EVENTS_DIR / f'{mid}.parquet')
    df = df[df['event'].isin(FLOW_SIGN)].copy()
    df['sign'] = df['event'].map(FLOW_SIGN)
    df['channel'] = df['event'].map(CHANNEL)
    df['side'] = np.where(df['event'].isin(B_EVENTS), 'B', 'S')
    df['pre'] = np.where(df['side'] == 'B', df['borrow_before'], df['supply_before'])
    df['amount'] = pd.to_numeric(df['loan_movement'], errors='coerce')
    n0 = len(df)
    df = df[(df['pre'] > 0) & df['amount'].notna() & (df['amount'] > 0)].copy()
    dropped = n0 - len(df)
    df['signed_delta'] = df['sign'] * df['amount']
    df['xi'] = np.log1p(df['signed_delta'] / df['pre'])
    df = df[np.isfinite(df['xi'])].copy()
    df['hour'] = (df['hour_ts'] // 3600 * 3600).astype('int64')
    return df[['hour', 'event', 'channel', 'side', 'amount', 'pre', 'signed_delta', 'xi']], dropped
