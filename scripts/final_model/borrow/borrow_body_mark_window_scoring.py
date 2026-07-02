"""Direct validation of empirical body-mark trailing windows.

For each validation body event, the trailing empirical pool of train+past-val
body marks strictly before the event defines a predictive distribution for the
next body mark. Candidate window widths are scored by CRPS and empirical PIT
calibration. No path simulation and no test split are used.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
TRAIN_INPUT = HERE / "borrow_log_increments_train.csv"
VAL_INPUT = HERE / "borrow_log_increments_validate.csv"
OUT_DIR = HERE / "borrow_body_mark_window_scoring_out"
OUT_DIR.mkdir(exist_ok=True)

Q = 0.97
MIN_POOL = 40
SEED = 20260625
MARKETS = ["CBBTC/USDC", "WBTC/USDT", "WBTC/USDC"]
CHANNELS = ["B+", "B-"]
WINDOWS = {
    "3d": 72,
    "1w": 168,
    "2w": 336,
    "4w": 672,
    "8w": 1344,
    "static": None,
}


def ensure_validation_event_file() -> None:
    """Build validation event log increments if it is not already present."""
    if VAL_INPUT.exists():
        return
    # Reuse same schema as train builder by taking rows from train/validate features is not enough;
    # fail loudly with instruction rather than silently building from wrong source.
    raise FileNotFoundError(
        f"{VAL_INPUT} not found. Build the validation borrow log-increment event file "
        "with the same schema as borrow_log_increments_train.csv before running this script."
    )


def crps_empirical(pool: np.ndarray, x: float) -> float:
    pool = np.asarray(pool, float)
    term1 = float(np.mean(np.abs(pool - x)))
    ps = np.sort(pool)
    n = len(ps)
    # Efficient E|X-X'| for empirical sample: 2/n^2 * sum_i (2i-n-1)x_i, i 1-indexed.
    i = np.arange(1, n + 1)
    e_pair = float((2.0 / (n * n)) * np.sum((2 * i - n - 1) * ps))
    return term1 - 0.5 * e_pair


def empirical_pit(pool: np.ndarray, x: float, rng: np.random.Generator) -> float:
    # Randomized empirical PIT. Ties are rare but handled correctly.
    less = np.sum(pool < x)
    equal = np.sum(pool == x)
    return float((less + rng.uniform() * equal) / len(pool)) if equal else float(less / len(pool))


def get_pool(history_h: np.ndarray, history_x: np.ndarray, t: float, window: int | None) -> np.ndarray:
    hi = np.searchsorted(history_h, t, side="left")
    if window is None:
        lo = 0
    else:
        lo = np.searchsorted(history_h, t - window * 3600, side="left")
    if hi - lo < MIN_POOL:
        lo = max(0, hi - MIN_POOL * 4)
    return history_x[lo:hi]


def ad_uniform_mc(pit: np.ndarray, n_mc: int = 50_000) -> tuple[float, float]:
    pit = np.sort(np.clip(np.asarray(pit, float), 1e-12, 1 - 1e-12))
    n = len(pit)
    i = np.arange(1, n + 1)
    a2 = float(-n - np.mean((2 * i - 1) * (np.log(pit) + np.log(1 - pit[::-1]))))
    rng = np.random.default_rng(SEED + n)
    sims = rng.uniform(size=(n_mc, n))
    sims.sort(axis=1)
    sims = np.clip(sims, 1e-12, 1 - 1e-12)
    sim_a2 = -n - np.mean((2 * i - 1) * (np.log(sims) + np.log(1 - sims[:, ::-1])), axis=1)
    p = float((np.sum(sim_a2 >= a2) + 1) / (n_mc + 1))
    return a2, p


def body_filter(df: pd.DataFrame, thresholds: dict[tuple[str, str], float]) -> pd.DataFrame:
    rows = []
    for channel in CHANNELS:
        for market in MARKETS:
            u = thresholds[(market, channel)]
            d = df[(df["market"] == market) & (df["channel"] == channel)].copy()
            d["mag"] = d["log_increment"].abs()
            d = d[(d["mag"] > 0) & (d["mag"] < u)]
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ensure_validation_event_file()
    rng = np.random.default_rng(SEED)
    train = pd.read_csv(TRAIN_INPUT)
    val = pd.read_csv(VAL_INPUT)

    thresholds = {}
    for channel in CHANNELS:
        for market in MARKETS:
            x = train[(train["market"] == market) & (train["channel"] == channel)]["log_increment"].abs().to_numpy()
            thresholds[(market, channel)] = float(np.quantile(x, Q))

    train_body = body_filter(train, thresholds)
    val_body = body_filter(val, thresholds)

    rows = []
    pit_store = {}
    for channel in CHANNELS:
        for market in MARKETS:
            hist = train_body[(train_body["market"] == market) & (train_body["channel"] == channel)].copy()
            future = val_body[(val_body["market"] == market) & (val_body["channel"] == channel)].copy()
            hist = hist.sort_values("model_hour")
            future = future.sort_values("model_hour")
            base_h = hist["model_hour"].to_numpy(float)
            base_x = hist["mag"].to_numpy(float)
            fut_h = future["model_hour"].to_numpy(float)
            fut_x = future["mag"].to_numpy(float)

            # History grows through validation after each event, but each event is scored using
            # strictly prior train+validation body marks.
            for label, win in WINDOWS.items():
                crps_vals = []
                pits = []
                h_hist = base_h.copy()
                x_hist = base_x.copy()
                for t, x in zip(fut_h, fut_x):
                    order = np.argsort(h_hist)
                    h_hist = h_hist[order]
                    x_hist = x_hist[order]
                    pool = get_pool(h_hist, x_hist, t, win)
                    if len(pool) == 0:
                        continue
                    crps_vals.append(crps_empirical(pool, float(x)))
                    pits.append(empirical_pit(pool, float(x), rng))
                    h_hist = np.append(h_hist, t)
                    x_hist = np.append(x_hist, x)
                pits = np.asarray(pits, float)
                if len(pits) >= 8:
                    ad, ad_p = ad_uniform_mc(pits, n_mc=20_000)
                    ks_p = float(stats.kstest(pits, "uniform").pvalue)
                else:
                    ad, ad_p, ks_p = np.nan, np.nan, np.nan
                key = (channel, market, label)
                pit_store[key] = pits
                rows.append({
                    "channel": channel,
                    "market": market,
                    "window": label,
                    "window_hours": -1 if win is None else win,
                    "n_val_body": len(crps_vals),
                    "mean_crps": float(np.mean(crps_vals)) if crps_vals else np.nan,
                    "median_crps": float(np.median(crps_vals)) if crps_vals else np.nan,
                    "pit_mean": float(np.mean(pits)) if len(pits) else np.nan,
                    "pit_ad_stat": ad,
                    "pit_ad_p": ad_p,
                    "pit_ks_p": ks_p,
                })

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "borrow_body_mark_window_scores_by_group.csv", index=False)

    agg = res.groupby("window", as_index=False).agg(
        mean_crps=("mean_crps", "mean"),
        median_crps=("median_crps", "mean"),
        min_pit_ad_p=("pit_ad_p", "min"),
        mean_pit_ad_p=("pit_ad_p", "mean"),
        total_val_body=("n_val_body", "sum"),
    )
    order = {k: i for i, k in enumerate(WINDOWS)}
    agg["order"] = agg["window"].map(order)
    agg = agg.sort_values("order").drop(columns="order")
    agg.to_csv(OUT_DIR / "borrow_body_mark_window_scores_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(agg["window"], agg["mean_crps"], marker="o")
    ax.set_xlabel("Trailing window")
    ax.set_ylabel("Mean validation CRPS")
    ax.set_title("Body-mark one-step empirical window scoring")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "borrow_body_mark_window_crps.png", dpi=200)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("Window score summary")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nScores by market/channel")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"\nWrote artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
