"""BrisT1D loading and windowing.

Each row of train.csv is one patient snapshot: a trailing 6-hour glucose
history at 5-minute resolution (columns bg-5:55 ... bg-0:00, oldest to
newest) plus a "current" reading (bg-0:00). We treat bg-0:00 as the newly
arrived reading and the other 71 columns as that patient's own recent
history -- this mirrors a real streaming deployment ("a new reading just
came in, is it wrong or unusual given this patient's last 6 hours?") and
sidesteps the fact that train.csv has no date column to stitch rows across
days into one continuous series.
"""

import os

import numpy as np
import pandas as pd

import config

_HOURS = list(range(5, -1, -1))
_MINUTES = list(range(55, -1, -5))
BG_COLS = [f"bg-{h}:{m:02d}" for h in _HOURS for m in _MINUTES if not (h == 0 and m > 55)]
# bg-0:00 is the current/newest reading; everything before it is history.
CURRENT_COL = BG_COLS[-1]
HISTORY_COLS = BG_COLS[:-1]


def load_raw(path: str = config.TRAIN_CSV) -> pd.DataFrame:
    # Only the bg-* columns are needed for glucose anomaly detection; the
    # full file also has insulin/carbs/hr/steps/cals/activity blocks whose
    # mixed dtypes (activity is text) trigger pandas' low-memory dtype
    # warning and slow the load for no benefit here.
    return pd.read_csv(path, usecols=["id", "p_num", "time"] + BG_COLS)


def build_windows(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per usable (p_num, id) sample: id, p_num, the 72 bg
    columns, current_mmol, prev_mmol/prev_minutes_ago (most recent non-null
    history point), n_context (# non-null history points).
    """
    df = raw[["id", "p_num", "time"] + BG_COLS].copy()

    current = df[CURRENT_COL]
    history = df[HISTORY_COLS]
    n_context = history.notna().sum(axis=1)

    # Most recent non-null history point before "current", scanning back
    # from bg-0:05 (closest) to bg-5:55 (farthest).
    reversed_hist_cols = HISTORY_COLS[::-1]
    prev_val = pd.Series(np.nan, index=df.index)
    prev_minutes = pd.Series(np.nan, index=df.index)
    still_missing = pd.Series(True, index=df.index)
    for step, col in enumerate(reversed_hist_cols, start=1):
        minutes_ago = step * config.BG_STEP_MINUTES
        col_vals = history[col]
        take = still_missing & col_vals.notna()
        prev_val.loc[take] = col_vals.loc[take]
        prev_minutes.loc[take] = minutes_ago
        still_missing &= ~take
        if not still_missing.any():
            break

    out = pd.DataFrame(
        {
            "id": df["id"],
            "p_num": df["p_num"],
            "time": df["time"],
            "current_mmol": current,
            "prev_mmol": prev_val,
            "prev_minutes_ago": prev_minutes,
            "n_context": n_context,
        }
    )
    out = pd.concat([out, history.reset_index(drop=True).set_axis(out.index)], axis=1)

    usable = (
        out["current_mmol"].notna()
        & out["prev_mmol"].notna()
        & (out["n_context"] >= config.MIN_CONTEXT_POINTS)
    )
    return out.loc[usable].reset_index(drop=True)


def subsample_per_patient(windows: pd.DataFrame, cap: int = config.MAX_ROWS_PER_PATIENT,
                           seed: int = config.SPLIT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for p_num, grp in windows.groupby("p_num", sort=False):
        if len(grp) > cap:
            idx = rng.choice(grp.index.to_numpy(), size=cap, replace=False)
            parts.append(grp.loc[np.sort(idx)])
        else:
            parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def split_by_patient(windows: pd.DataFrame, holdout_frac: float = config.HOLDOUT_PATIENT_FRACTION,
                      seed: int = config.SPLIT_SEED):
    patients = sorted(windows["p_num"].unique())
    rng = np.random.default_rng(seed)
    n_holdout = max(1, round(len(patients) * holdout_frac))
    holdout_patients = set(rng.choice(patients, size=n_holdout, replace=False))
    train = windows[~windows["p_num"].isin(holdout_patients)].reset_index(drop=True)
    holdout = windows[windows["p_num"].isin(holdout_patients)].reset_index(drop=True)
    return train, holdout, sorted(holdout_patients)


def load_dataset():
    """Convenience entrypoint: raw -> windows -> subsample -> patient split."""
    raw = load_raw()
    windows = build_windows(raw)
    windows = subsample_per_patient(windows)
    train, holdout, holdout_patients = split_by_patient(windows)
    return train, holdout, holdout_patients
