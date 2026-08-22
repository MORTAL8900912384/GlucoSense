"""Stage 3: per-patient statistical anomaly detection.

Distinct from rules.py the same way SecureCGM keeps its physiological and
security checks in separate modules and separate logs: this layer never
asks "is this value physically possible," only "is this value unusual
*for this patient*, relative to their own last couple of hours." A reading
can pass every Stage 2 rule (plausible absolute value, plausible rate of
change) and still be a statistical outlier against that patient's recent
pattern -- e.g. a value the patient's trend suggests shouldn't be flat.

Each row of the BrisT1D window already IS one patient's trailing history,
so "rolling mean/std of recent readings" here means: over the trailing
STAT_ROLLING_POINTS history columns of that row (excluding the current
reading itself), not a global/universal threshold.
"""

import warnings

import numpy as np
import pandas as pd

import config
from data.loader import HISTORY_COLS


def apply_statistical(df: pd.DataFrame, window_points: int = config.STAT_ROLLING_POINTS,
                       z_threshold: float = config.STAT_Z_THRESHOLD) -> pd.DataFrame:
    context_cols = HISTORY_COLS[-window_points:]
    context = df[context_cols].to_numpy(dtype=float)

    # Rows whose only context points fall outside this trailing window yield
    # all-NaN slices here (still usable rows overall -- build_windows only
    # guarantees MIN_CONTEXT_POINTS somewhere in the full 71-point history,
    # not within this narrower window); nanmean/nanstd's "empty slice"
    # warning is expected and handled below via the n_obs >= 3 flag guard.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rolling_mean = np.nanmean(context, axis=1)
        rolling_std = np.nanstd(context, axis=1)
    n_obs = np.sum(~np.isnan(context), axis=1)

    rolling_std_floored = np.maximum(rolling_std, config.STAT_MIN_STD_MMOL)
    current = df["current_mmol"].to_numpy(dtype=float)
    z = (current - rolling_mean) / rolling_std_floored

    flag = (np.abs(z) > z_threshold) & (n_obs >= 3)

    return pd.DataFrame(
        {
            "flag_statistical": flag,
            "rolling_mean_mmol": rolling_mean,
            "rolling_std_mmol": rolling_std,
            "z_score": z,
            "n_context_points": n_obs,
        },
        index=df.index,
    )
