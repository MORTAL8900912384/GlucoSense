"""Synthetic anomaly injection for Stage 5 evaluation.

BrisT1D is cleaned competition data -- it doesn't come with labeled sensor
errors, so there's no ground truth to score precision/recall against. We
manufacture ground truth the standard way for unsupervised anomaly
detection eval: take real held-out readings and corrupt a known subset of
them, then check which methods catch which corruptions.

Three corruption types, deliberately different in character so the three
detectors are expected to disagree (this is the interesting part of the
Stage 5 write-up, not a bug):

- impossible_spike / impossible_value: violate hard physiological limits
  outright -> the rule-based baseline (Stage 2) should always catch these.
- contextual_outlier: stays within physiological bounds and rate limits,
  but is far from *this patient's* recent mean -- only a personalized
  statistical check (Stage 3) is positioned to catch it.
- stuck_sensor: repeats the previous value with zero variation -- within
  bounds, low rate of change, and not necessarily far from the rolling
  mean, so both baselines can plausibly miss it while a feature-based ML
  model (Stage 4) that sees "context is suspiciously flat" has a shot.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from data.loader import HISTORY_COLS


@dataclass
class InjectionResult:
    df: pd.DataFrame           # holdout rows, some with corrupted current_mmol
    is_anomaly: pd.Series      # bool, True where current_mmol was corrupted
    anomaly_type: pd.Series    # "" for clean rows, else the corruption name


def inject_anomalies(holdout: pd.DataFrame, rate: float = config.INJECT_RATE,
                      seed: int = config.INJECT_SEED) -> InjectionResult:
    rng = np.random.default_rng(seed)
    df = holdout.copy().reset_index(drop=True)
    n = len(df)

    anomaly_type = pd.Series([""] * n, index=df.index, dtype=object)
    types = ["impossible_spike", "impossible_value", "contextual_outlier", "stuck_sensor"]

    n_per_type = max(1, int(n * rate / len(types)))
    remaining = set(df.index)
    for t in types:
        pick = rng.choice(sorted(remaining), size=min(n_per_type, len(remaining)), replace=False)
        remaining -= set(pick)
        anomaly_type.loc[pick] = t

    for idx in df.index[anomaly_type == "impossible_spike"]:
        sign = rng.choice([-1, 1])
        jump = rng.uniform(8.0, 15.0)  # mmol/L in a single 5-min step -- physically impossible
        df.at[idx, "current_mmol"] = float(np.clip(df.at[idx, "prev_mmol"] + sign * jump, 0.1, 40.0))

    for idx in df.index[anomaly_type == "impossible_value"]:
        df.at[idx, "current_mmol"] = float(rng.choice([rng.uniform(0.1, 1.0), rng.uniform(34.0, 40.0)]))

    for idx in df.index[anomaly_type == "contextual_outlier"]:
        hist = df.loc[idx, HISTORY_COLS].dropna().to_numpy(dtype=float)
        mean, std = hist.mean(), max(hist.std(), 0.3)
        sign = rng.choice([-1, 1])
        # 4-6 sigma from this patient's own recent mean, but still clamped to a
        # physiologically plausible absolute range and a plausible rate of change
        # from the previous reading -- so Stage 2 rules pass it through clean.
        candidate = mean + sign * rng.uniform(4.0, 6.0) * std
        prev = df.at[idx, "prev_mmol"]
        max_step = config.PHYSIO_MAX_RATE_MMOL_PER_MIN * df.at[idx, "prev_minutes_ago"] * 0.9
        candidate = np.clip(candidate, prev - max_step, prev + max_step)
        candidate = np.clip(candidate, config.PHYSIO_ABS_MIN_MMOL + 0.5, config.PHYSIO_ABS_MAX_MMOL - 0.5)
        df.at[idx, "current_mmol"] = float(candidate)

    for idx in df.index[anomaly_type == "stuck_sensor"]:
        # Overwrite the last few history points and the current reading with
        # one flat value -- a classic stuck-sensor artifact.
        stuck_val = df.at[idx, "prev_mmol"]
        df.at[idx, "current_mmol"] = float(stuck_val)
        for col in HISTORY_COLS[-4:]:
            if pd.notna(df.at[idx, col]):
                df.at[idx, col] = float(stuck_val)

    is_anomaly = anomaly_type != ""
    return InjectionResult(df=df, is_anomaly=is_anomaly, anomaly_type=anomaly_type)
