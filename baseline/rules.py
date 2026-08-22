"""Stage 2: rule-based physiological plausibility baseline.

Direct port of SecureCGM's detection/physiological.py check_physiological()
logic (absolute range + max rate-of-change), adapted from mg/dL to mmol/L
and vectorized over a DataFrame instead of one reading at a time. This is
the "impossible" layer -- it says nothing about what's unusual for a given
patient, only what's inconsistent with human physiology at all. It must
run first because a fancier model's whole pitch is "does it beat this
simple sanity check."
"""

import pandas as pd

import config


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame indexed like df with: flag_rule (bool),
    violation_abs (bool), violation_rate (bool), implied_rate_mmol_per_min.
    """
    current = df["current_mmol"]
    prev = df["prev_mmol"]
    minutes = df["prev_minutes_ago"]

    violation_abs = (current < config.PHYSIO_ABS_MIN_MMOL) | (current > config.PHYSIO_ABS_MAX_MMOL)

    delta = (current - prev).abs()
    implied_rate = delta / minutes
    violation_rate = implied_rate > config.PHYSIO_MAX_RATE_MMOL_PER_MIN

    flag = violation_abs | violation_rate

    return pd.DataFrame(
        {
            "flag_rule": flag,
            "violation_abs": violation_abs,
            "violation_rate": violation_rate,
            "implied_rate_mmol_per_min": implied_rate,
        },
        index=df.index,
    )
