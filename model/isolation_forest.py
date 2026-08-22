"""Stage 4: unsupervised ML anomaly detector (Isolation Forest).

Trained only on the training-patient windows (assumed overwhelmingly
normal, no injected anomalies), then scored on held-out patients. Unlike
Stages 2-3, this model never sees a hand-written rule or threshold for
what "wrong" looks like -- it learns the shape of a normal 6-hour glucose
window from engineered features (level, spread, trend, most recent
rate of change) and flags windows that sit apart from that learned shape,
the same "learn normal, flag what doesn't fit" paradigm as an
autoencoder's reconstruction error, just with an isolation-based scorer
instead of a reconstruction one -- simpler to train well on ~thousands of
rows in a couple of days.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import config
from data.loader import HISTORY_COLS

RECENT_HOUR_COLS = HISTORY_COLS[-12:]  # last hour of history, 5-min steps


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    history = df[HISTORY_COLS].to_numpy(dtype=float)
    recent = df[RECENT_HOUR_COLS].to_numpy(dtype=float)
    older_cols = HISTORY_COLS[:-12]
    older = df[older_cols].to_numpy(dtype=float)
    current = df["current_mmol"].to_numpy(dtype=float)
    prev = df["prev_mmol"].to_numpy(dtype=float)
    prev_minutes = df["prev_minutes_ago"].to_numpy(dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        hist_mean = np.nanmean(history, axis=1)
        hist_std = np.nanstd(history, axis=1)
        hist_min = np.nanmin(history, axis=1)
        hist_max = np.nanmax(history, axis=1)
        recent_mean = np.nanmean(recent, axis=1)
        older_mean = np.nanmean(older, axis=1)

    feats = pd.DataFrame(
        {
            "current_mmol": current,
            "hist_mean": hist_mean,
            "hist_std": hist_std,
            "hist_min": hist_min,
            "hist_max": hist_max,
            "hist_range": hist_max - hist_min,
            "trend_recent_minus_older": recent_mean - older_mean,
            "current_minus_hist_mean": current - hist_mean,
            "current_rate_mmol_per_min": (current - prev) / prev_minutes,
            "n_context": df["n_context"].to_numpy(dtype=float),
        },
        index=df.index,
    )
    return feats.fillna(feats.median(numeric_only=True))


class GlucoseAnomalyForest:
    def __init__(self, contamination: float = 0.06, random_state: int = 42, n_estimators: int = 200):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        self.feature_cols = None

    def fit(self, train_df: pd.DataFrame):
        feats = build_features(train_df)
        self.feature_cols = feats.columns.tolist()
        self.model.fit(feats)
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = build_features(df)[self.feature_cols]
        raw_pred = self.model.predict(feats)  # -1 = anomaly, 1 = normal
        score = self.model.decision_function(feats)  # higher = more normal
        return pd.DataFrame(
            {
                "flag_ml": raw_pred == -1,
                "ml_anomaly_score": -score,  # flip sign: higher = more anomalous, for consistency
            },
            index=df.index,
        )
