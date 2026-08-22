"""Shared configuration for GlucoSense anomaly detection.

Thresholds in this file mirror the physiological-plausibility logic from
SecureCGM (detection/physiological.py), converted from mg/dL to mmol/L
since BrisT1D reports glucose in mmol/L (1 mmol/L = 18.0182 mg/dL).
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "brist1d")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

MGDL_PER_MMOL = 18.0182

# --- Stage 2: rule-based physiological plausibility (SecureCGM-derived) ---
# Same bounds as SecureCGM's PHYSIOLOGICAL_ABS_MIN/MAX_MGDL (20-600), converted.
PHYSIO_ABS_MIN_MMOL = 20.0 / MGDL_PER_MMOL
PHYSIO_ABS_MAX_MMOL = 600.0 / MGDL_PER_MMOL
# Same as SecureCGM's PHYSIOLOGICAL_MAX_RATE_MGDL_PER_MIN (4.0), converted.
PHYSIO_MAX_RATE_MMOL_PER_MIN = 4.0 / MGDL_PER_MMOL

# --- Stage 3: statistical anomaly detection (per-patient rolling stats) ---
# Trailing context window used to compute each row's own rolling mean/std,
# expressed in number of 5-minute bg-* columns preceding the current reading.
STAT_ROLLING_POINTS = 24  # 2 hours of trailing history
STAT_Z_THRESHOLD = 3.0
STAT_MIN_STD_MMOL = 0.15  # floor to avoid exploding z-scores on near-flat windows

# --- Data loading ---
BG_STEP_MINUTES = 5
BG_WINDOW_STEPS = 72  # bg-5:55 ... bg-0:00
MAX_ROWS_PER_PATIENT = 4000  # subsample cap so the demo runs in seconds, not minutes
MIN_CONTEXT_POINTS = 6  # a usable row needs at least this many non-null history points

# --- Train/holdout split (by patient, like train_baseline.py's GroupKFold) ---
HOLDOUT_PATIENT_FRACTION = 0.3
SPLIT_SEED = 42

# --- Synthetic anomaly injection (Stage 5 ground truth) ---
INJECT_SEED = 7
INJECT_RATE = 0.06  # fraction of holdout rows corrupted per anomaly type group
