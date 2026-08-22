# GlucoSense — Physiological Anomaly Detection for Continuous Glucose Monitoring

GlucoSense flags glucose readings in the BrisT1D dataset that are either
**physiologically impossible** or **statistically abnormal for that
specific patient**, using three progressively more sophisticated methods
run side by side on the same held-out data.

**Why this exists:** my forecasting work (`Physiology-Guided Residual
Learning: A Hybrid Framework for Blood Glucose Forecasting in
MDI-Managed Type 1 Diabetes`, and `brist1d/train_baseline.py` /
`train_hybrid.py` here) assumes the incoming glucose stream is clean and
plausible. It isn't a safe assumption in a real deployment — sensor
faults, compression artifacts, and dropouts happen. GlucoSense is the
missing filtering layer that would sit *in front of* that forecaster:
reject or flag bad readings before they corrupt a forecast, rather than
let the forecaster silently learn from garbage input.

## Data

Reuses `brist1d/train.csv` (same dataset as the forecasting paper) —
no new data collection. Each row is one patient snapshot: a trailing
6-hour glucose history at 5-minute resolution (`bg-5:55` ... `bg-0:00`,
72 columns, mmol/L) plus a target (`bg+1:00`, unused here).

There's no date column, so rows can't be stitched across days into one
continuous per-patient stream. Instead, `bg-0:00` (the newest value in
each row) is treated as "a reading that just arrived," and the other 71
columns as that patient's own trailing history — a real streaming
deployment scenario ("is this new reading wrong or unusual, given this
patient's last 6 hours?") that sidesteps the missing-date problem
entirely. See [data/loader.py](data/loader.py).

Patients are split at the *patient* level (not row level) into
train/holdout — 30% of the ~9 patients held out, unseen by the Stage 4
model during training — matching the leave-patient-out validation the
forecasting baseline already uses (`GroupKFold` on `p_num`). Rows are
capped at 4,000/patient so the full pipeline runs in seconds.

### Why the ground truth is synthetic

BrisT1D is cleaned competition data with no labeled sensor errors, so
there's nothing to score precision/recall against out of the box.
[data/inject.py](data/inject.py) corrupts a known subset of held-out
readings with four distinct fault types, then everything downstream is
scored against that known ground truth:

| type | what it does | designed to be caught by |
|---|---|---|
| `impossible_spike` | ±8–15 mmol/L jump in a single 5-min step | Stage 2 (hard rate limit) |
| `impossible_value` | reading set outside 1.1–33.3 mmol/L | Stage 2 (hard absolute bounds) |
| `contextual_outlier` | 4–6σ from *this patient's* recent mean, but within physiological bounds and rate limits | Stage 3 (personalized z-score) |
| `stuck_sensor` | last 4 history points + current reading flattened to one repeated value | Stage 4 (ML), in principle |

These aren't picked to make every method look good — they're picked to
expose where each method's *design* should and shouldn't work, which is
exactly what Stage 5 found (see below).

## The three methods

### Stage 2 — Rule-based baseline (`baseline/rules.py`)

Direct port of SecureCGM's `detection/physiological.py` (absolute range
+ max rate-of-change), converted mg/dL → mmol/L. Two checks:
absolute bounds (1.1–33.3 mmol/L) and max rate of change (0.22
mmol/L/min, i.e. the mmol/L equivalent of SecureCGM's 4 mg/dL/min).
No learning, no per-patient state — same threshold for everyone.

### Stage 3 — Statistical baseline (`baseline/statistical.py`)

For each reading, computes a rolling mean/std from that *same patient's*
trailing 2 hours (24 five-minute points) and flags a z-score beyond 3σ.
Deliberately kept separate from Stage 2 in code and in the results table
— "impossible" and "unusual for this person" are different claims, and
conflating them would hide exactly the disagreement that turned out to
matter (see Stuck sensors below).

### Stage 4 — ML anomaly detector (`model/isolation_forest.py`)

An Isolation Forest trained only on held-in (training-patient) windows,
assumed overwhelmingly normal. Features per window: current value,
history mean/std/min/max/range, recent-hour vs. older-hour trend,
current-vs-history-mean deviation, and the implied rate of change into
the current reading. No hand-written threshold — the model learns what
a normal window's *shape* looks like and scores deviation from it, the
same "learn normal, flag what doesn't fit" idea as an autoencoder's
reconstruction error, just with an isolation-based scorer (faster to
get working well in a couple of days on this data volume).

## Stage 5 — Results

Run: `python -m eval.compare` (writes CSVs to `results/`)

**Overall (720 injected anomalies / 12,000 held-out readings):**

| method | precision | recall | F1 | false positive rate |
|---|---|---|---|---|
| rule | **0.884** | 0.499 | 0.638 | **0.004** |
| statistical | 0.297 | 0.574 | 0.391 | 0.087 |
| ml | 0.170 | **0.564** | 0.261 | 0.176 |

**Catch rate by injected fault type:**

| type | rule | statistical | ml |
|---|---|---|---|
| impossible_spike | 99.4% | 92.2% | 92.2% |
| impossible_value | 100% | 96.7% | 91.1% |
| contextual_outlier | **0%** | **40.6%** | 26.7% |
| stuck_sensor | **0%** | **0%** | **15.6%** |

Full per-row output: `results/full_holdout_results.csv`.
Disagreement examples: `results/sample_flagged_examples.csv`.

### What this actually shows

- **The rule-based baseline is exactly as rigid as expected, and that's
  its value.** It catches essentially every hard-limit violation
  (spike/value) and almost nothing else, at a false-positive rate 20-40x
  lower than the other two. If you need an interpretable, always-on
  sanity check a clinician would trust without explanation, this is it
  — but it is structurally blind to anything that stays inside
  physiological bounds.

- **The statistical layer catches what the rules can't (contextual
  outliers, 40.6%) — but it has a real blind spot, not just a smaller
  one: stuck sensors, 0%.** This isn't a tuning failure. A stuck sensor
  overwrites the *same* trailing window the statistical check uses as
  its own reference — the corruption poisons its own baseline, so the
  z-score comes out near zero by construction. A personalized check is
  only as trustworthy as the personal history it's computed from, and
  a sustained fault corrupts both.

- **The Isolation Forest is the only method that catches any stuck
  sensors at all (15.6%)** — it sees the whole window's shape (including
  history variance collapsing), not just the current point against a
  short rolling mean. But that comes at a real cost: an 18% false
  positive rate, over 40x the rule-based baseline's, and it's the
  hardest of the three to explain to a clinician ("the isolation score
  was low" vs. "this jumped 12 mmol/L in five minutes").

- **None of the three is close to catching stuck sensors reliably.**
  That's an honest gap, not swept under the rug — a real deployment
  would likely need a dedicated flatline/variance-collapse check
  layered on top of these three, which is a natural next iteration
  rather than a redesign.

### Practical takeaway for deployment ahead of the forecaster

Run Stage 2 unconditionally (cheap, near-zero false positives, catches
the readings that would most obviously corrupt a forecast). Layer Stage
3 for early warning on subtler personal deviations, accepting more false
positives in exchange for catching what Stage 2 structurally cannot.
Treat Stage 4 as a research/triage signal, not an autonomous filter, at
this false-positive rate — and note that isolation-forest style models
generally need either more training data or explicit reconstruction
error against a sequence model (autoencoder/LSTM) before they'd be worth
the interpretability cost against a clinician-facing product.

## Repo layout

```
config.py              thresholds, paths, split/injection settings
data/
  loader.py            BrisT1D loading, windowing, patient train/holdout split
  inject.py            synthetic anomaly injection (Stage 5 ground truth)
baseline/
  rules.py             Stage 2 — physiological plausibility rules
  statistical.py        Stage 3 — per-patient rolling mean/std z-score
model/
  isolation_forest.py  Stage 4 — feature engineering + Isolation Forest
eval/
  compare.py            Stage 5 — runs all three, writes results/ CSVs
dashboard/
  app.py                Stage 6 — Streamlit view over results/
results/                metrics_table.csv, anomaly_type_breakdown.csv,
                        sample_flagged_examples.csv, full_holdout_results.csv
```

## Running it

```bash
pip install -r requirements.txt
python -m eval.compare
streamlit run dashboard/app.py
```

## Stage 6 — Dashboard

`streamlit run dashboard/app.py` (or preview via `.claude/launch.json`).
Reads `results/full_holdout_results.csv` directly — run `python -m
eval.compare` first, or use the in-app "Run Stage 5 evaluation now"
button if `results/` doesn't exist yet.

- **Trend view**: per-patient glucose trend with rule/statistical/ML
  flags overlaid as distinct markers, plus a ring around synthetically
  injected ground-truth points. The x-axis is that patient's real row
  order in `train.csv` (their native ~15-minute CGM cadence); the line
  is broken wherever `loader.py`'s per-patient subsampling skipped a
  row, rather than falsely connecting across the gap. A windowed
  view (default 300 points, adjustable) keeps ~4,000 points/patient
  from turning into unreadable marker soup — use the sidebar sliders
  to scroll through the rest.
- **Flagged-readings table**: every row any method flagged, with each
  method's own evidence (z-score, implied rate, isolation score).
- **Stage 5 summary**: the same precision/recall/F1 and catch-rate-by-
  fault-type numbers as the README above, generated live from
  `results/`.

Method colors are held constant across every chart in the dashboard
(rule = blue, statistical = orange, ML = aqua) so color always means the
same thing regardless of which view you're looking at.
