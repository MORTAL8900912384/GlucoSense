"""Stage 5: run rule-based, statistical, and ML detectors on the same
held-out data and compare.

Ground truth comes from data/inject.py's synthetic corruptions (see that
module's docstring for why real BrisT1D data has no natural anomaly
labels to score against). Run as a script:

    python -m eval.compare
"""

import os

import numpy as np
import pandas as pd

import config
from baseline.rules import apply_rules
from baseline.statistical import apply_statistical
from data.inject import inject_anomalies
from data.loader import load_dataset
from model.isolation_forest import GlucoseAnomalyForest

METHODS = ["rule", "statistical", "ml"]


def _confusion(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_true) & (y_pred)).sum())
    fp = int(((~y_true) & (y_pred)).sum())
    fn = int(((y_true) & (~y_pred)).sum())
    tn = int(((~y_true) & (~y_pred)).sum())
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) and not np.isnan(precision + recall) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=precision, recall=recall, f1=f1, false_positive_rate=fpr)


def run() -> dict:
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    print("Loading BrisT1D windows and splitting by patient...")
    train, holdout, holdout_patients = load_dataset()
    print(f"  train rows={len(train)}  holdout rows={len(holdout)}  holdout patients={holdout_patients}")

    print("Injecting synthetic anomalies into holdout for ground truth...")
    inj = inject_anomalies(holdout)
    labeled = inj.df
    labeled["is_anomaly"] = inj.is_anomaly.values
    labeled["anomaly_type"] = inj.anomaly_type.values
    print(f"  injected {int(inj.is_anomaly.sum())} / {len(labeled)} rows "
          f"({labeled.loc[inj.is_anomaly, 'anomaly_type'].value_counts().to_dict()})")

    print("Running Stage 2 (rule-based)...")
    rule_out = apply_rules(labeled)

    print("Running Stage 3 (statistical)...")
    stat_out = apply_statistical(labeled)

    print("Training + scoring Stage 4 (Isolation Forest)...")
    forest = GlucoseAnomalyForest(contamination=config.INJECT_RATE).fit(train)
    ml_out = forest.score(labeled)

    combined = pd.concat(
        [
            labeled[["id", "p_num", "time", "current_mmol", "prev_mmol", "is_anomaly", "anomaly_type"]],
            rule_out,
            stat_out,
            ml_out,
        ],
        axis=1,
    )
    combined["n_methods_flagged"] = (
        combined["flag_rule"].astype(int) + combined["flag_statistical"].astype(int) + combined["flag_ml"].astype(int)
    )

    y_true = combined["is_anomaly"]
    metrics = {
        "rule": _confusion(y_true, combined["flag_rule"]),
        "statistical": _confusion(y_true, combined["flag_statistical"]),
        "ml": _confusion(y_true, combined["flag_ml"]),
    }
    metrics_df = pd.DataFrame(metrics).T
    metrics_df.index.name = "method"

    flag_cols = {"rule": "flag_rule", "statistical": "flag_statistical", "ml": "flag_ml"}
    breakdown_rows = []
    for atype, grp in combined[combined["is_anomaly"]].groupby("anomaly_type"):
        row = {"anomaly_type": atype, "n_injected": len(grp)}
        for name, col in flag_cols.items():
            row[f"caught_by_{name}"] = int(grp[col].sum())
            row[f"catch_rate_{name}"] = grp[col].mean()
        breakdown_rows.append(row)
    breakdown_df = pd.DataFrame(breakdown_rows).set_index("anomaly_type")

    disagreements = combined[
        combined["is_anomaly"] & (combined["n_methods_flagged"] < 3) & (combined["n_methods_flagged"] > 0)
        | (~combined["is_anomaly"] & (combined["n_methods_flagged"] > 0))
    ].sort_values("n_methods_flagged", ascending=False)

    metrics_path = os.path.join(config.RESULTS_DIR, "metrics_table.csv")
    breakdown_path = os.path.join(config.RESULTS_DIR, "anomaly_type_breakdown.csv")
    samples_path = os.path.join(config.RESULTS_DIR, "sample_flagged_examples.csv")
    all_path = os.path.join(config.RESULTS_DIR, "full_holdout_results.csv")

    metrics_df.to_csv(metrics_path)
    breakdown_df.to_csv(breakdown_path)
    disagreements.head(50).to_csv(samples_path, index=False)
    combined.to_csv(all_path, index=False)

    print("\n=== Metrics (Stage 5) ===")
    print(metrics_df.round(3).to_string())
    print("\n=== Catch rate by injected anomaly type ===")
    print(breakdown_df.round(3).to_string())
    print(f"\nWrote: {metrics_path}\n       {breakdown_path}\n       {samples_path}\n       {all_path}")

    return dict(combined=combined, metrics=metrics_df, breakdown=breakdown_df)


if __name__ == "__main__":
    run()
