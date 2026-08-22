"""
BrisT1D hybrid model: physiological simulator + ML residual correction
------------------------------------------------------------------------
Phase 3 of the research plan: combine a physiological component with the
ML baseline instead of training ML alone on raw history.

Physiological component (population defaults for now -- these two numbers,
ISF and carb ratio, are exactly the knobs that get personalized in Phase 4):
  - Insulin-on-board (IOB) using the standard oref0 exponential decay curve
    for rapid-acting insulin (peak ~75 min, duration of action ~5 hours).
  - A simple linear carb-absorption model (absorbed evenly over ~3 hours).
  - physio_prediction = bg_now - (insulin used up in next hour * ISF)
                                + (carbs absorbed in next hour * carb_factor)

ML component:
  - LightGBM does NOT predict bg+1:00 directly. It predicts the RESIDUAL
    (actual - physio_prediction), i.e. it only has to learn what the
    physiological approximation gets wrong. This is "residual learning" --
    the simplest defensible way to fuse a physiological model with ML.

Final prediction = physio_prediction + predicted_residual

Compares three numbers so you can quote all of them in the paper:
  1. Physiology-only RMSE (no ML at all)
  2. Pure-ML RMSE (Phase 2 baseline, reused from train_baseline.py logic)
  3. Hybrid (physio + residual-ML) RMSE
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

CHANNELS_NUMERIC = ["bg", "insulin", "carbs", "hr", "steps", "cals"]
ACTIVITIES = [a.strip() for a in open("activities.txt", encoding="utf-8") if a.strip()]

# ---- population-average physiological parameters (Phase 4 will personalize these) ----
ISF = 3.0          # mmol/L drop per unit of insulin (population default)
CARB_RATIO = 10.0  # grams of carb "covered" by 1 unit of insulin (population default)
CARB_FACTOR = ISF / CARB_RATIO   # mmol/L rise per gram of carb absorbed

INSULIN_PEAK_MIN = 75     # rapid-acting insulin (Humalog/Novolog-type) time-to-peak
INSULIN_DIA_MIN = 300     # duration of insulin action, 5 hours
CARB_ABSORPTION_MIN = 180  # assume carbs absorb evenly over 3 hours


def get_time_cols(df, prefix):
    return [c for c in df.columns if c.startswith(prefix + "-")]


def col_offset_minutes(colname, prefix):
    """'-5:55' -> 355 (minutes before now). '-0:00' -> 0 (now)."""
    hh, mm = colname[len(prefix) + 1:].split(":")
    return int(hh) * 60 + int(mm)


def iob_fraction_remaining(t, peak=INSULIN_PEAK_MIN, dia=INSULIN_DIA_MIN):
    """oref0 exponential IOB curve: fraction of a bolus still active t minutes after it was given."""
    t = np.asarray(t, dtype=float)
    tau = peak * (1 - peak / dia) / (1 - 2 * peak / dia)
    a = 2 * tau / dia
    S = 1 / (1 - a + (1 + a) * np.exp(-dia / tau))
    iob = 1 - S * (1 - a) * (((t ** 2) / (tau * dia * (1 - a)) - t / tau - 1) * np.exp(-t / tau) + 1)
    iob = np.where(t < 0, 1.0, iob)      # not yet given -> fully "on board" (won't occur here)
    iob = np.where(t > dia, 0.0, iob)    # fully cleared
    return iob


def carb_fraction_remaining(t, duration=CARB_ABSORPTION_MIN):
    """Linear absorption: fraction of carbs not yet absorbed, t minutes after eating."""
    t = np.asarray(t, dtype=float)
    frac_absorbed = np.clip(t / duration, 0, 1)
    return 1 - frac_absorbed


def build_physio_features(df):
    """Vectorized: same offset columns for every row, so precompute weight vectors once."""
    insulin_cols = get_time_cols(df, "insulin")
    carb_cols = get_time_cols(df, "carbs")

    insulin_offsets = np.array([col_offset_minutes(c, "insulin") for c in insulin_cols])
    carb_offsets = np.array([col_offset_minutes(c, "carbs") for c in carb_cols])

    # IOB weight vectors: how much of a dose taken `offset` minutes ago is still active
    # (a) right now, and (b) 60 minutes from now (assuming no further insulin is given)
    w_iob_now = iob_fraction_remaining(insulin_offsets)
    w_iob_plus60 = iob_fraction_remaining(insulin_offsets + 60)

    # carb weight vectors: fraction of a meal eaten `offset` minutes ago still unabsorbed
    w_carb_now = carb_fraction_remaining(carb_offsets)
    w_carb_plus60 = carb_fraction_remaining(carb_offsets + 60)

    insulin_vals = df[insulin_cols].astype(float).fillna(0).values
    carb_vals = df[carb_cols].astype(float).fillna(0).values

    iob_now = insulin_vals @ w_iob_now
    iob_plus60 = insulin_vals @ w_iob_plus60
    insulin_used_next_hr = np.clip(iob_now - iob_plus60, a_min=0, a_max=None)

    carb_remaining_now = carb_vals @ w_carb_now
    carb_remaining_plus60 = carb_vals @ w_carb_plus60
    carbs_absorbed_next_hr = np.clip(carb_remaining_now - carb_remaining_plus60, a_min=0, a_max=None)

    bg_cols = get_time_cols(df, "bg")
    bg_now = df[bg_cols].astype(float).ffill(axis=1).iloc[:, -1].values

    glucose_drop = insulin_used_next_hr * ISF
    glucose_rise = carbs_absorbed_next_hr * CARB_FACTOR
    physio_pred = bg_now - glucose_drop + glucose_rise

    return pd.DataFrame({
        "bg_now": bg_now,
        "iob_now": iob_now,
        "iob_plus60": iob_plus60,
        "insulin_used_next_hr": insulin_used_next_hr,
        "carb_remaining_now": carb_remaining_now,
        "carbs_absorbed_next_hr": carbs_absorbed_next_hr,
        "physio_pred": physio_pred,
    }, index=df.index)


def build_ml_features(df):
    """Same summary-stat features as the Phase 2 baseline."""
    feats = pd.DataFrame(index=df.index)
    t = pd.to_datetime(df["time"], format="%H:%M:%S")
    minutes = t.dt.hour * 60 + t.dt.minute
    feats["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    feats["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)

    for ch in CHANNELS_NUMERIC:
        cols = get_time_cols(df, ch)
        block = df[cols].astype(float)
        feats[f"{ch}_last"] = block.ffill(axis=1).iloc[:, -1]
        feats[f"{ch}_mean"] = block.mean(axis=1)
        feats[f"{ch}_std"] = block.std(axis=1)
        feats[f"{ch}_min"] = block.min(axis=1)
        feats[f"{ch}_max"] = block.max(axis=1)
        feats[f"{ch}_n_obs"] = block.notna().sum(axis=1)
        recent = block.iloc[:, -12:].mean(axis=1)
        older = block.iloc[:, :-12].mean(axis=1)
        feats[f"{ch}_trend"] = recent - older
        if ch in ("insulin", "carbs"):
            feats[f"{ch}_sum"] = block.sum(axis=1)
            feats[f"{ch}_last1h_sum"] = block.iloc[:, -12:].sum(axis=1)

    act_cols = get_time_cols(df, "activity")
    act_block = df[act_cols]
    for act in ACTIVITIES:
        feats[f"act_{act.replace(' ', '_')}"] = (act_block == act).any(axis=1).astype(int)
    feats["act_any_last1h"] = act_block.iloc[:, -12:].notna().any(axis=1).astype(int)
    return feats


def main():
    train = pd.read_csv("train.csv", low_memory=False)
    test = pd.read_csv("test.csv", low_memory=False)

    print("Building physiological features...")
    physio_train = build_physio_features(train)
    physio_test = build_physio_features(test)

    print("Building ML features...")
    ml_train = build_ml_features(train)
    ml_test = build_ml_features(test)

    X_train = pd.concat([ml_train, physio_train], axis=1)
    X_test = pd.concat([ml_test, physio_test], axis=1)

    y_train = train["bg+1:00"].astype(float)
    groups = train["p_num"]

    valid = y_train.notna()
    X_train, y_train, groups = X_train[valid], y_train[valid], groups[valid]
    physio_pred_train = X_train["physio_pred"]

    # ---- (1) physiology-only score ----
    physio_only_rmse = np.sqrt(mean_squared_error(y_train, physio_pred_train))
    print(f"\n[Physiology-only]  RMSE = {physio_only_rmse:.3f} mmol/L  (no ML at all)")

    # ---- residual target: what the physiological model gets wrong ----
    residual_train = y_train - physio_pred_train

    gkf = GroupKFold(n_splits=5)
    oof_residual = np.zeros(len(X_train))
    params = dict(
        objective="regression", metric="rmse", learning_rate=0.03, num_leaves=63,
        min_data_in_leaf=30, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=5, verbosity=-1, seed=42,
    )

    models = []
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_train, residual_train, groups)):
        tr_set = lgb.Dataset(X_train.iloc[tr_idx], residual_train.iloc[tr_idx])
        val_set = lgb.Dataset(X_train.iloc[val_idx], residual_train.iloc[val_idx], reference=tr_set)
        model = lgb.train(
            params, tr_set, num_boost_round=2000, valid_sets=[val_set],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof_residual[val_idx] = model.predict(X_train.iloc[val_idx], num_iteration=model.best_iteration)
        models.append(model)

    hybrid_pred = physio_pred_train.values + oof_residual
    hybrid_rmse = np.sqrt(mean_squared_error(y_train, hybrid_pred))

    # pure-ML-only comparison: train residual model's twin, but on raw bg (i.e. Phase 2 baseline) --
    # re-derive here quickly for a fair side-by-side using the same folds/features (minus physio ones)
    oof_pure_ml = np.zeros(len(X_train))
    X_train_noPhysio = X_train.drop(columns=["bg_now", "iob_now", "iob_plus60",
                                              "insulin_used_next_hr", "carb_remaining_now",
                                              "carbs_absorbed_next_hr", "physio_pred"])
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_train_noPhysio, y_train, groups)):
        tr_set = lgb.Dataset(X_train_noPhysio.iloc[tr_idx], y_train.iloc[tr_idx])
        val_set = lgb.Dataset(X_train_noPhysio.iloc[val_idx], y_train.iloc[val_idx], reference=tr_set)
        model = lgb.train(
            params, tr_set, num_boost_round=2000, valid_sets=[val_set],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof_pure_ml[val_idx] = model.predict(X_train_noPhysio.iloc[val_idx], num_iteration=model.best_iteration)
    pure_ml_rmse = np.sqrt(mean_squared_error(y_train, oof_pure_ml))

    print(f"[Pure ML only]     RMSE = {pure_ml_rmse:.3f} mmol/L  (Phase 2 baseline, same folds)")
    print(f"[Hybrid physio+ML] RMSE = {hybrid_rmse:.3f} mmol/L  (physiology + residual correction)")

    improvement_vs_physio = (physio_only_rmse - hybrid_rmse) / physio_only_rmse * 100
    diff_vs_pure_ml = hybrid_rmse - pure_ml_rmse
    print(f"\nHybrid improves {improvement_vs_physio:.1f}% over physiology alone.")
    print(f"Hybrid vs pure-ML difference: {diff_vs_pure_ml:+.3f} mmol/L "
          f"({'hybrid better' if diff_vs_pure_ml < 0 else 'pure ML better'})")

    # ---- final model trained on all data, for the actual test-set submission ----
    final_train = lgb.Dataset(X_train, residual_train)
    best_iters = [m.best_iteration for m in models]
    final_model = lgb.train(params, final_train, num_boost_round=int(np.mean(best_iters)))
    test_residual_pred = final_model.predict(X_test)
    test_final_pred = X_test["physio_pred"].values + test_residual_pred

    sub = pd.read_csv("sample_submission.csv")

    sub["bg+1:00"] = test_final_pred
    sub.to_csv("submission_hybrid.csv", index=False)
    print("\nSuccessfully created submission_hybrid.csv")

    imp = pd.Series(final_model.feature_importance(importance_type="gain"), index=X_train.columns)
    print("\nTop 10 residual-model features by gain (what the physiology model still misses):")
    print(imp.sort_values(ascending=False).head(10))


if __name__ == "__main__":
    main()
