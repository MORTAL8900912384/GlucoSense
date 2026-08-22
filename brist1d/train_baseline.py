"""
BrisT1D baseline trainer - LOCAL VERSION
----------------------------------------
Predicts bg+1:00 (blood glucose 1 hour ahead) from the 6-hour history window
of bg / insulin / carbs / hr / steps / cals / activity.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import os
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

CHANNELS_NUMERIC = ["bg", "insulin", "carbs", "hr", "steps", "cals"]

# Load activities from local file
def load_activities():
    activities_path = "activities.txt"  # or "activities" if no extension
    if os.path.exists(activities_path):
        with open(activities_path, encoding="utf-8") as f:
            return [a.strip() for a in f if a.strip()]
    elif os.path.exists("activities"):
        with open("activities", encoding="utf-8") as f:
            return [a.strip() for a in f if a.strip()]
    else:
        print("⚠️ activities file not found. Using common defaults.")
        return [
            "Walk", "Exercise", "Running", "Strength training", "Swimming",
            "Cycling", "Yoga", "Sleep", "Stress", "Meal", "Snack", "Alcohol",
            "Caffeine", "Sick", "High stress", "Low stress"
        ]

ACTIVITIES = load_activities()
print(f"Loaded {len(ACTIVITIES)} activities: {ACTIVITIES[:10]}...")

def get_time_cols(df, prefix):
    return [c for c in df.columns if c.startswith(prefix + "-")]

def build_features(df):
    feats = pd.DataFrame(index=df.index)
    
    # --- time of day ---
    t = pd.to_datetime(df["time"], format="%H:%M:%S")
    minutes = t.dt.hour * 60 + t.dt.minute
    feats["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    feats["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
    
    # --- numeric channels ---
    for ch in CHANNELS_NUMERIC:
        cols = get_time_cols(df, ch)
        block = df[cols].astype(float)
        
        feats[f"{ch}_last"] = block.ffill(axis=1).iloc[:, -1]
        feats[f"{ch}_mean"] = block.mean(axis=1)
        feats[f"{ch}_std"] = block.std(axis=1)
        feats[f"{ch}_min"] = block.min(axis=1)
        feats[f"{ch}_max"] = block.max(axis=1)
        feats[f"{ch}_n_obs"] = block.notna().sum(axis=1)
        
        # trend: recent (last hour) vs older
        recent = block.iloc[:, -12:].mean(axis=1)
        older = block.iloc[:, :-12].mean(axis=1)
        feats[f"{ch}_trend"] = recent - older
        
        if ch in ("insulin", "carbs"):
            feats[f"{ch}_sum"] = block.sum(axis=1)
            feats[f"{ch}_last1h_sum"] = block.iloc[:, -12:].sum(axis=1)
    
    # --- activity: multi-hot ---
    act_cols = get_time_cols(df, "activity")
    if act_cols:
        act_block = df[act_cols]
        for act in ACTIVITIES:
            feats[f"act_{act.replace(' ', '_').replace('/', '_')}"] = (act_block == act).any(axis=1).astype(int)
        feats["act_any_last1h"] = act_block.iloc[:, -12:].notna().any(axis=1).astype(int)
    else:
        print("Warning: No activity columns found.")
    
    return feats

def main():
    # LOCAL PATHS - adjust if your files are in a subfolder
    train_path = "train.csv" if os.path.exists("train.csv") else "train"
    test_path = "test.csv" if os.path.exists("test.csv") else "test"
    sample_path = "sample_submission.csv" if os.path.exists("sample_submission.csv") else "sample_submission"
    
    print("Loading data...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print(f"Train shape: {train.shape}, Test shape: {test.shape}")
    
    print("Building features...")
    X_train = build_features(train)
    y_train = train["bg+1:00"].astype(float)
    groups = train["p_num"]
    
    X_test = build_features(test)
    
    # drop rows with missing target
    valid = y_train.notna()
    X_train, y_train, groups = X_train[valid], y_train[valid], groups[valid]
    
    print(f"Final feature shape - Train: {X_train.shape}, Test: {X_test.shape}")
    
    # --- Grouped CV ---
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(X_train))
    models = []
    
    params = dict(
        objective="regression",
        metric="rmse",
        learning_rate=0.03,
        num_leaves=63,
        min_data_in_leaf=30,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        verbosity=-1,
        seed=42,
    )
    
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_train, y_train, groups)):
        tr_set = lgb.Dataset(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        val_set = lgb.Dataset(X_train.iloc[val_idx], y_train.iloc[val_idx], reference=tr_set)
        
        model = lgb.train(
            params, tr_set, num_boost_round=2000,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        
        oof_preds[val_idx] = model.predict(X_train.iloc[val_idx], num_iteration=model.best_iteration)
        fold_rmse = np.sqrt(mean_squared_error(y_train.iloc[val_idx], oof_preds[val_idx]))
        held_out = groups.iloc[val_idx].unique()
        print(f"Fold {fold} (held-out patient {held_out}): RMSE = {fold_rmse:.3f} mmol/L")
        models.append(model)
    
    overall_rmse = np.sqrt(mean_squared_error(y_train, oof_preds))
    print(f"\nOverall leave-one-patient-out RMSE: {overall_rmse:.3f} mmol/L")
    
    # --- Final model ---
    final_train = lgb.Dataset(X_train, y_train)
    best_iters = [m.best_iteration for m in models]
    final_model = lgb.train(params, final_train, num_boost_round=int(np.mean(best_iters)))
    
    preds = final_model.predict(X_test)
    
    # Save submission
    sub = pd.read_csv(sample_path)
    sub["bg+1:00"] = preds
    sub.to_csv("submission.csv", index=False)
    print("\n✅ Wrote submission.csv")
    
    # Top features
    imp = pd.Series(final_model.feature_importance(importance_type="gain"), 
                   index=X_train.columns)
    print("\nTop 15 features by gain:")
    print(imp.sort_values(ascending=False).head(15))

if __name__ == "__main__":
    main()
