"""
Leakage-free XGBoost benchmark for QNAV-AI odometry (dPx_m, dPy_m, dPz_m).

Matches the Deep-Learning pipeline exactly:
- Same 32 features (11 raw + 21 temporal diff1/rmean5/rstd5)
- Same mission-level train/val/test split (no cross-mission leakage)
- Same test timestamps (drops first cfg.SEQUENCE_LENGTH rows per mission)
- Same primary_metrics() + noise/route breakdown
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import congif as cfg
from evaluation.metrics import primary_metrics
from preprocessing.preprocess_dl import (
    load_raw_missions,
    mission_level_split,
    validate_missions,
)
from preprocessing.windowing import add_relative_targets, add_temporal_features


def align_to_dl_windows(df, sequence_length):
    """
    Drops the first `sequence_length` rows of each mission so XGBoost is
    evaluated on the exact same timestamps as the DL sliding windows.
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()
    mask = df.groupby("mission_id").cumcount() >= sequence_length
    return df[mask].reset_index(drop=True)

def add_causal_lags(df, lags=(1, 2, 4, 8)):
    """
    Optional: adds strictly past (causal) lag features within each mission_id.
    Never looks into the future and never crosses mission boundaries.
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()
    g = df.groupby("mission_id")

    lag_base_cols = [
        "Bx_meas_nT",
        "By_meas_nT",
        "Bz_meas_nT",
        "B_total_meas_nT",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
    ]
    new_cols = {}
    for col in lag_base_cols:
        for lag in lags:
            new_cols[f"{col}_lag{lag}"] = g[col].shift(lag).fillna(0.0)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df, list(new_cols.keys())


def main():
    # 1. Load data + compute targets & temporal features strictly per mission
    df = load_raw_missions()
    if list(cfg.TARGET_COLUMNS) == ["dPx_m", "dPy_m", "dPz_m"]:
        df = add_relative_targets(df)
    df = add_temporal_features(df)

    # Optional causal lags (set USE_LAGS = False to match DL's exact 32 features)
    USE_LAGS = True
    feat_cols = list(cfg.FEATURE_COLUMNS)
    if USE_LAGS:
        df, lag_cols = add_causal_lags(df, lags=(1, 2, 4, 8))
        feat_cols = feat_cols + lag_cols

    df = validate_missions(df)

    # 2. Strict mission-level split (exact same seed & splits as DL)
    splits = mission_level_split(df)

    # 3. Align to DL window timestamps so test metrics are 100% apples-to-apples
    train_df = align_to_dl_windows(splits["train"], cfg.SEQUENCE_LENGTH)
    val_df = align_to_dl_windows(splits["val"], cfg.SEQUENCE_LENGTH)
    test_df = align_to_dl_windows(splits["test"], cfg.SEQUENCE_LENGTH)

    # Assert zero mission overlap
    assert set(train_df["mission_id"]).isdisjoint(set(val_df["mission_id"]))
    assert set(train_df["mission_id"]).isdisjoint(set(test_df["mission_id"]))
    assert set(val_df["mission_id"]).isdisjoint(set(test_df["mission_id"]))

    X_train, y_train = train_df[feat_cols].values, train_df[cfg.TARGET_COLUMNS].values
    X_val, y_val = val_df[feat_cols].values, val_df[cfg.TARGET_COLUMNS].values
    X_test, y_test = test_df[feat_cols].values, test_df[cfg.TARGET_COLUMNS].values

    print(
        f"[XGB] features={len(feat_cols)} | "
        f"train={X_train.shape[0]} val={X_val.shape[0]} test={X_test.shape[0]}"
    )

    # 4. Train one XGBRegressor per axis (dPx_m, dPy_m, dPz_m) with val early stopping
    y_pred = np.zeros_like(y_test, dtype=np.float32)

    for i, target_col in enumerate(cfg.TARGET_COLUMNS):
        model = XGBRegressor(
            n_estimators=1500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=2.0,
            objective="reg:pseudohubererror",  # matches Smooth L1
            early_stopping_rounds=50,
            eval_metric="mae",
            n_jobs=-1,
            random_state=cfg.RANDOM_SEED,
        )
        model.fit(
            X_train,
            y_train[:, i],
            eval_set=[(X_val, y_val[:, i])],
            verbose=False,
        )
        y_pred[:, i] = model.predict(X_test)
        print(f"  [{target_col}] best_iteration={model.best_iteration}")

    # 5. Overall Test Set Performance
    print("\n=== XGBoost Overall Test Set Performance ===")
    overall = primary_metrics(y_test, y_pred)
    print(pd.DataFrame([overall]).to_string(index=False))

    # 6. Breakdown by Noise Level & Route Type
    mission_index_df = pd.read_csv(cfg.MISSION_INDEX_PATH)
    noise_map = mission_index_df.set_index("mission_id")["noise_level"].to_dict()
    route_map = mission_index_df.set_index("mission_id")["route_type"].to_dict()

    noise_labels = np.array([noise_map.get(mid, "unknown") for mid in test_df["mission_id"]])
    route_labels = np.array([route_map.get(mid, "unknown") for mid in test_df["mission_id"]])

    print("\n=== XGBoost By Noise Level ===")
    noise_rows = []
    for level in ["low", "medium", "high", "extreme"]:
        mask = noise_labels == level
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_test[mask], y_pred[mask])
        row["noise_level"] = level
        row["num_samples"] = int(mask.sum())
        noise_rows.append(row)
    print(pd.DataFrame(noise_rows).to_string(index=False))

    print("\n=== XGBoost By Route Type ===")
    route_rows = []
    for route in np.unique(route_labels):
        mask = route_labels == route
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_test[mask], y_pred[mask])
        row["route_type"] = route
        row["num_samples"] = int(mask.sum())
        route_rows.append(row)
    print(pd.DataFrame(route_rows).to_string(index=False))


if __name__ == "__main__":
    main()