"""
Leakage-free XGBoost benchmark with heading-relative targets (ds_along, ds_cross, dPz_m),
wrap-safe attitude features, and causal lags. Saves models/xgb_odometry_models.pkl.
"""

import os
import joblib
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
from preprocessing.windowing import (
    add_relative_targets,
    add_temporal_features,
    heading_to_enu_frame,
)


def align_to_dl_windows(df, sequence_length):
    df = df.sort_values(["mission_id", "time_s"]).copy()
    mask = df.groupby("mission_id").cumcount() >= sequence_length
    return df[mask].reset_index(drop=True)


def add_causal_lags(df, lags=(1, 2, 4, 8)):
    df = df.sort_values(["mission_id", "time_s"]).copy()
    g = df.groupby("mission_id")
    lag_base_cols = [
        "Bx_meas_nT",
        "By_meas_nT",
        "Bz_meas_nT",
        "B_total_meas_nT",
        "B_horiz_nT",
        "yaw_sin",
        "yaw_cos",
        "yaw_deg_diff1",
    ]
    new_cols = {}
    for col in lag_base_cols:
        for lag in lags:
            new_cols[f"{col}_lag{lag}"] = g[col].shift(lag).fillna(0.0).values
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df, list(new_cols.keys())


def main():
    df = load_raw_missions()
    df = add_relative_targets(df)
    df = add_temporal_features(df)

    df, lag_cols = add_causal_lags(df, lags=(1, 2, 4, 8))
    feat_cols = list(cfg.FEATURE_COLUMNS) + lag_cols
    df = validate_missions(df)

    splits = mission_level_split(df)
    train_df = align_to_dl_windows(splits["train"], cfg.SEQUENCE_LENGTH)
    val_df = align_to_dl_windows(splits["val"], cfg.SEQUENCE_LENGTH)
    test_df = align_to_dl_windows(splits["test"], cfg.SEQUENCE_LENGTH)

    assert set(train_df["mission_id"]).isdisjoint(set(val_df["mission_id"]))
    assert set(train_df["mission_id"]).isdisjoint(set(test_df["mission_id"]))
    assert set(val_df["mission_id"]).isdisjoint(set(test_df["mission_id"]))

    X_train, y_train = train_df[feat_cols].values, train_df[cfg.TARGET_COLUMNS].values
    X_val, y_val = val_df[feat_cols].values, val_df[cfg.TARGET_COLUMNS].values
    X_test = test_df[feat_cols].values

    print(
        f"[XGB] features={len(feat_cols)} | targets={cfg.TARGET_COLUMNS} | "
        f"train={X_train.shape[0]} val={X_val.shape[0]} test={X_test.shape[0]}"
    )

    y_pred_raw = np.zeros((len(X_test), 3), dtype=np.float32)
    xgb_models = {}

    for i, target_col in enumerate(cfg.TARGET_COLUMNS):
        model = XGBRegressor(
            n_estimators=1500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=2.0,
            objective="reg:pseudohubererror",
            early_stopping_rounds=50,
            eval_metric="mae",
            n_jobs=-1,
            random_state=cfg.RANDOM_SEED,
        )
        model.fit(X_train, y_train[:, i], eval_set=[(X_val, y_val[:, i])], verbose=False)
        xgb_models[target_col] = model
        y_pred_raw[:, i] = model.predict(X_test)
        print(f"  [{target_col}] best_iteration={model.best_iteration}")

    # Rotate heading-relative predictions back to global ENU (dPx_m, dPy_m, dPz_m)
    if cfg.USE_HEADING_RELATIVE_TARGETS:
        prev_yaw = test_df["prev_yaw_deg"].values
        dPx_pred, dPy_pred = heading_to_enu_frame(
            y_pred_raw[:, 0], y_pred_raw[:, 1], prev_yaw
        )
        y_pred_enu = np.column_stack([dPx_pred, dPy_pred, y_pred_raw[:, 2]])
    else:
        y_pred_enu = y_pred_raw

    y_test_enu = test_df[["dPx_m", "dPy_m", "dPz_m"]].values.astype(np.float32)

    os.makedirs(cfg.MODELS_DIR, exist_ok=True)
    joblib.dump(
        {
            "models": xgb_models,
            "feature_columns": feat_cols,
            "target_columns": list(cfg.TARGET_COLUMNS),
            "use_heading_relative_targets": cfg.USE_HEADING_RELATIVE_TARGETS,
            "sequence_length": cfg.SEQUENCE_LENGTH,
        },
        cfg.XGB_BUNDLE_PATH,
    )
    print(f"[XGB] Saved bundle to {cfg.XGB_BUNDLE_PATH}")

    print("\n=== XGBoost Overall Test Set Performance (ENU Odometry) ===")
    print(pd.DataFrame([primary_metrics(y_test_enu, y_pred_enu)]).to_string(index=False))

    mission_index_df = pd.read_csv(cfg.MISSION_INDEX_PATH)
    noise_map = mission_index_df.set_index("mission_id")["noise_level"].to_dict()
    route_map = mission_index_df.set_index("mission_id")["route_type"].to_dict()
    noise_labels = np.array([noise_map.get(mid, "unknown") for mid in test_df["mission_id"]])
    route_labels = np.array([route_map.get(mid, "unknown") for mid in test_df["mission_id"]])

    print("\n=== XGBoost By Route Type ===")
    rows = []
    for route in np.unique(route_labels):
        m = route_labels == route
        r = primary_metrics(y_test_enu[m], y_pred_enu[m])
        r["route_type"] = route
        r["num_samples"] = int(m.sum())
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()