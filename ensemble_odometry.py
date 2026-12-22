"""
Blends saved leakage-free XGBoost odometry predictions with the saved
Physics-Informed Transformer, then applies the adaptive 9-state CA-EKF.
"""

import joblib
import numpy as np
import pandas as pd
import torch

import congif as cfg
from benchmark_xgb_odometry import add_causal_lags, align_to_dl_windows
from evaluation.metrics import primary_metrics
from fusion.ekf import apply_ekf_per_mission
from models.physics_transformer import PhysicsInformedTransformer
from preprocessing.preprocess_dl import (
    apply_scalers,
    load_raw_missions,
    mission_level_split,
    validate_missions,
)
from preprocessing.windowing import (
    add_relative_targets,
    add_temporal_features,
    build_windows,
    heading_to_enu_frame,
)


def main(w_xgb=0.65):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Prepare identical test set
    df = load_raw_missions()
    df = add_relative_targets(df)
    df = add_temporal_features(df)
    df, _ = add_causal_lags(df, lags=(1, 2, 4, 8))
    df = validate_missions(df)

    splits = mission_level_split(df)
    test_df = align_to_dl_windows(splits["test"], cfg.SEQUENCE_LENGTH)
    y_test_enu = test_df[["dPx_m", "dPy_m", "dPz_m"]].values.astype(np.float32)
    mission_ids = test_df["mission_id"].values
    prev_yaw = test_df["prev_yaw_deg"].values

    # 2. XGBoost predictions
    bundle = joblib.load(cfg.XGB_BUNDLE_PATH)
    X_xgb = test_df[bundle["feature_columns"]].values
    y_xgb_raw = np.column_stack(
        [bundle["models"][c].predict(X_xgb) for c in bundle["target_columns"]]
    )
    if bundle.get("use_heading_relative_targets", False):
        dx, dy = heading_to_enu_frame(y_xgb_raw[:, 0], y_xgb_raw[:, 1], prev_yaw)
        y_xgb_enu = np.column_stack([dx, dy, y_xgb_raw[:, 2]])
    else:
        y_xgb_enu = y_xgb_raw

    # 3. Physics-Informed Transformer predictions + uncertainty
    feat_scaler = joblib.load(cfg.DL_SCALER_PATH)
    tgt_scaler = joblib.load(cfg.DL_TARGET_SCALER_PATH)
    test_scaled = apply_scalers(splits["test"], feat_scaler, tgt_scaler)
    X_dl, _, _, _ = build_windows(test_scaled, cfg.SEQUENCE_LENGTH)

    model = PhysicsInformedTransformer(
        num_features=X_dl.shape[2], predict_uncertainty=True
    ).to(device)
    model.load_state_dict(torch.load(cfg.PHYSICS_TRANSFORMER_MODEL_PATH, map_location=device))
    model.eval()

    with torch.no_grad():
        X_t = torch.tensor(X_dl, dtype=torch.float32, device=device)
        out = model(X_t)
        y_dl_scaled = out[0].cpu().numpy()
        log_var = np.clip(out[1].cpu().numpy(), -10.0, cfg.MAX_LOG_VAR)

    y_dl_raw = tgt_scaler.inverse_transform(y_dl_scaled)
    if cfg.USE_HEADING_RELATIVE_TARGETS:
        dx, dy = heading_to_enu_frame(y_dl_raw[:, 0], y_dl_raw[:, 1], prev_yaw)
        y_dl_enu = np.column_stack([dx, dy, y_dl_raw[:, 2]])
    else:
        y_dl_enu = y_dl_raw

    pred_var = np.exp(log_var) * (tgt_scaler.scale_ ** 2)

    # 4. Blend + Adaptive 9-state CA-EKF
    y_blend = w_xgb * y_xgb_enu + (1.0 - w_xgb) * y_dl_enu
    y_blend_ekf = apply_ekf_per_mission(y_blend, mission_ids, variances=pred_var, dt_s=cfg.DT_S)

    print(f"=== Ensemble Results (w_xgb={w_xgb:.2f}, w_dl={1.0 - w_xgb:.2f}) ===")
    rows = []
    for name, pred in [
        ("XGBoost", y_xgb_enu),
        ("Physics-Informed Transformer", y_dl_enu),
        ("Blended Ensemble", y_blend),
        ("Blended Ensemble + Adaptive CA-EKF", y_blend_ekf),
    ]:
        r = primary_metrics(y_test_enu, pred)
        r["model"] = name
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(w_xgb=0.65)