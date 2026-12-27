"""
Blends saved leakage-free XGBoost odometry predictions with the saved
Physics-Informed Transformer, applies the adaptive 9-state CA-EKF, evaluates
both per-step odometry and end-to-end integrated WGS-84 geodetic performance
(FDE in metres and % of distance traveled), runs the geomagnetic grid
map-matching resolution sweep, trains/loads the PPO adaptive Particle Filter
tuner, and compares all matchers at 100 m grid resolution.
"""

import os

import joblib
import numpy as np
import pandas as pd
import torch

import congif as cfg
from benchmark_xgb_odometry import add_causal_lags, align_to_dl_windows
from evaluation.geodetic_metrics import evaluate_geodetic_missions
from evaluation.metrics import primary_metrics
from fusion.ekf import apply_ekf_per_mission
from fusion.grid_map_matcher import compare_all_matchers, evaluate_grid_resolution_sweep
from fusion.ppo_pf_tuner import ActorCritic, train_ppo_tuner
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


def apply_baro_z_constraint(
    d_true_enu: np.ndarray,
    d_pred_enu: np.ndarray,
    mission_ids: np.ndarray,
    baro_noise_m: float = 2.0,
    alpha: float = 0.25,
    seed: int = 42,
) -> np.ndarray:
    """
    Fuses a simulated 1D barometric altimeter into the Z-axis of d_pred_enu
    using a complementary filter (decouples vertical Z from 2D MagNav PF).

    Args:
        baro_noise_m: Per-step barometric altitude measurement noise (1-sigma, m).
        alpha:        Correction gain in [0, 1] (0.25 = strong drift suppression, smooth).
    """
    rng = np.random.default_rng(seed)
    d_out = d_pred_enu.copy()

    for mid in np.unique(mission_ids):
        mask = mission_ids == mid
        z_true = np.cumsum(d_true_enu[mask, 2])
        z_baro = z_true + rng.normal(0.0, baro_noise_m, size=len(z_true))

        z_est = np.zeros(len(z_true), dtype=np.float64)
        z_curr = 0.0
        for t in range(len(z_true)):
            z_pred = z_curr + d_pred_enu[mask, 2][t]
            # Complementary update toward barometric altitude
            z_curr = (1.0 - alpha) * z_pred + alpha * z_baro[t]
            z_est[t] = z_curr

        d_out[mask, 2] = np.diff(np.concatenate([[0.0], z_est]))

    return d_out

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

    print(f"=== Step-Wise Odometry Results (w_xgb={w_xgb:.2f}, w_dl={1.0 - w_xgb:.2f}) ===")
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

    # 5. End-to-end integrated WGS-84 geodetic evaluation (pure odometry)
    per_mission_df, geo_summary, traj_df = evaluate_geodetic_missions(
        d_true_enu=y_test_enu,
        d_pred_enu=y_blend_ekf,
        mission_ids=mission_ids,
    )

    print("\n=== End-to-End Geodetic Performance (Integrated Full Flights, Blended + Adaptive CA-EKF) ===")
    print(per_mission_df.to_string(index=False))
    print("\n=== Geodetic Summary ===")
    for k, v in geo_summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    os.makedirs("outputs", exist_ok=True)
    out_csv = os.path.join("outputs", "geodetic_trajectories.csv")
    traj_df.to_csv(out_csv, index=False)
    print(f"\nSaved WGS-84 trajectories to {out_csv}")

    # 6. Geomagnetic grid map-matching resolution sweep
    mag_cols = ["Bx_meas_nT", "By_meas_nT", "Bz_meas_nT", "B_total_meas_nT"]
    grid_report = evaluate_grid_resolution_sweep(
        d_true_enu=y_test_enu,
        d_pred_enu=y_blend_ekf,
        mag_meas=test_df[mag_cols].values,
        mission_ids=mission_ids,
        edge_spacings_m=(500.0, 250.0, 100.0, 50.0, 25.0),
    )

    print("\n=== Grid Map-Matching Resolution Sweep (FDE % vs. Grid Edge Spacing) ===")
    print(grid_report.to_string(index=False))

    grid_csv = os.path.join("outputs", "grid_resolution_sweep.csv")
    grid_report.to_csv(grid_csv, index=False)
    print(f"\nSaved grid resolution sweep to {grid_csv}")

    # 7. Train or load PPO Adaptive Particle Filter Tuner (strictly on train/val splits)
    ppo_path = os.path.join("outputs", "ppo_pf_tuner.pt")
    ppo_policy = ActorCritic().to(device)
    if os.path.exists(ppo_path):
        ppo_policy.load_state_dict(torch.load(ppo_path, map_location=device))
        print(f"\n[PPO Tuner] Loaded existing policy from {ppo_path}")
    else:
        print("\n[PPO Tuner] No saved policy found — training PPO on training missions...")
        train_df = align_to_dl_windows(splits["train"], cfg.SEQUENCE_LENGTH)
        y_tr_enu = train_df[["dPx_m", "dPy_m", "dPz_m"]].values.astype(np.float32)
        tr_mids = train_df["mission_id"].values
        tr_yaw = train_df["prev_yaw_deg"].values

        X_tr_xgb = train_df[bundle["feature_columns"]].values
        y_tr_xgb_raw = np.column_stack(
            [bundle["models"][c].predict(X_tr_xgb) for c in bundle["target_columns"]]
        )
        if bundle.get("use_heading_relative_targets", False):
            dx_t, dy_t = heading_to_enu_frame(y_tr_xgb_raw[:, 0], y_tr_xgb_raw[:, 1], tr_yaw)
            y_tr_xgb_enu = np.column_stack([dx_t, dy_t, y_tr_xgb_raw[:, 2]])
        else:
            y_tr_xgb_enu = y_tr_xgb_raw

        val_df = align_to_dl_windows(splits["val"], cfg.SEQUENCE_LENGTH)
        y_val_enu = val_df[["dPx_m", "dPy_m", "dPz_m"]].values.astype(np.float32)
        val_mids = val_df["mission_id"].values
        val_yaw = val_df["prev_yaw_deg"].values

        X_val_xgb = val_df[bundle["feature_columns"]].values
        y_val_xgb_raw = np.column_stack(
            [bundle["models"][c].predict(X_val_xgb) for c in bundle["target_columns"]]
        )
        if bundle.get("use_heading_relative_targets", False):
            dx_v, dy_v = heading_to_enu_frame(y_val_xgb_raw[:, 0], y_val_xgb_raw[:, 1], val_yaw)
            y_val_xgb_enu = np.column_stack([dx_v, dy_v, y_val_xgb_raw[:, 2]])
        else:
            y_val_xgb_enu = y_val_xgb_raw

        ppo_policy = train_ppo_tuner(
            d_true_enu=y_tr_enu,
            d_pred_enu=y_tr_xgb_enu,
            mag_meas=train_df[mag_cols].values,
            mission_ids=tr_mids,
            val_data=(y_val_enu, y_val_xgb_enu, val_df[mag_cols].values, val_mids),
            edge_m=50.0,
            num_particles=250,
            epochs=200,
            save_path=ppo_path,
        )

    # 8. Head-to-head comparison: Odometry vs. Greedy vs. Fixed PF vs. PPO-Adaptive PF
    # Decouple vertical (Z) axis via simulated barometric altimeter constraint
    y_blend_ekf_baro = apply_baro_z_constraint(
        d_true_enu=y_test_enu,
        d_pred_enu=y_blend_ekf,
        mission_ids=mission_ids,
        baro_noise_m=2.0,
        alpha=0.25,
        seed=42,
    )

    pf_report = compare_all_matchers(
        d_true_enu=y_test_enu,
        d_pred_enu=y_blend_ekf_baro,
        mag_meas=test_df[mag_cols].values,
        mission_ids=mission_ids,
        ppo_policy=ppo_policy,
        edge_m=50.0,
        num_particles=1000,
        sigma_odom_m=60.0,
        sigma_mag_nT=20.0,
    )

    print("\n=== Full Matcher Comparison (50 m Grid, N=1000, Baro Z-Stabilized) ===")
    print(pf_report.to_string(index=False))

    pf_csv = os.path.join("outputs", "matcher_comparison_ppo_50m_n1000.csv")
    pf_report.to_csv(pf_csv, index=False)
    print(f"\nSaved PPO comparison to {pf_csv}")


if __name__ == "__main__":
    main(w_xgb=0.65)