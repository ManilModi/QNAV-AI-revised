"""
Stage 9 -- Experimental evaluation.

Core comparison:
BiLSTM vs Transformer vs Physics-Informed Transformer vs
Physics-Informed Transformer + Uncertainty vs
Physics-Informed Transformer + Uncertainty + EKF

Supports both:
- Absolute position targets: ["Px_m", "Py_m", "Pz_m"]
- Relative odometry targets: ["dPx_m", "dPy_m", "dPz_m"]
  By default, evaluates per-step displacement error (matching Stage 10
  ablation and keeping uncertainty calibration NLL/coverage_95 accurate).
  Pass evaluate_step_level=False to integrate displacements into full
  open-loop ENU trajectories.
"""

import numpy as np
import pandas as pd

import congif as cfg
from evaluation.inference import predict_baseline, predict_physics_informed
from evaluation.metrics import primary_metrics, uncertainty_metrics
from fusion.ekf import apply_ekf_per_mission, integrate_odometry_per_mission


def _is_odometry_mode():
    return list(cfg.TARGET_COLUMNS) == ["dPx_m", "dPy_m", "dPz_m"]


def _noise_labels_for_windows(mission_index_df, mission_ids):
    lookup = mission_index_df.set_index("mission_id")["noise_level"].to_dict()
    return np.array([lookup.get(mid, "unknown") for mid in mission_ids])


def _route_labels_for_windows(mission_index_df, mission_ids):
    lookup = mission_index_df.set_index("mission_id")["route_type"].to_dict()
    return np.array([lookup.get(mid, "unknown") for mid in mission_ids])


def _default_initial_positions(mission_ids):
    """Returns [0, 0, 0] for each unique mission when p0 is not provided."""
    return {mid: np.zeros(3, dtype=np.float32) for mid in np.unique(mission_ids)}


def evaluate_model_variant(name, y_true, y_pred, variance=None):
    metrics = primary_metrics(y_true, y_pred)
    metrics["model"] = name

    if variance is not None:
        metrics.update(uncertainty_metrics(y_true, y_pred, variance))

    return metrics


def run_stage9_evaluation(
    bilstm_model,
    transformer_model,
    physics_model,
    test_data,
    target_scaler,
    mission_index_df,
    dt_s=cfg.DT_S,
    initial_positions_by_mission=None,
    evaluate_step_level=True,
):
    X_test = test_data["X"]
    y_true_scaled = test_data["y"]
    mission_ids = test_data["mission_ids"]

    y_true_raw = y_true_scaled * target_scaler.scale_ + target_scaler.mean_
    odometry = _is_odometry_mode()
    integrate = odometry and (not evaluate_step_level)

    if integrate:
        p0_map = (
            initial_positions_by_mission
            if initial_positions_by_mission is not None
            else _default_initial_positions(mission_ids)
        )
        y_true_eval = integrate_odometry_per_mission(y_true_raw, mission_ids, p0_map)
    else:
        y_true_eval = y_true_raw

    results = []

    # 1) BiLSTM
    y_pred_bilstm = predict_baseline(bilstm_model, X_test, target_scaler)
    y_eval_bilstm = (
        integrate_odometry_per_mission(y_pred_bilstm, mission_ids, p0_map)
        if integrate
        else y_pred_bilstm
    )
    results.append(evaluate_model_variant("BiLSTM", y_true_eval, y_eval_bilstm))

    # 2) Temporal Transformer
    y_pred_transformer = predict_baseline(transformer_model, X_test, target_scaler)
    y_eval_transformer = (
        integrate_odometry_per_mission(y_pred_transformer, mission_ids, p0_map)
        if integrate
        else y_pred_transformer
    )
    results.append(
        evaluate_model_variant("Temporal Transformer", y_true_eval, y_eval_transformer)
    )

    # 3) Physics-Informed Transformer (position/displacement only)
    y_pred_physics, variance_physics = predict_physics_informed(
        physics_model, X_test, target_scaler
    )
    y_eval_physics = (
        integrate_odometry_per_mission(y_pred_physics, mission_ids, p0_map)
        if integrate
        else y_pred_physics
    )
    results.append(
        evaluate_model_variant("Physics-Informed Transformer", y_true_eval, y_eval_physics)
    )

    # 4) Physics-Informed Transformer + Uncertainty
    if variance_physics is not None:
        results.append(
            evaluate_model_variant(
                "Physics-Informed Transformer + Uncertainty",
                y_true_eval,
                y_eval_physics,
                variance_physics,
            )
        )

    # 5) Physics-Informed Transformer + Uncertainty + EKF
    if integrate:
        y_eval_ekf = integrate_odometry_per_mission(
            y_pred_physics, mission_ids, p0_map, pred_variances=variance_physics
        )
    else:
        y_eval_ekf = apply_ekf_per_mission(
            y_pred_physics, mission_ids, variance_physics, dt_s
        )
    results.append(
        evaluate_model_variant(
            "Physics-Informed Transformer + Uncertainty + EKF",
            y_true_eval,
            y_eval_ekf,
            variance_physics,
        )
    )

    overall_df = pd.DataFrame(results)

    # Break down Physics-Informed Transformer + EKF performance by noise
    # condition and by route type.
    noise_labels = _noise_labels_for_windows(mission_index_df, mission_ids)
    route_labels = _route_labels_for_windows(mission_index_df, mission_ids)

    noise_rows = []
    for level in ["low", "medium", "high", "extreme"]:
        mask = noise_labels == level
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_true_eval[mask], y_eval_ekf[mask])
        row["noise_level"] = level
        row["num_samples"] = int(mask.sum())
        noise_rows.append(row)
    noise_breakdown_df = pd.DataFrame(noise_rows)

    route_rows = []
    for route in np.unique(route_labels):
        mask = route_labels == route
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_true_eval[mask], y_eval_ekf[mask])
        row["route_type"] = route
        row["num_samples"] = int(mask.sum())
        route_rows.append(row)
    route_breakdown_df = pd.DataFrame(route_rows)

    return {
        "overall": overall_df,
        "by_noise_level": noise_breakdown_df,
        "by_route_type": route_breakdown_df,
    }