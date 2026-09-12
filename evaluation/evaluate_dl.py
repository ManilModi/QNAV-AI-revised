"""
Stage 9 -- Experimental evaluation.

Core comparison:
BiLSTM vs Transformer vs Physics-Informed Transformer vs
Physics-Informed Transformer + Uncertainty vs
Physics-Informed Transformer + Uncertainty + EKF

Evaluated under: low / medium / high / extreme noise, and across
known / unseen routes & missions (via the mission-level test split,
which by construction only contains missions unseen during training).
"""

import numpy as np
import pandas as pd

import congif as cfg
from evaluation.inference import predict_baseline, predict_physics_informed
from evaluation.metrics import primary_metrics, uncertainty_metrics
from fusion.ekf import apply_ekf_per_mission


def _noise_labels_for_windows(mission_index_df, mission_ids):
    lookup = mission_index_df.set_index("mission_id")["noise_level"].to_dict()
    return np.array([lookup.get(mid, "unknown") for mid in mission_ids])


def _route_labels_for_windows(mission_index_df, mission_ids):
    lookup = mission_index_df.set_index("mission_id")["route_type"].to_dict()
    return np.array([lookup.get(mid, "unknown") for mid in mission_ids])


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
):
    X_test = test_data["X"]
    y_true_scaled = test_data["y"]
    mission_ids = test_data["mission_ids"]

    y_true = y_true_scaled * target_scaler.scale_ + target_scaler.mean_

    results = []

    # 1) BiLSTM
    y_pred_bilstm = predict_baseline(bilstm_model, X_test, target_scaler)
    results.append(evaluate_model_variant("BiLSTM", y_true, y_pred_bilstm))

    # 2) Temporal Transformer
    y_pred_transformer = predict_baseline(transformer_model, X_test, target_scaler)
    results.append(evaluate_model_variant("Temporal Transformer", y_true, y_pred_transformer))

    # 3) Physics-Informed Transformer (position only)
    y_pred_physics, variance_physics = predict_physics_informed(
        physics_model, X_test, target_scaler
    )
    results.append(evaluate_model_variant("Physics-Informed Transformer", y_true, y_pred_physics))

    # 4) Physics-Informed Transformer + Uncertainty
    if variance_physics is not None:
        results.append(
            evaluate_model_variant(
                "Physics-Informed Transformer + Uncertainty",
                y_true,
                y_pred_physics,
                variance_physics,
            )
        )

    # 5) Physics-Informed Transformer + Uncertainty + EKF
    y_pred_ekf = apply_ekf_per_mission(y_pred_physics, mission_ids, variance_physics, dt_s)
    results.append(
        evaluate_model_variant(
            "Physics-Informed Transformer + Uncertainty + EKF",
            y_true,
            y_pred_ekf,
            variance_physics,
        )
    )

    overall_df = pd.DataFrame(results)

    # Break down Physics-Informed Transformer + EKF performance by noise
    # condition and by route type (known vs unseen is implicit -- the
    # test split contains only missions never seen in train/val).
    noise_labels = _noise_labels_for_windows(mission_index_df, mission_ids)
    route_labels = _route_labels_for_windows(mission_index_df, mission_ids)

    noise_rows = []
    for level in ["low", "medium", "high", "extreme"]:
        mask = noise_labels == level
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_true[mask], y_pred_ekf[mask])
        row["noise_level"] = level
        row["num_samples"] = int(mask.sum())
        noise_rows.append(row)
    noise_breakdown_df = pd.DataFrame(noise_rows)

    route_rows = []
    for route in np.unique(route_labels):
        mask = route_labels == route
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_true[mask], y_pred_ekf[mask])
        row["route_type"] = route
        row["num_samples"] = int(mask.sum())
        route_rows.append(row)
    route_breakdown_df = pd.DataFrame(route_rows)

    return {
        "overall": overall_df,
        "by_noise_level": noise_breakdown_df,
        "by_route_type": route_breakdown_df,
    }
