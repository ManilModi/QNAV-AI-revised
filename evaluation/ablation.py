"""
Stage 10 -- Ablation study.

Transformer -> + Magnetic Loss -> + Motion Loss -> + Smoothness Loss ->
+ Uncertainty -> + EKF

Tells us exactly what each proposed component contributes, by
incrementally enabling loss terms / stages and re-evaluating.
"""

import pandas as pd

import congif as cfg
from evaluation.inference import predict_physics_informed
from evaluation.metrics import primary_metrics
from fusion.ekf import apply_ekf_per_mission
from models.physics_transformer import PhysicsInformedTransformer
from training.train_dl import train_physics_informed_model

# Each stage of the ablation switches on one more loss component.
ABLATION_STAGES = [
    {"name": "Transformer (position only)", "magnetic": 0.0, "motion": 0.0, "smoothness": 0.0, "uncertainty": False, "ekf": False},
    {"name": "+ Magnetic Loss", "magnetic": cfg.LAMBDA_MAGNETIC, "motion": 0.0, "smoothness": 0.0, "uncertainty": False, "ekf": False},
    {"name": "+ Motion Loss", "magnetic": cfg.LAMBDA_MAGNETIC, "motion": cfg.LAMBDA_MOTION, "smoothness": 0.0, "uncertainty": False, "ekf": False},
    {"name": "+ Smoothness Loss", "magnetic": cfg.LAMBDA_MAGNETIC, "motion": cfg.LAMBDA_MOTION, "smoothness": cfg.LAMBDA_SMOOTHNESS, "uncertainty": False, "ekf": False},
    {"name": "+ Uncertainty", "magnetic": cfg.LAMBDA_MAGNETIC, "motion": cfg.LAMBDA_MOTION, "smoothness": cfg.LAMBDA_SMOOTHNESS, "uncertainty": True, "ekf": False},
    {"name": "+ EKF", "magnetic": cfg.LAMBDA_MAGNETIC, "motion": cfg.LAMBDA_MOTION, "smoothness": cfg.LAMBDA_SMOOTHNESS, "uncertainty": True, "ekf": True},
]


def run_ablation_study(
    num_features,
    train_data,
    val_data,
    test_data,
    feature_scaler,
    target_scaler,
    num_epochs=cfg.NUM_EPOCHS,
):
    rows = []

    y_true = test_data["y"] * target_scaler.scale_ + target_scaler.mean_

    for stage in ABLATION_STAGES:
        print(f"\n=== Ablation stage: {stage['name']} ===")

        model = PhysicsInformedTransformer(
            num_features=num_features,
            predict_uncertainty=stage["uncertainty"],
        )

        model, _ = train_physics_informed_model(
            model,
            train_data,
            val_data,
            target_scaler,
            feature_scaler,
            num_epochs=num_epochs,
            lambda_magnetic=stage["magnetic"],
            lambda_motion=stage["motion"],
            lambda_smoothness=stage["smoothness"],
        )

        y_pred, variance = predict_physics_informed(model, test_data["X"], target_scaler)

        if stage["ekf"]:
            y_pred = apply_ekf_per_mission(y_pred, test_data["mission_ids"], variance, cfg.DT_S)

        metrics = primary_metrics(y_true, y_pred)
        metrics["stage"] = stage["name"]
        rows.append(metrics)

    return pd.DataFrame(rows)
