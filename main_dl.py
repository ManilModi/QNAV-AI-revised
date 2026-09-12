"""
Final Deep-Learning Pipeline orchestrator.

NV Sensor Simulation -> Multi-Mission Dataset -> Leakage-Free
Preprocessing -> Temporal Windowing -> BiLSTM -> Temporal Transformer ->
Physics-Informed Transformer -> Uncertainty Estimation -> EKF Fusion ->
Robustness/Ablation Evaluation -> QNAV Visualization.

Run:
    python main_dl.py                # full pipeline
    python main_dl.py --skip-sim      # reuse existing data/multi_mission_dataset.csv
    python main_dl.py --skip-ablation # skip the (expensive) Stage 10 ablation study
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

import congif as cfg
from evaluation.ablation import run_ablation_study
from evaluation.evaluate_dl import run_stage9_evaluation
from evaluation.inference import predict_physics_informed
from evaluation.metrics import efficiency_metrics, primary_metrics
from export.export_dl import export_qnav_dashboard
from fusion.ekf import apply_ekf_per_mission
from models.bilstm import BiLSTMNavigator
from models.physics_transformer import PhysicsInformedTransformer
from models.transformer import TemporalTransformer
from preprocessing.preprocess_dl import preprocess
from preprocessing.windowing import build_all_splits
from simulate.nv_simulation import generate_multi_mission_dataset
from training.train_dl import train_baseline_model, train_physics_informed_model


def parse_args():
    parser = argparse.ArgumentParser(description="NV-QNAV deep-learning pipeline")
    parser.add_argument("--skip-sim", action="store_true", help="reuse existing dataset")
    parser.add_argument("--skip-ablation", action="store_true", help="skip stage-10 ablation")
    parser.add_argument("--num-missions", type=int, default=cfg.NUM_MISSIONS)
    parser.add_argument("--num-epochs", type=int, default=cfg.NUM_EPOCHS)
    return parser.parse_args()


def stage1_simulate(args):
    if args.skip_sim and os.path.exists(cfg.MULTI_MISSION_DATA_PATH):
        print(f"[stage1] reusing existing dataset at {cfg.MULTI_MISSION_DATA_PATH}")
        mission_index = pd.read_csv(cfg.MISSION_INDEX_PATH)
        return mission_index

    print(f"[stage1] simulating {args.num_missions} NV-center missions ...")
    dataset, mission_index = generate_multi_mission_dataset(
        num_missions=args.num_missions,
        dt_s=cfg.DT_S,
        seed=cfg.RANDOM_SEED,
    )
    os.makedirs("data", exist_ok=True)
    dataset.to_csv(cfg.MULTI_MISSION_DATA_PATH, index=False)
    mission_index.to_csv(cfg.MISSION_INDEX_PATH, index=False)
    return mission_index


def main():
    args = parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # ---- Stage 1: sensor / data generation ---------------------------
    mission_index = stage1_simulate(args)

    # ---- Stage 2: preprocessing ----------------------------------------
    print("\n[stage2] preprocessing (validate -> normalize -> mission split) ...")
    splits_scaled, splits_raw, feature_scaler, target_scaler = preprocess()

    # ---- Stage 3: sequence construction ---------------------------------
    print("\n[stage3] building sliding-window sequences ...")
    windowed = build_all_splits(splits_scaled)
    num_features = windowed["train"]["X"].shape[-1]

    # ---- Stage 4: BiLSTM baseline ----------------------------------------
    print("\n[stage4] training BiLSTM baseline ...")
    bilstm = BiLSTMNavigator(num_features=num_features)
    bilstm, bilstm_history = train_baseline_model(
        bilstm, windowed["train"], windowed["val"], num_epochs=args.num_epochs
    )
    torch.save(bilstm.state_dict(), cfg.BILSTM_MODEL_PATH)

    # ---- Stage 5: Temporal Transformer baseline ---------------------------
    print("\n[stage5] training Temporal Transformer baseline ...")
    transformer = TemporalTransformer(num_features=num_features)
    transformer, transformer_history = train_baseline_model(
        transformer, windowed["train"], windowed["val"], num_epochs=args.num_epochs
    )
    torch.save(transformer.state_dict(), cfg.TRANSFORMER_MODEL_PATH)

    # ---- Stage 6 + 7: Physics-Informed Transformer + Uncertainty -----------
    print("\n[stage6-7] training Physics-Informed Transformer (with uncertainty head) ...")
    physics_model = PhysicsInformedTransformer(num_features=num_features, predict_uncertainty=True)
    physics_model, physics_history = train_physics_informed_model(
        physics_model,
        windowed["train"],
        windowed["val"],
        target_scaler,
        feature_scaler,
        num_epochs=args.num_epochs,
    )
    torch.save(physics_model.state_dict(), cfg.PHYSICS_TRANSFORMER_MODEL_PATH)

    # ---- Stage 8: EKF fusion (applied at evaluation/export time) -----------
    y_pred_physics, variance_physics = predict_physics_informed(
        physics_model, windowed["test"]["X"], target_scaler
    )
    y_pred_ekf = apply_ekf_per_mission(
        y_pred_physics, windowed["test"]["mission_ids"], variance_physics, cfg.DT_S
    )

    # ---- Stage 9: experimental evaluation -----------------------------------
    print("\n[stage9] running experimental evaluation across models & noise levels ...")
    stage9_results = run_stage9_evaluation(
        bilstm,
        transformer,
        physics_model,
        windowed["test"],
        target_scaler,
        mission_index,
    )
    stage9_results["overall"].to_csv("outputs/stage9_model_comparison.csv", index=False)
    stage9_results["by_noise_level"].to_csv("outputs/stage9_by_noise_level.csv", index=False)
    stage9_results["by_route_type"].to_csv("outputs/stage9_by_route_type.csv", index=False)
    print(stage9_results["overall"])

    # ---- Stage 10: ablation study --------------------------------------------
    if not args.skip_ablation:
        print("\n[stage10] running ablation study ...")
        ablation_df = run_ablation_study(
            num_features,
            windowed["train"],
            windowed["val"],
            windowed["test"],
            feature_scaler,
            target_scaler,
            num_epochs=args.num_epochs,
        )
        ablation_df.to_csv("outputs/stage10_ablation.csv", index=False)
        print(ablation_df)

    # ---- Stage 11: efficiency metrics -----------------------------------------
    sample_input = torch.as_tensor(windowed["test"]["X"][:8], dtype=torch.float32)
    efficiency = {
        "BiLSTM": efficiency_metrics(bilstm, sample_input),
        "Temporal Transformer": efficiency_metrics(transformer, sample_input),
        "Physics-Informed Transformer": efficiency_metrics(
            _wrap_position_only(physics_model), sample_input
        ),
    }
    with open("outputs/stage11_efficiency_metrics.json", "w") as f:
        json.dump(efficiency, f, indent=2)

    # ---- Stage 12: QNAV export ------------------------------------------------
    print("\n[stage12] exporting QNAV dashboard JSON ...")
    y_true = windowed["test"]["y"] * target_scaler.scale_ + target_scaler.mean_

    lookup_noise = mission_index.set_index("mission_id")["noise_level"].to_dict()
    lookup_route = mission_index.set_index("mission_id")["route_type"].to_dict()
    noise_levels = [lookup_noise.get(m, "unknown") for m in windowed["test"]["mission_ids"]]
    route_types = [lookup_route.get(m, "unknown") for m in windowed["test"]["mission_ids"]]

    final_metrics = primary_metrics(y_true, y_pred_ekf)

    export_qnav_dashboard(
        y_true,
        y_pred_ekf,
        variance_physics,
        windowed["test"]["mission_ids"],
        windowed["test"]["t"],
        noise_levels,
        route_types,
        final_metrics,
        model_comparison=stage9_results["overall"],
    )

    print("\nPipeline complete.")


class _PositionOnlyWrapper(torch.nn.Module):
    """Efficiency-metric helper: physics model returns a (pos, log_var)
    tuple, but efficiency_metrics() just needs to call model(x)."""

    def __init__(self, physics_model):
        super().__init__()
        self.physics_model = physics_model

    def forward(self, x):
        position, _ = self.physics_model(x)
        return position


def _wrap_position_only(physics_model):
    return _PositionOnlyWrapper(physics_model)


if __name__ == "__main__":
    main()