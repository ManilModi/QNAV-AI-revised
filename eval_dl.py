import joblib
import pandas as pd
import torch

import congif as cfg
from evaluation.evaluate_dl import run_stage9_evaluation
from models.bilstm import BiLSTMNavigator
from models.physics_transformer import PhysicsInformedTransformer
from models.transformer import TemporalTransformer
from preprocessing.preprocess_dl import (
    apply_scalers,
    load_raw_missions,
    mission_level_split,
    validate_missions,
)
from preprocessing.windowing import build_windows

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load saved .pkl scalers
feature_scaler = joblib.load(cfg.DL_SCALER_PATH)
target_scaler = joblib.load(cfg.DL_TARGET_SCALER_PATH)

# 2. Rebuild the exact same mission-level test split and windows
df = load_raw_missions()
df = validate_missions(df)
splits_raw = mission_level_split(df)
test_df_scaled = apply_scalers(splits_raw["test"], feature_scaler, target_scaler)

X_test, y_test, t_test, mission_ids = build_windows(test_df_scaled, cfg.SEQUENCE_LENGTH)
test_data = {"X": X_test, "y": y_test, "t": t_test, "mission_ids": mission_ids}

num_features = X_test.shape[2]

# 3. Rebuild model architectures and load saved .pt weights
bilstm_model = BiLSTMNavigator(num_features=num_features)
bilstm_model.load_state_dict(torch.load(cfg.BILSTM_MODEL_PATH, map_location=device))

transformer_model = TemporalTransformer(num_features=num_features)
transformer_model.load_state_dict(torch.load(cfg.TRANSFORMER_MODEL_PATH, map_location=device))

physics_model = PhysicsInformedTransformer(num_features=num_features, predict_uncertainty=True)
physics_model.load_state_dict(torch.load(cfg.PHYSICS_TRANSFORMER_MODEL_PATH, map_location=device))

# 4. Run Stage 9 evaluation on the test set
mission_index_df = pd.read_csv(cfg.MISSION_INDEX_PATH)
results = run_stage9_evaluation(
    bilstm_model=bilstm_model,
    transformer_model=transformer_model,
    physics_model=physics_model,
    test_data=test_data,
    target_scaler=target_scaler,
    mission_index_df=mission_index_df,
    dt_s=cfg.DT_S,
)

print("\n=== Overall Test Set Performance ===")
print(results["overall"].to_string(index=False))

print("\n=== By Noise Level (Physics-Informed + Uncertainty + EKF) ===")
print(results["by_noise_level"].to_string(index=False))

print("\n=== By Route Type (Physics-Informed + Uncertainty + EKF) ===")
print(results["by_route_type"].to_string(index=False))