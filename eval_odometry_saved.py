import joblib
import pandas as pd
import torch

import congif as cfg
from evaluation.evaluate_dl import run_stage9_evaluation
from evaluation.plotly_dashboard import plot_error_breakdown, plot_3d_trajectory
from models.bilstm import BiLSTMNavigator
from models.physics_transformer import PhysicsInformedTransformer
from models.transformer import TemporalTransformer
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
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load your last trained .pkl scalers
feature_scaler = joblib.load(cfg.DL_SCALER_PATH)
target_scaler = joblib.load(cfg.DL_TARGET_SCALER_PATH)

# 2. Rebuild the exact same mission-level test split with odometry & temporal features
df = load_raw_missions()
odometry_cols = {"dPx_m", "dPy_m", "dPz_m", "ds_along_m", "ds_cross_m"}
if any(c in odometry_cols for c in cfg.TARGET_COLUMNS):
    df = add_relative_targets(df)
df = add_temporal_features(df)
df = validate_missions(df)

splits_raw = mission_level_split(df)
test_df_scaled = apply_scalers(splits_raw["test"], feature_scaler, target_scaler)

X_test, y_test, t_test, mission_ids = build_windows(test_df_scaled, cfg.SEQUENCE_LENGTH)
test_data = {"X": X_test, "y": y_test, "t": t_test, "mission_ids": mission_ids}
num_features = X_test.shape[2]

# 3. Load saved .pt model weights
bilstm_model = BiLSTMNavigator(num_features=num_features)
bilstm_model.load_state_dict(torch.load(cfg.BILSTM_MODEL_PATH, map_location=device))

transformer_model = TemporalTransformer(num_features=num_features)
transformer_model.load_state_dict(torch.load(cfg.TRANSFORMER_MODEL_PATH, map_location=device))

physics_model = PhysicsInformedTransformer(num_features=num_features, predict_uncertainty=True)
physics_model.load_state_dict(torch.load(cfg.PHYSICS_TRANSFORMER_MODEL_PATH, map_location=device))

# 4. Run Stage 9 evaluation (per-step odometry error by default)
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

print("\n=== By Noise Level ===")
print(results["by_noise_level"].to_string(index=False))

print("\n=== By Route Type ===")
print(results["by_route_type"].to_string(index=False))

# 5. Export interactive Plotly breakdown chart
plot_error_breakdown(results["by_noise_level"], results["by_route_type"])
print("\nSaved outputs/plots/error_breakdown.html")