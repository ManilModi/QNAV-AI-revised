# ---------------------------------------------------------------------------
# Legacy XGBoost baseline configuration (kept for backward compatibility)
# ---------------------------------------------------------------------------
DATA_PATH = "data/final_nv_navigation_dataset.csv"

MODEL_PATH = "models/xgboost_model.pkl"

SCALER_PATH = "models/scaler.pkl"

OUTPUT_PATH = "outputs/"


# ---------------------------------------------------------------------------
# Deep-learning pipeline configuration
# (Final Deep-Learning Pipeline: NV sim -> BiLSTM / Transformer ->
#  Physics-Informed Transformer -> Uncertainty -> EKF -> QNAV)
# ---------------------------------------------------------------------------

# ---- Stage 1: multi-mission NV sensor simulation --------------------------
MULTI_MISSION_DATA_PATH = "data/multi_mission_dataset.csv"
MISSION_INDEX_PATH = "data/mission_index.csv"
NUM_MISSIONS = 80
DT_S = 1.0
RANDOM_SEED = 42

# ---- Stage 2: preprocessing ------------------------------------------------
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
DL_SCALER_PATH = "models/dl_feature_scaler.pkl"
DL_TARGET_SCALER_PATH = "models/dl_target_scaler.pkl"

BASE_FEATURE_COLUMNS = [
    "Bx_meas_nT",
    "By_meas_nT",
    "Bz_meas_nT",
    "B_total_meas_nT",
    "B_proj_D1_nT",
    "B_proj_D2_nT",
    "B_proj_D3_nT",
    "B_proj_D4_nT",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
]

DERIVED_FEATURE_COLUMNS = [
    f"{c}_{suffix}"
    for c in [
        "Bx_meas_nT",
        "By_meas_nT",
        "Bz_meas_nT",
        "B_total_meas_nT",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
    ]
    for suffix in ["diff1", "rmean5", "rstd5"]
]

FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + DERIVED_FEATURE_COLUMNS

# Switch from absolute ENU position to relative step-wise displacement (odometry)
TARGET_COLUMNS = ["dPx_m", "dPy_m", "dPz_m"]

# ---- Stage 3: sequence construction ---------------------------------------
SEQUENCE_LENGTH = 16     # Tighter window avoids smearing curved turns

# ---- Stage 4 / 5 / 6: model hyper-parameters -------------------------------
HIDDEN_SIZE = 64
NUM_LSTM_LAYERS = 1
DROPOUT = 0.2

TRANSFORMER_D_MODEL = 64
TRANSFORMER_NHEAD = 4
TRANSFORMER_LAYERS = 2
TRANSFORMER_FF = 128

BATCH_SIZE = 256
NUM_EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EARLY_STOP_PATIENCE = 12

# ---- Stage 6: physics-informed loss weights --------------------------------
LAMBDA_POSITION = 1.0
LAMBDA_MAGNETIC = 0.05   # Start small so odometry loss still dominates
LAMBDA_MOTION = 0.0      # Disable until mission boundaries are masked in losses.py
LAMBDA_SMOOTHNESS = 0.0  # Disable until mission boundaries are masked in losses.py

# ---- Stage 7: uncertainty ---------------------------------------------------
MIN_LOG_VAR = -5.0
MAX_LOG_VAR = 3.0        # Prevents log_var from drowning out position gradients

# ---- Stage 8: EKF ------------------------------------------------------------
EKF_PROCESS_NOISE = 0.2  # Slightly tighter smoothing for the CA-EKF
EKF_USE_MODEL_UNCERTAINTY = True

# ---- Model checkpoint paths -------------------------------------------------
BILSTM_MODEL_PATH = "models/bilstm_model.pt"
TRANSFORMER_MODEL_PATH = "models/temporal_transformer_model.pt"
PHYSICS_TRANSFORMER_MODEL_PATH = "models/physics_transformer_model.pt"

# ---- Stage 12: QNAV export --------------------------------------------------
QNAV_EXPORT_PATH = "outputs/qnav_dashboard.json"