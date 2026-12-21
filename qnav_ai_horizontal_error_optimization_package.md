# QNAV-AI Horizontal Error Optimization Package

This document contains every updated and new file required to apply all **4 horizontal-error reduction strategies** with **zero data leakage**:

1. **Wrap-safe `dyaw`, `sin/cos` attitude encoding, and horizontal magnetic magnitude $B_h$** (`preprocessing/windowing.py`, `congif.py`).
2. **Heading-relative displacement targets `(ds_along, ds_cross, dPz_m)`** with exact inverse rotation back to ENU `(dPx_m, dPy_m, dPz_m)` (`preprocessing/windowing.py`, `benchmark_xgb_odometry.py`, `ensemble_odometry.py`).
3. **Leakage-free XGBoost + Physics-Informed Transformer ensemble** with saved model bundle (`benchmark_xgb_odometry.py`, `ensemble_odometry.py`).
4. **Adaptive innovation + norm-gated 9-state `ConstantAccelerationEKF`** with tuned `nis_threshold=2.0` and `max_q_scale=50.0` (`fusion/ekf.py`).

---

## 1. `congif.py` (Key Settings to Update)

Update these constants in your existing `congif.py`:

```python
# --- Feature & Target Configuration ---
SEQUENCE_LENGTH = 16

RAW_FEATURE_COLUMNS = [
    "Bx_meas_nT",
    "By_meas_nT",
    "Bz_meas_nT",
    "B_total_meas_nT",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "alt_m",
    "lat_deg",
    "lon_deg",
    "time_s",
]

# Derived continuous attitude + horizontal magnetic features
ENGINEERED_BASE_COLUMNS = [
    "Bh_nT",
    "B_along_nT",
    "B_cross_nT",
    "sin_yaw",
    "cos_yaw",
    "sin_roll",
    "cos_roll",
    "sin_pitch",
    "cos_pitch",
]

TEMPORAL_SOURCE_COLUMNS = [
    "Bx_meas_nT",
    "By_meas_nT",
    "Bz_meas_nT",
    "B_total_meas_nT",
    "Bh_nT",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
]

TEMPORAL_FEATURE_COLUMNS = []
for _col in TEMPORAL_SOURCE_COLUMNS:
    TEMPORAL_FEATURE_COLUMNS.extend([
        f"{_col}_diff1",
        f"{_col}_rmean5",
        f"{_col}_rstd5",
    ])

# Exclude raw discontinuous yaw_deg in favor of sin/cos + wrap-safe dyaw
FEATURE_COLUMNS = (
    [c for c in RAW_FEATURE_COLUMNS if c != "yaw_deg"]
    + ENGINEERED_BASE_COLUMNS
    + TEMPORAL_FEATURE_COLUMNS
)

# Toggle between global ENU odometry and heading-relative odometry
USE_HEADING_RELATIVE_TARGETS = True
if USE_HEADING_RELATIVE_TARGETS:
    TARGET_COLUMNS = ["ds_along_m", "ds_cross_m", "dPz_m"]
else:
    TARGET_COLUMNS = ["dPx_m", "dPy_m", "dPz_m"]

# --- Physics & EKF Tuning ---
LAMBDA_MAGNETIC = 0.05
EKF_PROCESS_NOISE = 0.5
EKF_USE_MODEL_UNCERTAINTY = True
```

---

## 2. `preprocessing/windowing.py`

Adds:
* `add_relative_targets(df)` — computes `(dPx_m, dPy_m, dPz_m)` **and** heading-relative `(ds_along_m, ds_cross_m, dPz_m)` strictly per mission.
* `rotate_heading_to_enu(ds_along, ds_cross, yaw_deg)` — exact inverse rotation back to global `(dPx_m, dPy_m)`.
* `add_temporal_features(df)` — wrap-safe `yaw_deg_diff1` in $[-180^\circ, 180^\circ]$, `sin/cos` of `yaw`/`roll`/`pitch`, horizontal magnetic magnitude $B_h = \sqrt{B_x^2 + B_y^2}$, heading-projected magnetic fields (`B_along_nT`, `B_cross_nT`), and per-mission `diff1` / `rmean5` / `rstd5`.

```python
"""
Windowing, target formulation, and causal temporal feature engineering.
All operations are strictly grouped by `mission_id` to prevent data leakage.
"""

import numpy as np
import pandas as pd

import congif as cfg


def add_relative_targets(df):
    """
    Computes step-wise relative displacement (dPx_m, dPy_m, dPz_m) and
    heading-relative displacements (ds_along_m, ds_cross_m, dPz_m)
    strictly inside each mission_id.
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()
    g = df.groupby("mission_id")

    df["dPx_m"] = g["Px_m"].diff(1).fillna(0.0)
    df["dPy_m"] = g["Py_m"].diff(1).fillna(0.0)
    df["dPz_m"] = g["Pz_m"].diff(1).fillna(0.0)

    # Rotate horizontal displacement into the aircraft's heading frame
    psi = np.deg2rad(df["yaw_deg"].values)
    cos_p = np.cos(psi)
    sin_p = np.sin(psi)

    dpx = df["dPx_m"].values
    dpy = df["dPy_m"].values
    df["ds_along_m"] = dpx * cos_p + dpy * sin_p
    df["ds_cross_m"] = -dpx * sin_p + dpy * cos_p

    return df


def rotate_heading_to_enu(ds_along, ds_cross, yaw_deg):
    """
    Exact inverse rotation from heading-relative (ds_along, ds_cross)
    back to global ENU displacements (dPx_m, dPy_m).
    """
    psi = np.deg2rad(yaw_deg)
    cos_p = np.cos(psi)
    sin_p = np.sin(psi)

    dpx = ds_along * cos_p - ds_cross * sin_p
    dpy = ds_along * sin_p + ds_cross * cos_p
    return dpx, dpy


def wrap_angle_deg(delta_deg):
    """Wraps angular differences into [-180, +180) degrees."""
    return ((delta_deg + 180.0) % 360.0) - 180.0


def add_temporal_features(df):
    """
    Adds:
    1. Continuous attitude encodings: sin/cos of yaw, roll, pitch.
    2. Horizontal magnetic magnitude Bh_nT and heading-projected B_along / B_cross.
    3. Strictly causal per-mission diff1 (wrap-safe for yaw), rmean5, rstd5.
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()

    # 1. Continuous attitude features
    yaw_rad = np.deg2rad(df["yaw_deg"].values)
    roll_rad = np.deg2rad(df["roll_deg"].values)
    pitch_rad = np.deg2rad(df["pitch_deg"].values)

    df["sin_yaw"] = np.sin(yaw_rad)
    df["cos_yaw"] = np.cos(yaw_rad)
    df["sin_roll"] = np.sin(roll_rad)
    df["cos_roll"] = np.cos(roll_rad)
    df["sin_pitch"] = np.sin(pitch_rad)
    df["cos_pitch"] = np.cos(pitch_rad)

    # 2. Horizontal & heading-projected magnetic field components
    bx = df["Bx_meas_nT"].values
    by = df["By_meas_nT"].values
    df["Bh_nT"] = np.sqrt(bx ** 2 + by ** 2)
    df["B_along_nT"] = bx * df["cos_yaw"].values + by * df["sin_yaw"].values
    df["B_cross_nT"] = -bx * df["sin_yaw"].values + by * df["cos_yaw"].values

    # 3. Strictly causal temporal derivatives & rolling statistics per mission
    g = df.groupby("mission_id")
    new_cols = {}

    for col in cfg.TEMPORAL_SOURCE_COLUMNS:
        if col == "yaw_deg":
            raw_dyaw = g[col].diff(1).fillna(0.0)
            new_cols[f"{col}_diff1"] = wrap_angle_deg(raw_dyaw)
        else:
            new_cols[f"{col}_diff1"] = g[col].diff(1).fillna(0.0)

        new_cols[f"{col}_rmean5"] = (
            g[col].transform(lambda s: s.rolling(5, min_periods=1).mean())
        )
        new_cols[f"{col}_rstd5"] = (
            g[col].transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0.0))
        )

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def build_windows(df, sequence_length):
    """
    Builds sliding windows strictly inside each mission_id.
    Returns X [N, L, F], y [N, 3], t [N,], mission_ids [N,].
    """
    X_list, y_list, t_list, m_list = [], [], [], []
    feat_cols = cfg.FEATURE_COLUMNS
    target_cols = cfg.TARGET_COLUMNS

    for mission_id, group in df.groupby("mission_id"):
        group = group.sort_values("time_s")
        if len(group) <= sequence_length:
            continue

        feats = group[feat_cols].values.astype(np.float32)
        targets = group[target_cols].values.astype(np.float32)
        times = group["time_s"].values.astype(np.float32)

        for i in range(sequence_length, len(group)):
            X_list.append(feats[i - sequence_length : i])
            y_list.append(targets[i])
            t_list.append(times[i])
            m_list.append(mission_id)

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(t_list, dtype=np.float32),
        np.array(m_list),
    )
```

---

## 3. `fusion/ekf.py` (Adaptive Innovation + Norm-Gated 9-State CA-EKF)

Lowers `nis_threshold` to `2.0` (so conservative model variances no longer suppress the gate), adds a raw innovation norm trigger (`innov_norm > 25.0`), and raises `max_q_scale` to `50.0` for rapid `zigzag` reversals.

```python
"""
Stage 8 -- EKF (Position/Odometry smoothing + Odometry integration).

Supports:
1. ConstantAccelerationEKF (9-state PVA with Joseph-form update +
   innovation-and-norm-gated adaptive Q-scaling).
2. ConstantVelocityEKF (legacy 6-state PV): kept for comparison.
3. Relative displacement (odometry) integration: integrate_odometry_ekf
   and integrate_odometry_per_mission.
"""

import numpy as np

import congif as cfg


class ConstantAccelerationEKF:
    """
    A 9-state (position, velocity, acceleration per ENU axis) EKF with
    Joseph-form covariance updates and dual-gated adaptive Q-scaling.
    """

    def __init__(
        self,
        dt_s=1.0,
        process_noise=None,
        adaptive=True,
        nis_threshold=2.0,
        innov_norm_threshold=25.0,
        max_q_scale=50.0,
    ):
        self.dt = dt_s
        self.base_q = cfg.EKF_PROCESS_NOISE if process_noise is None else process_noise
        self.adaptive = adaptive
        self.nis_threshold = nis_threshold
        self.innov_norm_threshold = innov_norm_threshold
        self.max_q_scale = max_q_scale
        self.q_scale = 1.0

        # State: [E, N, U, vE, vN, vU, aE, aN, aU]
        self.x = np.zeros(9)
        self.P = np.eye(9) * 100.0

        dt = self.dt
        dt2 = 0.5 * dt * dt
        self.F = np.eye(9)
        for i in range(3):
            self.F[i, i + 3] = dt
            self.F[i, i + 6] = dt2
            self.F[i + 3, i + 6] = dt

        self.Q_base = np.eye(9) * self.base_q
        self.H = np.zeros((3, 9))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self._initialized = False

    def initialize(self, position):
        self.x[:3] = position
        self.x[3:] = 0.0
        self.q_scale = 1.0
        self._initialized = True

    def step(self, measured_position, measurement_variance=None):
        if not self._initialized:
            self.initialize(measured_position)
            return self.x[:3].copy()

        # Predict using scaled process noise
        Q = self.Q_base * self.q_scale
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + Q

        # Measurement noise
        if measurement_variance is not None and cfg.EKF_USE_MODEL_UNCERTAINTY:
            R = np.diag(np.maximum(measurement_variance, 1e-3))
        else:
            R = np.eye(3) * 5.0

        # Innovation & dual-gated adaptive Q-scaling
        y = measured_position - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        S_inv = np.linalg.inv(S)

        if self.adaptive:
            nis = float(y.T @ S_inv @ y)
            innov_norm = float(np.linalg.norm(y))
            if nis > self.nis_threshold or innov_norm > self.innov_norm_threshold:
                ratio = max(
                    nis / self.nis_threshold,
                    (innov_norm / self.innov_norm_threshold) ** 2,
                )
                self.q_scale = float(np.clip(ratio, 1.0, self.max_q_scale))
            else:
                self.q_scale = float(max(1.0, 0.5 * (self.q_scale + 1.0)))

        # Update (Joseph form for numerical stability)
        K = P_pred @ self.H.T @ S_inv
        self.x = x_pred + K @ y
        I_KH = np.eye(9) - K @ self.H
        self.P = I_KH @ P_pred @ I_KH.T + K @ R @ K.T

        return self.x[:3].copy()


class ConstantVelocityEKF:
    """A minimal 6-state (position + velocity, per ENU axis) EKF (legacy)."""

    def __init__(self, dt_s=1.0, process_noise=None):
        self.dt = dt_s
        q = cfg.EKF_PROCESS_NOISE if process_noise is None else process_noise
        self.x = np.zeros(6)
        self.P = np.eye(6) * 100.0
        self.F = np.eye(6)
        for i in range(3):
            self.F[i, i + 3] = self.dt
        self.Q = np.eye(6) * q
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self._initialized = False

    def initialize(self, position):
        self.x[:3] = position
        self.x[3:] = 0.0
        self._initialized = True

    def step(self, measured_position, measurement_variance=None):
        if not self._initialized:
            self.initialize(measured_position)
            return self.x[:3].copy()
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q
        if measurement_variance is not None and cfg.EKF_USE_MODEL_UNCERTAINTY:
            R = np.diag(np.maximum(measurement_variance, 1e-3))
        else:
            R = np.eye(3) * 5.0
        y = measured_position - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        self.P = (np.eye(6) - K @ self.H) @ P_pred
        return self.x[:3].copy()


def integrate_odometry_ekf(
    pred_deltas,
    initial_position,
    pred_variances=None,
    process_noise=None,
):
    q = cfg.EKF_PROCESS_NOISE if process_noise is None else process_noise
    n = len(pred_deltas)
    est_positions = np.zeros((n, 3), dtype=np.float32)
    est_covariances = np.zeros((n, 3), dtype=np.float32)
    state = np.array(initial_position, dtype=np.float32).copy()
    P = np.zeros(3, dtype=np.float32)
    for i in range(n):
        state = state + pred_deltas[i]
        if pred_variances is not None and cfg.EKF_USE_MODEL_UNCERTAINTY:
            Q = np.maximum(pred_variances[i], 1e-3) + q
        else:
            Q = np.full(3, q, dtype=np.float32)
        P = P + Q
        est_positions[i] = state
        est_covariances[i] = P
    return est_positions, est_covariances


def integrate_odometry_per_mission(
    pred_deltas,
    mission_ids,
    initial_positions_by_mission,
    pred_variances=None,
    process_noise=None,
):
    est_positions = np.zeros_like(pred_deltas, dtype=np.float32)
    for mission_id in np.unique(mission_ids):
        mask = mission_ids == mission_id
        var_subset = pred_variances[mask] if pred_variances is not None else None
        p0 = initial_positions_by_mission[mission_id]
        pos_m, _ = integrate_odometry_ekf(
            pred_deltas[mask], p0, var_subset, process_noise=process_noise
        )
        est_positions[mask] = pos_m
    return est_positions


def apply_ekf_to_trajectory(positions, variances=None, dt_s=1.0, adaptive=True):
    ekf = ConstantAccelerationEKF(dt_s=dt_s, adaptive=adaptive)
    smoothed = np.zeros_like(positions)
    for i in range(len(positions)):
        var_i = variances[i] if variances is not None else None
        smoothed[i] = ekf.step(positions[i], var_i)
    return smoothed


def apply_ekf_per_mission(positions, mission_ids, variances=None, dt_s=1.0, adaptive=True):
    smoothed = np.zeros_like(positions)
    for mission_id in np.unique(mission_ids):
        mask = mission_ids == mission_id
        var_subset = variances[mask] if variances is not None else None
        smoothed[mask] = apply_ekf_to_trajectory(
            positions[mask], var_subset, dt_s, adaptive=adaptive
        )
    return smoothed
```

---

## 4. `benchmark_xgb_odometry.py` (Leakage-Free + Heading-Relative + Saves `.pkl`)

Trains on `cfg.TARGET_COLUMNS` (`ds_along_m`, `ds_cross_m`, `dPz_m`), rotates predictions back to global `(dPx_m, dPy_m, dPz_m)` for fair ENU scoring, reports noise/route breakdowns, and saves `models/xgb_odometry_models.pkl`.

```python
"""
Leakage-free XGBoost benchmark for QNAV-AI odometry.
Supports heading-relative targets (ds_along_m, ds_cross_m, dPz_m) with exact
inverse rotation back to global ENU (dPx_m, dPy_m, dPz_m).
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
    rotate_heading_to_enu,
)


def align_to_dl_windows(df, sequence_length):
    """Drops first `sequence_length` rows per mission to match DL windows."""
    df = df.sort_values(["mission_id", "time_s"]).copy()
    mask = df.groupby("mission_id").cumcount() >= sequence_length
    return df[mask].reset_index(drop=True)


def add_causal_lags(df, lags=(1, 2, 4, 8)):
    """Strictly past (causal) lags within each mission_id."""
    df = df.sort_values(["mission_id", "time_s"]).copy()
    g = df.groupby("mission_id")
    lag_base_cols = [
        "Bx_meas_nT",
        "By_meas_nT",
        "Bz_meas_nT",
        "B_total_meas_nT",
        "Bh_nT",
        "roll_deg",
        "pitch_deg",
        "sin_yaw",
        "cos_yaw",
    ]
    new_cols = {}
    for col in lag_base_cols:
        for lag in lags:
            new_cols[f"{col}_lag{lag}"] = g[col].shift(lag).fillna(0.0)
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df, list(new_cols.keys())


def main():
    df = load_raw_missions()
    df = add_relative_targets(df)
    df = add_temporal_features(df)

    USE_LAGS = True
    feat_cols = list(cfg.FEATURE_COLUMNS)
    if USE_LAGS:
        df, lag_cols = add_causal_lags(df, lags=(1, 2, 4, 8))
        feat_cols = feat_cols + lag_cols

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

    y_pred_raw = np.zeros((len(test_df), 3), dtype=np.float32)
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
        model.fit(
            X_train,
            y_train[:, i],
            eval_set=[(X_val, y_val[:, i])],
            verbose=False,
        )
        xgb_models[target_col] = model
        y_pred_raw[:, i] = model.predict(X_test)
        print(f"  [{target_col}] best_iteration={model.best_iteration}")

    # Save trained bundle
    os.makedirs("models", exist_ok=True)
    bundle_path = "models/xgb_odometry_models.pkl"
    joblib.dump(
        {
            "models": xgb_models,
            "feature_columns": feat_cols,
            "target_columns": list(cfg.TARGET_COLUMNS),
            "sequence_length": cfg.SEQUENCE_LENGTH,
            "heading_relative": cfg.USE_HEADING_RELATIVE_TARGETS,
        },
        bundle_path,
    )
    print(f"[XGB] Saved model bundle to {bundle_path}")

    # Convert heading-relative predictions back to global ENU (dPx, dPy, dPz)
    y_true_enu = test_df[["dPx_m", "dPy_m", "dPz_m"]].values.astype(np.float32)
    if cfg.USE_HEADING_RELATIVE_TARGETS:
        dpx_pred, dpy_pred = rotate_heading_to_enu(
            y_pred_raw[:, 0], y_pred_raw[:, 1], test_df["yaw_deg"].values
        )
        y_pred_enu = np.column_stack([dpx_pred, dpy_pred, y_pred_raw[:, 2]])
    else:
        y_pred_enu = y_pred_raw

    print("\n=== XGBoost Overall Test Set Performance (Global ENU dP) ===")
    print(pd.DataFrame([primary_metrics(y_true_enu, y_pred_enu)]).to_string(index=False))

    mission_index_df = pd.read_csv(cfg.MISSION_INDEX_PATH)
    noise_map = mission_index_df.set_index("mission_id")["noise_level"].to_dict()
    route_map = mission_index_df.set_index("mission_id")["route_type"].to_dict()
    noise_labels = np.array([noise_map.get(mid, "unknown") for mid in test_df["mission_id"]])
    route_labels = np.array([route_map.get(mid, "unknown") for mid in test_df["mission_id"]])

    print("\n=== XGBoost By Noise Level ===")
    noise_rows = []
    for level in ["low", "medium", "high", "extreme"]:
        mask = noise_labels == level
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_true_enu[mask], y_pred_enu[mask])
        row["noise_level"] = level
        row["num_samples"] = int(mask.sum())
        noise_rows.append(row)
    print(pd.DataFrame(noise_rows).to_string(index=False))

    print("\n=== XGBoost By Route Type ===")
    route_rows = []
    for route in np.unique(route_labels):
        mask = route_labels == route
        if mask.sum() == 0:
            continue
        row = primary_metrics(y_true_enu[mask], y_pred_enu[mask])
        row["route_type"] = route
        row["num_samples"] = int(mask.sum())
        route_rows.append(row)
    print(pd.DataFrame(route_rows).to_string(index=False))


if __name__ == "__main__":
    main()
```

---

## 5. `ensemble_odometry.py` (New File — XGBoost + Physics-Informed Transformer + Adaptive CA-EKF)

Loads both saved models, aligns them on the exact same mission-level test timestamps, rotates heading-relative predictions back to ENU if enabled, blends them (`0.65 * XGB + 0.35 * PhysicsTransformer`), and compares raw vs. blended vs. adaptive CA-EKF smoothed errors.

```python
"""
Ensemble evaluation: blends saved leakage-free XGBoost odometry predictions
with the Physics-Informed Transformer (+ Uncertainty), then applies the
dual-gated adaptive 9-state ConstantAccelerationEKF.
"""

import joblib
import numpy as np
import pandas as pd
import torch

import congif as cfg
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
    rotate_heading_to_enu,
)
from benchmark_xgb_odometry import add_causal_lags, align_to_dl_windows


def main(w_xgb=0.65):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Rebuild identical test split
    df = load_raw_missions()
    df = add_relative_targets(df)
    df = add_temporal_features(df)
    df, _ = add_causal_lags(df, lags=(1, 2, 4, 8))
    df = validate_missions(df)

    splits_raw = mission_level_split(df)
    test_df_raw = align_to_dl_windows(splits_raw["test"], cfg.SEQUENCE_LENGTH)

    # 2. Load XGBoost bundle & predict
    xgb_bundle = joblib.load("models/xgb_odometry_models.pkl")
    xgb_models = xgb_bundle["models"]
    xgb_feats = xgb_bundle["feature_columns"]
    xgb_targets = xgb_bundle["target_columns"]

    X_xgb = test_df_raw[xgb_feats].values
    y_xgb_raw = np.column_stack([xgb_models[c].predict(X_xgb) for c in xgb_targets])

    # 3. Load DL scalers + Physics-Informed Transformer & predict
    feature_scaler = joblib.load(cfg.DL_SCALER_PATH)
    target_scaler = joblib.load(cfg.DL_TARGET_SCALER_PATH)

    test_df_scaled = apply_scalers(splits_raw["test"], feature_scaler, target_scaler)
    X_dl, _, _, mission_ids = build_windows(test_df_scaled, cfg.SEQUENCE_LENGTH)

    physics_model = PhysicsInformedTransformer(
        num_features=X_dl.shape[2], predict_uncertainty=True
    ).to(device)
    physics_model.load_state_dict(
        torch.load(cfg.PHYSICS_TRANSFORMER_MODEL_PATH, map_location=device)
    )
    physics_model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(X_dl, dtype=torch.float32, device=device)
        out = physics_model(X_tensor)
        if isinstance(out, tuple):
            pred_scaled, log_var = out
            pred_var = np.exp(np.clip(log_var.cpu().numpy(), -6.0, 3.0))
        else:
            pred_scaled, pred_var = out, None
        y_dl_raw = target_scaler.inverse_transform(pred_scaled.cpu().numpy())

    # 4. Inverse-rotate heading-relative predictions back to ENU if enabled
    y_true_enu = test_df_raw[["dPx_m", "dPy_m", "dPz_m"]].values.astype(np.float32)
    yaw_deg = test_df_raw["yaw_deg"].values

    if cfg.USE_HEADING_RELATIVE_TARGETS:
        x_p, y_p = rotate_heading_to_enu(y_xgb_raw[:, 0], y_xgb_raw[:, 1], yaw_deg)
        y_xgb_enu = np.column_stack([x_p, y_p, y_xgb_raw[:, 2]])

        x_d, y_d = rotate_heading_to_enu(y_dl_raw[:, 0], y_dl_raw[:, 1], yaw_deg)
        y_dl_enu = np.column_stack([x_d, y_d, y_dl_raw[:, 2]])
    else:
        y_xgb_enu = y_xgb_raw
        y_dl_enu = y_dl_raw

    # 5. Blend & smooth with adaptive CA-EKF
    y_blend = w_xgb * y_xgb_enu + (1.0 - w_xgb) * y_dl_enu
    y_blend_ekf = apply_ekf_per_mission(
        y_blend, mission_ids, variances=pred_var, dt_s=cfg.DT_S, adaptive=True
    )

    rows = []
    for name, pred in [
        ("XGBoost", y_xgb_enu),
        ("Physics-Informed Transformer", y_dl_enu),
        (f"Ensemble ({w_xgb:.2f} XGB + {1-w_xgb:.2f} PT)", y_blend),
        ("Ensemble + Adaptive CA-EKF", y_blend_ekf),
    ]:
        r = primary_metrics(y_true_enu, pred)
        r["model"] = name
        rows.append(r)

    print("\n=== Ensemble Comparison (Global ENU dP) ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(w_xgb=0.65)
```

---

## Run Order

```powershell
python -m preprocessing.preprocess_dl
python main_dl.py
python .\benchmark_xgb_odometry.py
python .\ensemble_odometry.py
```