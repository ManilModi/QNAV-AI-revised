"""
Stage 3 -- Sequence construction.

Builds temporal windows [t-sequence_length ... t-1] -> target at t, per mission,
so that no window ever crosses a mission boundary (each mission is its own
independent trajectory).

Input per sample:  [sequence_length x num_features]
Target per sample: [dPx_m, dPy_m, dPz_m] (relative step-wise ENU displacement)
                   or whatever is configured in cfg.TARGET_COLUMNS.
"""

import numpy as np
import pandas as pd

import congif as cfg


def add_relative_targets(
    df,
    pos_cols=("Px_m", "Py_m", "Pz_m"),
    delta_cols=("dPx_m", "dPy_m", "dPz_m"),
):
    """
    Computes per-step displacement (odometry) strictly within each mission:
        dP(t) = P(t) - P(t - 1)
    The first row of each mission gets displacement 0.0.

    Call this in preprocess_dl.py right after validate_missions(df) and
    before mission_level_split(df) so target_scaler fits on dPx_m/dPy_m/dPz_m.
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()
    for p_col, d_col in zip(pos_cols, delta_cols):
        df[d_col] = df.groupby("mission_id")[p_col].diff().fillna(0.0)
    return df


def add_temporal_features(df):
    """
    Adds temporal derivative (diff1) and 5-step rolling denoising features
    (rmean5, rstd5) strictly within each mission_id (no cross-mission leakage).

    Call this in preprocess_dl.py right after add_relative_targets(df) and
    before mission_level_split(df).
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()
    g = df.groupby("mission_id")

    base_cols = [
        "Bx_meas_nT",
        "By_meas_nT",
        "Bz_meas_nT",
        "B_total_meas_nT",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
    ]
    new_cols = {}
    for col in base_cols:
        # 1-step derivative (rate of change / angular rate proxy)
        new_cols[f"{col}_diff1"] = g[col].diff(1).fillna(0.0)
        # 5-step rolling mean & std to denoise magnetic/attitude readings
        new_cols[f"{col}_rmean5"] = g[col].transform(
            lambda s: s.rolling(5, min_periods=1).mean()
        )
        new_cols[f"{col}_rstd5"] = g[col].transform(
            lambda s: s.rolling(5, min_periods=1).std().fillna(0.0)
        )

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def build_windows_for_mission(mission_df, sequence_length):
    mission_df = mission_df.sort_values("time_s").reset_index(drop=True)

    features = mission_df[cfg.FEATURE_COLUMNS].values.astype(np.float32)
    targets = mission_df[cfg.TARGET_COLUMNS].values.astype(np.float32)
    times = mission_df["time_s"].values.astype(np.float32)

    n = len(mission_df)
    if n <= sequence_length:
        return (
            np.empty((0, sequence_length, features.shape[1]), dtype=np.float32),
            np.empty((0, targets.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    num_windows = n - sequence_length
    x = np.stack(
        [features[i : i + sequence_length] for i in range(num_windows)], axis=0
    )
    y = targets[sequence_length:n]
    t = times[sequence_length:n]

    return x, y, t


def build_windows(df, sequence_length=None):
    """
    df must contain a 'mission_id' column. Returns (X, y, t, mission_ids)
    where X has shape [N, sequence_length, num_features].
    """
    sequence_length = sequence_length or cfg.SEQUENCE_LENGTH

    x_list, y_list, t_list, mission_id_list = [], [], [], []

    for mission_id, mission_df in df.groupby("mission_id"):
        x, y, t = build_windows_for_mission(mission_df, sequence_length)
        if len(x) == 0:
            continue
        x_list.append(x)
        y_list.append(y)
        t_list.append(t)
        mission_id_list.append(np.full(len(x), mission_id))

    if not x_list:
        raise ValueError("No windows could be built -- missions too short.")

    X = np.concatenate(x_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    t = np.concatenate(t_list, axis=0)
    mission_ids = np.concatenate(mission_id_list, axis=0)

    return X, y, t, mission_ids


def build_all_splits(splits_scaled, sequence_length=None):
    windowed = {}
    for name, split_df in splits_scaled.items():
        X, y, t, mission_ids = build_windows(split_df, sequence_length)
        windowed[name] = {"X": X, "y": y, "t": t, "mission_ids": mission_ids}
        print(f"[build_all_splits] {name}: X={X.shape} y={y.shape}")
    return windowed