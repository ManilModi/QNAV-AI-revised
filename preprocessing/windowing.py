import numpy as np
import pandas as pd

import congif as cfg


def wrap_angle_deg(angle_deg):
    """Wraps angle differences into [-180, 180) degrees."""
    return ((angle_deg + 180.0) % 360.0) - 180.0


def enu_to_heading_frame(dPx, dPy, yaw_deg):
    """
    Rotates global ENU horizontal displacement (dPx, dPy) into the aircraft's
    heading-relative body frame (ds_along, ds_cross).
    """
    psi = np.deg2rad(yaw_deg)
    c, s = np.cos(psi), np.sin(psi)
    ds_along = dPx * c + dPy * s
    ds_cross = -dPx * s + dPy * c
    return ds_along, ds_cross


def heading_to_enu_frame(ds_along, ds_cross, yaw_deg):
    """
    Inverse rotation: converts heading-relative (ds_along, ds_cross) back to
    global ENU horizontal displacement (dPx, dPy).
    """
    psi = np.deg2rad(yaw_deg)
    c, s = np.cos(psi), np.sin(psi)
    dPx = ds_along * c - ds_cross * s
    dPy = ds_along * s + ds_cross * c
    return dPx, dPy


def add_relative_targets(df):
    """
    Computes step-wise odometry targets strictly within each mission_id.
    Always produces (dPx_m, dPy_m, dPz_m) and also heading-relative
    (ds_along_m, ds_cross_m) for body-frame training.
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()
    g = df.groupby("mission_id")

    df["dPx_m"] = g["Px_m"].diff(1).fillna(0.0)
    df["dPy_m"] = g["Py_m"].diff(1).fillna(0.0)
    df["dPz_m"] = g["Pz_m"].diff(1).fillna(0.0)

    # Use previous-step yaw (causal) so rotation never leaks future heading
    prev_yaw = g["yaw_deg"].shift(1).fillna(df["yaw_deg"])
    ds_along, ds_cross = enu_to_heading_frame(
        df["dPx_m"].values, df["dPy_m"].values, prev_yaw.values
    )
    df["ds_along_m"] = ds_along
    df["ds_cross_m"] = ds_cross
    df["prev_yaw_deg"] = prev_yaw.values

    return df


def add_temporal_features(df):
    """
    Adds:
    1. Continuous sin/cos attitude features (eliminates +/-180 deg jumps).
    2. Horizontal magnetic magnitude Bh and heading-projected (B_along, B_cross).
    3. Strictly causal per-mission diff1 (wrap-safe for yaw/roll/pitch),
       rmean5, and rstd5.
    """
    df = df.sort_values(["mission_id", "time_s"]).copy()

    # 1. Sin / Cos attitude encoding
    yaw_rad = np.deg2rad(df["yaw_deg"].values)
    roll_rad = np.deg2rad(df["roll_deg"].values)
    pitch_rad = np.deg2rad(df["pitch_deg"].values)

    new_static = {
        "yaw_sin": np.sin(yaw_rad),
        "yaw_cos": np.cos(yaw_rad),
        "roll_sin": np.sin(roll_rad),
        "roll_cos": np.cos(roll_rad),
        "pitch_sin": np.sin(pitch_rad),
        "pitch_cos": np.cos(pitch_rad),
        "B_horiz_nT": np.sqrt(df["Bx_meas_nT"].values ** 2 + df["By_meas_nT"].values ** 2),
        "B_along_nT": (
            df["Bx_meas_nT"].values * np.cos(yaw_rad)
            + df["By_meas_nT"].values * np.sin(yaw_rad)
        ),
        "B_cross_nT": (
            -df["Bx_meas_nT"].values * np.sin(yaw_rad)
            + df["By_meas_nT"].values * np.cos(yaw_rad)
        ),
    }
    df = pd.concat([df, pd.DataFrame(new_static, index=df.index)], axis=1)

    # 2. Per-mission causal temporal features
    g = df.groupby("mission_id")
    angle_cols = {"yaw_deg", "roll_deg", "pitch_deg"}
    temp_cols = {}

    for col in cfg.TEMPORAL_BASE_COLUMNS:
        raw_diff = g[col].diff(1).fillna(0.0)
        if col in angle_cols:
            temp_cols[f"{col}_diff1"] = wrap_angle_deg(raw_diff.values)
        else:
            temp_cols[f"{col}_diff1"] = raw_diff.values

        temp_cols[f"{col}_rmean5"] = (
            g[col].transform(lambda s: s.rolling(5, min_periods=1).mean()).values
        )
        temp_cols[f"{col}_rstd5"] = (
            g[col].transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0.0)).values
        )

    df = pd.concat([df, pd.DataFrame(temp_cols, index=df.index)], axis=1)
    return df


def build_windows(df, sequence_length):
    """
    Constructs sliding windows [N, seq_len, num_features] strictly within
    each mission_id. Never crosses mission boundaries.
    """
    X_list, y_list, t_list, mid_list = [], [], [], []
    feat_cols = list(cfg.FEATURE_COLUMNS)
    tgt_cols = list(cfg.TARGET_COLUMNS)

    for mission_id, group in df.groupby("mission_id", sort=True):
        group = group.sort_values("time_s")
        X_vals = group[feat_cols].values.astype(np.float32)
        y_vals = group[tgt_cols].values.astype(np.float32)
        t_vals = group["time_s"].values.astype(np.float32)

        if len(group) <= sequence_length:
            continue

        for i in range(sequence_length, len(group)):
            X_list.append(X_vals[i - sequence_length : i])
            y_list.append(y_vals[i])
            t_list.append(t_vals[i])
            mid_list.append(mission_id)

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(t_list, dtype=np.float32),
        np.array(mid_list),
    )

def build_all_splits(splits, sequence_length=None):
    """
    Runs build_windows() independently on each split ('train', 'val', 'test')
    so no sliding window ever straddles a split boundary.
    """
    seq_len = cfg.SEQUENCE_LENGTH if sequence_length is None else sequence_length
    result = {}
    for name, split_df in splits.items():
        X, y, t, mid = build_windows(split_df, seq_len)
        result[name] = {
            "X": X,
            "y": y,
            "time_s": t,
            "mission_id": mid,
            "mission_ids": mid,
        }
    return result