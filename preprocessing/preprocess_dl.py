"""
Stage 2 -- Data preprocessing.

Raw missions -> relative displacement targets (global ENU + heading-relative)
-> temporal features (sin/cos attitude, Bh, wrap-safe diff1, rmean5, rstd5)
-> validation -> missing/invalid check -> mission-level train/val/test split
-> normalization -> (sequence generation happens in preprocessing/windowing.py, stage 3).

Split first, create windows second -- so that no sliding window ever
straddles a train/val/test boundary, and no mission appears in more than
one split (no leakage).
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import congif as cfg
from preprocessing.windowing import add_relative_targets, add_temporal_features


def load_raw_missions(path=None):
    path = path or cfg.MULTI_MISSION_DATA_PATH
    df = pd.read_csv(path)
    return df


def validate_missions(df):
    """Drop missions/rows with missing or invalid values."""
    required = cfg.FEATURE_COLUMNS + cfg.TARGET_COLUMNS + ["mission_id", "time_s"]

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    before = len(df)
    df = df.dropna(subset=required)
    df = df[np.isfinite(df[cfg.FEATURE_COLUMNS + cfg.TARGET_COLUMNS]).all(axis=1)]
    after = len(df)

    if after < before:
        print(f"[validate_missions] dropped {before - after} invalid rows")

    # Drop missions that became too short for a single sequence window.
    counts = df.groupby("mission_id").size()
    valid_missions = counts[counts >= cfg.SEQUENCE_LENGTH + 1].index
    df = df[df["mission_id"].isin(valid_missions)].reset_index(drop=True)

    return df


def mission_level_split(df, seed=None):
    """
    Split at the *mission* level (not the row level) so that a given
    mission's samples never appear in more than one of train/val/test.
    """
    seed = cfg.RANDOM_SEED if seed is None else seed
    rng = np.random.default_rng(seed)

    mission_ids = df["mission_id"].unique()
    rng.shuffle(mission_ids)

    n = len(mission_ids)
    n_train = int(round(n * cfg.TRAIN_FRACTION))
    n_val = int(round(n * cfg.VAL_FRACTION))

    train_ids = set(mission_ids[:n_train])
    val_ids = set(mission_ids[n_train : n_train + n_val])
    test_ids = set(mission_ids[n_train + n_val :])

    splits = {
        "train": df[df["mission_id"].isin(train_ids)].reset_index(drop=True),
        "val": df[df["mission_id"].isin(val_ids)].reset_index(drop=True),
        "test": df[df["mission_id"].isin(test_ids)].reset_index(drop=True),
    }

    print(
        f"[mission_level_split] missions -> "
        f"train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}"
    )

    return splits


def fit_scalers(train_df):
    feature_scaler = StandardScaler()
    feature_scaler.fit(train_df[cfg.FEATURE_COLUMNS].values)

    target_scaler = StandardScaler()
    target_scaler.fit(train_df[cfg.TARGET_COLUMNS].values)

    os.makedirs("models", exist_ok=True)
    joblib.dump(feature_scaler, cfg.DL_SCALER_PATH)
    joblib.dump(target_scaler, cfg.DL_TARGET_SCALER_PATH)

    return feature_scaler, target_scaler


def apply_scalers(df, feature_scaler, target_scaler):
    df = df.copy()
    df[cfg.FEATURE_COLUMNS] = feature_scaler.transform(df[cfg.FEATURE_COLUMNS].values)
    df[cfg.TARGET_COLUMNS] = target_scaler.transform(df[cfg.TARGET_COLUMNS].values)
    return df


def preprocess():
    """
    Full stage-2 pipeline: returns (splits_scaled, splits_raw, feature_scaler,
    target_scaler) where splits are dicts with keys 'train' / 'val' / 'test'.
    splits_raw keeps unscaled targets around for metric computation in
    physical units (metres).
    """
    df = load_raw_missions()

    # Compute relative step-wise displacement targets (both dPx/dPy/dPz and
    # heading-relative ds_along/ds_cross/dPz) strictly within each mission.
    odometry_cols = {"dPx_m", "dPy_m", "dPz_m", "ds_along_m", "ds_cross_m"}
    if any(c in odometry_cols for c in cfg.TARGET_COLUMNS):
        df = add_relative_targets(df)

    # Add sin/cos attitude, horizontal magnetic magnitude Bh, wrap-safe diff1,
    # and 5-step rolling denoising features strictly within each mission_id.
    df = add_temporal_features(df)

    df = validate_missions(df)

    splits_raw = mission_level_split(df)

    feature_scaler, target_scaler = fit_scalers(splits_raw["train"])

    splits_scaled = {
        name: apply_scalers(split_df, feature_scaler, target_scaler)
        for name, split_df in splits_raw.items()
    }

    return splits_scaled, splits_raw, feature_scaler, target_scaler


if __name__ == "__main__":
    splits_scaled, splits_raw, feature_scaler, target_scaler = preprocess()
    for name, split_df in splits_scaled.items():
        print(name, split_df.shape)