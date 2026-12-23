"""
End-to-end geodetic evaluation for QNAV-AI.

Integrates per-step ENU odometry predictions (dPx_m, dPy_m, dPz_m) strictly
within each mission_id, converts local ENU trajectories to WGS-84
(lat_deg, lon_deg, alt_m), and computes full-flight navigation metrics
including Final Displacement Error (FDE) in metres and % of total distance
traveled (directly comparable to real-world MagNav benchmarks).
"""

import numpy as np
import pandas as pd

# WGS-84 ellipsoid constants
WGS84_A = 6378137.0                    # Semi-major axis (m)
WGS84_F = 1.0 / 298.257223563          # Flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)    # Semi-minor axis (m)
WGS84_E2 = 2.0 * WGS84_F - WGS84_F ** 2
WGS84_EP2 = (WGS84_A ** 2 - WGS84_B ** 2) / (WGS84_B ** 2)

# Default reference origin (only used if mission start lat/lon/alt aren't provided)
DEFAULT_REF_LAT_DEG = 23.0225
DEFAULT_REF_LON_DEG = 72.5714
DEFAULT_REF_ALT_M = 50.0


def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    """Converts WGS-84 geodetic (deg, deg, m) to ECEF (m)."""
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)

    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """Converts ECEF (m) to WGS-84 geodetic (lat_deg, lon_deg, alt_m)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    p = np.hypot(x, y)
    lon = np.arctan2(y, x)

    # Bowring's method (fast, sub-millimetre accurate)
    theta = np.arctan2(z * WGS84_A, p * WGS84_B)
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    lat = np.arctan2(
        z + WGS84_EP2 * WGS84_B * sin_t ** 3,
        p - WGS84_E2 * WGS84_A * cos_t ** 3,
    )

    sin_lat = np.sin(lat)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    alt = p / np.maximum(np.cos(lat), 1e-12) - N

    return np.rad2deg(lat), np.rad2deg(lon), alt


def enu_to_geodetic(east_m, north_m, up_m, lat0_deg, lon0_deg, alt0_m):
    """
    Converts local ENU coordinates (m) relative to origin (lat0, lon0, alt0)
    into WGS-84 geodetic coordinates (lat_deg, lon_deg, alt_m).
    """
    e = np.asarray(east_m, dtype=np.float64)
    n = np.asarray(north_m, dtype=np.float64)
    u = np.asarray(up_m, dtype=np.float64)

    x0, y0, z0 = geodetic_to_ecef(lat0_deg, lon0_deg, alt0_m)

    lat0 = np.deg2rad(lat0_deg)
    lon0 = np.deg2rad(lon0_deg)
    sl, cl = np.sin(lat0), np.cos(lat0)
    so, co = np.sin(lon0), np.cos(lon0)

    # ENU -> ECEF delta rotation
    dx = -so * e - sl * co * n + cl * co * u
    dy = co * e - sl * so * n + cl * so * u
    dz = cl * n + sl * u

    return ecef_to_geodetic(x0 + dx, y0 + dy, z0 + dz)


def integrate_enu_steps(d_enu, p0=None):
    """
    Integrates step-wise ENU displacements [T, 3] into global ENU positions [T, 3].
    """
    d_enu = np.asarray(d_enu, dtype=np.float64)
    start = np.zeros(3, dtype=np.float64) if p0 is None else np.asarray(p0, dtype=np.float64)
    return start[None, :] + np.cumsum(d_enu, axis=0)


def evaluate_geodetic_missions(
    d_true_enu,
    d_pred_enu,
    mission_ids,
    lat0_deg=DEFAULT_REF_LAT_DEG,
    lon0_deg=DEFAULT_REF_LON_DEG,
    alt0_m=DEFAULT_REF_ALT_M,
    p0_enu=None,
):
    """
    Integrates step predictions per mission, converts to WGS-84 (lat, lon, alt),
    and returns:
        - per_mission_df: one row per mission with FDE, % distance, ATE, CEP50/95
        - summary_dict:   macro/overall summary across all evaluated missions
        - traj_df:        full step-by-step ENU + (lat, lon, alt) trajectories
    """
    d_true_enu = np.asarray(d_true_enu, dtype=np.float64)
    d_pred_enu = np.asarray(d_pred_enu, dtype=np.float64)
    mission_ids = np.asarray(mission_ids)

    per_mission_rows = []
    traj_frames = []

    for mid in np.unique(mission_ids):
        mask = mission_ids == mid
        dt = d_true_enu[mask]
        dp = d_pred_enu[mask]

        p_true = integrate_enu_steps(dt, p0=p0_enu)
        p_pred = integrate_enu_steps(dp, p0=p0_enu)

        err_vec = p_pred - p_true
        err_3d = np.linalg.norm(err_vec, axis=1)
        err_horiz = np.hypot(err_vec[:, 0], err_vec[:, 1])
        err_vert = np.abs(err_vec[:, 2])

        # Total 3D and horizontal path lengths
        step_dist_3d = np.linalg.norm(dt, axis=1)
        total_dist_m = float(np.sum(step_dist_3d))
        safe_dist = max(total_dist_m, 1e-6)

        fde_3d_m = float(err_3d[-1])
        fde_horiz_m = float(err_horiz[-1])
        fde_pct = 100.0 * fde_3d_m / safe_dist
        fde_horiz_pct = 100.0 * fde_horiz_m / safe_dist

        # Convert integrated ENU -> WGS-84 (lat, lon, alt)
        lat_true, lon_true, alt_true = enu_to_geodetic(
            p_true[:, 0], p_true[:, 1], p_true[:, 2], lat0_deg, lon0_deg, alt0_m
        )
        lat_pred, lon_pred, alt_pred = enu_to_geodetic(
            p_pred[:, 0], p_pred[:, 1], p_pred[:, 2], lat0_deg, lon0_deg, alt0_m
        )

        per_mission_rows.append(
            {
                "mission_id": mid,
                "num_steps": int(len(dt)),
                "distance_km": total_dist_m / 1000.0,
                "FDE_3D_m": fde_3d_m,
                "FDE_horiz_m": fde_horiz_m,
                "FDE_pct_dist": fde_pct,
                "FDE_horiz_pct_dist": fde_horiz_pct,
                "ATE_MAE_m": float(np.mean(err_3d)),
                "ATE_RMSE_m": float(np.sqrt(np.mean(err_3d ** 2))),
                "CEP50_m": float(np.percentile(err_horiz, 50)),
                "CEP95_m": float(np.percentile(err_horiz, 95)),
                "max_drift_m": float(np.max(err_3d)),
                "vertical_MAE_m": float(np.mean(err_vert)),
            }
        )

        traj_frames.append(
            pd.DataFrame(
                {
                    "mission_id": mid,
                    "step": np.arange(len(dt)),
                    "Px_true_m": p_true[:, 0],
                    "Py_true_m": p_true[:, 1],
                    "Pz_true_m": p_true[:, 2],
                    "Px_pred_m": p_pred[:, 0],
                    "Py_pred_m": p_pred[:, 1],
                    "Pz_pred_m": p_pred[:, 2],
                    "lat_true_deg": lat_true,
                    "lon_true_deg": lon_true,
                    "alt_true_m": alt_true,
                    "lat_pred_deg": lat_pred,
                    "lon_pred_deg": lon_pred,
                    "alt_pred_m": alt_pred,
                    "err_3d_m": err_3d,
                    "err_horiz_m": err_horiz,
                }
            )
        )

    per_mission_df = pd.DataFrame(per_mission_rows)
    traj_df = pd.concat(traj_frames, ignore_index=True)

    summary_dict = {
        "num_missions": int(len(per_mission_df)),
        "mean_distance_km": float(per_mission_df["distance_km"].mean()),
        "mean_FDE_3D_m": float(per_mission_df["FDE_3D_m"].mean()),
        "median_FDE_3D_m": float(per_mission_df["FDE_3D_m"].median()),
        "mean_FDE_pct_dist": float(per_mission_df["FDE_pct_dist"].mean()),
        "median_FDE_pct_dist": float(per_mission_df["FDE_pct_dist"].median()),
        "mean_ATE_MAE_m": float(per_mission_df["ATE_MAE_m"].mean()),
        "mean_CEP50_m": float(per_mission_df["CEP50_m"].mean()),
        "mean_CEP95_m": float(per_mission_df["CEP95_m"].mean()),
        "worst_mission_FDE_m": float(per_mission_df["FDE_3D_m"].max()),
    }

    return per_mission_df, summary_dict, traj_df


if __name__ == "__main__":
    # Quick sanity check
    rng = np.random.default_rng(42)
    T = 300
    d_true = np.column_stack([np.full(T, 10.0), np.zeros(T), np.zeros(T)])
    d_pred = d_true + rng.normal(0.0, 0.8, size=(T, 3))
    mids = np.array(["mission_0"] * T)

    per_m, summary, traj = evaluate_geodetic_missions(d_true, d_pred, mids)
    print("=== Sanity Check: Per-Mission ===")
    print(per_m.to_string(index=False))
    print("\n=== Final (lat, lon, alt) ===")
    print(traj[["lat_true_deg", "lon_true_deg", "alt_true_m",
                "lat_pred_deg", "lon_pred_deg", "alt_pred_m"]].tail(3).to_string(index=False))