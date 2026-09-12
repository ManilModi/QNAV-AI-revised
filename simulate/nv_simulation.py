"""
Stage 1 -- Sensor / data generation.

Simulates a large set of *independent missions* for an NV-center quantum
magnetometer navigating a vehicle. Each mission has its own randomly drawn
route, speed profile, altitude profile, orientation, sensor configuration,
noise level, bias and drift, and magnetic-disturbance profile.

Ground truth position (Px_m, Py_m, Pz_m -- local East/North/Up Cartesian
coordinates, plus lat/lon/alt) is retained only as the prediction
target / evaluation reference -- it is never fed into the model as a
feature.

Output columns
---------------
mission_id, time_s,
lat_deg, lon_deg, alt_m, Px_m, Py_m, Pz_m,
roll_deg, pitch_deg, yaw_deg,
Bx_true_nT, By_true_nT, Bz_true_nT, B_total_true_nT,
B_proj_D1_nT, B_proj_D2_nT, B_proj_D3_nT, B_proj_D4_nT,
Bx_meas_nT, By_meas_nT, Bz_meas_nT, B_total_meas_nT,
noise_level, route_type, mission_split_hint
"""

import numpy as np
import pandas as pd


EARTH_RADIUS_M = 6371000.0

# NV diamond has four possible <111> crystallographic axes. Projections of
# the ambient field onto these axes are what an NV magnetometer actually
# measures before the (Bx, By, Bz) vector is reconstructed.
NV_AXES = np.array(
    [
        [1, 1, 1],
        [1, -1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
    ],
    dtype=float,
)
NV_AXES = NV_AXES / np.linalg.norm(NV_AXES, axis=1, keepdims=True)

ROUTE_TYPES = ["straight", "climb_turn", "loiter_circle", "zigzag", "figure_eight"]
NOISE_LEVELS = ["low", "medium", "high", "extreme"]

NOISE_STD_NT = {
    "low": 5.0,
    "medium": 20.0,
    "high": 60.0,
    "extreme": 150.0,
}

BIAS_STD_NT = {
    "low": 2.0,
    "medium": 8.0,
    "high": 20.0,
    "extreme": 50.0,
}

DRIFT_RATE_NT_PER_S = {
    "low": 0.01,
    "medium": 0.05,
    "high": 0.15,
    "extreme": 0.4,
}


def _earth_dipole_field(east_m, north_m, up_m, base_lat_deg):
    """
    A smooth synthetic magnetic-field model used as ground truth. Not a
    literal IGRF model, but it captures the essential physics needed for
    the pipeline: a slowly-varying background field plus localized
    anomalies, so that a "magnetic forward model" the network can be
    checked against is well-defined.
    """
    # Background field resembling Earth's field magnitude/inclination at
    # the given latitude, in a local ENU frame.
    inclination = np.radians(base_lat_deg) * 1.4
    total = 45000.0  # nT, mid-latitude approx magnitude

    bx = total * np.cos(inclination) * np.ones_like(east_m)
    by = total * 0.02 * np.sin(east_m / 5000.0)
    bz = total * np.sin(inclination) * np.ones_like(up_m)

    # Localized magnetic anomalies (simulating terrain / geology / assets)
    anomaly_centers = [(1500.0, 800.0, 900.0), (-2500.0, 2000.0, -600.0)]
    for cx, cy, amp in anomaly_centers:
        r2 = (east_m - cx) ** 2 + (north_m - cy) ** 2 + 1.0
        bz = bz + amp * 2.0e7 / r2

    return bx, by, bz


def _generate_route(rng, route_type, duration_s, dt_s, speed_mps, climb_rate_mps, alt0_m):
    n = int(duration_s / dt_s)
    t = np.arange(n) * dt_s

    east = np.zeros(n)
    north = np.zeros(n)
    up = np.full(n, alt0_m)
    roll = np.zeros(n)
    pitch = np.zeros(n)
    yaw = np.zeros(n)

    heading = rng.uniform(0, 360)

    for i in range(1, n):
        time = t[i]

        if route_type == "straight":
            yaw_rate = 0.0
            vertical = climb_rate_mps if time < duration_s * 0.2 else 0.0
            pitch[i] = 4.0 if vertical != 0 else 0.0

        elif route_type == "climb_turn":
            if time < duration_s * 0.25:
                yaw_rate = 0.0
                vertical = climb_rate_mps
                pitch[i] = 5.0
            else:
                yaw_rate = 3.0
                vertical = 0.0
                roll[i] = 12.0

        elif route_type == "loiter_circle":
            yaw_rate = 6.0
            vertical = 0.0
            roll[i] = 18.0

        elif route_type == "zigzag":
            yaw_rate = 8.0 * np.sin(time / 20.0)
            vertical = 0.0
            roll[i] = 6.0 * np.sin(time / 20.0)

        else:  # figure_eight
            yaw_rate = 10.0 * np.sin(time / 30.0)
            vertical = 0.5 * np.sin(time / 45.0)
            roll[i] = 10.0 * np.cos(time / 30.0)

        heading = (heading + yaw_rate * dt_s) % 360
        yaw[i] = heading
        heading_rad = np.radians(heading)

        d_north = speed_mps * np.cos(heading_rad) * dt_s
        d_east = speed_mps * np.sin(heading_rad) * dt_s

        east[i] = east[i - 1] + d_east
        north[i] = north[i - 1] + d_north
        up[i] = up[i - 1] + vertical * dt_s

    return t, east, north, up, roll, pitch, yaw


def _measurement_chain(bx, by, bz, rng, noise_level, dt_s):
    """
    Stage 1 -> sensor reconstruction: project the true field onto the NV
    diamond axes, then add per-mission noise / bias / drift, then invert
    the projections back to an estimated (Bx, By, Bz) vector -- mimicking
    what an NV-center magnetometer actually outputs.
    """
    n = len(bx)
    b_true = np.stack([bx, by, bz], axis=1)  # [n, 3]

    proj_true = b_true @ NV_AXES.T  # [n, 4]

    noise_std = NOISE_STD_NT[noise_level]
    bias = rng.normal(0.0, BIAS_STD_NT[noise_level], size=4)
    drift_rate = rng.normal(0.0, DRIFT_RATE_NT_PER_S[noise_level], size=4)
    drift = np.outer(np.arange(n) * dt_s, drift_rate)

    noise = rng.normal(0.0, noise_std, size=(n, 4))

    proj_meas = proj_true + bias[None, :] + drift + noise

    # Least-squares reconstruction of (Bx, By, Bz) from 4 axis projections.
    axes_pinv = np.linalg.pinv(NV_AXES)  # [3, 4]
    b_meas = proj_meas @ axes_pinv.T  # [n, 3]

    b_total_true = np.linalg.norm(b_true, axis=1)
    b_total_meas = np.linalg.norm(b_meas, axis=1)

    return proj_meas, b_meas, b_total_true, b_total_meas


def simulate_mission(mission_id, rng, dt_s=1.0):
    duration_s = rng.uniform(200, 900)
    route_type = rng.choice(ROUTE_TYPES)
    noise_level = rng.choice(NOISE_LEVELS, p=[0.4, 0.3, 0.2, 0.1])
    speed_mps = rng.uniform(15, 220)
    climb_rate_mps = rng.uniform(0.5, 8.0)
    alt0_m = rng.uniform(200, 9000)
    base_lat = rng.uniform(-60, 60)
    base_lon = rng.uniform(-180, 180)

    t, east, north, up, roll, pitch, yaw = _generate_route(
        rng, route_type, duration_s, dt_s, speed_mps, climb_rate_mps, alt0_m
    )

    bx_true, by_true, bz_true = _earth_dipole_field(east, north, up, base_lat)

    proj_meas, b_meas, b_total_true, b_total_meas = _measurement_chain(
        bx_true, by_true, bz_true, rng, noise_level, dt_s
    )

    lat = base_lat + (north / EARTH_RADIUS_M) * (180.0 / np.pi)
    lon = base_lon + (
        east / (EARTH_RADIUS_M * np.cos(np.radians(base_lat)))
    ) * (180.0 / np.pi)

    df = pd.DataFrame(
        {
            "mission_id": mission_id,
            "time_s": t,
            "lat_deg": lat,
            "lon_deg": lon,
            "alt_m": up,
            "Px_m": east,
            "Py_m": north,
            "Pz_m": up - alt0_m,
            "roll_deg": roll,
            "pitch_deg": pitch,
            "yaw_deg": yaw,
            "Bx_true_nT": bx_true,
            "By_true_nT": by_true,
            "Bz_true_nT": bz_true,
            "B_total_true_nT": b_total_true,
            "B_proj_D1_nT": proj_meas[:, 0],
            "B_proj_D2_nT": proj_meas[:, 1],
            "B_proj_D3_nT": proj_meas[:, 2],
            "B_proj_D4_nT": proj_meas[:, 3],
            "Bx_meas_nT": b_meas[:, 0],
            "By_meas_nT": b_meas[:, 1],
            "Bz_meas_nT": b_meas[:, 2],
            "B_total_meas_nT": b_total_meas,
            "noise_level": noise_level,
            "route_type": route_type,
        }
    )

    mission_meta = {
        "mission_id": mission_id,
        "route_type": route_type,
        "noise_level": noise_level,
        "speed_mps": speed_mps,
        "duration_s": duration_s,
        "alt0_m": alt0_m,
        "num_samples": len(df),
    }

    return df, mission_meta


def generate_multi_mission_dataset(num_missions, dt_s=1.0, seed=42):
    rng = np.random.default_rng(seed)

    mission_frames = []
    mission_meta = []

    for mission_id in range(num_missions):
        df, meta = simulate_mission(mission_id, rng, dt_s=dt_s)
        mission_frames.append(df)
        mission_meta.append(meta)

    full_df = pd.concat(mission_frames, ignore_index=True)
    meta_df = pd.DataFrame(mission_meta)

    return full_df, meta_df


def main():
    import os
    import congif as cfg

    os.makedirs("data", exist_ok=True)

    dataset, mission_index = generate_multi_mission_dataset(
        num_missions=cfg.NUM_MISSIONS,
        dt_s=cfg.DT_S,
        seed=cfg.RANDOM_SEED,
    )

    dataset.to_csv(cfg.MULTI_MISSION_DATA_PATH, index=False)
    mission_index.to_csv(cfg.MISSION_INDEX_PATH, index=False)

    print(
        f"Generated {cfg.NUM_MISSIONS} missions, "
        f"{len(dataset)} total samples -> {cfg.MULTI_MISSION_DATA_PATH}"
    )


if __name__ == "__main__":
    main()
