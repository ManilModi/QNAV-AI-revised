"""
Interactive Plotly visualizer for QNAV-AI geomagnetic grid map matching.

Uses:
- go.Heatmap   -> background 2D geomagnetic anomaly grid (B_total_nT)
- go.Scattergl -> WebGL-accelerated trajectories comparing:
  1. Ground Truth
  2. Pure Odometry (unbounded drift)
  3. Greedy Grid Snapper
  4. SIR Particle Filter
  5. PPO-Adaptive SIR Particle Filter (if outputs/ppo_pf_tuner.pt exists)
"""

import argparse
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from scipy.spatial import cKDTree

import congif as cfg
from benchmark_xgb_odometry import add_causal_lags, align_to_dl_windows
from evaluation.geodetic_metrics import (
    DEFAULT_REF_ALT_M,
    DEFAULT_REF_LAT_DEG,
    DEFAULT_REF_LON_DEG,
    enu_to_geodetic,
)
from fusion.grid_map_matcher import (
    GeomagneticGridMap,
    match_mission_on_grid,
    match_mission_particle_filter,
)
from fusion.ppo_pf_tuner import ActorCritic, match_mission_ppo_pf
from preprocessing.preprocess_dl import load_raw_missions, mission_level_split, validate_missions
from preprocessing.windowing import add_relative_targets, add_temporal_features


def load_mission_mag(mission_id):
    """Loads measured magnetometer readings aligned to the DL test window."""
    df = load_raw_missions()
    df = add_relative_targets(df)
    df = add_temporal_features(df)
    df, _ = add_causal_lags(df, lags=(1, 2, 4, 8))
    df = validate_missions(df)

    splits = mission_level_split(df)
    test_df = align_to_dl_windows(splits["test"], cfg.SEQUENCE_LENGTH)
    sub = test_df[test_df["mission_id"] == mission_id].copy()
    if sub.empty:
        raise ValueError(f"mission_id={mission_id} not found in test split.")

    mag_cols = ["Bx_meas_nT", "By_meas_nT", "Bz_meas_nT", "B_total_meas_nT"]
    return sub[mag_cols].values.astype(np.float64)


def _enu_to_lla_cols(p_enu):
    """Converts [T, 3] ENU array into [T, 3] WGS-84 (lat_deg, lon_deg, alt_m)."""
    lat, lon, alt = enu_to_geodetic(
        p_enu[:, 0],
        p_enu[:, 1],
        p_enu[:, 2],
        DEFAULT_REF_LAT_DEG,
        DEFAULT_REF_LON_DEG,
        DEFAULT_REF_ALT_M,
    )
    return np.column_stack([lat, lon, alt])


def plot_grid_and_trajectories(
    mission_id=8,
    edge_m=100.0,
    search_radius_m=350.0,
    sigma_odom_m=60.0,
    sigma_mag_nT=35.0,
    alpha_snap=0.65,
    num_particles=500,
    pf_sigma_odom_m=60.0,
    pf_sigma_mag_nT=20.0,
    traj_csv="outputs/geodetic_trajectories.csv",
    out_dir="outputs/plots",
):
    # 1. Load saved true + pure-odometry ENU & WGS-84 trajectories
    traj_all = pd.read_csv(traj_csv)
    traj = traj_all[traj_all["mission_id"] == mission_id].sort_values("step").reset_index(drop=True)
    if traj.empty:
        available = sorted(traj_all["mission_id"].unique().tolist())
        raise ValueError(f"mission_id={mission_id} not in {traj_csv}. Available: {available}")

    p_true = traj[["Px_true_m", "Py_true_m", "Pz_true_m"]].values
    p_odom = traj[["Px_pred_m", "Py_pred_m", "Pz_pred_m"]].values

    # Step displacements from pure odometry (input for all map matchers)
    d_odom = np.vstack([p_odom[0], np.diff(p_odom, axis=0)])

    # 2. Load aligned magnetometer readings
    mag_meas = load_mission_mag(mission_id)
    if len(mag_meas) != len(p_true):
        n = min(len(mag_meas), len(p_true))
        mag_meas = mag_meas[:n]
        p_true, p_odom, d_odom, traj = p_true[:n], p_odom[:n], d_odom[:n], traj.iloc[:n]

    # 3. Build geomagnetic reference grid (2D ENU)
    pad = max(1000.0, 2.0 * edge_m)
    e_bounds = (p_true[:, 0].min() - pad, p_true[:, 0].max() + pad)
    n_bounds = (p_true[:, 1].min() - pad, p_true[:, 1].max() + pad)

    ref_tree = cKDTree(p_true[:, :2])

    def _idw_field(e, n, k=5):
        dists, idxs = ref_tree.query(np.column_stack([e, n]), k=min(k, len(mag_meas)))
        dists = np.maximum(dists, 1e-6)
        w = 1.0 / (dists ** 2)
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("ij,ijk->ik", w, mag_meas[idxs])

    grid = GeomagneticGridMap(e_bounds, n_bounds, edge_m=edge_m, mag_field_fn=_idw_field)

    # 4. Run Greedy Snapper and SIR Particle Filter
    p_greedy, _ = match_mission_on_grid(
        grid=grid,
        d_pred_enu=d_odom,
        mag_meas=mag_meas,
        search_radius_m=search_radius_m,
        sigma_odom_m=sigma_odom_m,
        sigma_mag_nT=sigma_mag_nT,
        alpha_snap=alpha_snap,
    )

    p_pf, _ = match_mission_particle_filter(
        grid=grid,
        d_pred_enu=d_odom,
        mag_meas=mag_meas,
        num_particles=num_particles,
        sigma_odom_m=pf_sigma_odom_m,
        sigma_mag_nT=pf_sigma_mag_nT,
    )

    # Compute final horizontal displacement error for legend labels
    odom_fde = np.hypot(p_odom[-1, 0] - p_true[-1, 0], p_odom[-1, 1] - p_true[-1, 1])
    greedy_fde = np.hypot(p_greedy[-1, 0] - p_true[-1, 0], p_greedy[-1, 1] - p_true[-1, 1])
    pf_fde = np.hypot(p_pf[-1, 0] - p_true[-1, 0], p_pf[-1, 1] - p_true[-1, 1])

    err_greedy = np.linalg.norm(p_greedy - p_true, axis=1)
    err_pf = np.linalg.norm(p_pf - p_true, axis=1)

    # Convert predicted ENU paths to WGS-84 (lat, lon, alt) for hover tooltips
    lla_odom = _enu_to_lla_cols(p_odom)
    lla_greedy = _enu_to_lla_cols(p_greedy)
    lla_pf = _enu_to_lla_cols(p_pf)

    # 5. Reshape B_total_nT into 2D grid for go.Heatmap
    ny, nx = len(grid.n_axis), len(grid.e_axis)
    b_total_2d = grid.node_mag[:, 3].reshape(ny, nx)

    fig = go.Figure()

    # Background geomagnetic reference grid (Heatmap)
    fig.add_trace(
        go.Heatmap(
            x=grid.e_axis,
            y=grid.n_axis,
            z=b_total_2d,
            colorscale="Viridis",
            opacity=0.65,
            colorbar=dict(title="B_total (nT)"),
            hovertemplate="East: %{x:.0f} m<br>North: %{y:.0f} m<br>B_total: %{z:.1f} nT<extra>Grid Node</extra>",
            name=f"Geomagnetic Grid ({int(edge_m)} m)",
        )
    )

    # Ground Truth trajectory
    fig.add_trace(
        go.Scattergl(
            x=p_true[:, 0],
            y=p_true[:, 1],
            mode="lines",
            line=dict(color="#FFFFFF", width=3),
            name="Ground Truth",
            customdata=np.column_stack(
                [traj["step"], traj["lat_true_deg"], traj["lon_true_deg"], traj["alt_true_m"]]
            ),
            hovertemplate=(
                "Step: %{customdata[0]:.0f}<br>"
                "Lat: %{customdata[1]:.5f}°, Lon: %{customdata[2]:.5f}°<br>"
                "Alt: %{customdata[3]:.1f} m<extra>Ground Truth</extra>"
            ),
        )
    )

    # Pure Odometry trajectory (unbounded drift)
    fig.add_trace(
        go.Scattergl(
            x=p_odom[:, 0],
            y=p_odom[:, 1],
            mode="lines",
            line=dict(color="#FF5252", width=2.2, dash="dash"),
            name=f"Pure Odometry (FDE: {odom_fde:,.0f} m)",
            customdata=np.column_stack([traj["step"], traj["err_3d_m"], lla_odom]),
            hovertemplate=(
                "Step: %{customdata[0]:.0f}<br>"
                "Lat: %{customdata[2]:.5f}°, Lon: %{customdata[3]:.5f}°<br>"
                "Alt: %{customdata[4]:.1f} m<br>"
                "Drift Error: %{customdata[1]:,.1f} m<extra>Pure Odometry</extra>"
            ),
        )
    )

    # Greedy Grid Snapper trajectory
    fig.add_trace(
        go.Scattergl(
            x=p_greedy[:, 0],
            y=p_greedy[:, 1],
            mode="lines",
            line=dict(color="#00B0FF", width=2.2),
            name=f"Greedy Snapper ({int(edge_m)} m | FDE: {greedy_fde:,.0f} m)",
            customdata=np.column_stack([traj["step"], err_greedy, lla_greedy]),
            hovertemplate=(
                "Step: %{customdata[0]:.0f}<br>"
                "Lat: %{customdata[2]:.5f}°, Lon: %{customdata[3]:.5f}°<br>"
                "Alt: %{customdata[4]:.1f} m<br>"
                "Greedy Error: %{customdata[1]:,.1f} m<extra>Greedy Snapper</extra>"
            ),
        )
    )

    # SIR Particle Filter trajectory
    fig.add_trace(
        go.Scattergl(
            x=p_pf[:, 0],
            y=p_pf[:, 1],
            mode="lines",
            line=dict(color="#00E676", width=2.6),
            name=f"SIR Particle Filter (N={num_particles} | FDE: {pf_fde:,.0f} m)",
            customdata=np.column_stack([traj["step"], err_pf, lla_pf]),
            hovertemplate=(
                "Step: %{customdata[0]:.0f}<br>"
                "Lat: %{customdata[2]:.5f}°, Lon: %{customdata[3]:.5f}°<br>"
                "Alt: %{customdata[4]:.1f} m<br>"
                "PF Error: %{customdata[1]:,.1f} m<extra>SIR Particle Filter</extra>"
            ),
        )
    )

    # Optional PPO-Adaptive SIR Particle Filter trajectory
    ppo_fde = None
    ppo_path = "outputs/ppo_pf_tuner.pt"
    if os.path.exists(ppo_path):
        ppo_policy = ActorCritic()
        ppo_policy.load_state_dict(torch.load(ppo_path, map_location="cpu"))
        p_ppo, _ = match_mission_ppo_pf(
            grid=grid,
            d_pred_enu=d_odom,
            mag_meas=mag_meas,
            policy=ppo_policy,
            num_particles=num_particles,
        )
        ppo_fde = np.hypot(p_ppo[-1, 0] - p_true[-1, 0], p_ppo[-1, 1] - p_true[-1, 1])
        err_ppo = np.linalg.norm(p_ppo - p_true, axis=1)
        lla_ppo = _enu_to_lla_cols(p_ppo)
        fig.add_trace(
            go.Scattergl(
                x=p_ppo[:, 0],
                y=p_ppo[:, 1],
                mode="lines",
                line=dict(color="#FFD740", width=2.6),
                name=f"PPO-Adaptive PF (N={num_particles} | FDE: {ppo_fde:,.0f} m)",
                customdata=np.column_stack([traj["step"], err_ppo, lla_ppo]),
                hovertemplate=(
                    "Step: %{customdata[0]:.0f}<br>"
                    "Lat: %{customdata[2]:.5f}°, Lon: %{customdata[3]:.5f}°<br>"
                    "Alt: %{customdata[4]:.1f} m<br>"
                    "PPO-PF Error: %{customdata[1]:,.1f} m<extra>PPO-Adaptive PF</extra>"
                ),
            )
        )

    # Start marker
    fig.add_trace(
        go.Scattergl(
            x=[p_true[0, 0]],
            y=[p_true[0, 1]],
            mode="markers",
            marker=dict(color="#FFD600", size=11, symbol="circle", line=dict(color="black", width=1.5)),
            name="Start",
        )
    )

    fig.update_layout(
        title=(
            f"QNAV-AI Mission {mission_id} — Geomagnetic Grid ({int(edge_m)} m): "
            "Truth vs. Odometry vs. Greedy vs. SIR PF vs. PPO-Adaptive PF"
        ),
        xaxis_title="East (m)",
        yaxis_title="North (m)",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        template="plotly_dark",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(0,0,0,0.65)"),
        height=760,
    )

    os.makedirs(out_dir, exist_ok=True)
    out_html = os.path.join(out_dir, f"grid_map_match_mission_{mission_id}.html")
    fig.write_html(out_html)
    print(f"Saved interactive plot to {out_html}")
    print(f"  Mission {mission_id} | Grid: {int(edge_m)} m ({grid.num_nodes:,} nodes)")
    print(f"  Pure Odometry FDE       : {odom_fde:,.1f} m")
    print(f"  Greedy Snapper FDE      : {greedy_fde:,.1f} m")
    print(f"  SIR Particle Filter FDE : {pf_fde:,.1f} m (N={num_particles})")
    if ppo_fde is not None:
        print(f"  PPO-Adaptive PF FDE     : {ppo_fde:,.1f} m (N={num_particles})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mission_id", type=int, default=8)
    parser.add_argument("--edge_m", type=float, default=100.0)
    parser.add_argument("--num_particles", type=int, default=500)
    parser.add_argument("--pf_sigma_odom", type=float, default=60.0)
    parser.add_argument("--pf_sigma_mag", type=float, default=20.0)
    args = parser.parse_args()

    plot_grid_and_trajectories(
        mission_id=args.mission_id,
        edge_m=args.edge_m,
        num_particles=args.num_particles,
        pf_sigma_odom_m=args.pf_sigma_odom,
        pf_sigma_mag_nT=args.pf_sigma_mag,
    )