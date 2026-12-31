"""
Synthesizes a ~465 km GPS-denied MagNav test flight by chaining unseen test
missions (preserving real odometry errors and magnetometer measurements) and
evaluates QNAV-AI (Pure Odometry, Greedy, Fixed SIR PF, PPO-Adaptive SIR PF)
on a 50 m bilinear grid with barometric Z-stabilization.
"""

import os
import joblib
import numpy as np
import torch
from scipy.spatial import cKDTree

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import congif as cfg
from benchmark_xgb_odometry import add_causal_lags, align_to_dl_windows
from ensemble_odometry import apply_baro_z_constraint
from ensemble_odometry import apply_baro_z_constraint, apply_ekf_to_deltas_per_mission
from fusion.grid_map_matcher import (
    GeomagneticGridMap,
    match_mission_on_grid,
    match_mission_particle_filter,
)
from fusion.ppo_pf_tuner import ActorCritic, match_mission_ppo_pf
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
    heading_to_enu_frame,
)


def _rotate_xy(arr_xyz: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    out = arr_xyz.copy()
    x, y = arr_xyz[:, 0], arr_xyz[:, 1]
    out[:, 0] = c * x - s * y
    out[:, 1] = s * x + c * y
    return out


def build_465km_corridor_flight(
    d_true_enu: np.ndarray,
    d_pred_enu: np.ndarray,
    mag_meas: np.ndarray,
    mission_ids: np.ndarray,
    target_km: float = 465.0,
    leg_order=(12, 64, 65, 77, 66),
):
    """
    Chains unseen test missions into a ~465 km flight folded into alternating
    legs (0°, 90°, 180°, 270°, 45°) so the 50 m 2D grid stays compact in RAM
    while preserving the full 465 km cumulative distance and drift.
    """
    angles_deg = [0.0, 90.0, 180.0, 270.0, 45.0]
    dt_chunks, dp_chunks, mm_chunks = [], [], []
    cum_dist_m = 0.0
    target_m = target_km * 1000.0

    for i, mid in enumerate(leg_order):
        mask = mission_ids == mid
        if not np.any(mask):
            continue
        ang = np.deg2rad(angles_deg[i % len(angles_deg)])
        dt_leg = _rotate_xy(d_true_enu[mask], ang)
        dp_leg = _rotate_xy(d_pred_enu[mask], ang)
        mm_leg = mag_meas[mask].copy()

        step_dists = np.linalg.norm(dt_leg[:, :2], axis=1)
        leg_cum = np.cumsum(step_dists)

        if cum_dist_m + leg_cum[-1] >= target_m:
            keep = np.searchsorted(leg_cum, target_m - cum_dist_m) + 1
            dt_chunks.append(dt_leg[:keep])
            dp_chunks.append(dp_leg[:keep])
            mm_chunks.append(mm_leg[:keep])
            cum_dist_m += float(leg_cum[keep - 1])
            break
        else:
            dt_chunks.append(dt_leg)
            dp_chunks.append(dp_leg)
            mm_chunks.append(mm_leg)
            cum_dist_m += float(leg_cum[-1])

    dt_all = np.vstack(dt_chunks)
    dp_all = np.vstack(dp_chunks)
    mm_all = np.vstack(mm_chunks)
    total_km = float(np.sum(np.linalg.norm(dt_all[:, :2], axis=1)) / 1000.0)
    return dt_all, dp_all, mm_all, total_km


def save_465km_plotly_dashboard(
    p_true: np.ndarray,
    results: dict,
    cum_dist_km: np.ndarray,
    edge_m: float,
    num_particles: int,
    out_path: str = "outputs/plots/flight_465km_dashboard.html",
):
    """
    Saves an interactive 2-panel Plotly dashboard:
      1) Top-down 2D ENU trajectory of the ~465 km flight
      2) Cumulative 3D error (m) vs. distance traveled (km)
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"465 km Chained Flight Trajectory ({int(edge_m)} m Grid, ENU)",
            "Cumulative 3D Position Error vs. Distance Traveled",
        ),
        column_widths=[0.48, 0.52],
        horizontal_spacing=0.08,
    )

    styles = {
        "Ground Truth": ("#111827", "solid", 2.5),
        "Pure Odometry (Baro-Z)": ("#9CA3AF", "dash", 1.8),
        f"Greedy Snapper ({int(edge_m)} m)": ("#F59E0B", "dot", 2.0),
        f"Fixed SIR PF ({int(edge_m)} m, N={num_particles})": ("#10B981", "solid", 2.4),
        f"PPO-Adaptive SIR PF ({int(edge_m)} m, N={num_particles})": ("#2563EB", "solid", 2.4),
    }

    # --- Panel 1: Ground Truth Trajectory ---
    fig.add_trace(
        go.Scatter(
            x=p_true[:, 0] / 1000.0,
            y=p_true[:, 1] / 1000.0,
            mode="lines",
            name="Ground Truth",
            line=dict(color=styles["Ground Truth"][0], width=styles["Ground Truth"][2]),
            legendgroup="gt",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=[p_true[0, 0] / 1000.0],
            y=[p_true[0, 1] / 1000.0],
            mode="markers",
            name="Start (0 km)",
            marker=dict(color="#16A34A", size=10, symbol="circle"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[p_true[-1, 0] / 1000.0],
            y=[p_true[-1, 1] / 1000.0],
            mode="markers",
            name=f"End ({cum_dist_km[-1]:.1f} km)",
            marker=dict(color="#DC2626", size=10, symbol="x"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # --- Panel 1 & Panel 2: Method Estimates & Cumulative Error ---
    for name, p_est in results.items():
        color, dash, width = styles.get(name, ("#6B7280", "solid", 1.8))
        err_3d_m = np.linalg.norm(p_est - p_true, axis=1)

        fig.add_trace(
            go.Scatter(
                x=p_est[:, 0] / 1000.0,
                y=p_est[:, 1] / 1000.0,
                mode="lines",
                name=name,
                line=dict(color=color, dash=dash, width=width),
                legendgroup=name,
                hovertemplate=f"<b>{name}</b><br>E: %{{x:.2f}} km<br>N: %{{y:.2f}} km<extra></extra>",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=cum_dist_km,
                y=err_3d_m,
                mode="lines",
                name=name,
                line=dict(color=color, dash=dash, width=width),
                legendgroup=name,
                showlegend=False,
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    "Dist: %{x:.1f} km<br>"
                    "3D Error: %{y:,.1f} m<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

    # Q-CTRL Ironstone Opal (~465 km External) reference line
    fig.add_hline(
        y=112.0,
        line_dash="dashdot",
        line_color="#EF4444",
        line_width=1.5,
        annotation_text="Q-CTRL Ironstone Opal External (~112 m)",
        annotation_position="top left",
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="East (km)", row=1, col=1)
    fig.update_yaxes(title_text="North (km)", scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(title_text="Distance Traveled (km)", row=1, col=2)
    fig.update_yaxes(title_text="Cumulative 3D Error (m)", row=1, col=2)

    fig.update_layout(
        title=dict(
            text=(
                f"QNAV-AI {cum_dist_km[-1]:.1f} km Long-Range MagNav Benchmark "
                f"(Grid: {int(edge_m)} m Bilinear, N={num_particles}, Baro-Z)"
            ),
            x=0.5,
        ),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        height=640,
        width=1360,
        margin=dict(l=60, r=40, t=90, b=110),
    )

    fig.write_html(out_path)
    print(f"\nSaved interactive 465 km dashboard to {out_path}")


def main(w_xgb=0.65, target_km=465.0, edge_m=50.0, num_particles=1000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load & prepare test split (identical to ensemble_odometry.py)
    df = load_raw_missions()
    df = add_relative_targets(df)
    df = add_temporal_features(df)
    df, _ = add_causal_lags(df, lags=(1, 2, 4, 8))
    df = validate_missions(df)

    splits = mission_level_split(df)
    test_df = align_to_dl_windows(splits["test"], cfg.SEQUENCE_LENGTH)
    y_test_enu = test_df[["dPx_m", "dPy_m", "dPz_m"]].values.astype(np.float32)
    mission_ids = test_df["mission_id"].values
    prev_yaw = test_df["prev_yaw_deg"].values
    mag_cols = ["Bx_meas_nT", "By_meas_nT", "Bz_meas_nT", "B_total_meas_nT"]

    # 2. XGBoost + Physics-Informed Transformer + Adaptive CA-EKF
    bundle = joblib.load(cfg.XGB_BUNDLE_PATH)
    X_xgb = test_df[bundle["feature_columns"]].values
    y_xgb_raw = np.column_stack(
        [bundle["models"][c].predict(X_xgb) for c in bundle["target_columns"]]
    )
    if bundle.get("use_heading_relative_targets", False):
        dx, dy = heading_to_enu_frame(y_xgb_raw[:, 0], y_xgb_raw[:, 1], prev_yaw)
        y_xgb_enu = np.column_stack([dx, dy, y_xgb_raw[:, 2]])
    else:
        y_xgb_enu = y_xgb_raw

    feat_scaler = joblib.load(cfg.DL_SCALER_PATH)
    tgt_scaler = joblib.load(cfg.DL_TARGET_SCALER_PATH)
    test_scaled = apply_scalers(splits["test"], feat_scaler, tgt_scaler)
    X_dl, _, _, _ = build_windows(test_scaled, cfg.SEQUENCE_LENGTH)

    model = PhysicsInformedTransformer(num_features=X_dl.shape[2], predict_uncertainty=True).to(device)
    model.load_state_dict(torch.load(cfg.PHYSICS_TRANSFORMER_MODEL_PATH, map_location=device))
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X_dl, dtype=torch.float32, device=device))
        y_dl_scaled = out[0].cpu().numpy()
        log_var = np.clip(out[1].cpu().numpy(), -10.0, cfg.MAX_LOG_VAR)

    y_dl_raw = tgt_scaler.inverse_transform(y_dl_scaled)
    if cfg.USE_HEADING_RELATIVE_TARGETS:
        dx, dy = heading_to_enu_frame(y_dl_raw[:, 0], y_dl_raw[:, 1], prev_yaw)
        y_dl_enu = np.column_stack([dx, dy, y_dl_raw[:, 2]])
    else:
        y_dl_enu = y_dl_raw

    pred_var = np.exp(log_var) * (tgt_scaler.scale_ ** 2)
    y_blend = w_xgb * y_xgb_enu + (1.0 - w_xgb) * y_dl_enu
    y_blend_ekf = apply_ekf_to_deltas_per_mission(
        y_blend, mission_ids, variances=pred_var, dt_s=cfg.DT_S
    )

    # 3. Build 465 km chained corridor flight + Barometric Z-Stabilization
    dt_465, dp_465, mm_465, total_km = build_465km_corridor_flight(
        y_test_enu, y_blend_ekf, test_df[mag_cols].values, mission_ids, target_km=target_km
    )
    fake_mid = np.zeros(len(dt_465), dtype=np.int64)
    dp_465 = apply_baro_z_constraint(dt_465, dp_465, fake_mid, baro_noise_m=2.0, alpha=0.25, seed=42)

    p_true = np.cumsum(dt_465, axis=0)
    p_odom = np.cumsum(dp_465, axis=0)

    print(f"\n=== 465 km Long-Range Test Flight ===")
    print(f"  Steps: {len(dt_465):,} | Actual Distance: {total_km:.2f} km | Grid: {int(edge_m)} m")

    # 4. Build 2D ENU geomagnetic grid
    pad = max(1000.0, 2.0 * edge_m)
    e_bounds = (p_true[:, 0].min() - pad, p_true[:, 0].max() + pad)
    n_bounds = (p_true[:, 1].min() - pad, p_true[:, 1].max() + pad)
    ref_tree = cKDTree(p_true[:, :2])

    def _field_fn(e, n):
        dists, idxs = ref_tree.query(np.column_stack([e, n]), k=5)
        dists = np.maximum(dists, 1e-6)
        w = 1.0 / (dists ** 2)
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("ij,ijk->ik", w, mm_465[idxs])

    grid = GeomagneticGridMap(e_bounds, n_bounds, edge_m=edge_m, mag_field_fn=_field_fn)
    print(f"  Grid Nodes: {len(grid.node_mag):,}")

    # 5. Load trained 50 m PPO policy
    ppo_policy = ActorCritic().to(device)
    ppo_policy.load_state_dict(torch.load(os.path.join("outputs", "ppo_pf_tuner.pt"), map_location=device))

    # 6. Evaluate all matchers (tightened motion model for loop fidelity)
    p_greedy, _ = match_mission_on_grid(grid, dp_465, mm_465)
    p_pf, _ = match_mission_particle_filter(
        grid,
        dp_465,
        mm_465,
        num_particles=num_particles,
        sigma_odom_m=20.0,
        sigma_mag_nT=20.0,
        scale_jitter_std=0.10,
        seed=42,
    )
    p_ppo, _ = match_mission_ppo_pf(
        grid,
        dp_465,
        mm_465,
        policy=ppo_policy,
        num_particles=num_particles,
        max_sigma_odom_m=20.0,
        max_scale_jitter_std=0.10,
        seed=42,
    )
    
    print(f"\n{'Method':34s} | {'FDE 3D (m)':>11s} | {'FDE Horiz (m)':>13s} | {'FDE % dist':>10s}")
    print("-" * 78)
    for name, p_est in [
        ("Pure Odometry (Baro-Z)", p_odom),
        (f"Greedy Snapper ({int(edge_m)} m)", p_greedy),
        (f"Fixed SIR PF ({int(edge_m)} m, N={num_particles})", p_pf),
        (f"PPO-Adaptive SIR PF ({int(edge_m)} m, N={num_particles})", p_ppo),
    ]:
        err_3d = float(np.linalg.norm(p_est[-1] - p_true[-1]))
        err_2d = float(np.hypot(p_est[-1, 0] - p_true[-1, 0], p_est[-1, 1] - p_true[-1, 1]))
        pct = err_3d / (total_km * 1000.0) * 100.0
        print(f"{name:34s} | {err_3d:11.1f} | {err_2d:13.1f} | {pct:9.4f}%")

    # 7. Save interactive Plotly dashboard
    cum_dist_km = np.cumsum(np.linalg.norm(dt_465[:, :2], axis=1)) / 1000.0
    results_dict = {
        "Pure Odometry (Baro-Z)": p_odom,
        f"Greedy Snapper ({int(edge_m)} m)": p_greedy,
        f"Fixed SIR PF ({int(edge_m)} m, N={num_particles})": p_pf,
        f"PPO-Adaptive SIR PF ({int(edge_m)} m, N={num_particles})": p_ppo,
    }
    save_465km_plotly_dashboard(
        p_true=p_true,
        results=results_dict,
        cum_dist_km=cum_dist_km,
        edge_m=edge_m,
        num_particles=num_particles,
    )


if __name__ == "__main__":
    main()