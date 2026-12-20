import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

os.makedirs("outputs/plots", exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Training & Validation Convergence History (with Linear / Log toggle)
# ---------------------------------------------------------------------------
def plot_training_history(history_dict, save_path="outputs/plots/training_history.html"):
    """
    history_dict: {
        "train_loss": [...],
        "val_loss": [...],
        # Optional physics components:
        # "position": [...], "magnetic": [...], "motion": [...], "smoothness": [...]
    }
    """
    epochs = list(range(1, len(history_dict["train_loss"]) + 1))
    best_ep = int(np.argmin(history_dict["val_loss"])) + 1
    best_val = history_dict["val_loss"][best_ep - 1]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=epochs, y=history_dict["train_loss"],
        mode="lines+markers", name="Train Loss",
        line=dict(color="#1f77b4", width=2.5),
        hovertemplate="Epoch %{x}<br>Train Loss: %{y:.5f}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=history_dict["val_loss"],
        mode="lines+markers", name="Val Loss",
        line=dict(color="#ff7f0e", width=2.5),
        hovertemplate="Epoch %{x}<br>Val Loss: %{y:.5f}<extra></extra>"
    ))

    # Optional sub-losses
    for key, color in [("position", "#2ca02c"), ("magnetic", "#d62728"),
                       ("motion", "#9467bd"), ("smoothness", "#8c564b")]:
        if key in history_dict:
            fig.add_trace(go.Scatter(
                x=epochs, y=history_dict[key],
                mode="lines", name=f"Loss: {key.capitalize()}",
                line=dict(color=color, width=1.5, dash="dash"),
                visible="legendonly",
            ))

    # Mark best validation epoch
    fig.add_trace(go.Scatter(
        x=[best_ep], y=[best_val],
        mode="markers+text", name=f"Best Val (Ep {best_ep})",
        marker=dict(color="red", size=12, symbol="star"),
        text=[f"Best: {best_val:.4f}"], textposition="top center",
    ))

    fig.update_layout(
        title="Model Training & Validation Convergence",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        template="plotly_white",
        hovermode="x unified",
        updatemenus=[dict(
            type="buttons", direction="left", x=0.0, y=1.15,
            buttons=[
                dict(label="Linear Scale", method="relayout", args=[{"yaxis.type": "linear"}]),
                dict(label="Log Scale", method="relayout", args=[{"yaxis.type": "log"}]),
            ]
        )],
    )
    fig.write_html(save_path)
    return fig


# ---------------------------------------------------------------------------
# 2. Ablation & Model Performance Comparison (Stage 10)
# ---------------------------------------------------------------------------
def plot_ablation_performance(ablation_df, save_path="outputs/plots/ablation_comparison.html"):
    """
    ablation_df: DataFrame with columns:
        ['stage', 'position_MAE_m', 'position_RMSE_m', 'median_position_error_m', 'CEP95_m']
    """
    fig = go.Figure()

    metrics = [
        ("position_MAE_m", "MAE (m)", "#1f77b4"),
        ("median_position_error_m", "Median / CEP50 (m)", "#2ca02c"),
        ("position_RMSE_m", "RMSE (m)", "#ff7f0e"),
        ("CEP95_m", "CEP95 (m)", "#d62728"),
    ]

    for col, label, color in metrics:
        if col in ablation_df.columns:
            fig.add_trace(go.Bar(
                x=ablation_df["stage"],
                y=ablation_df[col],
                name=label,
                marker_color=color,
                text=ablation_df[col].round(1),
                textposition="outside",
                hovertemplate="%{x}<br>" + label + ": %{y:.2f} m<extra></extra>",
            ))

    fig.update_layout(
        title="Stage 10 Ablation Study — Position Error Metrics (Lower is Better)",
        xaxis_title="Ablation Stage",
        yaxis_title="Error (meters)",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.write_html(save_path)
    return fig


# ---------------------------------------------------------------------------
# 3. Interactive 3D Trajectory Comparison (Ground Truth vs. Odometry)
# ---------------------------------------------------------------------------
def plot_3d_trajectory(y_true_enu, y_pred_enu, mission_id="Sample Mission",
                       save_path="outputs/plots/trajectory_3d_compare.html"):
    """
    y_true_enu, y_pred_enu: [T, 3] arrays in meters (E, N, U) for a single mission.
    """
    err = np.linalg.norm(y_true_enu - y_pred_enu, axis=1)

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=y_true_enu[:, 0], y=y_true_enu[:, 1], z=y_true_enu[:, 2],
        mode="lines", name="Ground Truth ENU",
        line=dict(color="#1f77b4", width=5),
    ))
    fig.add_trace(go.Scatter3d(
        x=y_pred_enu[:, 0], y=y_pred_enu[:, 1], z=y_pred_enu[:, 2],
        mode="lines+markers", name="Predicted Odometry",
        line=dict(color="#ff7f0e", width=3, dash="dash"),
        marker=dict(
            size=3, color=err, colorscale="Turbo",
            colorbar=dict(title="3D Error (m)"),
            showscale=True,
        ),
        customdata=err,
        hovertemplate="E: %{x:.1f} m<br>N: %{y:.1f} m<br>U: %{z:.1f} m<br>Error: %{customdata:.2f} m<extra></extra>",
    ))

    # Start & end markers
    fig.add_trace(go.Scatter3d(
        x=[y_true_enu[0, 0]], y=[y_true_enu[0, 1]], z=[y_true_enu[0, 2]],
        mode="markers", name="Start",
        marker=dict(size=7, color="green", symbol="diamond"),
    ))

    fig.update_layout(
        title=f"3D ENU Trajectory — {mission_id} (MAE: {err.mean():.2f} m | Max: {err.max():.2f} m)",
        scene=dict(
            xaxis_title="East (m)",
            yaxis_title="North (m)",
            zaxis_title="Up (m)",
            aspectmode="data",
        ),
        template="plotly_white",
    )
    fig.write_html(save_path)
    return fig


# ---------------------------------------------------------------------------
# 4. Performance Breakdown by Noise Level & Route Type + Error Drift
# ---------------------------------------------------------------------------
def plot_error_breakdown(noise_df, route_df,
                         save_path="outputs/plots/error_breakdown.html"):
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Error by Noise Level", "Error by Route Type"),
    )

    fig.add_trace(go.Bar(
        x=noise_df["noise_level"], y=noise_df["position_MAE_m"],
        name="MAE (Noise)", marker_color="#1f77b4",
        text=noise_df["position_MAE_m"].round(1), textposition="outside",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=noise_df["noise_level"], y=noise_df["CEP95_m"],
        name="CEP95 (Noise)", marker_color="#d62728",
        text=noise_df["CEP95_m"].round(1), textposition="outside",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=route_df["route_type"], y=route_df["position_MAE_m"],
        name="MAE (Route)", marker_color="#2ca02c",
        text=route_df["position_MAE_m"].round(1), textposition="outside",
    ), row=1, col=2)
    fig.add_trace(go.Bar(
        x=route_df["route_type"], y=route_df["CEP95_m"],
        name="CEP95 (Route)", marker_color="#ff7f0e",
        text=route_df["CEP95_m"].round(1), textposition="outside",
    ), row=1, col=2)

    fig.update_layout(
        title="Model Performance Breakdown — Noise Level & Route Type",
        barmode="group",
        template="plotly_white",
        yaxis_title="Error (meters)",
    )
    fig.write_html(save_path)
    return fig


# ---------------------------------------------------------------------------
# Quick demo using your latest Stage 10 ablation numbers
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ablation_latest = pd.DataFrame({
        "stage": [
            "Transformer (pos only)",
            "+ Magnetic Loss",
            "+ Motion Loss",
            "+ Smoothness Loss",
            "+ Uncertainty",
            "+ EKF (legacy)",
        ],
        "position_MAE_m": [56.27, 61.97, 60.61, 58.78, 60.38, 75.57],
        "position_RMSE_m": [66.48, 74.92, 73.45, 73.86, 72.08, 89.55],
        "median_position_error_m": [47.06, 51.70, 50.78, 45.14, 51.27, 64.64],
        "CEP95_m": [117.30, 152.89, 149.80, 139.47, 143.28, 159.01],
    })

    plot_ablation_performance(ablation_latest)
    print("Saved outputs/plots/ablation_comparison.html")