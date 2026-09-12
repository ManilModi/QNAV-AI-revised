"""
Stage 12 -- Final QNAV integration.

Python DL pipeline -> trained Physics Transformer -> prediction JSON ->
QNAV dashboard.

The exported JSON gives the dashboard everything it needs to render:
actual trajectory, predicted trajectory, position error, noise
condition, predicted uncertainty and model performance -- one record
per time-step, plus a summary block.
"""

import json
import os

import numpy as np

import congif as cfg
from evaluation.metrics import position_errors, primary_metrics


def export_qnav_dashboard(
    y_true,
    y_pred,
    variance,
    mission_ids,
    times,
    noise_levels,
    route_types,
    model_metrics,
    path=cfg.QNAV_EXPORT_PATH,
    model_comparison=None,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    error_3d, horizontal_error, vertical_error = position_errors(y_true, y_pred)

    sigma = np.sqrt(variance) if variance is not None else None

    trajectory = []
    for i in range(len(y_true)):
        point = {
            "mission_id": int(mission_ids[i]),
            "time_s": float(times[i]),
            "actual_E_m": float(y_true[i, 0]),
            "actual_N_m": float(y_true[i, 1]),
            "actual_U_m": float(y_true[i, 2]),
            "predicted_E_m": float(y_pred[i, 0]),
            "predicted_N_m": float(y_pred[i, 1]),
            "predicted_U_m": float(y_pred[i, 2]),
            "position_error_3d_m": float(error_3d[i]),
            "horizontal_error_m": float(horizontal_error[i]),
            "vertical_error_m": float(vertical_error[i]),
            "noise_condition": str(noise_levels[i]),
            "route_type": str(route_types[i]),
        }

        if sigma is not None:
            point["predicted_uncertainty_E_m"] = float(sigma[i, 0])
            point["predicted_uncertainty_N_m"] = float(sigma[i, 1])
            point["predicted_uncertainty_U_m"] = float(sigma[i, 2])

        trajectory.append(point)

    trajectory.sort(key=lambda p: (p["mission_id"], p["time_s"]))

    payload = {
        "model_performance": model_metrics,
        "trajectory": trajectory,
    }

    # Stage-9 style model-vs-model comparison table (BiLSTM / Transformer /
    # Physics-Informed Transformer / +Uncertainty / +EKF), if supplied --
    # this is what drives the "model upgrade" comparison chart on the
    # dashboard, separate from the single best trajectory above.
    if model_comparison is not None:
        if hasattr(model_comparison, "to_dict"):
            payload["model_comparison"] = model_comparison.to_dict(orient="records")
        else:
            payload["model_comparison"] = model_comparison

    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[export_qnav_dashboard] wrote {len(trajectory)} points -> {path}")

    return payload