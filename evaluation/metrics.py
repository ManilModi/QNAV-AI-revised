"""
Stage 11 -- Metrics.

Primary: Position MAE / RMSE, Median Position Error, 95th Percentile
Error, Maximum Error, Horizontal Error, Vertical Error.
Additional: CEP50, CEP95.
Uncertainty: NLL, Coverage, Calibration.
Efficiency: Inference time, Parameter count, Model size.
"""

import time

import numpy as np
import torch


def position_errors(y_true, y_pred):
    """y_true, y_pred: [N, 3] arrays in physical units (metres), ENU."""
    diff = y_true - y_pred
    error_3d = np.linalg.norm(diff, axis=1)
    horizontal_error = np.linalg.norm(diff[:, :2], axis=1)
    vertical_error = np.abs(diff[:, 2])
    return error_3d, horizontal_error, vertical_error


def primary_metrics(y_true, y_pred):
    error_3d, horizontal_error, vertical_error = position_errors(y_true, y_pred)

    return {
        "position_MAE_m": float(np.mean(error_3d)),
        "position_RMSE_m": float(np.sqrt(np.mean(error_3d ** 2))),
        "median_position_error_m": float(np.median(error_3d)),
        "p95_position_error_m": float(np.percentile(error_3d, 95)),
        "max_position_error_m": float(np.max(error_3d)),
        "horizontal_error_MAE_m": float(np.mean(horizontal_error)),
        "vertical_error_MAE_m": float(np.mean(vertical_error)),
        "CEP50_m": float(np.percentile(horizontal_error, 50)),
        "CEP95_m": float(np.percentile(horizontal_error, 95)),
    }


def uncertainty_metrics(y_true, y_pred, variance):
    """
    variance: [N, 3] predicted sigma^2 per axis.
    NLL: Gaussian negative log-likelihood.
    Coverage: fraction of true values within predicted 95% interval.
    Calibration: |coverage - 0.95| (lower is better).
    """
    variance = np.clip(variance, 1e-6, None)
    diff = y_true - y_pred

    nll = 0.5 * (np.log(2 * np.pi * variance) + (diff ** 2) / variance)
    nll = float(np.mean(nll))

    sigma = np.sqrt(variance)
    within_interval = np.abs(diff) <= 1.96 * sigma
    coverage = float(np.mean(within_interval))
    calibration_error = float(abs(coverage - 0.95))

    return {
        "NLL": nll,
        "coverage_95": coverage,
        "calibration_error": calibration_error,
    }


def efficiency_metrics(model, sample_input):
    param_count = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        for _ in range(20):
            _ = model(sample_input)
        elapsed = time.perf_counter() - start

    inference_time_ms = (elapsed / 20) * 1000.0 / sample_input.shape[0]

    return {
        "parameter_count": int(param_count),
        "model_size_MB": float(model_size_mb),
        "inference_time_ms_per_sample": float(inference_time_ms),
    }
