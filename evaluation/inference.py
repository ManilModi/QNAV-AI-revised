"""Shared inference helpers: run a model over windowed data and return
predictions (and uncertainty, where available) in physical units."""

import numpy as np
import torch

import congif as cfg


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_baseline(model, X, target_scaler, batch_size=256):
    """For BiLSTM / plain Temporal Transformer (no uncertainty head)."""
    device = _device()
    model.to(device)
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)

    preds_scaled = np.concatenate(preds, axis=0)
    preds_physical = preds_scaled * target_scaler.scale_ + target_scaler.mean_
    return preds_physical


def predict_physics_informed(model, X, target_scaler, batch_size=256):
    """
    For the Physics-Informed Transformer. Returns (positions_physical,
    variance_physical) where variance_physical is None if the model was
    not built with an uncertainty head.
    """
    device = _device()
    model.to(device)
    model.eval()

    positions, log_vars = [], []
    has_uncertainty = model.predict_uncertainty

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            pred_scaled, log_var = model(xb)
            positions.append(pred_scaled.cpu().numpy())
            if has_uncertainty:
                log_vars.append(log_var.cpu().numpy())

    positions_scaled = np.concatenate(positions, axis=0)
    positions_physical = positions_scaled * target_scaler.scale_ + target_scaler.mean_

    if not has_uncertainty:
        return positions_physical, None

    log_var_scaled = np.concatenate(log_vars, axis=0)
    # Var in physical units = Var in scaled units * scale^2 (linear rescale)
    variance_physical = np.exp(log_var_scaled) * (target_scaler.scale_ ** 2)

    return positions_physical, variance_physical
