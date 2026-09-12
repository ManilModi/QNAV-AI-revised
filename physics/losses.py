"""
Stage 6 -- Physics-informed loss terms for the Physics-Informed
Transformer.

Ltotal = lambda1 * L_position
       + lambda2 * L_magnetic
       + lambda3 * L_motion
       + lambda4 * L_smoothness
"""

import torch
import torch.nn as nn

import congif as cfg
from physics.magnetic_forward_model import predicted_field


def position_loss(pred_position, true_position, log_var=None):
    """
    Predicted position vs true position.

    If log_var is provided (Stage 7 uncertainty head), uses a Gaussian
    negative log-likelihood so the model is trained to predict calibrated
    uncertainty jointly with position; otherwise falls back to plain MSE.
    """
    if log_var is None:
        return nn.functional.mse_loss(pred_position, true_position)

    precision = torch.exp(-log_var)
    nll = 0.5 * (precision * (pred_position - true_position) ** 2 + log_var)
    return nll.mean()


def magnetic_consistency_loss(pred_position_physical, measured_field_physical):
    """
    Predicted position -> magnetic forward model -> predicted magnetic
    field -> compare with the measured magnetic field at that time step.

    The raw field values live on a ~45,000 nT scale, so a plain MSE here
    would be many orders of magnitude larger than the position loss
    (which operates on standardized targets) and would dominate the
    combined objective regardless of lambda_magnetic. Normalize by the
    squared field scale so this term is on a comparable footing with the
    other three loss terms before weighting.
    """
    predicted = predicted_field(pred_position_physical)
    field_scale = 45000.0
    normalized_diff = (predicted - measured_field_physical) / field_scale
    return (normalized_diff ** 2).mean()


def motion_consistency_loss(pred_position_physical, dt_s=1.0, max_speed_mps=350.0):
    """
    Ensure consecutive predictions within a batch are physically
    consistent -- i.e. implied velocity between consecutive samples in
    the batch does not exceed a physically plausible vehicle speed.
    (Samples in a batch are shuffled sequence *windows*, so this
    regularizes the magnitude of frame-to-frame displacement rather than
    literal adjacency; combined with the smoothness loss below it
    discourages physically implausible jumps.)
    """
    if pred_position_physical.size(0) < 2:
        return torch.tensor(0.0, device=pred_position_physical.device)

    diffs = pred_position_physical[1:] - pred_position_physical[:-1]
    implied_speed = torch.norm(diffs, dim=1) / dt_s
    violation = torch.clamp(implied_speed - max_speed_mps, min=0.0)
    return (violation ** 2).mean()


def smoothness_loss(pred_position_physical, position_scale_m=200.0):
    """
    Penalize unrealistic position jumps (second-derivative-style).

    pred_position_physical is in metres, where a typical frame-to-frame
    displacement is on the order of tens to a couple hundred metres
    (speed * dt). Normalize by position_scale_m so this term sits on a
    comparable footing with the (standardized-target-scale) position
    loss before weighting -- otherwise, like the magnetic loss above,
    the raw squared-metres magnitude would dominate the combined
    objective regardless of lambda_smoothness.
    """
    if pred_position_physical.size(0) < 3:
        return torch.tensor(0.0, device=pred_position_physical.device)

    first_diff = pred_position_physical[1:] - pred_position_physical[:-1]
    second_diff = (first_diff[1:] - first_diff[:-1]) / position_scale_m
    return (second_diff ** 2).mean()


def physics_informed_total_loss(
    pred_position_scaled,
    true_position_scaled,
    pred_position_physical,
    measured_field_physical,
    log_var=None,
    lambda_position=cfg.LAMBDA_POSITION,
    lambda_magnetic=cfg.LAMBDA_MAGNETIC,
    lambda_motion=cfg.LAMBDA_MOTION,
    lambda_smoothness=cfg.LAMBDA_SMOOTHNESS,
):
    l_position = position_loss(pred_position_scaled, true_position_scaled, log_var)
    l_magnetic = magnetic_consistency_loss(pred_position_physical, measured_field_physical)
    l_motion = motion_consistency_loss(pred_position_physical)
    l_smooth = smoothness_loss(pred_position_physical)

    total = (
        lambda_position * l_position
        + lambda_magnetic * l_magnetic
        + lambda_motion * l_motion
        + lambda_smoothness * l_smooth
    )

    components = {
        "position": float(l_position.detach()),
        "magnetic": float(l_magnetic.detach()),
        "motion": float(l_motion.detach()),
        "smoothness": float(l_smooth.detach()),
        "total": float(total.detach()),
    }

    return total, components
