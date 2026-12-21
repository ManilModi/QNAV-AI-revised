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
    Predicted displacement/position vs true displacement/position.
    Uses Smooth L1 (Huber) loss so rare extreme-noise spikes don't
    skew gradients while staying quadratic near zero.
    """
    return nn.functional.smooth_l1_loss(pred_position, true_position, beta=1.0)


def magnetic_consistency_loss(
    pred_position_physical,
    measured_field_physical,
    prev_position_physical=None,
):
    """
    Predicted position (or prev_pos + pred_delta in odometry mode) ->
    magnetic forward model -> predicted magnetic field -> compare with
    the measured magnetic field at that time step.

    Uses Smooth L1 (Huber) loss to prevent extreme outliers from the
    forward model from exploding gradients.
    """
    if prev_position_physical is not None:
        query_position = prev_position_physical + pred_position_physical
    else:
        query_position = pred_position_physical

    predicted = predicted_field(query_position)
    field_scale = 45000.0
    normalized_diff = (predicted - measured_field_physical) / field_scale
    return nn.functional.smooth_l1_loss(
        normalized_diff,
        torch.zeros_like(normalized_diff),
        beta=1.0,
    )


def motion_consistency_loss(pred_position_physical, dt_s=1.0, max_speed_mps=350.0):
    """
    Ensure consecutive predictions within a batch are physically
    consistent. Normalized by max_speed_mps so mission-boundary jumps
    stay bounded instead of producing 10^8+ spikes.
    """
    if pred_position_physical.size(0) < 2:
        return torch.tensor(0.0, device=pred_position_physical.device)

    diffs = pred_position_physical[1:] - pred_position_physical[:-1]
    implied_speed = torch.norm(diffs, dim=1) / dt_s
    violation = torch.clamp((implied_speed - max_speed_mps) / max_speed_mps, min=0.0)
    return (violation ** 2).mean()


def smoothness_loss(pred_position_physical, position_scale_m=200.0):
    """
    Penalize unrealistic position jumps (second-derivative-style),
    normalized by position_scale_m.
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
    prev_position_physical=None,
    lambda_position=cfg.LAMBDA_POSITION,
    lambda_magnetic=cfg.LAMBDA_MAGNETIC,
    lambda_motion=cfg.LAMBDA_MOTION,
    lambda_smoothness=cfg.LAMBDA_SMOOTHNESS,
):
    l_position = position_loss(pred_position_scaled, true_position_scaled, log_var)
    l_magnetic = magnetic_consistency_loss(
        pred_position_physical,
        measured_field_physical,
        prev_position_physical=prev_position_physical,
    )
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