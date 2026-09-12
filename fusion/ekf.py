"""
Stage 8 -- Optional EKF.

Physics-Informed Transformer -> (position, uncertainty) -> EKF ->
smoothed position.

The EKF is an *integration layer*, not the main AI contribution: it
takes the network's per-step position estimate and its predicted
uncertainty (when available) and fuses them over time with a simple
constant-velocity process model to produce a smoothed trajectory.
"""

import numpy as np

import congif as cfg


class ConstantVelocityEKF:
    """A minimal 6-state (position + velocity, per ENU axis) EKF."""

    def __init__(self, dt_s=1.0, process_noise=None):
        self.dt = dt_s
        q = cfg.EKF_PROCESS_NOISE if process_noise is None else process_noise

        # State: [E, N, U, vE, vN, vU]
        self.x = np.zeros(6)
        self.P = np.eye(6) * 100.0

        self.F = np.eye(6)
        for i in range(3):
            self.F[i, i + 3] = self.dt

        self.Q = np.eye(6) * q
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self._initialized = False

    def initialize(self, position):
        self.x[:3] = position
        self.x[3:] = 0.0
        self._initialized = True

    def step(self, measured_position, measurement_variance=None):
        if not self._initialized:
            self.initialize(measured_position)
            return self.x[:3].copy()

        # Predict
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Measurement noise: use model-predicted variance if available,
        # otherwise a fixed default.
        if measurement_variance is not None and cfg.EKF_USE_MODEL_UNCERTAINTY:
            R = np.diag(np.maximum(measurement_variance, 1e-3))
        else:
            R = np.eye(3) * 5.0

        # Update
        y = measured_position - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x = x_pred + K @ y
        self.P = (np.eye(6) - K @ self.H) @ P_pred

        return self.x[:3].copy()


def apply_ekf_to_trajectory(positions, variances=None, dt_s=1.0):
    """
    positions: [N, 3] array of per-step Physics-Informed Transformer
    position estimates (physical units, metres), assumed time-ordered.
    variances: optional [N, 3] array of predicted variances (sigma^2).
    Returns smoothed [N, 3] positions.
    """
    ekf = ConstantVelocityEKF(dt_s=dt_s)
    smoothed = np.zeros_like(positions)

    for i in range(len(positions)):
        var_i = variances[i] if variances is not None else None
        smoothed[i] = ekf.step(positions[i], var_i)

    return smoothed


def apply_ekf_per_mission(positions, mission_ids, variances=None, dt_s=1.0):
    """Runs a fresh EKF for each mission so trajectories don't bleed across missions."""
    smoothed = np.zeros_like(positions)

    for mission_id in np.unique(mission_ids):
        mask = mission_ids == mission_id
        var_subset = variances[mask] if variances is not None else None
        smoothed[mask] = apply_ekf_to_trajectory(positions[mask], var_subset, dt_s)

    return smoothed
