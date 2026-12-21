"""
Stage 8 -- EKF (Position/Odometry smoothing + Odometry integration).

Supports:
1. ConstantAccelerationEKF (9-state PVA with Joseph-form update + optional
   innovation-based adaptive Q-scaling): reduces turning lag on figure_eight,
   loiter_circle, and sharp reversals on zigzag routes.
2. ConstantVelocityEKF (legacy 6-state PV): kept for comparison.
3. Relative displacement (odometry) integration: integrate_odometry_ekf
   and integrate_odometry_per_mission.
"""

import numpy as np

import congif as cfg


class ConstantAccelerationEKF:
    """
    A 9-state (position, velocity, acceleration per ENU axis) EKF with
    Joseph-form covariance updates and innovation-based adaptive Q-scaling.
    """

    def __init__(
        self,
        dt_s=1.0,
        process_noise=None,
        adaptive=True,
        nis_threshold=7.81,   # chi2.ppf(0.95, df=3)
        max_q_scale=10.0,
    ):
        self.dt = dt_s
        self.base_q = cfg.EKF_PROCESS_NOISE if process_noise is None else process_noise
        self.adaptive = adaptive
        self.nis_threshold = nis_threshold
        self.max_q_scale = max_q_scale
        self.q_scale = 1.0

        # State: [E, N, U, vE, vN, vU, aE, aN, aU]
        self.x = np.zeros(9)
        self.P = np.eye(9) * 100.0

        dt = self.dt
        dt2 = 0.5 * dt * dt
        self.F = np.eye(9)
        for i in range(3):
            self.F[i, i + 3] = dt
            self.F[i, i + 6] = dt2
            self.F[i + 3, i + 6] = dt

        self.Q_base = np.eye(9) * self.base_q
        self.H = np.zeros((3, 9))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self._initialized = False

    def initialize(self, position):
        self.x[:3] = position
        self.x[3:] = 0.0
        self.q_scale = 1.0
        self._initialized = True

    def step(self, measured_position, measurement_variance=None):
        if not self._initialized:
            self.initialize(measured_position)
            return self.x[:3].copy()

        # Predict using scaled process noise
        Q = self.Q_base * self.q_scale
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + Q

        # Measurement noise: use model-predicted variance if available,
        # otherwise a fixed default.
        if measurement_variance is not None and cfg.EKF_USE_MODEL_UNCERTAINTY:
            R = np.diag(np.maximum(measurement_variance, 1e-3))
        else:
            R = np.eye(3) * 5.0

        # Innovation & adaptive Q-scaling check
        y = measured_position - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        S_inv = np.linalg.inv(S)

        if self.adaptive:
            nis = float(y.T @ S_inv @ y)
            if nis > self.nis_threshold:
                # Sharp maneuver / reversal detected -> loosen Q for next step
                ratio = nis / self.nis_threshold
                self.q_scale = float(np.clip(ratio, 1.0, self.max_q_scale))
            else:
                # Smooth motion -> decay q_scale back toward 1.0
                self.q_scale = float(max(1.0, 0.5 * (self.q_scale + 1.0)))

        # Update (Joseph form for numerical stability)
        K = P_pred @ self.H.T @ S_inv
        self.x = x_pred + K @ y
        I_KH = np.eye(9) - K @ self.H
        self.P = I_KH @ P_pred @ I_KH.T + K @ R @ K.T

        return self.x[:3].copy()


class ConstantVelocityEKF:
    """A minimal 6-state (position + velocity, per ENU axis) EKF (legacy)."""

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


def integrate_odometry_ekf(
    pred_deltas,
    initial_position,
    pred_variances=None,
    process_noise=None,
):
    """
    Integrates predicted relative displacements (dPx, dPy, dPz) starting
    from a mission's initial position p0 = [Px_0, Py_0, Pz_0].

    Args:
        pred_deltas: [N, 3] predicted step displacements in meters.
        initial_position: [3,] starting ENU position [Px_0, Py_0, Pz_0].
        pred_variances: optional [N, 3] predicted variances (sigma^2).
        process_noise: base process noise scalar.

    Returns:
        est_positions: [N, 3] reconstructed ENU trajectory in meters.
        est_covariances: [N, 3] per-axis variance at each step.
    """
    q = cfg.EKF_PROCESS_NOISE if process_noise is None else process_noise
    n = len(pred_deltas)
    est_positions = np.zeros((n, 3), dtype=np.float32)
    est_covariances = np.zeros((n, 3), dtype=np.float32)

    state = np.array(initial_position, dtype=np.float32).copy()
    P = np.zeros(3, dtype=np.float32)

    for i in range(n):
        state = state + pred_deltas[i]
        if pred_variances is not None and cfg.EKF_USE_MODEL_UNCERTAINTY:
            Q = np.maximum(pred_variances[i], 1e-3) + q
        else:
            Q = np.full(3, q, dtype=np.float32)
        P = P + Q
        est_positions[i] = state
        est_covariances[i] = P

    return est_positions, est_covariances


def integrate_odometry_per_mission(
    pred_deltas,
    mission_ids,
    initial_positions_by_mission,
    pred_variances=None,
    process_noise=None,
):
    """
    Reconstructs global ENU trajectories mission-by-mission from predicted
    step-wise displacements.

    initial_positions_by_mission: dict mapping mission_id -> [Px_0, Py_0, Pz_0].
    """
    est_positions = np.zeros_like(pred_deltas, dtype=np.float32)

    for mission_id in np.unique(mission_ids):
        mask = mission_ids == mission_id
        var_subset = pred_variances[mask] if pred_variances is not None else None
        p0 = initial_positions_by_mission[mission_id]
        pos_m, _ = integrate_odometry_ekf(
            pred_deltas[mask], p0, var_subset, process_noise=process_noise
        )
        est_positions[mask] = pos_m

    return est_positions


def apply_ekf_to_trajectory(
    positions,
    variances=None,
    dt_s=1.0,
    adaptive=True,
):
    """
    positions: [N, 3] array of per-step Physics-Informed Transformer
    position/displacement estimates (physical units, metres), assumed
    time-ordered.
    variances: optional [N, 3] array of predicted variances (sigma^2).
    Returns smoothed [N, 3] estimates using adaptive ConstantAccelerationEKF.
    """
    ekf = ConstantAccelerationEKF(dt_s=dt_s, adaptive=adaptive)
    smoothed = np.zeros_like(positions)

    for i in range(len(positions)):
        var_i = variances[i] if variances is not None else None
        smoothed[i] = ekf.step(positions[i], var_i)

    return smoothed


def apply_ekf_per_mission(
    positions,
    mission_ids,
    variances=None,
    dt_s=1.0,
    adaptive=True,
):
    """Runs a fresh EKF for each mission so trajectories don't bleed across missions."""
    smoothed = np.zeros_like(positions)

    for mission_id in np.unique(mission_ids):
        mask = mission_ids == mission_id
        var_subset = variances[mask] if variances is not None else None
        smoothed[mask] = apply_ekf_to_trajectory(
            positions[mask], var_subset, dt_s, adaptive=adaptive
        )

    return smoothed