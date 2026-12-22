"""
Stage 8 -- Adaptive 9-State Constant-Acceleration EKF + Odometry integration.
"""

import numpy as np

import congif as cfg


class ConstantAccelerationEKF:
    """
    9-state (E, N, U, vE, vN, vU, aE, aN, aU) EKF with Joseph-form covariance
    updates and dual-gated adaptive Q-scaling (NIS + raw innovation norm).
    """

    def __init__(
        self,
        dt_s=1.0,
        process_noise=None,
        adaptive=None,
        nis_threshold=None,
        innov_norm_threshold=None,
        max_q_scale=None,
    ):
        self.dt = dt_s
        self.base_q = cfg.EKF_PROCESS_NOISE if process_noise is None else process_noise
        self.adaptive = cfg.EKF_ADAPTIVE if adaptive is None else adaptive
        self.nis_threshold = (
            cfg.EKF_NIS_THRESHOLD if nis_threshold is None else nis_threshold
        )
        self.innov_norm_threshold = (
            cfg.EKF_INNOV_NORM_THRESHOLD
            if innov_norm_threshold is None
            else innov_norm_threshold
        )
        self.max_q_scale = cfg.EKF_MAX_Q_SCALE if max_q_scale is None else max_q_scale
        self.q_scale = 1.0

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

        # Predict with adaptive Q
        Q = self.Q_base * self.q_scale
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + Q

        if measurement_variance is not None and cfg.EKF_USE_MODEL_UNCERTAINTY:
            R = np.diag(np.maximum(measurement_variance, 1e-3))
        else:
            R = np.eye(3) * 5.0

        y = measured_position - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        S_inv = np.linalg.inv(S)

        if self.adaptive:
            nis = float(y.T @ S_inv @ y)
            innov_norm = float(np.linalg.norm(y))
            if nis > self.nis_threshold or innov_norm > self.innov_norm_threshold:
                ratio = max(
                    nis / self.nis_threshold,
                    (innov_norm / self.innov_norm_threshold) ** 2,
                )
                self.q_scale = float(np.clip(ratio, 1.0, self.max_q_scale))
            else:
                self.q_scale = float(max(1.0, 0.5 * (self.q_scale + 1.0)))

        # Joseph-form update
        K = P_pred @ self.H.T @ S_inv
        self.x = x_pred + K @ y
        I_KH = np.eye(9) - K @ self.H
        self.P = I_KH @ P_pred @ I_KH.T + K @ R @ K.T

        return self.x[:3].copy()


def integrate_odometry_ekf(pred_deltas, initial_position, pred_variances=None, process_noise=None):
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
    pred_deltas, mission_ids, initial_positions_by_mission, pred_variances=None, process_noise=None
):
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


def apply_ekf_to_trajectory(positions, variances=None, dt_s=1.0, adaptive=None):
    ekf = ConstantAccelerationEKF(dt_s=dt_s, adaptive=adaptive)
    smoothed = np.zeros_like(positions)
    for i in range(len(positions)):
        var_i = variances[i] if variances is not None else None
        smoothed[i] = ekf.step(positions[i], var_i)
    return smoothed


def apply_ekf_per_mission(positions, mission_ids, variances=None, dt_s=1.0, adaptive=None):
    smoothed = np.zeros_like(positions)
    for mission_id in np.unique(mission_ids):
        mask = mission_ids == mission_id
        var_subset = variances[mask] if variances is not None else None
        smoothed[mask] = apply_ekf_to_trajectory(
            positions[mask], var_subset, dt_s, adaptive=adaptive
        )
    return smoothed