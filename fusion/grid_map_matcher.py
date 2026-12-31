"""
Grid-based Geomagnetic Map Matcher for QNAV-AI.

Builds a reference grid of geomagnetic nodes with configurable edge spacing
(e.g., 500m, 250m, 100m, 50m, 25m), fuses per-step ensemble odometry predictions
(dPx_m, dPy_m, dPz_m) with measured magnetic vectors (Bx, By, Bz, B_total) via
either:
- Local Bayesian greedy centroid snapping (match_mission_on_grid)
- Lightweight SIR Particle Filter (match_mission_particle_filter)

and evaluates end-to-end WGS-84 geodetic FDE (% of distance traveled).
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from evaluation.geodetic_metrics import (
    DEFAULT_REF_ALT_M,
    DEFAULT_REF_LAT_DEG,
    DEFAULT_REF_LON_DEG,
    enu_to_geodetic,
    evaluate_geodetic_missions,
)


class GeomagneticGridMap:
    """
    2D ENU geomagnetic reference grid with configurable node spacing (edge_m).
    Each node stores its local (E, N), WGS-84 (lat, lon), and reference
    magnetic field vector [Bx, By, Bz, B_total] in nT.
    """

    def __init__(
        self,
        east_bounds,
        north_bounds,
        edge_m,
        mag_field_fn,
        lat0_deg=DEFAULT_REF_LAT_DEG,
        lon0_deg=DEFAULT_REF_LON_DEG,
        alt0_m=DEFAULT_REF_ALT_M,
    ):
        self.edge_m = float(edge_m)
        e_min, e_max = east_bounds
        n_min, n_max = north_bounds

        self.e_axis = np.arange(e_min, e_max + self.edge_m, self.edge_m, dtype=np.float64)
        self.n_axis = np.arange(n_min, n_max + self.edge_m, self.edge_m, dtype=np.float64)
        EE, NN = np.meshgrid(self.e_axis, self.n_axis, indexing="xy")

        self.node_e = EE.ravel()
        self.node_n = NN.ravel()
        self.node_xy = np.column_stack([self.node_e, self.node_n])

        # Reference magnetic values at every grid node: [N_nodes, 4]
        self.node_mag = np.asarray(
            mag_field_fn(self.node_e, self.node_n), dtype=np.float64
        )
        # Reshape into 2D grid [ny, nx, 4] for fast O(1) bilinear interpolation
        self.mag_grid_2d = self.node_mag.reshape(len(self.n_axis), len(self.e_axis), -1)

        self.node_lat, self.node_lon, _ = enu_to_geodetic(
            self.node_e,
            self.node_n,
            np.zeros_like(self.node_e),
            lat0_deg,
            lon0_deg,
            alt0_m,
        )

        # KDTree for fast local radius & nearest-neighbor queries
        self.tree = cKDTree(self.node_xy)

    @property
    def num_nodes(self):
        return int(len(self.node_e))

    def query_radius(self, xy, radius_m):
        """Returns indices of all grid nodes within radius_m of xy=[E, N]."""
        return self.tree.query_ball_point(xy, r=radius_m)

    def interpolate_bilinear(self, xy):
        """
        Vectorized bilinear interpolation of [Bx, By, Bz, B_total] at continuous
        2D ENU coordinates xy=[N, 2].

        Returns:
          mag_interp: [N, 4] interpolated magnetic vectors
          out_of_bounds: [N] boolean mask (True if outside grid bounds)
        """
        xy = np.asarray(xy, dtype=np.float64)
        e0, n0 = self.e_axis[0], self.n_axis[0]
        nx, ny = len(self.e_axis), len(self.n_axis)

        # Continuous grid indices
        fx = (xy[:, 0] - e0) / self.edge_m
        fy = (xy[:, 1] - n0) / self.edge_m

        out_of_bounds = (fx < 0.0) | (fx >= nx - 1) | (fy < 0.0) | (fy >= ny - 1)

        # Clamp for safe indexing
        fx_c = np.clip(fx, 0.0, nx - 1.0 - 1e-9)
        fy_c = np.clip(fy, 0.0, ny - 1.0 - 1e-9)

        ix = np.floor(fx_c).astype(np.int64)
        iy = np.floor(fy_c).astype(np.int64)
        dx = (fx_c - ix)[:, None]
        dy = (fy_c - iy)[:, None]

        q00 = self.mag_grid_2d[iy, ix]
        q10 = self.mag_grid_2d[iy, ix + 1]
        q01 = self.mag_grid_2d[iy + 1, ix]
        q11 = self.mag_grid_2d[iy + 1, ix + 1]

        mag_interp = (
            q00 * (1.0 - dx) * (1.0 - dy)
            + q10 * dx * (1.0 - dy)
            + q01 * (1.0 - dx) * dy
            + q11 * dx * dy
        )
        return mag_interp, out_of_bounds


def build_grid_from_dataframe(
    ref_df,
    edge_m,
    mag_cols=("Bx_meas_nT", "By_meas_nT", "Bz_meas_nT", "B_total_meas_nT"),
    pos_cols=("Px_m", "Py_m"),
    pad_m=1000.0,
    lat0_deg=DEFAULT_REF_LAT_DEG,
    lon0_deg=DEFAULT_REF_LON_DEG,
    alt0_m=DEFAULT_REF_ALT_M,
):
    """
    Fits a smooth local geomagnetic reference field from a reference DataFrame
    using inverse-distance weighting onto a uniform grid of edge spacing `edge_m`.
    """
    pts = ref_df[list(pos_cols)].values.astype(np.float64)
    vals = ref_df[list(mag_cols)].values.astype(np.float64)
    ref_tree = cKDTree(pts)

    e_bounds = (pts[:, 0].min() - pad_m, pts[:, 0].max() + pad_m)
    n_bounds = (pts[:, 1].min() - pad_m, pts[:, 1].max() + pad_m)

    def _idw_field(e, n, k=8):
        query_xy = np.column_stack([e, n])
        dists, idxs = ref_tree.query(query_xy, k=min(k, len(pts)))
        dists = np.maximum(dists, 1e-6)
        weights = 1.0 / (dists ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        return np.einsum("ij,ijk->ik", weights, vals[idxs])

    return GeomagneticGridMap(
        east_bounds=e_bounds,
        north_bounds=n_bounds,
        edge_m=edge_m,
        mag_field_fn=_idw_field,
        lat0_deg=lat0_deg,
        lon0_deg=lon0_deg,
        alt0_m=alt0_m,
    )


def match_mission_on_grid(
    grid: GeomagneticGridMap,
    d_pred_enu: np.ndarray,
    mag_meas: np.ndarray,
    p0_enu: np.ndarray = None,
    search_radius_m: float = 350.0,
    sigma_odom_m: float = 60.0,
    sigma_mag_nT: float = 35.0,
    alpha_snap: float = 0.65,
):
    """
    Fuses a single mission's per-step ENU odometry predictions with the
    geomagnetic grid map using a local Bayesian greedy centroid update.

    Returns:
      p_est_enu: [T, 3] bounded global ENU trajectory
      d_est_enu: [T, 3] equivalent step displacements (for geodetic_metrics)
    """
    T = len(d_pred_enu)
    p_est = np.zeros((T, 3), dtype=np.float64)
    p0 = np.zeros(3, dtype=np.float64) if p0_enu is None else np.asarray(p0_enu, dtype=np.float64)
    p_curr = p0.copy()

    effective_radius = max(search_radius_m, 1.5 * grid.edge_m)
    inv_2_odom = 0.5 / (sigma_odom_m ** 2)
    inv_2_mag = 0.5 / (sigma_mag_nT ** 2)

    for t in range(T):
        # 1. Odometry prediction step
        p_hat = p_curr + d_pred_enu[t]

        # 2. Local grid node lookup
        idxs = grid.query_radius(p_hat[:2], radius_m=effective_radius)

        if len(idxs) > 0:
            node_xy = grid.node_xy[idxs]
            node_b = grid.node_mag[idxs]

            dist_sq = np.sum((node_xy - p_hat[:2]) ** 2, axis=1)
            mag_sq = np.sum((node_b - mag_meas[t]) ** 2, axis=1)

            log_w = -inv_2_odom * dist_sq - inv_2_mag * mag_sq
            log_w -= np.max(log_w)
            w = np.exp(log_w)
            w_sum = np.sum(w)

            if w_sum > 1e-12:
                w /= w_sum
                p_fix_xy = np.sum(node_xy * w[:, None], axis=0)
                p_hat[:2] = (1.0 - alpha_snap) * p_hat[:2] + alpha_snap * p_fix_xy

        p_curr = p_hat
        p_est[t] = p_curr

    d_est = np.vstack([p_est[0] - p0, np.diff(p_est, axis=0)])
    return p_est, d_est


def _systematic_resample(weights, rng):
    """Low-variance O(N) systematic resampling."""
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def match_mission_particle_filter(
    grid: GeomagneticGridMap,
    d_pred_enu: np.ndarray,
    mag_meas: np.ndarray,
    p0_enu: np.ndarray = None,
    num_particles: int = 300,
    sigma_odom_m: float = 35.0,
    sigma_mag_nT: float = 25.0,
    scale_jitter_std: float = 0.35,
    resample_ratio: float = 0.5,
    init_spread_m: float = 15.0,
    seed: int = 42,
):
    """
    Lightweight SIR (Sequential Importance Resampling) Particle Filter on the
    geomagnetic reference grid. Keeps multi-modal hypotheses alive across
    ambiguous magnetic regions instead of greedy single-step snapping.
    """
    rng = np.random.default_rng(seed)
    T = len(d_pred_enu)

    p0 = np.zeros(3, dtype=np.float64) if p0_enu is None else np.asarray(p0_enu, dtype=np.float64)
    particles_xy = p0[:2][None, :] + rng.normal(0.0, init_spread_m, size=(num_particles, 2))
    weights = np.full(num_particles, 1.0 / num_particles, dtype=np.float64)

    p_est = np.zeros((T, 3), dtype=np.float64)
    z_curr = float(p0[2])
    inv_2_mag = 0.5 / (sigma_mag_nT ** 2)
    neff_thresh = resample_ratio * num_particles

    for t in range(T):
        # 1. Predict: propagate with both additive noise AND scale uncertainty
        #    (covers biased/overshooting odometry like Mission 8)
        scale_jitter = rng.normal(1.0, scale_jitter_std, size=(num_particles, 1))
        particles_xy += (
            d_pred_enu[t, :2][None, :] * scale_jitter
            + rng.normal(0.0, sigma_odom_m, size=(num_particles, 2))
        )
        z_curr += float(d_pred_enu[t, 2])

        # 2. Weight: continuous bilinear interpolation likelihood
        node_b, out_of_bounds = grid.interpolate_bilinear(particles_xy)
        mag_sq = np.sum((node_b - mag_meas[t]) ** 2, axis=1)

        log_w = np.log(np.maximum(weights, 1e-300)) - inv_2_mag * mag_sq
        log_w[out_of_bounds] -= 100.0  # kill particles that drift off the map
        log_w -= np.max(log_w)
        w_new = np.exp(log_w)
        w_sum = np.sum(w_new)

        if w_sum > 1e-15:
            weights = w_new / w_sum
        else:
            weights.fill(1.0 / num_particles)

        # 3. Estimate: weighted mean across all particles
        p_est[t, 0] = np.sum(weights * particles_xy[:, 0])
        p_est[t, 1] = np.sum(weights * particles_xy[:, 1])
        p_est[t, 2] = z_curr

        # 4. Resample only when N_eff drops below threshold
        n_eff = 1.0 / np.sum(weights ** 2)
        if n_eff < neff_thresh:
            resample_idx = _systematic_resample(weights, rng)
            particles_xy = particles_xy[resample_idx]
            weights.fill(1.0 / num_particles)

    d_est = np.vstack([p_est[0] - p0, np.diff(p_est, axis=0)])
    return p_est, d_est


def evaluate_grid_resolution_sweep(
    d_true_enu,
    d_pred_enu,
    mag_meas,
    mission_ids,
    edge_spacings_m=(500.0, 250.0, 100.0, 50.0),
    mag_field_fn=None,
    search_radius_m=350.0,
    sigma_odom_m=60.0,
    sigma_mag_nT=35.0,
    alpha_snap=0.65,
):
    """
    Runs end-to-end geodetic evaluation for pure odometry (no grid) and for
    each geomagnetic grid spacing in `edge_spacings_m` using greedy snapping.
    """
    d_true_enu = np.asarray(d_true_enu, dtype=np.float64)
    d_pred_enu = np.asarray(d_pred_enu, dtype=np.float64)
    mag_meas = np.asarray(mag_meas, dtype=np.float64)
    mission_ids = np.asarray(mission_ids)

    rows = []

    _, base_summary, _ = evaluate_geodetic_missions(
        d_true_enu=d_true_enu,
        d_pred_enu=d_pred_enu,
        mission_ids=mission_ids,
    )
    base_summary["grid_edge_m"] = "None (Pure Odometry)"
    base_summary["num_nodes_per_mission"] = 0
    rows.append(base_summary)

    for edge_m in edge_spacings_m:
        d_fused_all = np.zeros_like(d_pred_enu)
        node_counts = []

        for mid in np.unique(mission_ids):
            mask = mission_ids == mid
            dt = d_true_enu[mask]
            dp = d_pred_enu[mask]
            mm = mag_meas[mask]

            p_true = np.cumsum(dt, axis=0)
            pad = max(1000.0, 2.0 * edge_m)
            e_bounds = (p_true[:, 0].min() - pad, p_true[:, 0].max() + pad)
            n_bounds = (p_true[:, 1].min() - pad, p_true[:, 1].max() + pad)

            if mag_field_fn is not None:
                field_fn = mag_field_fn
            else:
                ref_tree = cKDTree(p_true[:, :2])

                def field_fn(e, n, _tree=ref_tree, _mm=mm):
                    dists, idxs = _tree.query(np.column_stack([e, n]), k=min(5, len(_mm)))
                    dists = np.maximum(dists, 1e-6)
                    w = 1.0 / (dists ** 2)
                    w /= w.sum(axis=1, keepdims=True)
                    return np.einsum("ij,ijk->ik", w, _mm[idxs])

            grid = GeomagneticGridMap(e_bounds, n_bounds, edge_m=edge_m, mag_field_fn=field_fn)
            node_counts.append(grid.num_nodes)

            _, d_est = match_mission_on_grid(
                grid=grid,
                d_pred_enu=dp,
                mag_meas=mm,
                search_radius_m=search_radius_m,
                sigma_odom_m=sigma_odom_m,
                sigma_mag_nT=sigma_mag_nT,
                alpha_snap=alpha_snap,
            )
            d_fused_all[mask] = d_est

        _, summary, _ = evaluate_geodetic_missions(
            d_true_enu=d_true_enu,
            d_pred_enu=d_fused_all,
            mission_ids=mission_ids,
        )
        summary["grid_edge_m"] = f"{int(edge_m)} m"
        summary["num_nodes_per_mission"] = int(np.mean(node_counts))
        rows.append(summary)

    cols = [
        "grid_edge_m",
        "num_nodes_per_mission",
        "median_FDE_3D_m",
        "median_FDE_pct_dist",
        "mean_FDE_3D_m",
        "mean_FDE_pct_dist",
        "mean_ATE_MAE_m",
        "mean_CEP50_m",
        "mean_CEP95_m",
        "worst_mission_FDE_m",
    ]
    return pd.DataFrame(rows)[cols]


def compare_greedy_vs_pf(
    d_true_enu,
    d_pred_enu,
    mag_meas,
    mission_ids,
    edge_m=100.0,
    num_particles=300,
    sigma_odom_m=35.0,
    sigma_mag_nT=25.0,
):
    """
    Compares Pure Odometry, Greedy Grid Snapper (baseline 1.65% median FDE),
    and the SIR Particle Filter at a fixed geomagnetic grid spacing.
    """
    d_true_enu = np.asarray(d_true_enu, dtype=np.float64)
    d_pred_enu = np.asarray(d_pred_enu, dtype=np.float64)
    mag_meas = np.asarray(mag_meas, dtype=np.float64)
    mission_ids = np.asarray(mission_ids)

    d_greedy_all = np.zeros_like(d_pred_enu)
    d_pf_all = np.zeros_like(d_pred_enu)

    for mid in np.unique(mission_ids):
        mask = mission_ids == mid
        dt, dp, mm = d_true_enu[mask], d_pred_enu[mask], mag_meas[mask]

        p_true = np.cumsum(dt, axis=0)
        pad = max(1000.0, 2.0 * edge_m)
        e_bounds = (p_true[:, 0].min() - pad, p_true[:, 0].max() + pad)
        n_bounds = (p_true[:, 1].min() - pad, p_true[:, 1].max() + pad)

        ref_tree = cKDTree(p_true[:, :2])

        def _field_fn(e, n, _tree=ref_tree, _mm=mm):
            dists, idxs = _tree.query(np.column_stack([e, n]), k=min(5, len(_mm)))
            dists = np.maximum(dists, 1e-6)
            w = 1.0 / (dists ** 2)
            w /= w.sum(axis=1, keepdims=True)
            return np.einsum("ij,ijk->ik", w, _mm[idxs])

        grid = GeomagneticGridMap(e_bounds, n_bounds, edge_m=edge_m, mag_field_fn=_field_fn)

        _, d_greedy_all[mask] = match_mission_on_grid(
            grid=grid, d_pred_enu=dp, mag_meas=mm
        )
        _, d_pf_all[mask] = match_mission_particle_filter(
            grid=grid,
            d_pred_enu=dp,
            mag_meas=mm,
            num_particles=num_particles,
            sigma_odom_m=sigma_odom_m,
            sigma_mag_nT=sigma_mag_nT,
        )

    rows = []
    for label, d_est in [
        ("None (Pure Odometry)", d_pred_enu),
        (f"Greedy Snapper ({int(edge_m)} m)", d_greedy_all),
        (f"SIR Particle Filter ({int(edge_m)} m, N={num_particles})", d_pf_all),
    ]:
        _, s, _ = evaluate_geodetic_missions(d_true_enu, d_est, mission_ids)
        s["method"] = label
        rows.append(s)

    cols = [
        "method",
        "median_FDE_3D_m",
        "median_FDE_pct_dist",
        "mean_FDE_3D_m",
        "mean_FDE_pct_dist",
        "mean_ATE_MAE_m",
        "mean_CEP50_m",
        "mean_CEP95_m",
        "worst_mission_FDE_m",
    ]
    return pd.DataFrame(rows)[cols]


def compare_all_matchers(
    d_true_enu,
    d_pred_enu,
    mag_meas,
    mission_ids,
    ppo_policy=None,
    alt_m=None,
    edge_m=50.0,
    num_particles=500,
    sigma_odom_m=60.0,
    sigma_mag_nT=20.0,
):
    """
    Compares Pure Odometry, Greedy Snapper, Fixed SIR Particle Filter, and
    (optionally) PPO-Adaptive SIR Particle Filter on the same grid.
    """
    from fusion.ppo_pf_tuner import match_mission_ppo_pf

    d_true_enu = np.asarray(d_true_enu, dtype=np.float64)
    d_pred_enu = np.asarray(d_pred_enu, dtype=np.float64)
    mag_meas = np.asarray(mag_meas, dtype=np.float64)
    mission_ids = np.asarray(mission_ids)
    alt_arr = None if alt_m is None else np.asarray(alt_m, dtype=np.float64)

    d_greedy = np.zeros_like(d_pred_enu)
    d_pf = np.zeros_like(d_pred_enu)
    d_ppo = np.zeros_like(d_pred_enu) if ppo_policy is not None else None

    for mid in np.unique(mission_ids):
        mask = mission_ids == mid
        dt, dp, mm = d_true_enu[mask], d_pred_enu[mask], mag_meas[mask]
        am = alt_arr[mask] if alt_arr is not None else None
        p_true = np.cumsum(dt, axis=0)
        pad = max(1000.0, 2.0 * edge_m)
        e_bounds = (p_true[:, 0].min() - pad, p_true[:, 0].max() + pad)
        n_bounds = (p_true[:, 1].min() - pad, p_true[:, 1].max() + pad)

        ref_tree = cKDTree(p_true[:, :2])

        def _field_fn(e, n, _tree=ref_tree, _mm=mm):
            dists, idxs = _tree.query(np.column_stack([e, n]), k=min(5, len(_mm)))
            dists = np.maximum(dists, 1e-6)
            w = 1.0 / (dists ** 2)
            w /= w.sum(axis=1, keepdims=True)
            return np.einsum("ij,ijk->ik", w, _mm[idxs])

        grid = GeomagneticGridMap(e_bounds, n_bounds, edge_m=edge_m, mag_field_fn=_field_fn)

        _, d_greedy[mask] = match_mission_on_grid(grid, dp, mm)
        _, d_pf[mask] = match_mission_particle_filter(
            grid,
            dp,
            mm,
            num_particles=num_particles,
            sigma_odom_m=sigma_odom_m,
            sigma_mag_nT=sigma_mag_nT,
        )
        if ppo_policy is not None:
            _, d_ppo[mask] = match_mission_ppo_pf(
                grid, dp, mm, policy=ppo_policy, num_particles=num_particles,
            )

    candidates = [
        ("None (Pure Odometry)", d_pred_enu),
        (f"Greedy Snapper ({int(edge_m)} m)", d_greedy),
        (f"Fixed SIR PF ({int(edge_m)} m, N={num_particles})", d_pf),
    ]
    if ppo_policy is not None:
        candidates.append((f"PPO-Adaptive SIR PF ({int(edge_m)} m, N={num_particles})", d_ppo))

    rows = []
    for label, d_est in candidates:
        _, s, _ = evaluate_geodetic_missions(d_true_enu, d_est, mission_ids)
        s["method"] = label
        rows.append(s)

    cols = [
        "method",
        "median_FDE_3D_m",
        "median_FDE_pct_dist",
        "mean_FDE_3D_m",
        "mean_FDE_pct_dist",
        "mean_ATE_MAE_m",
        "mean_CEP50_m",
        "mean_CEP95_m",
        "worst_mission_FDE_m",
    ]
    return pd.DataFrame(rows)[cols]


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    T = 400
    d_true = np.column_stack([np.full(T, 15.0), np.sin(np.linspace(0, 4, T)) * 5.0, np.zeros(T)])
    p_true = np.cumsum(d_true, axis=0)
    d_pred = d_true + np.array([1.2, -0.8, 0.0]) + rng.normal(0, 2.0, size=(T, 3))
    mag_true = np.column_stack([
        200.0 * np.sin(p_true[:, 0] / 800.0),
        180.0 * np.cos(p_true[:, 1] / 600.0),
        120.0 * np.sin((p_true[:, 0] + p_true[:, 1]) / 1000.0),
        45000.0 + 300.0 * np.sin(p_true[:, 0] / 1200.0),
    ])
    mag_meas = mag_true + rng.normal(0, 10.0, size=mag_true.shape)
    mids = np.array(["mission_0"] * T)

    print("=== Greedy vs. SIR Particle Filter (Sanity Check, 100 m Grid) ===")
    print(compare_greedy_vs_pf(d_true, d_pred, mag_meas, mids, edge_m=100.0).to_string(index=False))