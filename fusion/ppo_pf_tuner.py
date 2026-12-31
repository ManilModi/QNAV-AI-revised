"""
PPO-based Adaptive Hyperparameter Tuner for the QNAV-AI SIR Particle Filter.

Observes local geomagnetic & filter diagnostics at each timestep (6D):
  [grad_b_norm, neff_ratio, particle_spread_m, odom_speed_mps, mag_resid_norm, out_of_bounds_frac]

Outputs continuous filter parameters:
  [sigma_odom_m, sigma_mag_nT, scale_jitter_std]

Trains on the 50 m bilinear geomagnetic grid using:
- Batched multi-mission rollouts (reduces gradient variance)
- Clipped PPO + entropy regularization
- Frequent validation checkpointing & early stopping (strictly on val split)
"""

import copy
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from fusion.grid_map_matcher import GeomagneticGridMap, _systematic_resample

# Action bounds: [sigma_odom_m, sigma_mag_nT, scale_jitter_std]
ACTION_LOW = np.array([15.0, 8.0, 0.05], dtype=np.float32)
ACTION_HIGH = np.array([120.0, 80.0, 0.55], dtype=np.float32)
STATE_DIM = 6
ACTION_DIM = 3


def _scale_action(raw_tanh_action):
    """Maps tanh output [-1, 1] -> physical parameter bounds."""
    return ACTION_LOW + 0.5 * (raw_tanh_action + 1.0) * (ACTION_HIGH - ACTION_LOW)


def _estimate_local_gradient(grid: GeomagneticGridMap, xy: np.ndarray, h: float = None):
    """Estimates local spatial magnetic gradient norm ||∇B|| (nT/m) around xy."""
    step = grid.edge_m if h is None else h
    pts = np.array([
        [xy[0] + step, xy[1]],
        [xy[0] - step, xy[1]],
        [xy[0], xy[1] + step],
        [xy[0], xy[1] - step],
    ])
    _, idxs = grid.tree.query(pts, k=1)
    bx_diff = grid.node_mag[idxs[0]] - grid.node_mag[idxs[1]]
    by_diff = grid.node_mag[idxs[2]] - grid.node_mag[idxs[3]]
    return float(np.linalg.norm(np.hstack([bx_diff, by_diff])) / (2.0 * step))


class ActorCritic(nn.Module):
    """Lightweight Gaussian Actor-Critic for real-time (<1 ms/step) PF tuning."""

    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dim=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        mu = torch.tanh(self.actor(state))
        std = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
        value = self.critic(state).squeeze(-1)
        return mu, std, value

    def act(self, state_np, deterministic=False, device="cpu"):
        s_t = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            mu, std, val = self.forward(s_t)
            if deterministic:
                raw_action = mu
                log_prob = torch.zeros(1, device=device)
            else:
                dist = torch.distributions.Normal(mu, std)
                raw_action = torch.clamp(dist.sample(), -1.0, 1.0)
                log_prob = dist.log_prob(raw_action).sum(dim=-1)
        return (
            raw_action.squeeze(0).cpu().numpy(),
            float(log_prob.item()),
            float(val.item()),
        )


def _build_obs(grad_norm, neff_ratio, spread_m, speed_mps, mag_resid, oob_frac):
    """Normalizes raw filter diagnostics into a bounded 6D RL state vector."""
    return np.array(
        [
            np.clip(grad_norm / 2.0, 0.0, 5.0),
            np.clip(neff_ratio, 0.0, 1.0),
            np.clip(spread_m / 500.0, 0.0, 5.0),
            np.clip(speed_mps / 150.0, 0.0, 3.0),
            np.clip(mag_resid / 100.0, 0.0, 5.0),
            np.clip(oob_frac, 0.0, 1.0),
        ],
        dtype=np.float32,
    )


def _run_pf_step(
    particles_xy,
    weights,
    z_curr,
    d_step,
    mag_t,
    grid,
    sigma_odom_m,
    sigma_mag_nT,
    scale_jitter_std,
    rng,
    resample_ratio=0.5,
):
    """Executes one SIR Particle Filter step using bilinear grid interpolation."""
    num_particles = len(particles_xy)
    inv_2_mag = 0.5 / (max(sigma_mag_nT, 1e-3) ** 2)

    scale_jitter = rng.normal(1.0, scale_jitter_std, size=(num_particles, 1))
    particles_xy = (
        particles_xy
        + d_step[:2][None, :] * scale_jitter
        + rng.normal(0.0, sigma_odom_m, size=(num_particles, 2))
    )
    z_curr += float(d_step[2])

    node_b, out_of_bounds = grid.interpolate_bilinear(particles_xy)
    mag_sq = np.sum((node_b - mag_t) ** 2, axis=1)
    oob_frac = float(np.mean(out_of_bounds))

    log_w = np.log(np.maximum(weights, 1e-300)) - inv_2_mag * mag_sq
    log_w[out_of_bounds] -= 100.0
    log_w -= np.max(log_w)
    w_new = np.exp(log_w)
    w_sum = np.sum(w_new)

    if w_sum > 1e-15:
        weights = w_new / w_sum
    else:
        weights = np.full(num_particles, 1.0 / num_particles, dtype=np.float64)

    mean_x = float(np.sum(weights * particles_xy[:, 0]))
    mean_y = float(np.sum(weights * particles_xy[:, 1]))
    p_hat = np.array([mean_x, mean_y, z_curr], dtype=np.float64)

    spread_m = float(
        np.sqrt(
            np.sum(weights * ((particles_xy[:, 0] - mean_x) ** 2 + (particles_xy[:, 1] - mean_y) ** 2))
        )
    )
    mag_resid = float(np.sum(weights * np.sqrt(mag_sq)))
    n_eff_ratio = float((1.0 / np.sum(weights ** 2)) / num_particles)

    if n_eff_ratio < resample_ratio:
        r_idx = _systematic_resample(weights, rng)
        particles_xy = particles_xy[r_idx]
        weights = np.full(num_particles, 1.0 / num_particles, dtype=np.float64)

    return particles_xy, weights, z_curr, p_hat, n_eff_ratio, spread_m, mag_resid, oob_frac


def _build_mission_grids(d_true_enu, d_pred_enu, mag_meas, mission_ids, edge_m=50.0):
    """Pre-builds per-mission geomagnetic grids for fast batched training/validation."""
    mission_data = []
    for mid in np.unique(mission_ids):
        mask = mission_ids == mid
        dt, dp, mm = d_true_enu[mask], d_pred_enu[mask], mag_meas[mask]
        if len(dt) < 30:
            continue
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
        mission_data.append((mid, dt, dp, mm, p_true, grid))
    return mission_data


def _collect_episode(policy, dt, dp, mm, p_true, grid, num_particles, smooth_penalty, oob_penalty, rng, device):
    """Collects one full mission rollout for batched PPO updates."""
    T = len(dt)
    particles_xy = rng.normal(0.0, 15.0, size=(num_particles, 2))
    weights = np.full(num_particles, 1.0 / num_particles, dtype=np.float64)
    z_curr = 0.0

    obs = _build_obs(0.5, 1.0, 15.0, float(np.linalg.norm(dp[0, :2])), 20.0, 0.0)
    prev_action = np.zeros(ACTION_DIM, dtype=np.float32)

    states, actions, log_probs, rewards, values = [], [], [], [], []
    ep_err_sum = 0.0

    for t in range(T):
        raw_act, log_p, val = policy.act(obs, deterministic=False, device=device)
        phys_act = _scale_action(raw_act)
        sigma_odom_m, sigma_mag_nT, scale_jitter_std = (
            float(phys_act[0]),
            float(phys_act[1]),
            float(phys_act[2]),
        )

        particles_xy, weights, z_curr, p_hat, neff_r, spread_m, mag_res, oob_f = _run_pf_step(
            particles_xy, weights, z_curr, dp[t], mm[t], grid,
            sigma_odom_m, sigma_mag_nT, scale_jitter_std, rng,
        )

        err_m = float(np.hypot(p_hat[0] - p_true[t, 0], p_hat[1] - p_true[t, 1]))
        action_delta = float(np.mean((raw_act - prev_action) ** 2))
        reward = -(err_m / 1000.0) - smooth_penalty * action_delta - oob_penalty * oob_f

        states.append(obs)
        actions.append(raw_act)
        log_probs.append(log_p)
        rewards.append(reward)
        values.append(val)
        ep_err_sum += err_m

        grad_norm = _estimate_local_gradient(grid, p_hat[:2])
        speed_mps = float(np.linalg.norm(dp[t, :2]))
        obs = _build_obs(grad_norm, neff_r, spread_m, speed_mps, mag_res, oob_f)
        prev_action = raw_act

    return states, actions, log_probs, rewards, values, ep_err_sum / T


def _evaluate_val_median_fde(policy, val_mission_data, num_particles=500, seed=42):
    """Computes median final horizontal displacement error (m) on validation missions."""
    fdes = []
    for _, dt, dp, mm, p_true, grid in val_mission_data:
        p_est, _ = match_mission_ppo_pf(
            grid, dp, mm, policy=policy, num_particles=num_particles, seed=seed
        )
        fdes.append(float(np.hypot(p_est[-1, 0] - p_true[-1, 0], p_est[-1, 1] - p_true[-1, 1])))
    return float(np.median(fdes)) if fdes else float("inf")


def train_ppo_tuner(
    d_true_enu,
    d_pred_enu,
    mag_meas,
    mission_ids,
    val_data=None,
    edge_m=50.0,
    num_particles=250,
    val_num_particles=500,
    epochs=80,
    batch_size=4,
    val_every=5,
    patience=6,
    lr=1e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    entropy_coef=0.01,
    ppo_updates=4,
    smooth_penalty=0.05,
    oob_penalty=2.0,
    save_path="outputs/ppo_pf_tuner.pt",
    seed=42,
):
    """
    Trains the 6D PPO adaptive tuner on the 50 m bilinear grid using batched
    multi-mission rollouts, entropy regularization, validation checkpointing,
    and early stopping.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ActorCritic().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    mission_data = _build_mission_grids(d_true_enu, d_pred_enu, mag_meas, mission_ids, edge_m=edge_m)
    val_mission_data = (
        _build_mission_grids(*val_data, edge_m=edge_m) if val_data is not None else None
    )

    best_val_fde = float("inf")
    best_state_dict = None
    no_improve_count = 0

    print(
        f"[PPO Tuner] Training (6D) on {len(mission_data)} missions | "
        f"edge={int(edge_m)} m | batch={batch_size} | val={len(val_mission_data) if val_mission_data else 0} | "
        f"epochs={epochs} | lr={lr} | device={device}"
    )

    for ep in range(1, epochs + 1):
        # Collect batch_size independent mission rollouts before each PPO update
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        batch_errs, batch_rews = [], []

        picked_idxs = rng.choice(len(mission_data), size=min(batch_size, len(mission_data)), replace=False)
        for idx in picked_idxs:
            _, dt, dp, mm, p_true, grid = mission_data[int(idx)]
            states, actions, log_probs, rewards, values, mean_err = _collect_episode(
                policy, dt, dp, mm, p_true, grid, num_particles,
                smooth_penalty, oob_penalty, rng, device,
            )
            T = len(rewards)
            advantages = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(T)):
                next_val = values[t + 1] if t + 1 < T else 0.0
                delta = rewards[t] + gamma * next_val - values[t]
                gae = delta + gamma * gae_lambda * gae
                advantages[t] = gae
            returns = advantages + np.array(values, dtype=np.float32)

            all_s.append(np.array(states, dtype=np.float32))
            all_a.append(np.array(actions, dtype=np.float32))
            all_lp.append(np.array(log_probs, dtype=np.float32))
            all_adv.append(advantages)
            all_ret.append(returns)
            batch_errs.append(mean_err)
            batch_rews.append(sum(rewards))

        adv_cat = np.concatenate(all_adv)
        adv_cat = (adv_cat - adv_cat.mean()) / (adv_cat.std() + 1e-8)

        s_t = torch.tensor(np.concatenate(all_s), dtype=torch.float32, device=device)
        a_t = torch.tensor(np.concatenate(all_a), dtype=torch.float32, device=device)
        old_lp_t = torch.tensor(np.concatenate(all_lp), dtype=torch.float32, device=device)
        adv_t = torch.tensor(adv_cat, dtype=torch.float32, device=device)
        ret_t = torch.tensor(np.concatenate(all_ret), dtype=torch.float32, device=device)

        for _ in range(ppo_updates):
            mu, std, vals = policy(s_t)
            dist = torch.distributions.Normal(mu, std)
            new_lp = dist.log_prob(a_t).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()
            ratio = torch.exp(new_lp - old_lp_t)

            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.functional.mse_loss(vals, ret_t)
            loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()

        if ep % val_every == 0 or ep == 1:
            msg = (
                f"  Epoch {ep:03d}/{epochs} | mean_err={np.mean(batch_errs):,.1f} m | "
                f"ep_reward={np.mean(batch_rews):,.2f}"
            )
            if val_mission_data is not None:
                val_fde = _evaluate_val_median_fde(
                    policy, val_mission_data, num_particles=val_num_particles, seed=seed
                )
                msg += f" | val_med_FDE={val_fde:,.1f} m"
                if val_fde < best_val_fde:
                    best_val_fde = val_fde
                    best_state_dict = copy.deepcopy(policy.state_dict())
                    no_improve_count = 0
                    msg += " *BEST*"
                else:
                    no_improve_count += 1
            print(msg)

            if val_mission_data is not None and no_improve_count >= patience:
                print(f"[PPO Tuner] Early stopping at epoch {ep} (no val improvement for {patience} checks).")
                break

    if best_state_dict is not None:
        policy.load_state_dict(best_state_dict)
        print(f"[PPO Tuner] Restored best val checkpoint (val_med_FDE={best_val_fde:,.1f} m)")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(policy.state_dict(), save_path)
    print(f"[PPO Tuner] Saved trained 6D policy to {save_path}")
    return policy

def match_mission_ppo_pf(
    grid: GeomagneticGridMap,
    d_pred_enu: np.ndarray,
    mag_meas: np.ndarray,
    policy: ActorCritic,
    p0_enu: np.ndarray = None,
    num_particles: int = 500,
    init_spread_m: float = 15.0,
    max_sigma_odom_m: float = None,
    max_scale_jitter_std: float = None,
    seed: int = 42,
):
    """
    Runs the SIR Particle Filter using the trained 6D PPO policy to adapt
    sigma_odom_m, sigma_mag_nT, and scale_jitter_std online at every step.

    Optional upper-bound caps (max_sigma_odom_m, max_scale_jitter_std) prevent
    magnetic tunneling/shortcutting across tight overlapping calibration loops.
    """
    device = next(policy.parameters()).device
    policy.eval()
    rng = np.random.default_rng(seed)
    T = len(d_pred_enu)

    p0 = np.zeros(3, dtype=np.float64) if p0_enu is None else np.asarray(p0_enu, dtype=np.float64)
    particles_xy = p0[:2][None, :] + rng.normal(0.0, init_spread_m, size=(num_particles, 2))
    weights = np.full(num_particles, 1.0 / num_particles, dtype=np.float64)
    z_curr = float(p0[2])

    p_est = np.zeros((T, 3), dtype=np.float64)
    obs = _build_obs(0.5, 1.0, init_spread_m, float(np.linalg.norm(d_pred_enu[0, :2])), 20.0, 0.0)

    for t in range(T):
        raw_act, _, _ = policy.act(obs, deterministic=True, device=device)
        phys_act = _scale_action(raw_act)
        sigma_odom_m, sigma_mag_nT, scale_jitter_std = (
            float(phys_act[0]),
            float(phys_act[1]),
            float(phys_act[2]),
        )

        # Optional loop-safe upper bounds to prevent shortcutting across tight turns
        if max_sigma_odom_m is not None:
            sigma_odom_m = min(sigma_odom_m, max_sigma_odom_m)
        if max_scale_jitter_std is not None:
            scale_jitter_std = min(scale_jitter_std, max_scale_jitter_std)

        particles_xy, weights, z_curr, p_hat, neff_r, spread_m, mag_res, oob_f = _run_pf_step(
            particles_xy, weights, z_curr, d_pred_enu[t], mag_meas[t], grid,
            sigma_odom_m, sigma_mag_nT, scale_jitter_std, rng,
        )
        p_est[t] = p_hat

        grad_norm = _estimate_local_gradient(grid, p_hat[:2])
        speed_mps = float(np.linalg.norm(d_pred_enu[t, :2]))
        obs = _build_obs(grad_norm, neff_r, spread_m, speed_mps, mag_res, oob_f)

    d_est = np.vstack([p_est[0] - p0, np.diff(p_est, axis=0)])
    return p_est, d_est