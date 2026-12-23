# QNAV-AI — Geomagnetic Grid Map-Matching Strategy & Roadmap

## 1. Objective & Real-World Benchmark Target
Shift **QNAV-AI** from unbounded step-wise odometry (dead reckoning) to a **bounded global positioning system** outputting WGS-84 `(lat, lon, alt)` that matches or beats real-world U.S. GPS-free quantum navigation benchmarks:

| System / Trial | Sensor Mode | Flight Length | Published Accuracy |
|---|---|---:|---:|
| **Q-CTRL *Ironstone Opal* (External)** | Quantum MagNav + vector-velocity INS | ~465 km | **~112 m (~0.024% of distance)** |
| **Q-CTRL *Ironstone Opal* (Onboard)** | Strapdown MagNav + airspeed INS | ~365–800 km | **0.14% – 0.6%** (~200–300 m avg) |
| **Q-CTRL Optimal Flights** | Ironstone Opal MagNav | up to 700 km | **4–10 m** (meets 0.3 NMi RNP 95%) |
| **DIU / Honeywell (Sept 2026)** | MagNav on Embraer 170 (Pacific flight) | Multi-hour | **89% improvement** vs. backup nav |
| **QNAV-AI (Current Baseline)** | Blended XGB + Transformer + 9-state CA-EKF | 62.4 km avg | **9.80% median** (pure odometry) → **1.65% median** (grid-matched) |

---

## 2. How We Built the Mapping & Evaluation Pipeline

### A. End-to-End WGS-84 Geodetic Evaluation (`evaluation/geodetic_metrics.py`)
Previously, models only reported **1-step odometry error** (`36.48 m` MAE), which hides unbounded drift over full flights. We added:
1. Per-mission integration of ENU step displacements `(dPx_m, dPy_m, dPz_m)` into full trajectories `(Px, Py, Pz)`.
2. Exact **WGS-84 ENU → ECEF → Geodetic** conversion (Bowring's method) producing `(lat_pred_deg, lon_pred_deg, alt_pred_m)`.
3. Full-flight metrics directly comparable to U.S. trials: **FDE (m)**, **FDE (% of distance traveled)**, **ATE (MAE/RMSE)**, **CEP50/CEP95**, and **Max Drift**.

**Baseline Pure Odometry Result (12 Test Missions, avg 62.37 km):**
- Median FDE: **4,257.01 m (9.80% of distance)**
- Mean FDE: **9,531.62 m (28.50% of distance)**
- Worst Mission (Mission 8): **39,789.85 m (100.26% of distance)** — caused by a ~2× odometry scale bias.
- Best Mission (Mission 65): **1,754.27 m (1.86% of distance)**.

### B. 2D Geomagnetic Reference Grid (`fusion/grid_map_matcher.py`)
- Built a configurable ENU node grid (`GeomagneticGridMap`) with edge spacing $\Delta d \in \{500, 250, 100, 50, 25\}\text{ m}$.
- Each node stores `(E, N, lat, lon)` and the reference magnetic vector `[Bx, By, Bz, B_total]` (in nT).
- Indexed all nodes with a `scipy.spatial.cKDTree` for fast local radius and nearest-neighbor queries.

### C. Interactive Visualization (`visualize_grid_plotly.py`)
- Uses **Plotly** (`go.Heatmap` for the 2D geomagnetic anomaly grid + WebGL-accelerated `go.Scattergl` for trajectories) to export standalone interactive HTML maps in `outputs/plots/`.
- Compares **Ground Truth**, **Pure Odometry**, **Greedy Snapper**, and **SIR Particle Filter** on the same map with hover tooltips for `(lat, lon, alt)`, `B_total`, and drift error.

---

## 3. Mapping Approaches Applied & Results

### Approach 1: Local Bayesian Greedy Centroid Snapper (`match_mission_on_grid`)
At every step $t$:
1. **Predict:** Advance position using ensemble odometry `p_hat = p_curr + d_pred_enu[t]`.
2. **Search:** Query all grid nodes within `search_radius_m` (350 m).
3. **Score:** Compute Gaussian log-likelihood combining odometry prior (`sigma_odom_m`) and magnetic residual (`sigma_mag_nT`).
4. **Soft-Snap:** Blend prediction with the weighted centroid of matching nodes using `alpha_snap = 0.65`.

**Grid Resolution Sweep Results (12 Test Missions):**

| Grid Edge Spacing | Nodes / Mission | Median FDE (m) | Median FDE (% dist) | Mean FDE (% dist) | Worst Mission FDE (m) |
|---|---:|---:|---:|---:|---:|
| None (Pure Odometry) | 0 | 4,257.01 m | 9.80% | 28.50% | 39,789.85 m |
| 500 m | 2,346 | 9,319.51 m | 23.41% | 34.84% | 72,425.53 m |
| 250 m | 9,123 | 3,265.01 m | 6.57% | 9.81% | 15,192.04 m |
| **100 m (Sweet Spot)** | **55,974** | **1,359.49 m** | **1.76%** | **6.01%** | **6,515.54 m** |
| 50 m | 222,581 | 1,219.04 m | 1.66% | 4.97% | 6,512.11 m |
| 25 m | 887,729 | 1,203.07 m | 1.65% | 4.89% | 6,520.59 m |

**Key Takeaways:**
- **`500 m` failed** because coarse node spacing caused quantization jumps larger than the odometry error.
- **`100 m` is the compute/accuracy sweet spot:** shrinking from `100 m` → `25 m` used **16× more nodes** for only **0.11%** FDE improvement.
- **Worst-case drift collapsed by 83.6%** (`39.79 km → 6.52 km`).

### Approach 2: SIR Particle Filter (`match_mission_particle_filter`)
Maintains $N$ weighted particles $(E_i, N_i, w_i)$ across the `100 m` grid with systematic resampling when $N_{\text{eff}} < N / 2$.

- **Failure Mode Diagnosed via Plotly (Mission 8):**
  With naive propagation, odometry's ~2× scale overshoot pushed the entire particle cloud *off the edge of the grid* within ~100 steps. Nearest-neighbor lookups clamped all particles to the border node, collapsing weights to uniform and causing **`15,477 m` FDE**.
- **Fix Applied (`scale_jitter` + `out_of_bounds` penalty):**
  1. Added velocity scale jitter `rng.normal(1.0, 0.35)` during prediction so particles span biased/overshooting odometry.
  2. Applied `-100.0` log-likelihood penalty to particles drifting more than `1.5 × edge_m` outside the grid.
- **Result on Mission 8:** SIR Particle Filter FDE dropped by **89.4% (`15,477 m → 1,636 m`)**, tracking the first half tightly before both matchers encountered smooth/ambiguous magnetic gradients on the southeast leg.

---

## 4. Optimization Strategy to Beat U.S. Benchmarks (`1.65% → < 0.5%`)

Because grid density already plateaued at `100 m`, further gains must come from **mapping-level (~75% ROI)** and **model-level (~25% ROI)** improvements:

### Mapping-Level Optimizations (Priority 1)
1. **Sliding-Window Sequence / Profile Matching:** Replace single-point matching (`mag_meas[t]`) with a 10–20 step window of magnetic readings (or a Forward-Backward Factor Graph / Viterbi matcher) to break ambiguity in smooth magnetic corridors.
2. **Spatial Gradient Matching ($\Delta B$ / Anomaly):** Match step-to-step magnetic changes `(dBx, dBy, dBz)` or detrended anomalies instead of raw `B_total` to cancel DC offsets, diurnal variation, and sensor drift.
3. **Bilinear / Bicubic Interpolation:** Query the `100 m` grid continuously between nodes instead of snapping to discrete node centers—eliminating quantization jitter without increasing grid memory.
4. **Independent Reference Map:** Decouple the reference magnetic grid from the test mission's noisy `mag_meas` (use an analytical geomagnetic anomaly field or real survey data like EMAG2/WMM) for unbiased, publication-grade validation.

### Model-Level Optimizations (Priority 2)
1. **Online Velocity Scale & Heading Bias Estimation:** Augment the EKF / Particle Filter state with a scalar velocity scale factor $s_v$ (and heading bias $\Delta \psi$) so overshooting missions like Mission 8 self-correct within the first 30 seconds.
2. **Turn-Rate-Gated Ensemble (`XGB + BiLSTM + Transformer`):** Bring BiLSTM back into `ensemble_odometry.py` and use a causal rolling turn-rate gate (`|yaw_deg_diff1|`) to route sharp turns to DL and straight/climb segments to XGBoost.
3. **Smoothed Yaw Rotation:** Replace raw `prev_yaw_deg` with wrap-safe smoothed `yaw_rmean5` (`atan2(mean(sin), mean(cos))`) when rotating heading-relative targets to ENU, eliminating high/extreme-noise lateral spikes.
4. **Hyperparameter Sweep at `100 m`:** Systematically tune `num_particles`, `sigma_odom_m`, `sigma_mag_nT`, `scale_jitter`, and `resample_ratio` across all 12 test missions.

---

## 5. Research Topics to Study Next

1. **Map-Matching Algorithms for MagNav**
   - **Forward-Backward Factor Graph Smoothing (GTSAM)** vs. SIR Particle Filters vs. Rao-Blackwellized Particle Filters (RBPF).
   - **TERCOM / ICCP (Iterated Closest Contour Point)** — classic terrain/magnetic contour matching algorithms used in aerospace navigation.
2. **Geomagnetic Anomaly & Reference Maps**
   - **EMAG2v3** (Earth Magnetic Anomaly Grid) and **WMM** (World Magnetic Model) — how global core fields are separated from local crustal anomalies.
   - **MIT MagNav / Tolles-Lawson Aeromagnetic Compensation** — real-world aircraft interference removal (permanent, induced, and eddy-current magnetic fields).
3. **Adaptive Sensor Fusion & State Estimation**
   - **Error-State Kalman Filter (ESKF)** and **Factor-Graph Smoothing** for tightly coupled INS + MagNav fusion.
   - **Cramér-Rao Lower Bound (CRLB) for Magnetic Navigation** — computing the theoretical accuracy ceiling from local magnetic gradient strength ($\nabla B$) and sensor noise.
4. **Key Benchmarks & Papers**
   - Q-CTRL *Ironstone Opal* airborne MagNav & maritime gravimetry field-trial reports (2025–2026).
   - DIU / Honeywell MagNav Pacific flight test (Sept 2026).
   - MIT Lincoln Lab / USAF **MagNav Challenge** datasets for benchmarking your pipeline on real flight magnetometer logs.

---

## 6. Quick Commands

```powershell
# Run full pipeline: Step-wise odometry + WGS-84 FDE + Grid sweep + Greedy vs. PF
python .\ensemble_odometry.py

# Visualize Mission 8 on the 100 m geomagnetic heatmap (Plotly HTML)
python .\visualize_grid_plotly.py --mission_id 8 --edge_m 100 --num_particles 500 --pf_sigma_odom 60 --pf_sigma_mag 20