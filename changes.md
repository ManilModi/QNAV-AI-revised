Here is a complete breakdown of every major engineering change made to your **QNAV-AI** pipeline so far—covering **what changed**, **why it improved the metrics**, and **how it maps to real-world navigation scenarios** with concrete examples.

---

### 1. Heading-Relative (Body-Frame) Target Formulation

* **What changed:** Switched prediction targets in `congif.py` and `preprocessing/windowing.py` from global East-North-Up step displacements (`dPx_m`, `dPy_m`, `dPz_m`) to heading-relative body-frame displacements (`ds_along_m`, `ds_cross_m`, `dPz_m`), rotated causally using `prev_yaw_deg` and converted back to global ENU at evaluation time.
* **Why it improved performance:**
* In global ENU coordinates, the same forward speed of $10\text{ m/s}$ looks completely different depending on whether the aircraft is flying North ($dP_x=0, dP_y=10$), East ($dP_x=10, dP_y=0$), or South ($dP_x=0, dP_y=-10$). Models waste capacity learning rotation matrices instead of motion dynamics.
* In the heading-relative frame, **forward motion stays tightly centered around cruise speed (`ds_along_m`)** and lateral drift/slip stays near zero (`ds_cross_m`).
* **Impact:**
* XGBoost overall MAE dropped from **`41.22 m` → `37.19 m`** (**-4.03 m**, median error down to **`25.79 m`**).
* DL turning error collapsed across every curved route: `figure_eight` (**`109.21 m` → `64.47 m`**, -41.0%), `loiter_circle` (**`60.45 m` → `37.07 m`**, -38.7%), `zigzag` (**`94.77 m` → `59.27 m`**, -37.5%), and `climb_turn` (**`54.56 m` → `39.44 m`**, -27.7%).




* **Real-world scenario & example:**
* **Autonomous drone or aircraft flying arbitrary compass headings:** If a drone flies a `loiter_circle` surveillance pattern around a tower in GPS-denied conditions, its magnetic heading sweeps continuously through $0^\circ \to 360^\circ$. In body-frame coordinates, the flight physics remain nearly constant ("keep moving forward and drifting slightly inward"), allowing the model to generalize across *any* takeoff direction or compass orientation it wasn't explicitly trained on.



---

### 2. Continuous `sin/cos` Attitude Encoding & Wrap-Safe Angular Derivatives

* **What changed:** Replaced raw Euler angles (`roll_deg`, `pitch_deg`, `yaw_deg`) in the model input features with continuous unit-circle pairs (`yaw_sin`/`yaw_cos`, `roll_sin`/`roll_cos`, `pitch_sin`/`pitch_cos`), and added `wrap_angle_deg()` to keep `yaw_deg_diff1`, `roll_deg_diff1`, and `pitch_deg_diff1` strictly inside $[-180^\circ, 180^\circ)$.
* **Why it improved performance:**
* Raw yaw jumps discontinuously from $+179.9^\circ$ to $-179.9^\circ$—a massive $359.8^\circ$ spike in both the feature value and its derivative `diff1`, even though the aircraft only turned $0.2^\circ$.
* Neural networks and tree splits interpret that discontinuity as a violent spin. `sin/cos` encoding and wrap-safe differencing make the state space smooth everywhere on the circle.
* **Impact:** Eliminated artificial spikes during North/South heading crossings, directly fueling the **~38–41% error drop** on `loiter_circle`, `figure_eight`, and `zigzag`.


* **Real-world scenario & example:**
* **Crossing due North or South on a long-range flight:** An aircraft flying due South with small turbulence oscillating between $179.5^\circ$ and $-179.5^\circ$ would constantly trigger false turn-rate spikes under raw angles. With `sin/cos` + wrap-safe `diff1`, the autopilot sees a smooth $1^\circ$ oscillation instead of a $359^\circ$ glitch.



---

### 3. Horizontal Magnetic Field Magnitude & Heading-Projected Magnetic Cues

* **What changed:** Added three physically grounded magnetic features in `preprocessing/windowing.py`:
* `B_horiz_nT` $= \sqrt{B_x^2 + B_y^2}$ (total horizontal magnetic intensity)
* `B_along_nT` (magnetic field projected along the aircraft's forward axis)
* `B_cross_nT` (magnetic field projected perpendicular to the heading)


* **Why it improved performance:**
* `B_horiz_nT` is **rotation-invariant** in the horizontal plane—it stays stable regardless of aircraft yaw, giving the models a clean spatial anchor for magnetic anomaly gradients.
* `B_along_nT` and `B_cross_nT` align the sensor readings directly with the same heading-relative frame as the targets (`ds_along_m`, `ds_cross_m`), making it easier for both XGBoost and the Transformer to link magnetic changes to forward/lateral displacement.


* **Real-world scenario & example:**
* **Magnetic anomaly navigation (MagNav) over variable terrain:** When flying over an iron-rich geological ridge in a GPS-denied valley, total horizontal intensity (`B_horiz_nT`) rises and falls smoothly with geography even while the pilot banks and turns to avoid terrain.



---

### 4. Causal Per-Mission Temporal Features & Lags

* **What changed:** Engineered strictly causal per-mission derivatives (`diff1`), rolling means (`rmean5`), and rolling standard deviations (`rstd5`) across magnetic and attitude channels—plus causal lags (`1, 2, 4, 8`) for XGBoost—grouped strictly inside each `mission_id` so sliding windows never cross mission boundaries.
* **Why it improved performance:**
* `rmean5` acts as a lightweight causal denoiser for high-frequency NV-center magnetometer jitter.
* `rstd5` tells the model when the sensor is noisy or the aircraft is undergoing rapid maneuvering.
* `diff1` and lags give tree models (which otherwise only see a single row) temporal memory of turn rate and magnetic gradient direction.
* **Impact:** Allowed XGBoost to maintain **`27.02 m` MAE on `straight`** and **`26.39 m` on `climb_turn`**, outperforming the DL models on low-curvature flights.


* **Real-world scenario & example:**
* **Real-time onboard inference:** Because every feature uses only *past and current* timestamps (`shift`, `diff`, causal `rolling`), the exact same code runs live onboard an aircraft with zero future-data leakage—unlike offline batch smoothing that requires knowing where the plane will be 5 seconds later.



---

### 5. Dual-Gated Adaptive 9-State CA-EKF (`fusion/ekf.py`)

* **What changed:** Upgraded the 9-state Constant-Acceleration Extended Kalman Filter (`E, N, U, vE, vN, vU, aE, aN, aU`) with **Joseph-form covariance updates** and **dual-gated adaptive process noise ($Q$) scaling** triggered whenever either:
* Normalized Innovation Squared ($\text{NIS} > 2.0$), or
* Raw innovation norm ($\Vert{}y\Vert{} > 25.0\text{ m}$) exceeds threshold, scaling $Q$ up to `50x` and relaxing it smoothly back toward `1.0` when steady.


* **Why it improved performance:**
* A fixed-$Q$ Kalman filter faces a classic trade-off: low $Q$ smooths straight flights nicely but lags badly during sharp turns; high $Q$ tracks sharp turns but passes raw jitter through on straightaways.
* Dual-gating lets the EKF stay tight and smooth on calm segments while automatically trusting the incoming measurements more when a sudden maneuver or outlier occurs.
* **Impact:** Cut ensemble **max error from `170.01 m` → `125.30 m`** (**-44.71 m** / **-26.3%**) and **CEP95 from `100.53 m` → `89.74 m`**.


* **Real-world scenario & example:**
* **Sudden evasive maneuver or wind gust:** During a calm cruise, the EKF filters out magnetometer spikes. The moment the aircraft banks sharply into a turn, the innovation gate opens ($Q$ scales up), preventing the filter from overshooting the turn trajectory.



---

### 6. Multi-Model Ensembling (`ensemble_odometry.py`)

* **What changed:** Combined the complementary strengths of heading-relative **XGBoost** (`37.19 m` overall) and the **Physics-Informed Transformer** (`53.49 m` overall, with uncertainty output) using a `0.65 / 0.35` blend passed into the adaptive CA-EKF.
* **Why it improved performance:**
* **By Route Type:** XGBoost dominates **`straight` (`27.02 m`)**, **`zigzag` (`38.79 m`)**, and **`climb_turn` (`26.39 m`)**, while DL dominates **`loiter_circle` (`37.07 m`)** and **`figure_eight` (`64.47 m`)** by **~40.5 m**.
* **Overall Result:** Even a simple static blend + Adaptive CA-EKF achieved your best all-around performance yet:
* **MAE:** **`36.48 m`** (beats XGBoost `37.19 m` and Transformer `53.49 m`)
* **RMSE:** **`45.51 m`** (down from `47.67 m`)
* **P95 / CEP95:** **`89.74 m`** (down from `100.53 m`)
* **Max Error:** **`125.30 m`** (down from `170.01 m`)




* **Real-world scenario & example:**
* **Redundant sensor/model fusion for safety-critical navigation:** Just as aviation systems cross-check multiple independent sensors rather than relying on one, pairing a fast, sharp gradient-boosted tree with a sequence-aware neural network (plus uncertainty estimation) prevents single-model failure modes when the flight regime changes unexpectedly.