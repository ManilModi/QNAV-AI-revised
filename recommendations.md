Your horizontal error (`~41.18 m` on XGBoost, `~52.58 m` on the Physics-Informed Transformer) is now **almost 100% of your total 3D error**, concentrated heavily on turning maneuvers (`figure_eight`: `96–109 m`, `loiter_circle`: `60–77 m`, `zigzag`: `42–95 m`).

Because the two models already win on *different* subsets, here are the **four highest-leverage ways** to push horizontal error down from **~41 m into the 20s–30s m** range without any data leakage:

---

### 1. Predict Heading-Relative / Polar Displacement Instead of Raw `(dPx, dPy)`

Right now both models predict East/North steps `(dPx_m, dPy_m)` directly in the global frame. On a `loiter_circle` or `figure_eight`, the same aircraft moving at the same speed produces completely different `(dPx, dPy)` signs depending on where it is in the turn—forcing the model to memorize 360° of vector rotations.

Instead, transform the horizontal target into the **aircraft's body/heading frame** using `yaw_deg`:

* **Forward speed step (`ds_along`):** $dP_x \cos(\psi) + dP_y \sin(\psi)$
* **Cross-track drift (`ds_cross`):** $-dP_x \sin(\psi) + dP_y \cos(\psi)$

Then reconstruct East/North after prediction using the exact inverse rotation. This makes a `loiter_circle` look just like a `straight` flight to both XGBoost and the Transformer, directly cutting `figure_eight` and `loiter_circle` horizontal error.

---

### 2. Add `sin(yaw)` / `cos(yaw)` and Wrap-Safe `dyaw`

Raw `yaw_deg` jumps discontinuously from **`+180°` to `-180°`** (or `359°` to `0°`), which creates massive fake spikes in `yaw_deg_diff1` and confuses tree splits on `loiter_circle` and `figure_eight`.

* Replace raw `yaw_deg` (and `roll_deg`, `pitch_deg`) with **`sin` and `cos`** components.
* Compute a **wrap-safe angular rate** inside `add_temporal_features(df)`:
```python
raw_dyaw = g["yaw_deg"].diff(1).fillna(0.0)
new_cols["yaw_deg_diff1"] = ((raw_dyaw + 180.0) % 360.0) - 180.0

```


* Add **magnetic field rotation features** (horizontal magnitude $B_h = \sqrt{B_x^2 + B_y^2}$ and heading-projected gradients) so the models get cleaner horizontal spatial cues.

---

### 3. Blend Your Complementary Models (XGBoost + Physics-Informed Transformer)

Your route breakdown already proved that blending will beat both models individually:

* **XGBoost wins** on `climb_turn` (`22.6 m` vs `54.6 m`), `zigzag` (`41.9 m` vs `94.8 m`), and `figure_eight` (`96.4 m` vs `109.2 m`).
* **Physics-Informed Transformer wins** on `loiter_circle` (`60.5 m` vs `77.3 m`), `straight` (`34.0 m` vs `38.3 m`), and `extreme` noise (`43.4 m` vs `48.2 m`).

A simple weighted blend (`y_blend = 0.65 * y_xgb + 0.35 * y_transformer`)—or a **meta-learner / regime-weighted blend** conditioned on turning rate `|yaw_deg_diff1|` and sensor noise `rstd5`—immediately captures the best of both worlds while preserving the Transformer's calibrated uncertainty head.

---

### 4. Tune the 9-State CA-EKF with Innovation-Based `Q`-Scaling

Your updated 9-state `ConstantAccelerationEKF` cut `loiter_circle` by **-62.8%**, but its fixed `Q` (`EKF_PROCESS_NOISE = 0.2`) is still slightly too rigid on rapid direction reversals (`zigzag`) and sudden curvature changes (`figure_eight`).

* Raising base `EKF_PROCESS_NOISE` to `0.5–1.0`—or adding **adaptive `Q`-scaling** that bumps process noise whenever the innovation residual $y = z - H\hat{x}$ or `|dyaw|` spikes—prevents the filter from overshooting sharp turns while keeping `straight` flights tightly smoothed.

---

### Recommended Order to Test

1. **Wrap-safe `dyaw` + `sin/cos(yaw)`** (5-minute edit, zero risk).
2. **Heading-relative `(ds_along, ds_cross)` targets** (biggest single accuracy lever for `figure_eight` and `loiter_circle`).
3. **XGBoost + Physics-Transformer ensemble** (free accuracy boost from models you already have saved).
4. **Adaptive `Q` in `ConstantAccelerationEKF`** (fixes remaining turn overshoot on `zigzag`).