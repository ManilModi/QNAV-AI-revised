Here is the exact **horizontal vs. vertical error (MAE)** breakdown across your current models, from the latest leakage-free Stage 9 and XGBoost test runs (on the identical 12 test missions):

### Overall Models: Horizontal vs. Vertical Error

| Model | Overall MAE (m) | **Horizontal MAE (m)** | **Vertical MAE (m)** | Horizontal Share of Error |
| --- | --- | --- | --- | --- |
| **XGBoost (32 feat + causal lags)** | **41.22** | **41.18** | 0.45 | ~99.9% |
| **Physics-Informed Transformer** | 52.60 | 52.58 | **0.44** | ~99.9% |
| **Physics-Informed Transformer + Unc.** | 52.60 | 52.58 | **0.44** | ~99.9% |
| **Temporal Transformer** | 52.89 | 52.87 | 0.47 | ~99.9% |
| **BiLSTM** | 53.88 | 53.85 | 0.53 | ~99.9% |
| **Physics-Informed + Unc. + CA-EKF** | 56.86 | 56.84 | 0.44 | ~99.9% |

*(Note: Vertical error is suppressed below **0.55 m** on every model, so total 3D error is essentially 100% driven by horizontal East/North error.)*

---

### By Route Type (Horizontal / Vertical MAE in meters)

| Route Type | XGBoost (H / V) | Physics-Informed + CA-EKF (H / V) |
| --- | --- | --- |
| **`climb_turn`** | **22.64 m** / 0.42 m | 54.55 m / 0.57 m |
| **`straight`** | 38.18 m / 0.75 m | **33.93 m** / 0.61 m |
| **`zigzag`** | **41.85 m** / **0.01 m** | 94.77 m / 0.08 m |
| **`loiter_circle`** | 77.32 m / **0.02 m** | **60.45 m** / 0.08 m |
| **`figure_eight`** | **96.36 m** / 0.26 m | 109.21 m / 0.29 m |

---

### By Noise Level (Horizontal / Vertical MAE in meters)

| Noise Level | XGBoost (H / V) | Physics-Informed + CA-EKF (H / V) |
| --- | --- | --- |
| **`low`** | **44.36 m** / 0.39 m | 68.68 m / 0.54 m |
| **`medium`** | **38.82 m** / 0.41 m | 53.46 m / 0.43 m |
| **`high`** | **30.90 m** / 0.38 m | 57.81 m / 0.33 m |
| **`extreme`** | 48.12 m / 0.67 m | **43.40 m** / 0.38 m |

**Key takeaway:** Every model has **sub-meter vertical accuracy** (`0.01 m – 0.75 m`), while horizontal error accounts for virtually all of the remaining **41–57 m**—concentrated mainly on `figure_eight` (`96–109 m`) and `loiter_circle` (`60–77 m`).