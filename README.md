<<<<<<< HEAD
# QNAV-AI

**Deep-learning navigation pipeline for NV-center quantum magnetometer sensing**, built for the QNAV project. Upgrades the original single-mission XGBoost baseline into a full multi-mission deep-learning pipeline, culminating in a **Physics-Informed Transformer** with uncertainty estimation and Kalman-filter fusion.

---

## Pipeline

```
NV Sensor Simulation
   → Multi-Mission Dataset
   → Leakage-Free Preprocessing        (mission-level split)
   → Temporal Windowing                (sliding window, seq_len = 32)
   → BiLSTM                            (DL baseline)
   → Temporal Transformer              (DL baseline)
   → Physics-Informed Transformer      (proposed model)
   → Uncertainty Estimation            (mean + variance head)
   → EKF Fusion                        (optional integration layer)
   → Robustness / Ablation Evaluation
   → QNAV Dashboard Export
```

## Quickstart

```bash
pip install -r requirements.txt
python main_dl.py
```

Useful flags:

| Flag | Effect |
|---|---|
| `--skip-sim` | Reuse `data/multi_mission_dataset.csv` instead of re-simulating missions |
| `--skip-ablation` | Skip the (expensive) Stage 10 ablation study |
| `--num-missions N` | Override the mission count in `congif.py` |
| `--num-epochs N` | Override the epoch cap in `congif.py` |

## Pipeline stages

| Stage | Description | Location |
|---|---|---|
| 1 | NV sensor / multi-mission simulation | `simulate/nv_simulation.py` |
| 2 | Validation, normalization, mission-level split | `preprocessing/preprocess_dl.py` |
| 3 | Sliding-window sequence construction | `preprocessing/windowing.py` |
| 4 | BiLSTM baseline | `models/bilstm.py` |
| 5 | Temporal Transformer baseline | `models/transformer.py` |
| 6 | Physics-Informed Transformer (proposed model) | `models/physics_transformer.py`, `physics/losses.py`, `physics/magnetic_forward_model.py` |
| 7 | Uncertainty estimation (mean + variance head, NLL loss) | `models/physics_transformer.py`, `physics/losses.py` |
| 8 | EKF fusion (optional integration layer) | `fusion/ekf.py` |
| 9 | Experimental evaluation across models & noise levels | `evaluation/evaluate_dl.py` |
| 10 | Ablation study | `evaluation/ablation.py` |
| 11 | Metrics (MAE / RMSE / CEP / NLL / coverage / efficiency) | `evaluation/metrics.py` |
| 12 | QNAV dashboard export | `export/export_dl.py` |

Training loops (shared by stages 4–6) live in `training/train_dl.py`; the PyTorch `Dataset` wrapper is in `training/dataset.py`.

## The proposed model — Physics-Informed Transformer

A Transformer encoder trained with a composite, physics-aware loss:

```
L_total = λ1·L_position + λ2·L_magnetic + λ3·L_motion + λ4·L_smoothness
```

- **L_position** — Gaussian negative log-likelihood between predicted and true position, using the model's own predicted variance (Stage 7 uncertainty head)
- **L_magnetic** — predicted position → differentiable magnetic forward model → compared against the field the sensor actually measured, enforcing physical self-consistency
- **L_motion** — penalizes implied velocities between predictions that exceed a physically plausible maximum
- **L_smoothness** — second-derivative penalty discouraging unrealistic position jumps

## Outputs

- `outputs/stage9_model_comparison.csv` — BiLSTM vs Transformer vs Physics-Informed Transformer vs +Uncertainty vs +EKF
- `outputs/stage9_by_noise_level.csv` / `stage9_by_route_type.csv` — robustness breakdowns
- `outputs/stage10_ablation.csv` — incremental loss-term ablation
- `outputs/stage11_efficiency_metrics.json` — parameter count / model size / inference time per model
- `outputs/qnav_dashboard.json` — trajectory + error + uncertainty + model-comparison export consumed by the QNAV web dashboard

Trained weights land in `models/` (`bilstm_model.pt`, `temporal_transformer_model.pt`, `physics_transformer_model.pt`) along with the fitted feature/target scalers.

## Legacy baseline

The original XGBoost baseline (`train.py`, `evaluate.py`, `preprocess.py`, `export.py`, `plots.py`, `main.py`, driven by `congif.py`'s `DATA_PATH` / `MODEL_PATH` / `SCALER_PATH`) is kept unchanged and still runs against the original single-mission `data/final_nv_navigation_dataset.csv`:

```bash
python main.py
```

## Technologies

- Python, NumPy, Pandas, Matplotlib
- Scikit-learn, XGBoost (legacy baseline)
- PyTorch (BiLSTM / Temporal Transformer / Physics-Informed Transformer)

## Author

Ujas Banke
=======
# QNAV-AI-revised
>>>>>>> 38182cadfe9e5bb052c9b9d9065fea4c278dc73b
