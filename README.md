# NV_ML

Machine-learning framework developed for NV-center-based quantum navigation
simulations, built for the QNAV project.

## Pipeline

```
NV Sensor Simulation
   -> Multi-Mission Dataset
   -> Leakage-Free Preprocessing (mission-level split)
   -> Temporal Windowing (sliding window, seq_len=32)
   -> BiLSTM                       (DL baseline)
   -> Temporal Transformer         (DL baseline)
   -> Physics-Informed Transformer (proposed model)
   -> Uncertainty Estimation       (mean + variance head)
   -> EKF Fusion                   (optional integration layer)
   -> Robustness / Ablation Evaluation
   -> QNAV Visualization (prediction JSON)
```

Run the full deep-learning pipeline end to end:

```bash
pip install -r requirements.txt
python main_dl.py
```

Useful flags:

- `--skip-sim` reuse `data/multi_mission_dataset.csv` instead of
  re-simulating missions.
- `--skip-ablation` skip the (expensive) Stage 10 ablation study.
- `--num-missions N` / `--num-epochs N` override defaults in `congif.py`.

### Stage-by-stage layout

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
| 11 | Metrics (MAE/RMSE/CEP/NLL/coverage/efficiency) | `evaluation/metrics.py` |
| 12 | QNAV dashboard export | `export/export_dl.py` |

Training loops (shared by stages 4/5/6) live in `training/train_dl.py`;
the torch `Dataset` wrapper is in `training/dataset.py`.

Outputs land in `outputs/` (per-model comparison CSVs, ablation CSV,
efficiency metrics, and `outputs/qnav_dashboard.json` for the dashboard).
Trained weights land in `models/` (`bilstm_model.pt`,
`temporal_transformer_model.pt`, `physics_transformer_model.pt`) along
with the fitted feature/target scalers.

## Legacy baseline

The original XGBoost baseline (`train.py`, `evaluate.py`,
`preprocess.py`, `export.py`, `plots.py`, `main.py`, driven by
`congif.py`'s `DATA_PATH` / `MODEL_PATH` / `SCALER_PATH`) is kept
unchanged and still runs against the original single-mission
`data/final_nv_navigation_dataset.csv`:

```bash
python main.py
```

## Technologies

- Python, NumPy, Pandas, Matplotlib
- Scikit-learn, XGBoost (legacy baseline)
- PyTorch (BiLSTM / Transformer / Physics-Informed Transformer)

## Author

Ujas Banke
