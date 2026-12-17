"""
Generic training loop shared by Stage 4 (BiLSTM), Stage 5 (Temporal
Transformer) and Stage 6 (Physics-Informed Transformer). The physics
losses only apply when training the physics-informed model.
"""

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader

import congif as cfg
from physics.losses import physics_informed_total_loss
from training.dataset import SequenceDataset


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_baseline_model(
    model,
    train_data,
    val_data,
    num_epochs=cfg.NUM_EPOCHS,
    batch_size=cfg.BATCH_SIZE,
    lr=cfg.LEARNING_RATE,
    patience=cfg.EARLY_STOP_PATIENCE,
):
    """Trains BiLSTM / plain Temporal Transformer with straightforward MSE."""
    device = _device()
    model.to(device)

    train_loader = DataLoader(
        SequenceDataset(train_data["X"], train_data["y"]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        SequenceDataset(val_data["X"], val_data["y"]),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.WEIGHT_DECAY)
    criterion = torch.nn.MSELoss()

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history = []

    for epoch in range(num_epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_losses.append(criterion(pred, yb).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        print(f"[epoch {epoch + 1}/{num_epochs}] train={train_loss:.5f} val={val_loss:.5f}")

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    return model, history


def train_physics_informed_model(
    model,
    train_data,
    val_data,
    target_scaler,
    feature_scaler,
    num_epochs=cfg.NUM_EPOCHS,
    batch_size=cfg.BATCH_SIZE,
    lr=cfg.LEARNING_RATE,
    patience=cfg.EARLY_STOP_PATIENCE,
    lambda_position=cfg.LAMBDA_POSITION,
    lambda_magnetic=cfg.LAMBDA_MAGNETIC,
    lambda_motion=cfg.LAMBDA_MOTION,
    lambda_smoothness=cfg.LAMBDA_SMOOTHNESS,
):
    """
    Trains the Physics-Informed Transformer (Stage 6) with the combined
    position + magnetic + motion + smoothness loss, and (Stage 7)
    uncertainty-aware NLL when the model predicts log-variance.
    """
    device = _device()
    model.to(device)

    # NOTE: shuffle=False here on purpose. motion_consistency_loss and
    # smoothness_loss compare consecutive items *within a batch* as if
    # they were adjacent time steps. Stage 3's windowing concatenates
    # windows mission-by-mission in chronological order, so leaving this
    # unshuffled keeps most within-batch neighbours temporally close;
    # shuffling would compare unrelated windows from different missions
    # and inject nonsense gradients into those two loss terms.
    train_loader = DataLoader(
        SequenceDataset(train_data["X"], train_data["y"]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        SequenceDataset(val_data["X"], val_data["y"]),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.WEIGHT_DECAY)

    target_scale = torch.tensor(target_scaler.scale_, dtype=torch.float32, device=device)
    target_mean = torch.tensor(target_scaler.mean_, dtype=torch.float32, device=device)

    # Index of the measured total-field-related features used for the
    # magnetic consistency loss (Bx, By, Bz measured -- first 3 feature
    # columns per congif.FEATURE_COLUMNS).
    feature_scale = torch.tensor(feature_scaler.scale_[:3], dtype=torch.float32, device=device)
    feature_mean = torch.tensor(feature_scaler.mean_[:3], dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history = []

    for epoch in range(num_epochs):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            pred_scaled, log_var = model(xb)

            pred_physical = pred_scaled * target_scale + target_mean
            measured_field_scaled = xb[:, -1, :3]  # last time step, Bx/By/Bz meas
            measured_field_physical = measured_field_scaled * feature_scale + feature_mean

            loss, components = physics_informed_total_loss(
                pred_scaled,
                yb,
                pred_physical,
                measured_field_physical,
                log_var=log_var,
                lambda_position=lambda_position,
                lambda_magnetic=lambda_magnetic,
                lambda_motion=lambda_motion,
                lambda_smoothness=lambda_smoothness,
            )

            if epoch == 0 and len(train_losses) == 0:
                print("First batch physics losses:", components)

            if components["total"] > 10.0:
                print(f"SPIKE at epoch {epoch + 1}:", components)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(components["total"])

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred_scaled, log_var = model(xb)
                pred_physical = pred_scaled * target_scale + target_mean
                measured_field_scaled = xb[:, -1, :3]
                measured_field_physical = measured_field_scaled * feature_scale + feature_mean

                loss, components = physics_informed_total_loss(
                    pred_scaled,
                    yb,
                    pred_physical,
                    measured_field_physical,
                    log_var=log_var,
                    lambda_position=lambda_position,
                    lambda_magnetic=lambda_magnetic,
                    lambda_motion=lambda_motion,
                    lambda_smoothness=lambda_smoothness,
                )
                val_losses.append(components["total"])

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        print(f"[epoch {epoch + 1}/{num_epochs}] train={train_loss:.5f} val={val_loss:.5f}")

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    return model, history
