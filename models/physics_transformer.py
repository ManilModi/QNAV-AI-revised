"""
Stage 6 -- Physics-Informed Transformer (main proposed model).

Sensor Sequence -> Embedding -> Transformer Encoder -> Temporal
Representation -> Position Head -> Predicted E/N/U

Stage 7 upgrades the output head from (E, N, U) to
(muE, muN, muU, sigmaE, sigmaN, sigmaU) so the model reports both a
position estimate and its confidence/uncertainty. The uncertainty head
is included here (rather than as a separate model) since it is a direct
extension of this architecture's output layer.
"""

import torch
import torch.nn as nn

import congif as cfg
from models.transformer import PositionalEncoding


class PhysicsInformedTransformer(nn.Module):
    def __init__(
        self,
        num_features,
        d_model=cfg.TRANSFORMER_D_MODEL,
        nhead=cfg.TRANSFORMER_NHEAD,
        num_layers=cfg.TRANSFORMER_LAYERS,
        dim_feedforward=cfg.TRANSFORMER_FF,
        dropout=cfg.DROPOUT,
        predict_uncertainty=True,
    ):
        super().__init__()

        self.predict_uncertainty = predict_uncertainty

        self.embedding = nn.Linear(num_features, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Position head: mean E / N / U
        self.position_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3),
        )

        # Stage 7: uncertainty head -> log-variance per axis
        if predict_uncertainty:
            self.log_var_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 3),
            )

    def temporal_representation(self, x):
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)
        return x  # [batch, seq_len, d_model]

    def forward(self, x):
        representation = self.temporal_representation(x)
        pooled = representation.mean(dim=1)

        position = self.position_head(pooled)

        if not self.predict_uncertainty:
            return position, None

        log_var = self.log_var_head(pooled)
        log_var = torch.clamp(log_var, cfg.MIN_LOG_VAR, cfg.MAX_LOG_VAR)

        return position, log_var
