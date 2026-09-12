"""
Stage 5 -- Temporal Transformer deep-learning baseline.

Input Sequence -> Linear Embedding -> Positional Encoding ->
Transformer Encoder -> Temporal Pooling -> Regression Head -> E / N / U

Purpose: determine whether attention-based temporal modelling captures
useful long-range navigation dependencies.
"""

import math

import torch
import torch.nn as nn

import congif as cfg


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        num_features,
        d_model=cfg.TRANSFORMER_D_MODEL,
        nhead=cfg.TRANSFORMER_NHEAD,
        num_layers=cfg.TRANSFORMER_LAYERS,
        dim_feedforward=cfg.TRANSFORMER_FF,
        dropout=cfg.DROPOUT,
    ):
        super().__init__()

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

        self.regression_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3),
        )

    def encode(self, x):
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)
        pooled = x.mean(dim=1)  # temporal pooling
        return pooled

    def forward(self, x):
        pooled = self.encode(x)
        position = self.regression_head(pooled)
        return position
