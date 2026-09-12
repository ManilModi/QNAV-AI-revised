"""
Stage 4 -- BiLSTM deep-learning baseline.

Input Sequence -> Feature Embedding -> 2-layer BiLSTM -> Dropout ->
Fully Connected -> E / N / U

Purpose: establish whether temporal deep learning improves navigation
estimation over the classical XGBoost baseline.
"""

import torch
import torch.nn as nn

import congif as cfg


class BiLSTMNavigator(nn.Module):
    def __init__(
        self,
        num_features,
        hidden_size=cfg.HIDDEN_SIZE,
        num_layers=cfg.NUM_LSTM_LAYERS,
        dropout=cfg.DROPOUT,
    ):
        super().__init__()

        self.embedding = nn.Linear(num_features, hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 3),
        )

    def forward(self, x):
        # x: [batch, seq_len, num_features]
        x = self.embedding(x)
        out, _ = self.lstm(x)
        last = out[:, -1, :]  # final time-step representation
        last = self.dropout(last)
        position = self.head(last)
        return position
