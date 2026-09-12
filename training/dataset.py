import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    """Wraps windowed [N, seq_len, F] sequences and [N, 3] ENU targets."""

    def __init__(self, X, y, t=None, mission_ids=None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.t = t
        self.mission_ids = mission_ids

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
