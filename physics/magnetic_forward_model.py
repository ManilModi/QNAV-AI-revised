"""
Differentiable magnetic forward model: predicted position -> predicted
magnetic field, used by the magnetic-consistency loss. Mirrors (in a
differentiable, torch form) the synthetic field used in
simulate/nv_simulation.py, so predictions can be checked for physical
plausibility against the measured field even without knowing the true
position.
"""

import torch

TOTAL_FIELD_NT = 45000.0

ANOMALY_CENTERS = [
    (1500.0, 800.0, 900.0),
    (-2500.0, 2000.0, -600.0),
]


def predicted_field(position_enu, base_inclination_rad=0.6):
    """
    position_enu: [batch, 3] tensor of (E, N, U) in metres (physical
    units -- already inverse-transformed from the target scaler).
    Returns predicted (Bx, By, Bz) in nT, shape [batch, 3].
    """
    east = position_enu[:, 0]
    north = position_enu[:, 1]

    bx = TOTAL_FIELD_NT * torch.cos(torch.tensor(base_inclination_rad)) * torch.ones_like(east)
    by = TOTAL_FIELD_NT * 0.02 * torch.sin(east / 5000.0)
    bz = TOTAL_FIELD_NT * torch.sin(torch.tensor(base_inclination_rad)) * torch.ones_like(east)

    for cx, cy, amp in ANOMALY_CENTERS:
        r2 = (east - cx) ** 2 + (north - cy) ** 2 + 1.0
        bz = bz + amp * 2.0e7 / r2

    return torch.stack([bx, by, bz], dim=1)
