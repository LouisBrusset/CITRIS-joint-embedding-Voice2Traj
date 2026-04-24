"""
model.py — StepPredictor head for next-step trajectory prediction.

Takes the MAE encoder output at the 4 masked positions and predicts
the 4 future delta z-scores (one per timestep) in a single forward pass.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class StepPredictor(nn.Module):
    """
    One-shot predictor of future trajectory steps from MAE encoder representations.

    Architecture
    ------------
    Input  : (B, N_FUTURE, D_MODEL)  — encoder output at the masked positions
    Flatten: (B, N_FUTURE * D_MODEL)
    MLP    : Linear -> GELU -> LayerNorm  (repeated for each hidden dim)
    Output : (B, N_FUTURE, N_FEATURES)   — predicted delta z-scores

    The output is in the same normalised delta space used by the MAE:
        delta[t] = z_score[t] - z_score[t-1]   (with delta[0] = z_score[0])
    To recover absolute raw values, cumsum the deltas -> z_scores, then
    denormalise with (feature_mean, feature_std) from the MAE checkpoint.
    """

    def __init__(
        self,
        d_model:     int       = 128,
        n_future:    int       = 4,
        n_features:  int       = 6,
        hidden_dims: list[int] = None,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256]

        self.n_future   = n_future
        self.n_features = n_features

        in_dim  = n_future * d_model    # 4 * 128 = 512
        out_dim = n_future * n_features # 4 * 6   = 24

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.GELU())
            layers.append(nn.LayerNorm(h))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, masked_reps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            masked_reps: (B, N_FUTURE, D_MODEL)
        Returns:
            (B, N_FUTURE, N_FEATURES)  predicted delta z-scores
        """
        B = masked_reps.size(0)
        flat = masked_reps.reshape(B, -1)                   # (B, N_FUTURE * D_MODEL)
        out  = self.net(flat)                               # (B, N_FUTURE * N_FEATURES)
        return out.reshape(B, self.n_future, self.n_features)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
