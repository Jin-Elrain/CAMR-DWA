"""Matched GRU/LSTM trajectory baselines; cell type is their only architectural difference."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RecurrentPredictor(nn.Module):
    def __init__(self, cell_type: str, hidden_size: int = 128,
                 dropout: float = 0.1, coordinate_scale_m: float = 10.0):
        super().__init__()
        if cell_type not in ("GRU", "LSTM"):
            raise ValueError("cell_type must be GRU or LSTM")
        if coordinate_scale_m <= 0:
            raise ValueError("coordinate_scale_m must be positive")
        cell = nn.GRU if cell_type == "GRU" else nn.LSTM
        self.target_encoder = cell(2, hidden_size, num_layers=1, batch_first=True)
        self.neighbor_encoder = cell(2, hidden_size, num_layers=1, batch_first=True)
        fused_size = 3 * (hidden_size + 2)
        self.head = nn.Sequential(
            nn.Linear(fused_size, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 24),
        )
        self.cell_type = cell_type
        self.coordinate_scale_m = coordinate_scale_m

    @staticmethod
    def _last_hidden(encoder: nn.Module, sequence: torch.Tensor) -> torch.Tensor:
        _, state = encoder(sequence)
        hidden = state[0] if isinstance(state, tuple) else state
        return hidden[-1]

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        target = inputs["target_history_xy"].float()
        neighbors = inputs["neighbor_history_xy"].float()
        mask = inputs["neighbor_mask"].bool()
        agent_type = inputs["agent_type"].long()
        neighbor_type = inputs["neighbor_type"].long()
        if target.ndim != 3 or target.shape[1:] != (5, 2):
            raise ValueError("target_history_xy must be [B,5,2]")
        batch, maximum, steps, coords = neighbors.shape
        if batch != len(target) or (steps, coords) != (5, 2) or mask.shape != (batch, maximum):
            raise ValueError("Neighbor positions/mask must be [B,M,5,2]/[B,M]")
        if agent_type.shape != (batch,) or neighbor_type.shape != (batch, maximum):
            raise ValueError("Agent type shapes are incorrect")
        target_state = self._last_hidden(self.target_encoder, target / self.coordinate_scale_m)
        neighbor_state = self._last_hidden(
            self.neighbor_encoder, neighbors.reshape(batch * maximum, steps, coords) / self.coordinate_scale_m,
        ).reshape(batch, maximum, -1)
        target_feature = torch.cat((target_state, F.one_hot(agent_type, 2).float()), dim=-1)
        neighbor_feature = torch.cat((neighbor_state, F.one_hot(neighbor_type.clamp(min=0), 2).float()), dim=-1)
        masked = neighbor_feature * mask.unsqueeze(-1)
        mean_feature = masked.sum(dim=1) / mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
        max_feature = neighbor_feature.masked_fill(~mask.unsqueeze(-1), torch.finfo(neighbor_feature.dtype).min).amax(dim=1)
        max_feature = torch.where(mask.any(dim=1, keepdim=True), max_feature, torch.zeros_like(max_feature))
        fused = torch.cat((target_feature, mean_feature, max_feature), dim=-1)
        return self.head(fused).reshape(batch, 12, 2) * self.coordinate_scale_m


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
