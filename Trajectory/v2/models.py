"""Matched K=1/K=6 temporal-interaction Transformers and six-feature RNNs."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .contract import HISTORY, FUTURE, MAX_NEIGHBORS, FEATURE_SCALES


class FeatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scales", torch.tensor(FEATURE_SCALES, dtype=torch.float32))

    def forward(self, features):
        return features / self.scales


def checked_inputs(inputs):
    target = inputs["target_history_features"].float()
    neighbors = inputs["neighbor_history_features"].float()
    mask = inputs["neighbor_mask"].bool()
    kinds = inputs["agent_type"].long()
    neighbor_kinds = inputs["neighbor_type"].long()
    b = len(target)
    if (target.shape != (b, HISTORY, 6) or neighbors.shape != (b, MAX_NEIGHBORS, HISTORY, 6)
            or mask.shape != (b, MAX_NEIGHBORS) or kinds.shape != (b,)
            or neighbor_kinds.shape != mask.shape or not torch.isfinite(target).all()
            or not torch.isfinite(neighbors[mask]).all() or not torch.all((kinds >= 0) & (kinds <= 1))
            or not torch.all((neighbor_kinds[mask] >= 0) & (neighbor_kinds[mask] <= 1))):
        raise ValueError("Malformed v2 history, masks or class IDs")
    # Eliminate even NaN/extreme padding before temporal encoding.
    neighbors = neighbors.masked_fill(~mask[:, :, None, None], 0)
    return target, neighbors, mask, kinds, neighbor_kinds


class InteractionTransformer(nn.Module):
    def __init__(self, num_modes=6, width=256, heads=8, feedforward=1024,
                 temporal_layers=2, agent_layers=2, dropout=.1):
        super().__init__()
        if num_modes not in (1, 6) or width <= 0 or heads <= 0 or width % heads:
            raise ValueError("Expected K=1/6 and valid attention dimensions")
        self.num_modes = num_modes
        self.scaler = FeatureScaler()
        self.input_projection = nn.Linear(6, width)
        times = torch.arange(HISTORY).float()[:, None]
        frequency = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.) / width))
        encoding = torch.zeros(HISTORY, width)
        encoding[:, 0::2] = torch.sin(times * frequency)
        encoding[:, 1::2] = torch.cos(times * frequency[:encoding[:, 1::2].shape[1]])
        self.register_buffer("time_encoding", encoding)
        self.role_embedding = nn.Embedding(2, width)
        self.type_embedding = nn.Embedding(3, width, padding_idx=0)
        def encoder(layers):
            layer = nn.TransformerEncoderLayer(width, heads, feedforward, dropout,
                                               activation="gelu", batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.temporal_encoder = encoder(temporal_layers)
        self.agent_encoder = encoder(agent_layers)
        self.target_query = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.mode_embedding = nn.Embedding(num_modes, width)
        self.trajectory_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                             nn.ReLU(), nn.Linear(width, FUTURE * 2))
        self.probability_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                              nn.ReLU(), nn.Linear(width, num_modes))

    def encode(self, inputs):
        target, neighbors, mask, kinds, neighbor_kinds = checked_inputs(inputs)
        b = len(target)
        agents = torch.cat((target[:, None], neighbors), dim=1)
        tokens = self.input_projection(self.scaler(agents)).reshape(b * 9, HISTORY, -1)
        tokens = self.temporal_encoder(tokens + self.time_encoding[None])[:, -1].reshape(b, 9, -1)
        roles = torch.ones(9, dtype=torch.long, device=target.device)
        roles[0] = 0
        semantic = torch.cat((kinds[:, None] + 1, torch.where(mask, neighbor_kinds + 1, 0)), 1)
        tokens = tokens + self.role_embedding(roles)[None] + self.type_embedding(semantic)
        padding = torch.cat((torch.zeros(b, 1, dtype=torch.bool, device=mask.device), ~mask), 1)
        interaction = self.agent_encoder(tokens, src_key_padding_mask=padding)
        context, _ = self.target_query(interaction[:, :1], interaction, interaction,
                                       key_padding_mask=padding, need_weights=False)
        return context[:, 0]

    def forward(self, inputs):
        context = self.encode(inputs)
        modes = self.mode_embedding.weight[None] + context[:, None]
        paths = self.trajectory_head(modes).reshape(-1, self.num_modes, FUTURE, 2) * 10.
        logits = self.probability_head(context)
        return {"trajectories_xy": paths, "mode_logits": logits,
                "mode_probabilities": logits.softmax(-1)}

    @torch.inference_mode()
    def predict(self, inputs):
        was_training = self.training
        try:
            self.eval()
            return self(inputs)
        finally:
            self.train(was_training)


class SingleTrajectoryTransformer(InteractionTransformer):
    def __init__(self, **kwargs):
        super().__init__(num_modes=1, **kwargs)

    def forward(self, inputs):
        return super().forward(inputs)["trajectories_xy"][:, 0]


class MultiTrajectoryTransformer(InteractionTransformer):
    def __init__(self, **kwargs):
        super().__init__(num_modes=6, **kwargs)


class RecurrentPredictor(nn.Module):
    def __init__(self, cell_type, hidden_size=128, dropout=.1, coordinate_scale_m=10.):
        super().__init__()
        if cell_type not in ("GRU", "LSTM") or coordinate_scale_m != 10.:
            raise ValueError("Expected GRU/LSTM and the v2 10m output scale")
        self.scaler = FeatureScaler()
        cell = nn.GRU if cell_type == "GRU" else nn.LSTM
        self.target_encoder = cell(6, hidden_size, batch_first=True)
        self.neighbor_encoder = cell(6, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(3 * (hidden_size + 2), 256), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(256, FUTURE * 2))

    @staticmethod
    def last_hidden(cell, sequence):
        _, state = cell(sequence)
        return (state[0] if isinstance(state, tuple) else state)[-1]

    def forward(self, inputs):
        target, neighbors, mask, kinds, nkinds = checked_inputs(inputs)
        b = len(target)
        th = self.last_hidden(self.target_encoder, self.scaler(target))
        nh = self.last_hidden(self.neighbor_encoder, self.scaler(neighbors).reshape(b * 8, HISTORY, 6)).reshape(b, 8, -1)
        target_token = torch.cat((th, F.one_hot(kinds, 2).float()), -1)
        neighbor_token = torch.cat((nh, F.one_hot(nkinds.clamp(0, 1), 2).float()), -1)
        mean = (neighbor_token * mask[..., None]).sum(1) / mask.sum(1).clamp(min=1)[:, None]
        maximum = neighbor_token.masked_fill(~mask[..., None], torch.finfo(nh.dtype).min).amax(1)
        maximum = torch.where(mask.any(1)[:, None], maximum, torch.zeros_like(maximum))
        return self.head(torch.cat((target_token, mean, maximum), -1)).reshape(b, FUTURE, 2) * 10.
