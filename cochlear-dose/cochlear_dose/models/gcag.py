"""Moved unchanged from main_method/gcag_l0_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

import math
from cochlear_dose.models.pointnet import DEFAULT_DROPOUT
from cochlear_dose.points import N_COCHLEA_PTS
from cochlear_dose.points import N_TUMOUR_PTS


D_MODEL = 48
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS
EDGE_FEATURE_DIM = 6
EDGE_HIDDEN_DIM = 16
NODE_FEATURE_DIM = 7
DISTANCE_DECAY_MM = 3.0


def compute_edge_features(points_mm):
    """SE(3)-invariant bipartite edge features (B, 64, 256, 6) from mm-space points (B, 320, >=6).

    Cochlea node i is the query, tumour node j is the key. Features per edge:
    log1p(d), 1 / (d + 1), exp(-d / 3), n_T . (-u), n_C . u, n_T . n_C with u = delta / (d + 1e-6).
    """
    import torch

    tumour_xyz = points_mm[:, :N_TUMOUR_PTS, 0:3]
    tumour_normal = points_mm[:, :N_TUMOUR_PTS, 3:6]
    cochlea_xyz = points_mm[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, 0:3]
    cochlea_normal = points_mm[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, 3:6]

    delta = tumour_xyz[:, None, :, :] - cochlea_xyz[:, :, None, :]
    distance = torch.sqrt((delta ** 2).sum(dim=-1) + 1e-12)
    unit = delta / (distance[..., None] + 1e-6)

    tumour_normal_b = tumour_normal[:, None, :, :]
    cochlea_normal_b = cochlea_normal[:, :, None, :]
    tumour_facing = (tumour_normal_b * (-unit)).sum(dim=-1)
    cochlea_facing = (cochlea_normal_b * unit).sum(dim=-1)
    normal_alignment = (tumour_normal_b * cochlea_normal_b).sum(dim=-1)

    return torch.stack([
        torch.log1p(distance),
        1.0 / (distance + 1.0),
        torch.exp(-distance / DISTANCE_DECAY_MM),
        tumour_facing,
        cochlea_facing,
        normal_alignment,
    ], dim=-1)


def make_gcag_class():
    import torch
    import torch.nn as nn

    class GeometricCrossAttentionDose(nn.Module):
        def __init__(self, global_dim=1, dropout=DEFAULT_DROPOUT):
            super().__init__()
            self.tumour_enc = nn.Sequential(nn.Linear(NODE_FEATURE_DIM, D_MODEL), nn.LayerNorm(D_MODEL), nn.ReLU())
            self.cochlea_enc = nn.Sequential(nn.Linear(NODE_FEATURE_DIM, D_MODEL), nn.LayerNorm(D_MODEL), nn.ReLU())
            self.edge_bias_mlp = nn.Sequential(
                nn.Linear(EDGE_FEATURE_DIM, EDGE_HIDDEN_DIM), nn.ReLU(), nn.Linear(EDGE_HIDDEN_DIM, N_HEADS)
            )
            self.w_query = nn.Linear(D_MODEL, D_MODEL)
            self.w_key = nn.Linear(D_MODEL, D_MODEL)
            self.w_value = nn.Linear(D_MODEL, D_MODEL)
            self.w_out = nn.Linear(D_MODEL, D_MODEL)
            self.attn_dropout = nn.Dropout(dropout)
            self.attn_residual_dropout = nn.Dropout(dropout)
            self.attn_norm = nn.LayerNorm(D_MODEL)
            self.ffn = nn.Sequential(
                nn.Linear(D_MODEL, D_MODEL), nn.ReLU(), nn.Dropout(dropout), nn.Linear(D_MODEL, D_MODEL)
            )
            self.ffn_residual_dropout = nn.Dropout(dropout)
            self.ffn_norm = nn.LayerNorm(D_MODEL)
            self.head = nn.Sequential(
                nn.Linear(2 * D_MODEL + global_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
            )

        def forward(self, points, edge_features, glob, return_attn=False):
            # points: (B, 320, >=7) scaled; edge_features: (B, 64, 256, 6); glob: (B, G)
            batch = points.shape[0]
            tumour_h = self.tumour_enc(points[:, :N_TUMOUR_PTS, :NODE_FEATURE_DIM])
            cochlea_h = self.cochlea_enc(points[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, :NODE_FEATURE_DIM])

            query = self.w_query(cochlea_h).view(batch, N_COCHLEA_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
            key = self.w_key(tumour_h).view(batch, N_TUMOUR_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
            value = self.w_value(tumour_h).view(batch, N_TUMOUR_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
            edge_bias = self.edge_bias_mlp(edge_features).permute(0, 3, 1, 2)  # (B, 4, 64, 256)

            logits = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(D_HEAD) + edge_bias
            attn = torch.softmax(logits, dim=-1)
            context = torch.matmul(self.attn_dropout(attn), value)  # (B, 4, 64, 12)
            context = context.permute(0, 2, 1, 3).reshape(batch, N_COCHLEA_PTS, D_MODEL)
            cochlea_h = self.attn_norm(cochlea_h + self.attn_residual_dropout(self.w_out(context)))
            cochlea_h = self.ffn_norm(cochlea_h + self.ffn_residual_dropout(self.ffn(cochlea_h)))

            pooled = torch.cat([cochlea_h.mean(dim=1), cochlea_h.max(dim=1).values], dim=-1)
            prediction = self.head(torch.cat([pooled, glob], dim=1)).squeeze(-1)
            if return_attn:
                return prediction, attn.mean(dim=(1, 2))  # (B, 256)
            return prediction

    return GeometricCrossAttentionDose
