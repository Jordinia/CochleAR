"""Moved unchanged from main_method/gcag_v2_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

import math
from cochlear_dose.models import gcag as g0
from cochlear_dose.models.pointnet import DEFAULT_DROPOUT
from cochlear_dose.points import N_COCHLEA_PTS
from cochlear_dose.points import N_TUMOUR_PTS


D_MODEL, N_HEADS, D_HEAD = g0.D_MODEL, g0.N_HEADS, g0.D_HEAD


NODE_MRI_DIM = 11
GAP_DIM = 3


def make_v2_class():
    import torch
    import torch.nn as nn

    class GCAGv2(nn.Module):
        def __init__(self, global_dim, summary=False, point_dose=False, mri_gap=False, mri_points=False,
                     no_edge_bias=False, edge_distance_only=False, dropout=DEFAULT_DROPOUT):
            super().__init__()
            self.summary, self.point_dose, self.mri_gap, self.mri_points = summary, point_dose, mri_gap, mri_points
            self.no_edge_bias, self.edge_distance_only = no_edge_bias, edge_distance_only
            nfd = g0.NODE_FEATURE_DIM
            self.tumour_enc = nn.Sequential(nn.Linear(nfd, D_MODEL), nn.LayerNorm(D_MODEL), nn.ReLU())
            self.cochlea_enc = nn.Sequential(nn.Linear(nfd, D_MODEL), nn.LayerNorm(D_MODEL), nn.ReLU())
            self.edge_bias_mlp = nn.Sequential(nn.Linear(g0.EDGE_FEATURE_DIM, g0.EDGE_HIDDEN_DIM), nn.ReLU(),
                                               nn.Linear(g0.EDGE_HIDDEN_DIM, N_HEADS))
            if summary:
                self.sum_to_tumour = nn.Linear(D_MODEL, D_MODEL)
                self.sum_to_cochlea = nn.Linear(D_MODEL, D_MODEL)
            if mri_gap:
                self.gap_mlp = nn.Sequential(nn.Linear(GAP_DIM, g0.EDGE_HIDDEN_DIM), nn.ReLU(),
                                             nn.Linear(g0.EDGE_HIDDEN_DIM, N_HEADS))
                self.alpha_gap = nn.Parameter(torch.zeros(1))
            if mri_points:
                self.point_mri = nn.Sequential(nn.Linear(NODE_MRI_DIM, D_MODEL), nn.ReLU(), nn.Linear(D_MODEL, D_MODEL))
                self.alpha_points = nn.Parameter(torch.zeros(1))
            self.w_query = nn.Linear(D_MODEL, D_MODEL)
            self.w_key = nn.Linear(D_MODEL, D_MODEL)
            self.w_value = nn.Linear(D_MODEL, D_MODEL)
            self.w_out = nn.Linear(D_MODEL, D_MODEL)
            self.attn_dropout = nn.Dropout(dropout)
            self.attn_residual_dropout = nn.Dropout(dropout)
            self.attn_norm = nn.LayerNorm(D_MODEL)
            self.ffn = nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.ReLU(), nn.Dropout(dropout), nn.Linear(D_MODEL, D_MODEL))
            self.ffn_residual_dropout = nn.Dropout(dropout)
            self.ffn_norm = nn.LayerNorm(D_MODEL)
            self.head = nn.Sequential(nn.Linear(2 * D_MODEL + global_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
            if point_dose:
                self.dose_head = nn.Sequential(nn.Linear(D_MODEL, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, points, edge_features, glob, gap=None, node_mri=None, return_extra=False):
            b = points.shape[0]
            nfd = g0.NODE_FEATURE_DIM
            tumour_h = self.tumour_enc(points[:, :N_TUMOUR_PTS, :nfd])
            cochlea_h = self.cochlea_enc(points[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, :nfd])
            if self.mri_points:
                tumour_h = tumour_h + torch.tanh(self.alpha_points) * self.point_mri(node_mri)
            if self.summary:
                s = tumour_h.max(dim=1).values
                tumour_h = tumour_h + self.sum_to_tumour(s)[:, None, :]
                cochlea_h = cochlea_h + self.sum_to_cochlea(s)[:, None, :]
            q = self.w_query(cochlea_h).view(b, N_COCHLEA_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
            k = self.w_key(tumour_h).view(b, N_TUMOUR_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
            v = self.w_value(tumour_h).view(b, N_TUMOUR_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
            if self.edge_distance_only:          # keep the 3 distance terms, drop the 3 direction terms
                edge_features = torch.cat([edge_features[..., :3], torch.zeros_like(edge_features[..., 3:])], -1)
            bias = self.edge_bias_mlp(edge_features)
            if self.no_edge_bias:                # plain attention: no geometric steering at all
                bias = torch.zeros_like(bias)
            if self.mri_gap:
                bias = bias + torch.tanh(self.alpha_gap) * self.gap_mlp(gap)
            logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D_HEAD) + bias.permute(0, 3, 1, 2)
            attn = torch.softmax(logits, dim=-1)
            ctx = torch.matmul(self.attn_dropout(attn), v).permute(0, 2, 1, 3).reshape(b, N_COCHLEA_PTS, D_MODEL)
            cochlea_h = self.attn_norm(cochlea_h + self.attn_residual_dropout(self.w_out(ctx)))
            cochlea_h = self.ffn_norm(cochlea_h + self.ffn_residual_dropout(self.ffn(cochlea_h)))
            pooled = torch.cat([cochlea_h.mean(dim=1), cochlea_h.max(dim=1).values], dim=-1)
            pred = self.head(torch.cat([pooled, glob], dim=1)).squeeze(-1)
            node = self.dose_head(cochlea_h).squeeze(-1) if self.point_dose else None
            if return_extra:
                return pred, node, attn.mean(dim=(1, 2))
            return pred, node

    return GCAGv2
