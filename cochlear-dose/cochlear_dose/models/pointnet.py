"""Moved unchanged from main_method/pointnet_l0_check.py, main_method/pointnet_ablation_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""



DEFAULT_DROPOUT = 0.3


def make_pointnet_class():
    import torch
    import torch.nn as nn

    class PointNetDose(nn.Module):
        def __init__(self, point_dim=8, global_dim=1, dropout=DEFAULT_DROPOUT):
            super().__init__()
            self.point_mlp = nn.Sequential(
                nn.Linear(point_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(128 + global_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, pts, glob):
            # pts: (B, N, 8), glob: (B, G)
            feat = self.point_mlp(pts)
            pooled = feat.max(dim=1).values
            return self.head(torch.cat([pooled, glob], dim=1)).squeeze(-1)

    return PointNetDose


def make_head_only_class():
    import torch.nn as nn

    class MLPHeadOnly(nn.Module):
        def __init__(self, global_dim=19, dropout=DEFAULT_DROPOUT):
            super().__init__()
            self.head = nn.Sequential(
                nn.Linear(global_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, glob):
            return self.head(glob).squeeze(-1)

    return MLPHeadOnly


def make_pointnet_mri_class():
    import torch
    import torch.nn as nn

    class PointNetDoseMRI(nn.Module):
        """Matches PointNetDose layer-for-layer at alpha=0 so initialization is identical to B."""

        def __init__(self, point_dim=8, global_dim=19, mri_dim=3, dropout=DEFAULT_DROPOUT):
            super().__init__()
            # Initialize base parameters FIRST in the exact same order as PointNetDose.
            self.point_mlp = nn.Sequential(
                nn.Linear(point_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(128 + global_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )
            # Zero-gated MRI residual branches: tanh(0) == 0 -> exact B output at init.
            self.mri_alpha = nn.Parameter(torch.zeros(1))
            self.mri_point_proj = nn.Linear(mri_dim, 64, bias=False)
            self.mri_tse_proj = nn.Linear(1, 64, bias=False)

        def forward(self, pts, glob, mri_pts, is_tse):
            gate = torch.tanh(self.mri_alpha)
            h = self.point_mlp[0](pts) + gate * self.mri_point_proj(mri_pts)
            h = self.point_mlp[1](h)
            h = self.point_mlp[2](h)
            h = self.point_mlp[3](h)
            h = self.point_mlp[4](h)
            h = self.point_mlp[5](h)
            pooled = h.max(dim=1).values
            x = torch.cat([pooled, glob], dim=1)
            z = self.head[0](x) + gate * self.mri_tse_proj(is_tse)
            z = self.head[1](z)
            z = self.head[2](z)
            return self.head[3](z).squeeze(-1)

    return PointNetDoseMRI
