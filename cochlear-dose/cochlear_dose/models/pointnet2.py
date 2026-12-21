"""Moved unchanged from main_method/pointnet2_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

from cochlear_dose.models import pointnet as p0


SA = ((64, 16, (32, 64)), (16, 8, (64, 128)))
GLOBAL_MLP = (128,)


def make_pointnet2_class():
    import torch
    import torch.nn as nn

    def mlp(sizes):
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.ReLU()]
        return nn.Sequential(*layers)

    def fps(xyz, k):
        """Farthest-point sampling, start at index 0 (the tumour point closest to the cochlea). xyz (B, N, 3)."""
        B, N, _ = xyz.shape
        idx = torch.zeros(B, k, dtype=torch.long, device=xyz.device)
        dist = torch.full((B, N), float("inf"), device=xyz.device)
        far = torch.zeros(B, dtype=torch.long, device=xyz.device)
        ar = torch.arange(B, device=xyz.device)
        for i in range(k):
            idx[:, i] = far
            d = ((xyz - xyz[ar, far][:, None, :]) ** 2).sum(-1)
            dist = torch.minimum(dist, d)
            far = dist.argmax(-1)
        return idx

    def gather(x, idx):
        """x (B, N, C), idx (B, ...) -> (B, ..., C)."""
        B = x.shape[0]
        flat = idx.reshape(B, -1)
        out = torch.gather(x, 1, flat[..., None].expand(-1, -1, x.shape[-1]))
        return out.reshape(*idx.shape, x.shape[-1])

    class SetAbstraction(nn.Module):
        def __init__(self, n_centres, k, in_dim, sizes):
            super().__init__()
            self.n_centres, self.k = n_centres, k
            self.mlp = mlp((in_dim + 3,) + tuple(sizes))

        def forward(self, xyz, feat):
            c_idx = fps(xyz, self.n_centres)                       # (B, M)
            c_xyz = gather(xyz, c_idx)                             # (B, M, 3)
            nn_idx = torch.cdist(c_xyz, xyz).topk(self.k, dim=-1, largest=False).indices   # (B, M, k)
            g_xyz = gather(xyz, nn_idx) - c_xyz[:, :, None, :]     # relative coordinates
            g_feat = gather(feat, nn_idx)
            h = self.mlp(torch.cat([g_xyz, g_feat], dim=-1))       # (B, M, k, C)
            return c_xyz, h.max(dim=2).values

    class PointNet2Dose(nn.Module):
        def __init__(self, point_dim=8, global_dim=1, dropout=p0.DEFAULT_DROPOUT):
            super().__init__()
            dims, self.sa = point_dim, nn.ModuleList()
            for m, k, sizes in SA:
                self.sa.append(SetAbstraction(m, k, dims, sizes))
                dims = sizes[-1]
            self.glob_mlp = mlp((dims + 3,) + GLOBAL_MLP)
            self.head = nn.Sequential(nn.Linear(GLOBAL_MLP[-1] + global_dim, 64), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(64, 1))

        def forward(self, pts, glob):
            xyz, feat = pts[..., :3].contiguous(), pts
            for sa in self.sa:
                xyz, feat = sa(xyz, feat)
            pooled = self.glob_mlp(torch.cat([xyz, feat], dim=-1)).max(dim=1).values
            return self.head(torch.cat([pooled, glob], dim=1)).squeeze(-1)

    return PointNet2Dose
