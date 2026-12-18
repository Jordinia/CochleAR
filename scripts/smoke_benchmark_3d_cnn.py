#!/usr/bin/env python3
"""Measured PyTorch GPU smoke benchmark on RTX 3060 for 3D scalar cochlear dose regression."""
import json
import os
import time
import torch
import torch.nn as nn

class ResBlock3D(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_c, affine=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_c, affine=True)
        self.skip = nn.Identity() if (in_c == out_c and stride == 1) else nn.Sequential(
            nn.Conv3d(in_c, out_c, 1, stride=stride, bias=False),
            nn.InstanceNorm3d(out_c, affine=True),
        )

    def forward(self, x):
        return self.act(self.norm2(self.conv2(self.act(self.norm1(self.conv1(x))))) + self.skip(x))


class CochleaROIScalarResNet(nn.Module):
    """Lightweight 3D Residual Encoder with fine-scale Cochlea+TV masked ROI pooling + GAP + Rx."""
    def __init__(self, in_channels=6, widths=(24, 48, 96, 192)):
        super().__init__()
        w1, w2, w3, w4 = widths
        # Keep stride=1 at stem so tiny ~40-voxel cochlea features are not immediately blurred
        self.stem = ResBlock3D(in_channels, w1, stride=1)
        self.stage1 = ResBlock3D(w1, w2, stride=2)  # /2
        self.stage2 = ResBlock3D(w2, w3, stride=2)  # /4
        self.stage3 = ResBlock3D(w3, w4, stride=2)  # /8
        # Feature dim: stage1 cochlea ROI pool (w2) + stage1 TV ROI pool (w2) + stage3 GAP (w4) + Rx/13 (1)
        self.head = nn.Sequential(
            nn.Linear(w2 * 2 + w4 + 1, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def _masked_avg(self, feat, mask):
        m = nn.functional.interpolate(mask, size=feat.shape[2:], mode="nearest")
        denom = m.sum(dim=(2, 3, 4)).clamp_min(1.0)
        return (feat * m).sum(dim=(2, 3, 4)) / denom

    def forward(self, x, tv_mask, co_mask, rx_norm):
        f0 = self.stem(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        co_feat = self._masked_avg(f1, co_mask)
        tv_feat = self._masked_avg(f1, tv_mask)
        gap = f3.mean(dim=(2, 3, 4))
        z = torch.cat([co_feat, tv_feat, gap, rx_norm[:, None]], dim=1)
        return self.head(z).squeeze(1)


def bench(crop_sz, batch_size, in_ch, widths=(24, 48, 96, 192), n_iters=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CochleaROIScalarResNet(in_channels=in_ch, widths=widths).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    x = torch.randn(batch_size, in_ch, crop_sz, crop_sz, crop_sz, device=device)
    tv_m = (torch.rand(batch_size, 1, crop_sz, crop_sz, crop_sz, device=device) > 0.95).float()
    co_m = (torch.rand(batch_size, 1, crop_sz, crop_sz, crop_sz, device=device) > 0.995).float()
    rx_n = torch.ones(batch_size, device=device)
    y = torch.full((batch_size,), 3.0, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    # Warmup
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = model(x, tv_m, co_m, rx_n)
            loss = nn.functional.l1_loss(pred, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = model(x, tv_m, co_m, rx_n)
            loss = nn.functional.l1_loss(pred, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / n_iters
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    # 114 training samples / batch_size steps per epoch * 80 epochs
    steps_per_ep = max(1, 114 // batch_size)
    est_fold_min = (steps_per_ep * dt * 80) / 60.0
    return {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "crop": f"{crop_sz}^3",
        "batch_size": batch_size,
        "in_channels": in_ch,
        "widths": list(widths),
        "params_M": round(n_params / 1e6, 3),
        "ms_per_step": round(dt * 1000, 1),
        "peak_vram_mb": round(vram_mb, 1),
        "est_80ep_1fold_min": round(est_fold_min, 2),
        "est_80ep_5fold_min": round(est_fold_min * 5, 2),
    }


if __name__ == "__main__":
    results = [
        bench(64, 4, 4, (24, 48, 96, 192)),
        bench(64, 4, 6, (24, 48, 96, 192)),
        bench(96, 4, 6, (24, 48, 96, 192)),
        bench(64, 4, 6, (32, 64, 128, 256)),
    ]
    out_p = "/home/jordinia/Documents/Projects/aiim-gamma-knife-research/data/audit/cnn_smoke_benchmark_20261215.json"
    with open(out_p, "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))
