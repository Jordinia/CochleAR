#!/usr/bin/env python3
"""Optional Pretrained 3D MRI Backbone Experiment (E1):
MedicalNet Med3D ResNet-10 (23 medical datasets, Chen et al. 2019, pre-2021 zero VS-SEG leakage)
with late fusion to geometric SDM + masks + Rx for small-sample (n=142) cochlear dose regression.
"""
import argparse
import json
import os
import time
import urllib.request

def _preinit():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--project_root", type=str, default=os.environ.get("PROJECT_ROOT", "/home/digilab/Documents/testing/aiim-cochlear-dose-regression"))
    ns, _ = p.parse_known_args()
    os.environ["ROCR_VISIBLE_DEVICES"] = str(ns.gpu)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    mb = os.path.join(ns.project_root, ".miopen")
    os.environ["MIOPEN_USER_DB_PATH"] = os.path.join(mb, f"db_gpu{ns.gpu}")
    os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = os.path.join(mb, f"cache_gpu{ns.gpu}")
    os.makedirs(os.environ["MIOPEN_USER_DB_PATH"], exist_ok=True)
    os.makedirs(os.environ["MIOPEN_CUSTOM_CACHE_DIR"], exist_ok=True)
    return ns

_E = _preinit()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from train_3d_cnn import CacheDataset, ResBlock3D, evaluate_loader, gpu_augment_batch, set_seed

MED3D_URL = "https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet10/resolve/main/resnet_10_23dataset.pth"


def downsample_basic_block(x, planes, stride):
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    zero_pads = torch.zeros(out.size(0), planes - out.size(1), out.size(2), out.size(3), out.size(4), device=out.device, dtype=out.dtype)
    return torch.cat([out, zero_pads], dim=1)


class Med3DBasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, 3, stride=1, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class Med3DResNet10Backbone(nn.Module):
    """Exact MedicalNet ResNet-10 architecture matching resnet_10_23dataset.pth keys."""
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 1, shortcut_type="B", stride=1, dilation=1)
        self.layer2 = self._make_layer(128, 1, shortcut_type="B", stride=2, dilation=1)
        self.layer3 = self._make_layer(256, 1, shortcut_type="B", stride=2, dilation=2)
        self.layer4 = self._make_layer(512, 1, shortcut_type="B", stride=2, dilation=4)

    def _make_layer(self, planes, blocks, shortcut_type, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes),
            )
        layers = [Med3DBasicBlock(self.inplanes, planes, stride, dilation, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(Med3DBasicBlock(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def forward_feats(self, x1):
        h = self.relu(self.bn1(self.conv1(x1)))  # /2 (64 ch)
        h_pool = self.maxpool(h)                 # /4
        l1 = self.layer1(h_pool)                 # /4 (64 ch)
        l2 = self.layer2(l1)                     # /8 (128 ch)
        l3 = self.layer3(l2)                     # /8 (256 ch)
        l4 = self.layer4(l3)                     # /8 (512 ch)
        return h, l1, l4


class Med3DFusionNet(nn.Module):
    """Frozen/fine-tuned Med3D T1+T2 encoders fused with fine-res 4-channel Geometry stem."""
    def __init__(self, weights_path, freeze_mri=True):
        super().__init__()
        self.med_t1 = Med3DResNet10Backbone()
        self.med_t2 = Med3DResNet10Backbone()
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        cleaned = {k.replace("module.", ""): v for k, v in sd.items() if k.replace("module.", "") in self.med_t1.state_dict()}
        assert len(cleaned) >= 40, f"Unexpected Med3D keys matched: {len(cleaned)}"
        self.med_t1.load_state_dict(cleaned, strict=True)
        self.med_t2.load_state_dict(cleaned, strict=True)
        if freeze_mri:
            for p in list(self.med_t1.parameters()) + list(self.med_t2.parameters()):
                p.requires_grad = False

        # Compact geometry branch (TV_mask, CO_mask, TV_SDM, CO_SDM)
        self.g_stem = ResBlock3D(4, 24, stride=1)
        self.g_s1 = ResBlock3D(24, 48, stride=2)
        self.g_s2 = ResBlock3D(48, 96, stride=2)
        # Pooled dims:
        # geom: g_stem(co+tv)=48 + g_s1(co+tv)=96 + g_s2 GAP=96
        # med3d T1 & T2: conv1 /2 (co+tv = 2*64*2 = 256) + l4 GAP (512*2 = 1024) -> project down cleanly
        self.mri_proj = nn.Sequential(nn.Linear(256 + 1024, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(
            nn.LayerNorm(48 + 96 + 96 + 64 + 1),
            nn.Linear(48 + 96 + 96 + 64 + 1, 128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _pool(feat, mask):
        f = feat.float()
        m = mask.float()
        if m.shape[2:] != f.shape[2:]:
            ratio = m.shape[-1] // f.shape[-1]
            m = F.avg_pool3d(m, kernel_size=ratio, stride=ratio)
        return (f * m).sum(dim=(2, 3, 4)) / m.sum(dim=(2, 3, 4)).clamp_min(1e-6)

    def forward(self, x, tv_mask, co_mask, rx_norm, base_pred=None):
        g0 = self.g_stem(x[:, 2:6])
        g1 = self.g_s1(g0)
        g2 = self.g_s2(g1)
        gf = torch.cat([
            self._pool(g0, co_mask), self._pool(g0, tv_mask),
            self._pool(g1, co_mask), self._pool(g1, tv_mask),
            g2.float().mean(dim=(2, 3, 4)),
        ], dim=1)

        t1_h, _, t1_l4 = self.med_t1.forward_feats(x[:, 0:1])
        t2_h, _, t2_l4 = self.med_t2.forward_feats(x[:, 1:2])
        mf = torch.cat([
            self._pool(t1_h, co_mask), self._pool(t1_h, tv_mask),
            self._pool(t2_h, co_mask), self._pool(t2_h, tv_mask),
            t1_l4.float().mean(dim=(2, 3, 4)), t2_l4.float().mean(dim=(2, 3, 4)),
        ], dim=1)
        mf_p = self.mri_proj(mf)
        z = torch.cat([gf, mf_p, rx_norm.float()[:, None]], dim=1)
        return self.head(z).squeeze(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--project_root", type=str, default=_E.project_root)
    p.add_argument("--exp_name", type=str, default="E1_1mm_med3d_frozen")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--unfreeze", action="store_true")
    args = p.parse_args()

    set_seed(args.seed + args.fold * 100)
    weights_dir = os.path.join(args.project_root, "pretrained")
    os.makedirs(weights_dir, exist_ok=True)
    wpath = os.path.join(weights_dir, "resnet_10_23dataset.pth")
    if not os.path.exists(wpath):
        urllib.request.urlretrieve(MED3D_URL, wpath)

    inv_df = pd.read_csv(os.path.join(args.project_root, "data", "audit", "patient_feature_inventory_142.csv"))
    cache_dir = os.path.join(args.project_root, "data", "cache_1mm")
    val_fold = (args.fold + 1) % 5
    tr_pats = inv_df.loc[(inv_df["fold"] != args.fold) & (inv_df["fold"] != val_fold), "patient"].tolist()
    va_pats = inv_df.loc[inv_df["fold"] == val_fold, "patient"].tolist()
    te_pats = inv_df.loc[inv_df["fold"] == args.fold, "patient"].tolist()

    ds_tr = CacheDataset(cache_dir, tr_pats, modality="mri_geom")
    ds_va = CacheDataset(cache_dir, va_pats, modality="mri_geom")
    ds_te = CacheDataset(cache_dir, te_pats, modality="mri_geom")
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=(len(ds_tr) > args.batch_size and len(ds_tr) % args.batch_size == 1))
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False)

    dev = torch.device("cuda:0")
    model = Med3DFusionNet(wpath, freeze_mri=not args.unfreeze).to(dev)
    nn.init.constant_(model.head[-1].bias, float(np.median([float(s[-2]) for s in ds_tr.samples])))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    out_dir = os.path.join(args.project_root, "outputs", args.exp_name, f"seed{args.seed}_fold{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_best = os.path.join(out_dir, "best.pt")

    min_best_ep = max(10, args.epochs // 6)
    best_va = float("inf")
    best_ep = -1
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        if not args.unfreeze:
            model.med_t1.eval()
            model.med_t2.eval()
        for img, tv, co, rx_n, _, y, _ in dl_tr:
            img, tv, co = img.to(dev).float(), tv.to(dev).float(), co.to(dev).float()
            rx_n, y = rx_n.to(dev), y.to(dev)
            img, tv, co = gpu_augment_batch(img, tv, co, "mri_geom", shift_vox=3)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img, tv, co, rx_n)
            loss = F.smooth_l1_loss(pred.float(), y.float(), beta=0.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        va_mae, _, _, _ = evaluate_loader(model, dl_va, dev, use_bf16=True, hybrid=False)
        if ep >= min_best_ep and va_mae < best_va:
            best_va = va_mae
            best_ep = ep
            torch.save({"model": model.state_dict(), "epoch": ep, "val_mae": va_mae}, ckpt_best)

    torch.cuda.synchronize()
    dt = time.time() - t0
    model.load_state_dict(torch.load(ckpt_best, map_location=dev, weights_only=False)["model"])
    te_mae, te_pred, te_y, te_pats = evaluate_loader(model, dl_te, dev, use_bf16=True, hybrid=False)
    pd.DataFrame({"patient": te_pats, "fold": args.fold, "seed": args.seed, "y_t1grid": te_y, "pred": te_pred}).to_csv(
        os.path.join(out_dir, "test_preds.csv"), index=False
    )
    meta = {
        "exp": args.exp_name, "res": "1mm", "modality": "med3d_mri_geom", "fold": args.fold, "seed": args.seed,
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_epoch": best_ep, "best_inner_val_mae": round(best_va, 4),
        "test_mae_gy": round(te_mae, 4), "train_sec": round(dt, 2), "peak_mb": round(torch.cuda.max_memory_allocated(dev) / 1e6, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"meta": meta}, f, indent=2)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
