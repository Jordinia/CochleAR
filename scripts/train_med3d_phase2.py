#!/usr/bin/env python3
"""Phase P1-A / P1-B: Official Tencent/MedicalNet ResNet-10 (layer3 stride=1, dilation=2;
layer4 stride=1, dilation=4 -> 8^3 output) matched evaluation:
  - M1_1mm_matched_geom         : Matched geometry backbone control (zero MRI)
  - M2_1mm_med3d_official_frozen: Matched geometry + frozen official MedicalNet T1+T2 ROI/GAP
  - M3_1mm_med3d_rand_frozen    : Matched geometry + randomly initialized frozen ResNet-10 control
  - M4_1mm_med3d_partial_l4     : Optional partial fine-tuning (only layer4 + head unfrozen)

Logs complete epoch histories, LR, peak VRAM, wall-time, and asserts strict frozen-weight/BN invariance.
"""
import argparse
import hashlib
import json
import os
import time


def _preinit():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--project_root",
        type=str,
        default=os.environ.get("PROJECT_ROOT", "/home/digilab/Documents/testing/aiim-cochlear-dose-regression"),
    )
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


class Med3DBasicBlockOfficial(nn.Module):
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


class Med3DResNet10Official(nn.Module):
    """Exact official Tencent/MedicalNet ResNet-10 (SHA 20f76aaab5, shortcut='B', output /8 -> 8^3)."""

    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)
        self.layer1 = self._make_layer(64, 1, stride=1, dilation=1)
        self.layer2 = self._make_layer(128, 1, stride=2, dilation=1)
        self.layer3 = self._make_layer(256, 1, stride=1, dilation=2)
        self.layer4 = self._make_layer(512, 1, stride=1, dilation=4)

    def _make_layer(self, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes),
            )
        layers = [Med3DBasicBlockOfficial(self.inplanes, planes, stride, dilation, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(Med3DBasicBlockOfficial(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def forward_feats(self, x1):
        h = self.relu(self.bn1(self.conv1(x1)))  # [B, 64, 32, 32, 32]
        hp = self.maxpool(h)                     # [B, 64, 16, 16, 16]
        l1 = self.layer1(hp)                     # [B, 64, 16, 16, 16]
        l2 = self.layer2(l1)                     # [B, 128, 8, 8, 8]
        l3 = self.layer3(l2)                     # [B, 256, 8, 8, 8]
        l4 = self.layer4(l3)                     # [B, 512, 8, 8, 8]
        return h, l4


class MatchedMed3DFusionNet(nn.Module):
    """Matched Geometry vs Official MedicalNet Fusion network."""

    def __init__(self, mode, weights_path=None):
        super().__init__()
        self.mode = mode
        # Shared Geometry branch across M1, M2, M3, M4
        self.g_stem = ResBlock3D(4, 24, stride=1)   # 64^3
        self.g_s1 = ResBlock3D(24, 48, stride=2)    # 32^3
        self.g_s2 = ResBlock3D(48, 96, stride=2)    # 16^3
        geom_dim = 3 * 24 + 2 * 48 + 2 * 96         # 72 + 96 + 192 = 360

        self.use_mri = mode != "m1_geom"
        if self.use_mri:
            self.med_t1 = Med3DResNet10Official()
            self.med_t2 = Med3DResNet10Official()
            if mode in ("m2_med3d_official_frozen", "m4_med3d_partial_l4"):
                assert weights_path and os.path.exists(weights_path), f"Missing {weights_path}"
                ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
                sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
                cleaned = {k.replace("module.", ""): v for k, v in sd.items() if k.replace("module.", "") in self.med_t1.state_dict()}
                assert len(cleaned) == 72, f"Expected 72 MedicalNet keys, got {len(cleaned)}"
                self.med_t1.load_state_dict(cleaned, strict=True)
                self.med_t2.load_state_dict(cleaned, strict=True)
            elif mode == "m3_med3d_rand_frozen":
                for m in list(self.med_t1.modules()) + list(self.med_t2.modules()):
                    if isinstance(m, nn.Conv3d):
                        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if mode in ("m2_med3d_official_frozen", "m3_med3d_rand_frozen"):
                for p in list(self.med_t1.parameters()) + list(self.med_t2.parameters()):
                    p.requires_grad = False
            elif mode == "m4_med3d_partial_l4":
                for p in list(self.med_t1.parameters()) + list(self.med_t2.parameters()):
                    p.requires_grad = False
                for p in list(self.med_t1.layer4.parameters()) + list(self.med_t2.layer4.parameters()):
                    p.requires_grad = True

            # T1 & T2: conv1(32^3: co+tv=128) + l4(8^3: co+tv+gap=1536) per modality -> 3328 -> 64
            self.mri_proj = nn.Sequential(
                nn.LayerNorm(3328),
                nn.Linear(3328, 64),
                nn.SiLU(),
                nn.Dropout(0.30),
            )
            head_in = geom_dim + 64 + 1
        else:
            self.med_t1 = None
            self.med_t2 = None
            self.mri_proj = None
            head_in = geom_dim + 1

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, 128),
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
        denom = m.sum(dim=(2, 3, 4))
        assert torch.all(denom > 1e-6), f"Collapsed ROI mask in pooling! shape={f.shape} min={denom.min().item()}"
        return (f * m).sum(dim=(2, 3, 4)) / denom.clamp_min(1e-6)

    def forward(self, x, tv_mask, co_mask, rx_norm, base_pred=None):
        co_bin = (co_mask > 0.05).float()
        co_dil = F.max_pool3d(co_bin, kernel_size=3, stride=1, padding=1)
        peri = (co_dil - co_bin).clamp_min(0.0)
        if not torch.all(peri.sum(dim=(2, 3, 4)) > 0):
            peri = co_dil

        g0 = self.g_stem(x[:, 2:6])
        g1 = self.g_s1(g0)
        g2 = self.g_s2(g1)
        g2_f = g2.float()
        gf = torch.cat([
            self._pool(g0, co_mask),
            self._pool(g0, peri),
            self._pool(g0, tv_mask),
            self._pool(g1, co_mask),
            self._pool(g1, tv_mask),
            g2_f.mean(dim=(2, 3, 4)),
            g2_f.amax(dim=(2, 3, 4)),
        ], dim=1)

        if self.use_mri:
            t1_h, t1_l4 = self.med_t1.forward_feats(x[:, 0:1])
            t2_h, t2_l4 = self.med_t2.forward_feats(x[:, 1:2])
            mf = torch.cat([
                self._pool(t1_h, co_mask), self._pool(t1_h, tv_mask),
                self._pool(t2_h, co_mask), self._pool(t2_h, tv_mask),
                self._pool(t1_l4, co_mask), self._pool(t1_l4, tv_mask),
                t1_l4.float().mean(dim=(2, 3, 4)),
                self._pool(t2_l4, co_mask), self._pool(t2_l4, tv_mask),
                t2_l4.float().mean(dim=(2, 3, 4)),
            ], dim=1)
            mf_p = self.mri_proj(mf)
            z = torch.cat([gf, mf_p, rx_norm.float()[:, None]], dim=1)
        else:
            z = torch.cat([gf, rx_norm.float()[:, None]], dim=1)
        return self.head(z).squeeze(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--project_root", type=str, default=_E.project_root)
    p.add_argument("--exp_name", type=str, required=True)
    p.add_argument("--mode", choices=["m1_geom", "m2_med3d_official_frozen", "m3_med3d_rand_frozen", "m4_med3d_partial_l4"], required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no_bf16", dest="bf16", action="store_false")
    args = p.parse_args()

    set_seed(args.seed + args.fold * 100)
    wpath = os.path.join(args.project_root, "pretrained", "resnet_10_23dataset.pth")
    ckpt_sha = hashlib.sha256(open(wpath, "rb").read()).hexdigest() if os.path.exists(wpath) else ""

    inv_df = pd.read_csv(os.path.join(args.project_root, "data", "audit", "patient_feature_inventory_142.csv"))
    cache_dir = os.path.join(args.project_root, "data", "cache_1mm")
    val_fold = (args.fold + 1) % 5
    tr_pats = inv_df.loc[(inv_df["fold"] != args.fold) & (inv_df["fold"] != val_fold), "patient"].tolist()
    va_pats = inv_df.loc[inv_df["fold"] == val_fold, "patient"].tolist()
    te_pats = inv_df.loc[inv_df["fold"] == args.fold, "patient"].tolist()

    ds_mod = "geom" if args.mode == "m1_geom" else "mri_geom"
    ds_tr = CacheDataset(cache_dir, tr_pats, modality=ds_mod)
    ds_va = CacheDataset(cache_dir, va_pats, modality=ds_mod)
    ds_te = CacheDataset(cache_dir, te_pats, modality=ds_mod)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=(len(ds_tr) > args.batch_size and len(ds_tr) % args.batch_size == 1))
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False)

    dev = torch.device("cuda:0")
    model = MatchedMed3DFusionNet(mode=args.mode, weights_path=wpath).to(dev)
    nn.init.constant_(model.head[-1].bias, float(np.median([float(s[-2]) for s in ds_tr.samples])))

    # Snapshot frozen reference to verify strict invariance after training
    frozen_snap = None
    if args.mode in ("m2_med3d_official_frozen", "m3_med3d_rand_frozen"):
        frozen_snap = {
            k: v.detach().cpu().clone()
            for k, v in model.med_t1.state_dict().items()
        }

    opt = torch.optim.AdamW([pr for pr in model.parameters() if pr.requires_grad], lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    out_dir = os.path.join(args.project_root, "outputs", args.exp_name, f"seed{args.seed}_fold{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_best = os.path.join(out_dir, "best.pt")

    min_best_ep = max(10, args.epochs // 6)
    best_va = float("inf")
    best_ep = -1
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        if args.mode in ("m2_med3d_official_frozen", "m3_med3d_rand_frozen"):
            model.med_t1.eval()
            model.med_t2.eval()
        elif args.mode == "m4_med3d_partial_l4":
            model.med_t1.eval(); model.med_t2.eval()
            model.med_t1.layer4.train(); model.med_t2.layer4.train()

        ep_losses = []
        for img, tv, co, rx_n, _, y, _ in dl_tr:
            img, tv, co = img.to(dev).float(), tv.to(dev).float(), co.to(dev).float()
            rx_n, y = rx_n.to(dev), y.to(dev)
            img, tv, co = gpu_augment_batch(img, tv, co, ds_mod, shift_vox=3)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                pred = model(img, tv, co, rx_n)
            loss = F.smooth_l1_loss(pred.float(), y.float(), beta=0.35)
            assert torch.isfinite(loss), f"Non-finite loss ep={ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.detach()))
        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        va_mae, _, _, _ = evaluate_loader(model, dl_va, dev, use_bf16=args.bf16, hybrid=False)
        history.append({"epoch": ep, "train_loss": float(np.mean(ep_losses)), "val_mae": va_mae, "lr": cur_lr})
        if ep >= min_best_ep and va_mae < best_va:
            best_va = va_mae
            best_ep = ep
            torch.save({"model": model.state_dict(), "epoch": ep, "val_mae": va_mae, "args": vars(args)}, ckpt_best)

    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(dev) / 1e6

    if frozen_snap is not None:
        max_frozen_drift = max(
            float((model.med_t1.state_dict()[k].detach().cpu() - v).abs().max().item())
            for k, v in frozen_snap.items()
        )
        assert max_frozen_drift == 0.0, f"Frozen Med3D weights or BN running stats drifted by {max_frozen_drift}!"
    else:
        max_frozen_drift = 0.0

    state = torch.load(ckpt_best, map_location=dev, weights_only=False)
    model.load_state_dict(state["model"])
    va_chk, _, _, _ = evaluate_loader(model, dl_va, dev, use_bf16=args.bf16, hybrid=False)
    assert abs(va_chk - best_va) < 1e-4, f"Checkpoint reload parity fail: {va_chk} vs {best_va}"

    te_mae, te_pred, te_y, te_pats = evaluate_loader(model, dl_te, dev, use_bf16=args.bf16, hybrid=False)
    pd.DataFrame({"patient": te_pats, "fold": args.fold, "seed": args.seed, "y_t1grid": te_y, "pred": te_pred}).to_csv(
        os.path.join(out_dir, "test_preds.csv"), index=False
    )
    meta = {
        "exp": args.exp_name, "mode": args.mode, "res": "1mm", "modality": ds_mod, "fold": args.fold, "seed": args.seed,
        "bf16": args.bf16, "ckpt_sha256": ckpt_sha, "max_frozen_drift": max_frozen_drift,
        "params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "params_total": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_ep, "best_inner_val_mae": round(best_va, 4),
        "test_mae_gy": round(te_mae, 4), "train_sec": round(dt, 2), "peak_mb": round(peak_mb, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"meta": meta, "history": history}, f, indent=2)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
