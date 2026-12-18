#!/usr/bin/env python3
"""3D Cochlea-ROI Residual Network training, ablation, and verification gates
on ROCm (AMD Radeon AI PRO R9700). Uses isolated ROCR_VISIBLE_DEVICES and per-GPU
MIOpen caches, float16 host storage with GPU-side batch augmentation, and strict
inner-fold checkpoint selection after warmup.
"""
import argparse
import json
import os
import random
import time

def _preinit_env():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--project_root", type=str, default=os.environ.get("PROJECT_ROOT", "/home/digilab/Documents/testing/aiim-cochlear-dose-regression"))
    ns, _ = p.parse_known_args()
    os.environ["ROCR_VISIBLE_DEVICES"] = str(ns.gpu)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    miopen_base = os.path.join(ns.project_root, ".miopen")
    os.environ["MIOPEN_USER_DB_PATH"] = os.path.join(miopen_base, f"db_gpu{ns.gpu}")
    os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = os.path.join(miopen_base, f"cache_gpu{ns.gpu}")
    os.makedirs(os.environ["MIOPEN_USER_DB_PATH"], exist_ok=True)
    os.makedirs(os.environ["MIOPEN_CUSTOM_CACHE_DIR"], exist_ok=True)
    return ns

_EARLY = _preinit_env()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CacheDataset(Dataset):
    """Stores float16 image & mask tensors in host RAM (4x less RAM, zero CPU copy overhead)."""
    def __init__(self, cache_dir, patients, modality="mri_geom", base_preds=None):
        self.samples = []
        self.modality = modality
        for pat in patients:
            z = np.load(os.path.join(cache_dir, f"{pat}.npz"))
            img = z["image"].astype(np.float16)  # [6, S, S, S]
            if modality == "geom":
                img[0:2] = 0.0
            elif modality == "t2_geom":
                img[0:1] = 0.0
            elif modality == "t1_geom":
                img[1:2] = 0.0
            elif modality != "mri_geom":
                raise ValueError(f"Unknown modality: {modality}")

            tv = z["tv_mask"].astype(np.float16)[None, ...]
            co = z["co_mask"].astype(np.float32)[None, ...]
            y = float(z["y_t1grid"])
            rx_norm = float(z["rx_gy"]) / 13.0
            base = float(base_preds[pat]) if (base_preds is not None and pat in base_preds) else 0.0
            assert co.sum() > 0, f"Empty cochlea mask in {pat}"
            self.samples.append((img, tv, co, np.float32(rx_norm), np.float32(base), np.float32(y), pat))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, tv, co, rx_n, base, y, pat = self.samples[idx]
        return (
            torch.from_numpy(img),
            torch.from_numpy(tv),
            torch.from_numpy(co),
            torch.tensor(rx_n, dtype=torch.float32),
            torch.tensor(base, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            pat,
        )


def gpu_augment_batch(img, tv, co, modality, shift_vox=3):
    """Fast batch-level GPU augmentation without modifying masked-out MRI channels."""
    B = img.shape[0]
    for b in range(B):
        if torch.rand(1, device=img.device).item() < 0.5:
            img[b] = torch.flip(img[b], dims=[3])
            tv[b] = torch.flip(tv[b], dims=[3])
            co[b] = torch.flip(co[b], dims=[3])
        if shift_vox > 0:
            sz, sy, sx = [int(v) for v in torch.randint(-shift_vox, shift_vox + 1, (3,)).tolist()]
            if sz != 0 or sy != 0 or sx != 0:
                img[b] = torch.roll(img[b], shifts=(sz, sy, sx), dims=(1, 2, 3))
                tv[b] = torch.roll(tv[b], shifts=(sz, sy, sx), dims=(1, 2, 3))
                co[b] = torch.roll(co[b], shifts=(sz, sy, sx), dims=(1, 2, 3))
        for ch in (0, 1):
            if (ch == 0 and modality in ("mri_geom", "t1_geom")) or (ch == 1 and modality in ("mri_geom", "t2_geom")):
                scale = float(0.90 + 0.20 * torch.rand(1).item())
                bias = float(-0.10 + 0.20 * torch.rand(1).item())
                img[b, ch] = torch.clamp(img[b, ch] * scale + bias, -5.0, 5.0)
    return img, tv, co


class ResBlock3D(nn.Module):
    def __init__(self, in_c, out_c, stride=1, dropout=0.0):
        super().__init__()
        g = min(8, out_c)
        self.conv1 = nn.Conv3d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, out_c)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, out_c)
        self.skip = nn.Identity() if (in_c == out_c and stride == 1) else nn.Sequential(
            nn.Conv3d(in_c, out_c, 1, stride=stride, bias=False),
            nn.GroupNorm(g, out_c),
        )

    def forward(self, x):
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class CochleaROIScalarResNetV2(nn.Module):
    """Resolution-preserving Cochlea + Pericochlear + TV masked ROI pooling 3D ResNet."""
    def __init__(self, in_channels=6, widths=(24, 48, 96, 192), deep_s4=False, dropout=0.25, init_bias=0.0):
        super().__init__()
        w1, w2, w3, w4 = widths
        self.stem = ResBlock3D(in_channels, w1, stride=1)
        self.stage1 = ResBlock3D(w1, w2, stride=2)
        self.stage2 = ResBlock3D(w2, w3, stride=2, dropout=0.05)
        self.stage3 = ResBlock3D(w3, w4, stride=2, dropout=0.10)
        self.stage4 = ResBlock3D(w4, w4, stride=2, dropout=0.10) if deep_s4 else None
        feat_dim = 3 * w1 + 2 * w2 + 2 * w4 + 1
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        nn.init.constant_(self.head[-1].bias, float(init_bias))

    @staticmethod
    def _masked_avg(feat, mask):
        f = feat.float()
        m = mask.float()
        if m.shape[2:] != f.shape[2:]:
            ratio = m.shape[-1] // f.shape[-1]
            m = F.avg_pool3d(m, kernel_size=ratio, stride=ratio)
        denom = m.sum(dim=(2, 3, 4))
        assert torch.all(denom > 1e-6), f"Collapsed ROI mask in pooling! min denom={denom.min().item()}"
        return (f * m).sum(dim=(2, 3, 4)) / denom.clamp_min(1e-6)

    def forward(self, x, tv_mask, co_mask, rx_norm, base_pred=None):
        f0 = self.stem(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        ff = self.stage4(f3) if self.stage4 is not None else f3

        co_bin = (co_mask > 0.05).float()
        co_dil = F.max_pool3d(co_bin, kernel_size=3, stride=1, padding=1)
        peri = (co_dil - co_bin).clamp_min(0.0)
        if not torch.all(peri.sum(dim=(2, 3, 4)) > 0):
            peri = co_dil

        co0 = self._masked_avg(f0, co_mask)
        pe0 = self._masked_avg(f0, peri)
        tv0 = self._masked_avg(f0, tv_mask)
        co1 = self._masked_avg(f1, co_mask)
        tv1 = self._masked_avg(f1, tv_mask)
        ff_f = ff.float()
        gap = ff_f.mean(dim=(2, 3, 4))
        gmp = ff_f.amax(dim=(2, 3, 4))

        z = torch.cat([co0, pe0, tv0, co1, tv1, gap, gmp, rx_norm.float()[:, None]], dim=1)
        raw = self.head(z).squeeze(1)
        if base_pred is not None:
            return base_pred.float() + raw
        return raw


def evaluate_loader(model, loader, device, use_bf16=True, hybrid=False):
    model.eval()
    preds, targets, pats = [], [], []
    with torch.no_grad():
        for img, tv, co, rx_n, base, y, pat in loader:
            img = img.to(device, non_blocking=True).float()
            tv = tv.to(device, non_blocking=True).float()
            co = co.to(device, non_blocking=True).float()
            rx_n, base = rx_n.to(device), base.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(img, tv, co, rx_n, base_pred=(base if hybrid else None))
            preds.extend(out.float().cpu().numpy().tolist())
            targets.extend(y.numpy().tolist())
            pats.extend(list(pat))
    p_arr = np.maximum(0.0, np.asarray(preds, dtype=float))
    y_arr = np.asarray(targets, dtype=float)
    return float(np.mean(np.abs(p_arr - y_arr))), p_arr, y_arr, pats


def train_fold(args, fold, device):
    set_seed(args.seed + fold * 100)
    inv_df = pd.read_csv(os.path.join(args.project_root, "data", "audit", "patient_feature_inventory_142.csv"))
    cache_dir = os.path.join(args.project_root, "data", "cache_1mm" if args.res == "1mm" else "cache_05mm")
    shift_vox = 3 if args.res == "1mm" else 6

    base_preds = None
    if args.hybrid_csv:
        hdf = pd.read_csv(args.hybrid_csv)
        col = f"base_fold{fold}"
        assert col in hdf.columns, f"Missing {col} in {args.hybrid_csv}"
        base_preds = dict(zip(hdf["patient"], hdf[col]))

    if args.gate == "single":
        tr_pats = inv_df.loc[inv_df["fold"] != 0, "patient"].tolist()[:16]
        va_pats = tr_pats
        te_pats = tr_pats
    elif args.gate == "dev":
        tr_pats = inv_df.loc[inv_df["fold"] != 0, "patient"].tolist()[:48]
        va_pats = inv_df.loc[inv_df["fold"] == 0, "patient"].tolist()
        te_pats = va_pats
    else:
        val_fold = (fold + 1) % 5
        tr_pats = inv_df.loc[(inv_df["fold"] != fold) & (inv_df["fold"] != val_fold), "patient"].tolist()
        va_pats = inv_df.loc[inv_df["fold"] == val_fold, "patient"].tolist()
        te_pats = inv_df.loc[inv_df["fold"] == fold, "patient"].tolist()

    ds_tr = CacheDataset(cache_dir, tr_pats, modality=args.modality, base_preds=base_preds)
    ds_va = CacheDataset(cache_dir, va_pats, modality=args.modality, base_preds=base_preds)
    ds_te = CacheDataset(cache_dir, te_pats, modality=args.modality, base_preds=base_preds)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=(len(ds_tr) > args.batch_size and len(ds_tr) % args.batch_size == 1))
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=0)

    y_tr_vals = [float(s[-2]) for s in ds_tr.samples]
    init_bias = 0.0 if args.hybrid_csv else float(np.median(y_tr_vals))

    model = CochleaROIScalarResNetV2(
        in_channels=6, widths=(24, 48, 96, 192), deep_s4=(args.res == "05mm"),
        dropout=args.dropout, init_bias=init_bias,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    out_dir = os.path.join(args.project_root, "outputs", args.exp_name, f"seed{args.seed}_fold{fold}")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_best = os.path.join(out_dir, "best.pt")

    min_best_ep = 1 if args.gate != "none" else max(10, args.epochs // 6)
    best_va = float("inf")
    best_epoch = -1
    t0 = time.time()
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_losses = []
        for img, tv, co, rx_n, base, y, _ in dl_tr:
            img = img.to(device, non_blocking=True).float()
            tv = tv.to(device, non_blocking=True).float()
            co = co.to(device, non_blocking=True).float()
            rx_n, base, y = rx_n.to(device), base.to(device), y.to(device)
            if args.gate != "single":
                img, tv, co = gpu_augment_batch(img, tv, co, args.modality, shift_vox=shift_vox)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                pred = model(img, tv, co, rx_n, base_pred=(base if args.hybrid_csv else None))
            loss = F.smooth_l1_loss(pred.float(), y.float(), beta=0.35)
            assert torch.isfinite(loss), f"Non-finite loss at ep={ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.detach()))
        sched.step()

        va_mae, _, _, _ = evaluate_loader(model, dl_va, device, use_bf16=args.bf16, hybrid=bool(args.hybrid_csv))
        history.append({"epoch": ep, "train_loss": float(np.mean(ep_losses)), "val_mae": va_mae})
        if ep >= min_best_ep and va_mae < best_va:
            best_va = va_mae
            best_epoch = ep
            torch.save({"model": model.state_dict(), "epoch": ep, "val_mae": va_mae, "args": vars(args)}, ckpt_best)

    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / 1e6

    state = torch.load(ckpt_best, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    va_chk, _, _, _ = evaluate_loader(model, dl_va, device, use_bf16=args.bf16, hybrid=bool(args.hybrid_csv))
    assert abs(va_chk - best_va) < 1e-4, f"Checkpoint parity fail: {va_chk} vs {best_va}"

    te_mae, te_pred, te_y, te_pats = evaluate_loader(model, dl_te, device, use_bf16=args.bf16, hybrid=bool(args.hybrid_csv))
    pd.DataFrame({"patient": te_pats, "fold": fold, "seed": args.seed, "y_t1grid": te_y, "pred": te_pred}).to_csv(
        os.path.join(out_dir, "test_preds.csv"), index=False
    )
    meta = {
        "exp": args.exp_name, "res": args.res, "modality": args.modality, "fold": fold, "seed": args.seed,
        "gate": args.gate, "params": n_params, "best_epoch": best_epoch, "best_inner_val_mae": round(best_va, 4),
        "test_mae_gy": round(te_mae, 4), "train_sec": round(dt, 2), "peak_mb": round(peak_mb, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"meta": meta, "history": history}, f, indent=2)
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--project_root", type=str, default=os.environ.get("PROJECT_ROOT", "/home/digilab/Documents/testing/aiim-cochlear-dose-regression"))
    p.add_argument("--exp_name", type=str, required=True)
    p.add_argument("--res", choices=["1mm", "05mm"], default="1mm")
    p.add_argument("--modality", choices=["geom", "mri_geom", "t2_geom", "t1_geom"], default="mri_geom")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no_bf16", dest="bf16", action="store_false")
    p.add_argument("--hybrid_csv", type=str, default="")
    p.add_argument("--gate", choices=["none", "single", "dev"], default="none")
    args = p.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_fold(args, args.fold, dev)


if __name__ == "__main__":
    main()
