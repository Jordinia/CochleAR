#!/usr/bin/env python3
"""Phase 2 Targeted Variants importing reusable blocks from train_3d_cnn.py:
  1. sdm_mode in {all, tv_only, none}: Controlled SDM representation ablation (P0-E)
  2. split_cal mode (U4_D1_splitcal): Strict 2-fold proper train / 1-fold inner-val /
     1-fold isolated untouched calibration + outer-test predictions for leak-free CNN conformal.
  3. refit_full mode (P1-D): Fit D1 on all ~114 outer-training patients for a pre-declared
     epoch budget derived strictly from non-outer-test folds.
"""
import argparse
import json
import os
import time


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
from train_3d_cnn import CacheDataset, CochleaROIScalarResNetV2, evaluate_loader, gpu_augment_batch, set_seed


class SDMFilteredDataset(CacheDataset):
    def __init__(self, cache_dir, patients, sdm_mode="all"):
        super().__init__(cache_dir, patients, modality="geom")
        if sdm_mode == "tv_only":
            for img, *_ in self.samples:
                img[5:6] = 0.0
        elif sdm_mode == "none":
            for img, *_ in self.samples:
                img[4:6] = 0.0
        elif sdm_mode != "all":
            raise ValueError(sdm_mode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--project_root", type=str, default=_E.project_root)
    p.add_argument("--exp_name", type=str, required=True)
    p.add_argument("--variant", choices=["sdm_ablation", "split_cal", "refit_full"], required=True)
    p.add_argument("--sdm_mode", choices=["all", "tv_only", "none"], default="all")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--fixed_epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    args = p.parse_args()

    set_seed(args.seed + args.fold * 100)
    inv_df = pd.read_csv(os.path.join(args.project_root, "data", "audit", "patient_feature_inventory_142.csv"))
    cache_dir = os.path.join(args.project_root, "data", "cache_1mm")
    te_pats = inv_df.loc[inv_df["fold"] == args.fold, "patient"].tolist()

    if args.variant == "split_cal":
        # Strictly isolate cal_fold = (fold + 2) % 5 from BOTH training and checkpoint early-stopping!
        val_fold = (args.fold + 1) % 5
        cal_fold = (args.fold + 2) % 5
        tr_folds = [k for k in range(5) if k not in (args.fold, val_fold, cal_fold)]
        tr_pats = inv_df.loc[inv_df["fold"].isin(tr_folds), "patient"].tolist()
        va_pats = inv_df.loc[inv_df["fold"] == val_fold, "patient"].tolist()
        cal_pats = inv_df.loc[inv_df["fold"] == cal_fold, "patient"].tolist()
        ds_cal = SDMFilteredDataset(cache_dir, cal_pats, sdm_mode="all")
        dl_cal = DataLoader(ds_cal, batch_size=args.batch_size, shuffle=False)
    elif args.variant == "refit_full":
        tr_pats = inv_df.loc[inv_df["fold"] != args.fold, "patient"].tolist()
        va_pats = tr_pats
        dl_cal = None
    else:
        val_fold = (args.fold + 1) % 5
        tr_pats = inv_df.loc[(inv_df["fold"] != args.fold) & (inv_df["fold"] != val_fold), "patient"].tolist()
        va_pats = inv_df.loc[inv_df["fold"] == val_fold, "patient"].tolist()
        dl_cal = None

    ds_tr = SDMFilteredDataset(cache_dir, tr_pats, sdm_mode=args.sdm_mode)
    ds_va = SDMFilteredDataset(cache_dir, va_pats, sdm_mode=args.sdm_mode)
    ds_te = SDMFilteredDataset(cache_dir, te_pats, sdm_mode=args.sdm_mode)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=(len(ds_tr) > args.batch_size and len(ds_tr) % args.batch_size == 1))
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False)
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False)

    dev = torch.device("cuda:0")
    init_bias = float(np.median([float(s[-2]) for s in ds_tr.samples]))
    model = CochleaROIScalarResNetV2(in_channels=6, widths=(24, 48, 96, 192), deep_s4=False, dropout=0.25, init_bias=init_bias).to(dev)
    n_ep = args.fixed_epochs if args.variant == "refit_full" else args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=args.lr * 0.02)

    out_dir = os.path.join(args.project_root, "outputs", args.exp_name, f"seed{args.seed}_fold{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_best = os.path.join(out_dir, "best.pt")

    min_best_ep = max(10, n_ep // 6)
    best_va = float("inf")
    best_ep = -1
    history = []
    t0 = time.time()

    for ep in range(1, n_ep + 1):
        model.train()
        ep_losses = []
        for img, tv, co, rx_n, _, y, _ in dl_tr:
            img, tv, co = img.to(dev).float(), tv.to(dev).float(), co.to(dev).float()
            rx_n, y = rx_n.to(dev), y.to(dev)
            img, tv, co = gpu_augment_batch(img, tv, co, "geom", shift_vox=3)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img, tv, co, rx_n)
            loss = F.smooth_l1_loss(pred.float(), y.float(), beta=0.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.detach()))
        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        if args.variant == "refit_full":
            history.append({"epoch": ep, "train_loss": float(np.mean(ep_losses)), "val_mae": np.nan, "lr": cur_lr})
            if ep == n_ep:
                best_ep = ep
                best_va = float(np.mean(ep_losses))
                torch.save({"model": model.state_dict(), "epoch": ep}, ckpt_best)
        else:
            va_mae, _, _, _ = evaluate_loader(model, dl_va, dev, use_bf16=True, hybrid=False)
            history.append({"epoch": ep, "train_loss": float(np.mean(ep_losses)), "val_mae": va_mae, "lr": cur_lr})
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
    if dl_cal is not None:
        _, cal_pred, cal_y, cal_pats = evaluate_loader(model, dl_cal, dev, use_bf16=True, hybrid=False)
        pd.DataFrame({"patient": cal_pats, "outer_fold": args.fold, "y_t1grid": cal_y, "pred": cal_pred}).to_csv(
            os.path.join(out_dir, "cal_preds.csv"), index=False
        )

    meta = {
        "exp": args.exp_name, "variant": args.variant, "sdm_mode": args.sdm_mode, "fold": args.fold, "seed": args.seed,
        "n_train": len(tr_pats), "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_epoch": best_ep, "best_inner_val_mae": round(best_va, 4),
        "test_mae_gy": round(te_mae, 4), "train_sec": round(dt, 2),
        "peak_mb": round(torch.cuda.max_memory_allocated(dev) / 1e6, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"meta": meta, "history": history}, f, indent=2)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
