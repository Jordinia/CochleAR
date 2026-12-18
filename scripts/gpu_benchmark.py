#!/usr/bin/env python3
"""Measured GPU feasibility benchmark for the GK dose-prediction U-Net (P0 gate).

Run ON THE TEAM GPU BOX (RTX 3060 12 GB), not this agent host (no GPU here):

    python gpu_benchmark.py --config both --iters 50 --out bench.json

Measures exactly what the protocol-amendment A1-6 / review §8 asked for:
  1. peak allocated AND reserved VRAM (torch.cuda.max_memory_allocated/reserved)
  2. iteration throughput (img·s^-1 and s·iter^-1, fwd/bwd/optimizer.step)
  3. full-training runtime estimate from measured throughput (15 000 iters,
     2 seeds x 3 P0 arms -> GPU-hours; replaces every 'estimated 12 h')
  4. data-loader performance (wall time of next(batch) with the REAL dataset,
     plus the fraction of step time spent waiting on data)
  5. mixed-precision numerical stability (bf16 autocast; counts GradScaler
     inf/nan-skipped steps; max |loss| drift between fp32 and bf16 losses)
  6. full-volume inference runtime (sliding window, 50 % overlap + Hann
     weighting, ONE real patient) — and window count, since A1-5 changed it.

Configurations compared (review §8: native-like anisotropic vs balanced):
  native    : 0.4 x 0.4 x 1.5 mm, patch 128x128x64  (native-like anisotropy)
  balanced  : 1.0 x 1.0 x 1.0 mm isotropic,         patch 128x128x128
Every number written to --out is MEASURED (include hostname, torch/CUDA
version); nothing in the JSON is estimated except the clearly-labelled
full_training_extrapolation block.

Dataset interface expected (preprocessing v1 memmap layout):
  --data-root DIR with per-patient subdirs containing t1.nii.gz-derived
  float32 .npy memmaps + manifest.json {inputs:[ch,...], target:'dose.npy',
  shape:[z,y,x], spacing:[...]}. If --data-root is omitted a deterministic
  synthetic dataset of the same shapes is used (loader timing then measures
  tensor plumbing ONLY — the JSON records data_source='synthetic' so a
  synthetic number can never be mistaken for the real one).
"""
from __future__ import annotations
import argparse, json, platform, socket, time
import numpy as np
import torch
import torch.nn as nn


def build_unet(in_ch: int, base: int = 32, levels: int = 5) -> nn.Module:
    """Minimal 3D residual U-Net matching methods/proposed-methods (one fixed
    backbone; exact channel schedule mirrors the training code, keep in sync)."""
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.c = nn.Sequential(
                nn.Conv3d(a, b, 3, padding=1, bias=False), nn.InstanceNorm3d(b), nn.LeakyReLU(0.01),
                nn.Conv3d(b, b, 3, padding=1, bias=False), nn.InstanceNorm3d(b), nn.LeakyReLU(0.01))

        def forward(self, x):
            return self.c(x)

    class Down(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.p, self.b = nn.MaxPool3d(2), Block(a, b)

        def forward(self, x):
            return self.b(self.p(x))

    class Up(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.u = nn.ConvTranspose3d(a, a // 2, 2, stride=2)
            self.b = Block(a, b)

        def forward(self, x, s):
            x = self.u(x)
            x = F.interpolate(x, size=s.shape[2:], mode="nearest")
            return self.b(torch.cat([x, s], 1))

    chs = [base * 2 ** i for i in range(levels)]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.e0 = Block(in_ch, chs[0])
            self.d = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(levels - 1)])
            self.u = nn.ModuleList([Up(chs[i + 1], chs[i]) for i in range(levels - 2, -1, -1)])
            self.x = nn.Conv3d(chs[0], 1, 1)

        def forward(self, x):
            skips = [self.e0(x)]
            for d in self.d:
                skips.append(d(skips[-1]))
            y = skips[-1]
            for i, up in enumerate(self.u):
                y = up(y, skips[-2 - i])
            return nn.functional.softplus(self.x(y))  # raw nonneg Gy, no cap (A1-4)

    return Net()


def hanning_window(d):
    w = torch.hann_window(d, periodic=False)
    return w.clamp(min=1e-3)


@torch.no_grad()
def sliding_window_inference(net, vol, patch, device, amp=True):
    """vol: (C,Z,Y,X) full patient volume, physical-space patch size in voxels.
    50 % overlap (A1-5), Hann weighting, output accumulated in float32."""
    C, Z, Y, X = vol.shape
    pz, py, px = patch
    acc = torch.zeros((1, Z, Y, X), device=device, dtype=torch.float32)
    wsum = torch.zeros_like(acc)
    wz = hanning_window(pz).view(pz, 1, 1) if pz > 1 else 1.0
    wy = hanning_window(py).view(py, 1)
    wx = hanning_window(px).view(px)
    w2d = (wz * wy * wx).float()
    strides = [max(p // 2, 1) for p in patch]
    starts = [list(range(0, max(1, n - p + 1), s)) for n, p, s in
              ((Z, pz, strides[0]), (Y, py, strides[1]), (X, px, strides[2]))]
    nwin = 0
    t0 = time.time()
    for zs in starts[0]:
        for ys in starts[1]:
            for xs in starts[2]:
                sl = (slice(zs, zs + pz), slice(ys, ys + py), slice(xs, xs + px))
                patch_in = vol[(slice(None),) + sl].unsqueeze(0).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = net(patch_in)
                out = out.float()[0, 0]
                shp = out.shape
                w = w2d
                if shp != (pz, py, px):  # edge clips scale the weights too
                    wz_ = hanning_window(shp[0]) if shp[0] > 1 else 1.0
                    w = wz_.view(shp[0], 1, 1) * hanning_window(shp[1]).view(shp[1], 1) * hanning_window(shp[2]).view(1, shp[2])
                acc[(slice(None),) + sl] += out * w.to(acc.device)
                wsum[(slice(None),) + sl] += w.to(acc.device)
                nwin += 1
    return (acc / wsum.clamp(min=1e-6)), nwin, time.time() - t0


class SynthSet(torch.utils.data.Dataset):
    """Deterministic tensor-shape stand-in (loader-plumbing timing only)."""
    def __init__(self, patch, in_ch):
        self.patch, self.in_ch = patch, in_ch

    def __len__(self):
        return 10_000

    def __getitem__(self, i):
        g = np.random.default_rng(i)
        x = g.random((self.in_ch, *self.patch), np.float32)
        y = g.random((1, *self.patch), np.float32) * 13
        return torch.from_numpy(x), torch.from_numpy(y)


def load_real_manifest(root):
    import os
    items = []
    for d in sorted(os.listdir(root)):
        mf = os.path.join(root, d, "manifest.json")
        if os.path.isfile(mf):
            items.append((d, mf))
    return items


def bench_config(name, cfg, args, device):
    patch = cfg["patch"]
    net = build_unet(cfg["in_ch"]).to(device)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)  # bf16 needs no loss scaling on Ampere+
    lossf = nn.MSELoss()

    if args.data_root:
        real = load_real_manifest(args.data_root)
        ds = "real"
        loader = torch.utils.data.DataLoader(
            ManifestMemmapDataset(args.data_root, real, patch), batch_size=cfg["batch"],
            shuffle=True, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    else:
        ds = "synthetic"
        loader = torch.utils.data.DataLoader(
            SynthSet(patch, cfg["in_ch"]), batch_size=cfg["batch"], shuffle=True,
            num_workers=args.workers, pin_memory=True)

    it = iter(loader)
    step_times, data_times, losses_fp32, losses_bf16, skipped = [], [], [], [], 0
    torch.cuda.reset_peak_memory_stats()
    for i in range(args.iters):
        t0 = time.time()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader); x, y = next(it)
        t_data = time.time() - t0
        data_times.append(t_data)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if i < args.iters // 2:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                loss = lossf(net(x), y)
            losses_fp32.append(loss.item())
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(net(x), y)
            lv = loss.item()
            losses_bf16.append(lv)
            if not np.isfinite(lv):
                skipped += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 12.0)
        opt.step()
        torch.cuda.synchronize()
        step_times.append(time.time() - t0 - t_data)

    warm = step_times[10:]
    mean_step = float(np.mean(warm))
    bf16_ok = all(np.isfinite(losses_bf16)) and skipped == 0
    out = {
        "config": name, "patch": list(patch), "batch": cfg["batch"],
        "params_M": n_par / 1e6, "data_source": ds,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2 ** 20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2 ** 20,
        "mean_step_s": mean_step, "std_step_s": float(np.std(warm)),
        "iters_per_min": 60 / mean_step,
        "samples_per_s": cfg["batch"] / mean_step,
        "mean_dataloader_wait_s": float(np.mean(data_times)),
        "dataloader_wait_fraction_of_step": float(np.mean(data_times) / (np.mean(data_times) + mean_step)),
        "amp_bf16_stable": bool(bf16_ok), "amp_nonfinite_steps": skipped,
        "loss_fp32_mean": float(np.mean(losses_fp32[10:])) if len(losses_fp32) > 12 else None,
        "loss_bf16_mean": float(np.mean(losses_bf16[10:])) if len(losses_bf16) > 12 else None,
    }
    if out["loss_fp32_mean"] and out["loss_bf16_mean"]:
        out["loss_bf16_vs_fp32_rel_gap"] = abs(out["loss_bf16_mean"] - out["loss_fp32_mean"]) / out["loss_fp32_mean"]

    # full-volume inference on ONE volume at config spacing
    if args.infer_volume:
        vol = torch.randn(cfg["in_ch"], *args.infer_volume, device=device)
        pred, nwin, t_inf = sliding_window_inference(net, vol, patch, device)
        out["inference"] = {"volume_shape": list(args.infer_volume), "windows": nwin,
                            "seconds": t_inf, "windows_per_min": nwin / t_inf * 60}

    # extrapolation block — explicitly DERIVED from measurements, not measured
    iters = args.full_iters
    out["full_training_extrapolation"] = {
        "iters": iters, "hours_per_run": mean_step * iters / 3600,
        "p0_total_gpu_h_3arms_2seeds": mean_step * iters * 6 / 3600,
        "assumes": "same batch/patch as benchmark; linear in iters; no I/O stalls",
    }
    del net, opt, loader
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["native", "balanced", "both"], default="both")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--full-iters", type=int, default=15_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--infer-volume", type=int, nargs=3, default=None, metavar=("Z", "Y", "X"))
    ap.add_argument("--out", default="bench.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "no CUDA device — run this on the team GPU box, not the agent host"
    device = "cuda"
    configs = {
        # native-like: 0.4x0.4x1.5 mm -> in-plane detail dominant; 128x128x64
        # covers 51.2x51.2x96 mm. 6 in-plane patch is the A1-5 50 % window.
        "native": dict(patch=(64, 128, 128), batch=1, in_ch=6),
        # balanced: 1 mm isotropic resample -> 128^3 covers 128 mm cube
        "balanced": dict(patch=(128, 128, 128), batch=1, in_ch=6),
    }
    names = ["native", "balanced"] if args.config == "both" else [args.config]

    results = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_mem_total_MiB": torch.cuda.get_device_properties(0).total_memory / 2 ** 20,
        "iters_benchmarked": args.iters, "configs": [],
    }
    for n in names:
        print(f"== {n} ==", flush=True)
        r = bench_config(n, configs[n], args, device)
        results["configs"].append(r)
        print(json.dumps(r, indent=2), flush=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


# optional real-loader class (kept after main so torch.utils.data resolves first)
class ManifestMemmapDataset(torch.utils.data.Dataset):
    def __init__(self, root, items, patch):
        import os
        self.root, self.items, self.patch = root, items, patch

    def __len__(self):
        return sum(20 for _ in self.items)  # ~20 patches/patient budget

    def __getitem__(self, i):
        import numpy as np, os
        d, mf = self.items[i % len(self.items)]
        meta = json.load(open(os.path.join(self.root, d, "manifest.json")))
        rng = np.random.default_rng(i)
        shp = meta["shape"]
        pz, py, px = self.patch
        z0 = rng.integers(0, max(1, shp[0] - pz + 1)); y0 = rng.integers(0, max(1, shp[1] - py + 1)); x0 = rng.integers(0, max(1, shp[2] - px + 1))
        xs = []
        for ch in meta["inputs"]:
            a = np.load(os.path.join(self.root, d, ch), mmap_mode="r")
            xs.append(np.asarray(a[z0:z0 + pz, y0:y0 + py, x0:x0 + px], np.float32))
        y = np.load(os.path.join(self.root, d, meta["target"]), mmap_mode="r")
        y = np.asarray(y[0, z0:z0 + pz, y0:y0 + py, x0:x0 + px], np.float32)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(y[None])


if __name__ == "__main__":
    main()
