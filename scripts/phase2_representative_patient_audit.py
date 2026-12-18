#!/usr/bin/env python3
"""Phase P1-E: 8-Patient Representative & Failure-Mode Deep Audit + Figure 13.
Inspects T1/T2 MRI, TV & Cochlea contours, distance quantiles, Rx, historical plan
characteristics (n_shots, BOT, IDL, PCI, GI, coverage), RTDOSE, and OOF predictions
across the 8 target patients without causal sector-blocking speculation.
"""
import csv
import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_PHASE2 = os.path.join(AUDIT_DIR, "phase2")
FIG_PHASE2 = os.path.join(PROJECT_ROOT, "reports", "figures_phase2")
os.makedirs(OUT_PHASE2, exist_ok=True)
os.makedirs(FIG_PHASE2, exist_ok=True)

CASES = [
    ("VS-SEG-094", "CNN accurate vs ENet overpred"),
    ("VS-SEG-065", "Successful near-cochlea case"),
    ("VS-SEG-006", "Representative median-gap case"),
    ("VS-SEG-131", "Target-def >4 Gy flip (T1>4, T2<4)"),
    ("VS-SEG-050", "All models underpredict"),
    ("VS-SEG-012", "High-dose underprediction"),
    ("VS-SEG-030", "Severe neural overprediction"),
    ("VS-SEG-128", "Largest T1/T2 target discrepancy"),
]


def load_mod_map():
    mod_csv = os.path.join(PROJECT_ROOT, "data", "supplementary", "DirectoryNamesMappingModality.csv")
    with open(mod_csv, newline="") as fh:
        return {r["Classic Directory Name"].rstrip("/").split("/")[-1]: r["Modality"] for r in csv.DictReader(fh)}


def find_series(pat, mod_map):
    idc = os.path.join(PROJECT_ROOT, "data", "idc", "vestibular_schwannoma_seg")
    out = {}
    for sdir in sorted(glob.glob(os.path.join(idc, pat, "*", "*"))):
        dcms = sorted(glob.glob(os.path.join(sdir, "*.dcm")))
        if not dcms:
            continue
        ds = pydicom.dcmread(dcms[0], stop_before_pixels=True)
        out[mod_map.get(str(ds.SeriesInstanceUID), str(ds.Modality))] = sdir if ds.Modality == "MR" else dcms[0]
    return out


def main():
    inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    targ = pd.read_csv(os.path.join(AUDIT_DIR, "target_resampling_audit_142.csv"))
    oof = pd.read_csv(os.path.join(OUT_PHASE2, "phase1_oof_standardized_142.csv"))
    mod_map = load_mod_map()

    rows = []
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 17.5), dpi=170, constrained_layout=True)

    for ax, (pat, tag) in zip(axes.ravel(), CASES):
        r_inv = inv[inv["patient"] == pat].iloc[0]
        r_tar = targ[targ["patient"] == pat].iloc[0]
        r_oof = oof[oof["patient"] == pat].iloc[0]
        ser = find_series(pat, mod_map)

        dp = pydicom.dcmread(ser["T1 RTPLAN"], stop_before_pixels=True)
        beams = getattr(dp, "BeamSequence", [])
        cols_ok = [getattr(b, "BeamType", "") for b in beams]
        rows.append({
            "patient": pat,
            "reason": tag,
            "laterality": r_inv["laterality"],
            "t2_family": r_inv["t2_family"],
            "rx_gy": round(float(r_inv["rx_gy"]), 1),
            "min_dist_mm": round(float(r_inv["min_dist_mm"]), 3),
            "dth_p10_mm": round(float(r_inv["dth_p10_mm"]), 2),
            "dth_p50_mm": round(float(r_inv["dth_p50_mm"]), 2),
            "dth_p90_mm": round(float(r_inv["dth_p90_mm"]), 2),
            "tv_vol_cc": round(float(r_inv["tv_vol_cc"]), 3),
            "cochlea_vol_cc": round(float(r_inv["cochlea_vol_cc"]), 4),
            "y_t1grid": round(float(r_tar["y_t1grid"]), 3),
            "y_t2grid": round(float(r_tar["y_t2grid"]), 3),
            "y_sub025": round(float(r_tar["y_sub_025mm"]), 3),
            "co_dmax_gy": round(float(r_inv["co_dmax_gy"]), 2),
            "pred_Wang2020": round(float(r_oof["pred_B2_Wang2020_OVH50"]), 3),
            "pred_ENet": round(float(r_oof["pred_G2_ElasticNet_Geom"]), 3),
            "pred_D1_ens3": round(float(r_oof["pred_CNN_D1_1mm_geom_ens3seeds"]), 3),
            "pred_H1_s42": round(float(r_oof["pred_CNN_H1_1mm_geom_hybrid_s42"]), 3),
            "eval_n_shots": int(r_inv["eval_only_n_shots"]),
            "eval_bot_min": round(float(r_inv["eval_only_total_bot_min"]), 2),
            "eval_tv_cov_pct": round(float(r_inv["eval_only_tv_cov_pct"]), 1),
            "eval_gp_pci": round(float(r_inv["eval_only_gp_pci"]), 3),
            "eval_gp_gi": round(float(r_inv["eval_only_gp_gi"]), 3),
            "eval_gp_idl_pct": round(float(r_inv["eval_only_gp_idl_pct"]), 1),
        })

        # Render 0.5mm T2-registered MRI + TV/Cochlea contours + physical T1 RTDOSE overlay (consistent 0-16 Gy scale)
        z05 = np.load(os.path.join(PROJECT_ROOT, "data", "cache_05mm", f"{pat}.npz"))
        t2 = z05["image"][1].astype(np.float32)
        tv = z05["tv_mask"] > 0.5
        co = z05["co_mask"] > 0.2
        # Compute exact pre-planning Union-BBox midpoint center_lps from T1 RTSTRUCT (matching build_caches_dg.py)
        dr = pydicom.dcmread(ser["T1 RTSTRUCT"])
        roi_map = {r.ROINumber: r.ROIName.strip().lower() for r in dr.StructureSetROISequence}
        pts_u = []
        for rc in dr.ROIContourSequence:
            rn = roi_map.get(rc.ReferencedROINumber, "")
            if rn in {"tv", "an", "tumour", "rt an", "tvt1", "cochlea", "cochlea_c", "cochlea_d"}:
                for cs in getattr(rc, "ContourSequence", []):
                    pts_u.append(np.array(cs.ContourData, float).reshape(-1, 3))
        un_pts = np.vstack(pts_u)
        c_lps = 0.5 * (un_pts.min(0) + un_pts.max(0))

        # Build matching 0.5mm RTDOSE grid centered at same physical center_lps
        ds_d = pydicom.dcmread(ser["T1 RTDOSE"], stop_before_pixels=True)
        d_img = sitk.ReadImage(ser["T1 RTDOSE"])
        if d_img.GetDimension() == 4:
            sz = d_img.GetSize(); d_img = sitk.Extract(d_img, (sz[0], sz[1], sz[2], 0), (0, 0, 0, 0))
        d_img = sitk.Cast(d_img, sitk.sitkFloat32) * float(ds_d.DoseGridScaling)
        ref05 = sitk.Image(128, 128, 128, sitk.sitkFloat32)
        ref05.SetSpacing((0.5, 0.5, 0.5))
        half = (128 - 1) * 0.5 * 0.5
        ref05.SetOrigin((float(c_lps[0]) - half, float(c_lps[1]) - half, float(c_lps[2]) - half))
        ref05.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        dose05 = sitk.GetArrayFromImage(sitk.Resample(d_img, ref05, sitk.Transform(), sitk.sitkLinear, 0.0))

        zc = int(round(float(np.argwhere(co)[:, 0].mean())))
        z_mm = float(c_lps[2] - half + zc * 0.5)
        ax.imshow(t2[zc], cmap="gray", vmin=-1.5, vmax=3.0, origin="lower", extent=[-32, 32, -32, 32])
        im_d = ax.imshow(np.ma.masked_where(dose05[zc] < 1.5, dose05[zc]), cmap="inferno", vmin=0.0, vmax=16.0, alpha=0.45, origin="lower", extent=[-32, 32, -32, 32])
        if tv[zc].any():
            ax.contour(tv[zc], levels=[0.5], colors=["#ff3b30"], linewidths=1.5, origin="lower", extent=[-32, 32, -32, 32])
        ax.contour(co[zc], levels=[0.5], colors=["#00e5ff"], linewidths=1.7, origin="lower", extent=[-32, 32, -32, 32])
        ax.contour(dose05[zc], levels=[4.0, float(r_inv["rx_gy"])], colors=["#ffd60a", "#ffffff"], linestyles=["--", "-"], linewidths=[1.1, 1.0], origin="lower", extent=[-32, 32, -32, 32])
        fig.colorbar(im_d, ax=ax, fraction=0.042, label="Planned Dose (Gy)")
        ax.set_title(
            f"{pat} [{tag}] | z={z_mm:.1f} mm LPS\n"
            f"Gap={r_inv['min_dist_mm']:.2f}mm, TV={r_inv['tv_vol_cc']:.2f}cc, Rx={r_inv['rx_gy']:.0f}Gy, Shots={int(r_inv['eval_only_n_shots'])}\n"
            f"Obs={r_tar['y_t1grid']:.2f} (T2:{r_tar['y_t2grid']:.2f}) | ENet={r_oof['pred_G2_ElasticNet_Geom']:.2f}, D1={r_oof['pred_CNN_D1_1mm_geom_ens3seeds']:.2f}, H1={r_oof['pred_CNN_H1_1mm_geom_hybrid_s42']:.2f}",
            fontsize=8.5,
        )
        ax.set_xlabel("Relative ML (mm)"); ax.set_ylabel("Relative AP (mm)")

    fig.suptitle(
        "Representative OOF Patients (n=8): Pre-Planning T2 MRI, Contours (Red=TV, Cyan=Cochlea), & Physical RTDOSE (Yellow=4 Gy, White=Rx)",
        fontsize=11.5, fontweight="bold",
    )
    fig.savefig(os.path.join(FIG_PHASE2, "phase2_fig13_representative_8cases.png"), dpi=180)
    plt.close(fig)

    rep_df = pd.DataFrame(rows)
    rep_df.to_csv(os.path.join(OUT_PHASE2, "phase2_representative_8cases_detail.csv"), index=False)
    print(rep_df.to_string(index=False))


if __name__ == "__main__":
    main()
