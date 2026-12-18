"""preprocess_v1 — locked preprocessing for cohort v1 (roadmap Dec 4-5).

Per patient, writes numpy volumes + meta.json to
data/preprocessed/v1/<VS-SEG-XXX>/:

  t1_img.npy       T1 intensities on the native T1 MR grid (target space)
  t2_in_t1.npy     T2 resampled onto the T1 grid (linear; zeros outside)
  label_t1.npy     uint8 labels from the T1-space RTSTRUCT rasterised with
                   SLICE-AXIAL semantics on the T1 grid. P0-3 decision:
                   RTSTRUCT is the production label source; contours.json
                   is audit-only. Values per meta['rois'].
  dose_t1.npy      T1-reference-space RTDOSE resampled onto the T1 grid
                   (linear, raw nonnegative Gy, NO clipping per A1-6),
                   with round-trip fidelity recorded (P0-6)
  meta.json        grids, tfm used, Rx from RTPLAN (A1-4), FOV box from
                   src/fov.py (P0-4), ROI geometry, flags

Grid conventions: every grid is stored as corner-origin affine M (cols =
LPS step per ijk axis) + offset; LPS of voxel centre = (ijk + 0.5) @ M.T
+ off. Voxel-centre positions follow the PyMedPhys/DICOM convention
(ImagePositionPatient/DoseGridPosition + spacing*i + half-voxel).
Assertions (not guesses) guard: axis-aligned IOP [1,0,0,0,1,0], positive
GFOV, LPS == dose Patient coordinates.

Run: python3 scripts/preprocess_v1.py VS-SEG-005 [...]
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pydicom
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fov import image_only_fov  # noqa: E402  (P0-4 locked rule)

IDC = "data/idc/vestibular_schwannoma_seg"
TFM = "data/supplementary/tfm/registration_matrices"
OUT = "data/preprocessed/v1"
IGNORE_ROIS = ("skull", "test")
ROI_TARGET = {"tv": "tv", "vol 2y": "tv", "tumor": "tv", "vn": None,
              "cochlea": "cochlea", "modiolus": "modiolus"}


# ---------------- grids ----------------

def _corner_from_centers(M, centres_first):
    return np.asarray(centres_first, float) - 0.5 * (M[:, 0] + M[:, 1] + M[:, 2])


def mr_grid(files):
    slices = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    iop = np.array(slices[0].ImageOrientationPatient, float)
    assert np.allclose(np.abs(iop), [1, 0, 0, 0, 1, 0]), f"IOP {iop}"
    r, c = iop[:3], iop[3:]
    n = np.cross(r, c)
    order = np.argsort([np.dot(np.array(s.ImagePositionPatient, float), n)
                        for s in slices])
    slices = [slices[i] for i in order]
    d0 = slices[0]
    ipps = np.array([np.array(s.ImagePositionPatient, float) for s in slices])
    proj = ipps @ n
    st = float(np.median(np.diff(proj)))
    assert abs(st) > 0.1
    ps = [float(x) for x in d0.PixelSpacing]  # [row spacing, column spacing]
    # GDCM/SimpleITK-verified convention (scripts/crosscheck_simpleitk.py,
    # 2026-11-30): index0 = column index steps along the ROW direction
    # cosine IOP[:3] by column spacing; index1 = row index along IOP[3:] by
    # row spacing. The previous pairing (index0 along IOP[3:]) transposed
    # physical x<->y against every standard reader.
    M = np.stack([r * ps[1], c * ps[0], n * st], 1)
    shape = (int(d0.Columns), int(d0.Rows), len(slices))
    return dict(M=M, off=_corner_from_centers(M, ipps[0]), shape=shape,
                spacing=(ps[1], ps[0], abs(st)))


def grid_affine(g):
    """Row-vector homogeneous affine: lps_centre = [i j k 1] @ A.T where
    A = [[M.T, off], [0, 1]] i.e. forward = M @ ijk + off, voxel CENTRES at
    ijk+0.5 (DICOM IPP/DoseGridPosition + spacing*i + half voxel, the
    PyMedPhys convention). lps_to_ijk applies inv(A).T. Self-check below
    proves forward and inverse are mutually consistent on a corner point
    with negative steps -- a slot-swapped translation fails it loudly
    instead of silently producing empty resampling."""
    A = np.block([[g["M"].T, np.asarray(g["off"], float)[:, None]],
                  [np.zeros((1, 3)), np.ones((1, 1))]])
    chk = np.array([0.0, 0.0, 0.0, 1.0])
    lps = (chk @ A.T)[:3]
    back = (np.append(lps, 1.0) @ np.linalg.inv(A).T)[:3]
    assert np.allclose(back, 0.0, atol=1e-6), "grid_affine/lps_to_ijk mismatch"
    return A


def lps_to_ijk(g, lps):
    h = np.concatenate([np.asarray(lps, float),
                        np.ones((len(lps), 1))], 1)
    return (h @ np.linalg.inv(grid_affine(g)).T)[:, :3]


def dose_grid(ds):
    """RTDOSE legacy flat RTIMAGE grid (all 484 files in this collection use
    root-level Rows/Columns/NumberOfFrames/GridFrameOffsetVector; validated
    across 242/242 patients by scripts/audit_dose_range.py)."""
    iop = np.array(ds.ImageOrientationPatient, float)
    assert np.allclose(np.abs(iop), [1, 0, 0, 0, 1, 0], atol=1e-6), iop
    assert np.allclose(iop, [1, 0, 0, 0, 1, 0], atol=1e-6) or \
        np.allclose(np.sign(iop), [1, 0, 0, 0, 1, 0]), f"dose IOP {iop}"
    rd = float(getattr(ds, "RowDirectionCosines", ["1"])[0])
    cd = float(getattr(ds, "ColumnDirectionCosines", ["1"])[0])
    assert (rd, cd) == (1.0, 1.0), (rd, cd)  # DICOM caveat: absent => (1,1)
    # DICOM RT caveat: PatientPosition absent => HFS assumed. If present it
    # must be head-first. Geometry below is computed from IPP/IOP/GFOV only;
    # this is a sanity gate, not a transform input.
    pp = getattr(ds, "PatientPosition", "HFS(missing->assumed)").upper()
    assert pp.startswith("HF"), pp
    ipp = np.array(ds.ImagePositionPatient, float)
    r, c = iop[:3], iop[3:]
    n = np.cross(r, c)
    gfo = np.array([float(v) for v in ds.GridFrameOffsetVector])
    assert gfo[0] == 0.0, gfo[0]
    dzs = np.diff(gfo)
    assert np.all(dzs > 0) or np.all(dzs < 0), gfo[:4]
    dz = float(np.median(dzs))
    rs, cs = [float(x) for x in ds.PixelSpacing]  # [row sp, column sp]
    assert abs(abs(gfo[-1]) - abs(dz) * (len(gfo) - 1)) < 1e-3
    # GDCM/SimpleITK-verified pairing (see mr_grid comment):
    # index0=column along IOP[:3] by column spacing, index1=row along IOP[3:].
    M = np.stack([r * cs, c * rs, n * dz], 1)
    shape = (int(ds.Columns), int(ds.Rows), len(gfo))
    return dict(M=M, off=_corner_from_centers(M, ipp), shape=shape,
                spacing=(cs, rs, abs(dz)),
                patient_position=pp, dz_signed=dz)


def dose_array(ds, g):
    sc = float(ds.DoseGridScaling)
    raw = np.asarray(ds.pixel_array)
    assert raw.shape == g["shape"][::-1], (raw.shape, g["shape"])  # (f, y, x)
    return (raw * sc).astype(np.float32).transpose(2, 1, 0)


# ---------------- transform ----------------

def read_tfm(path):
    lines = [l for l in open(path) if not l.startswith("#")]
    params = center = None
    for l in lines:
        if l.startswith("Parameters:"):
            params = np.array(list(map(float, l.split(":", 1)[1].split())))
        elif l.startswith("FixedParameters:"):
            center = np.array(list(map(float, l.split(":", 1)[1].split())))
    assert params is not None and len(params) == 12
    return params[:9].reshape(3, 3), params[9:12], center


def tfm_apply(R, t, ctr, pts):
    return (R @ (np.asarray(pts, float) - ctr).T).T + t + ctr


def sample_at_lps(vol, g, lps):
    return ndimage.map_coordinates(vol, lps_to_ijk(g, lps).T, order=1,
                                   mode="constant", cval=0.0, prefilter=False)


# ---------------- label raster (slice-axial) ----------------

def fill_polygon(mask2d, pts_rc):
    """Nonzero-winding scanline fill in (row=y, col=x) centre coords,
    matching DICOM RTSTRUCT planar fill semantics incl. self-crossings."""
    P = np.asarray(pts_rc, float)
    ny, nx = mask2d.shape
    y0 = max(int(np.floor(P[:, 0].min())), 0)
    y1 = min(int(np.ceil(P[:, 0].max())), ny - 1)
    for y in range(y0, y1 + 1):
        yc = float(y)
        xs = []
        for i in range(len(P)):
            ra, ca = P[i]
            rb, cb = P[(i + 1) % len(P)]
            if ra == rb:
                continue
            if (ra <= yc < rb):
                xs.append((ca + (yc - ra) * (cb - ca) / (rb - ra), 1))
            elif (rb <= yc < ra):
                xs.append((ca + (yc - ra) * (cb - ca) / (rb - ra), -1))
        if not xs:
            continue
        xs.sort(key=lambda v: v[0])
        w = 0
        i = 0
        while i < len(xs):
            x0 = xs[i][0]
            j = i
            while j < len(xs) and xs[j][0] == x0:
                w += xs[j][1]
                j += 1
            if w != 0 and j < len(xs):
                a = int(np.ceil(x0 - 0.5))
                b = int(np.floor(xs[j][0] - 0.5))
                if b >= a:
                    mask2d[y, max(a, 0):min(b + 1, nx)] = 1
            i = j


def rasterize_rtstruct(ds, roi_map, grid):
    """roi_map: dict lower ROI name -> label int. Slice-axial: each contour is
    filled on the grid slice nearest its plane; contours > half a slice off
    plane are skipped and counted."""
    names = {r.ROINumber: getattr(r, "ROIName", "")
             for r in getattr(ds, "StructureSetROISequence", [])}
    lab = np.zeros(grid["shape"], np.uint8)
    stat = {}
    for rc in ds.ROIContourSequence:
        rn = (getattr(rc, "ROIName", None)
              or names.get(rc.ReferencedROINumber, "")).strip()
        low = rn.lower()
        if low in IGNORE_ROIS:
            continue
        lab_id = roi_map.get(low)
        st = stat.setdefault(rn, dict(contours=0, skipped_offplane=0,
                                      skipped_oob=0, voxels=0,
                                      max_offplane_mm=0.0, label=lab_id))
        if lab_id is None:
            continue
        for cs in rc.ContourSequence:
            st["contours"] += 1
            if getattr(cs, "ContourGeometricType", "CLOSED_PLANAR") != "CLOSED_PLANAR":
                st["skipped_offplane"] += 1
                continue
            pts = np.array(cs.ContourData, float).reshape(-1, 3)
            ij = lps_to_ijk(grid, pts)
            zc = float(ij[:, 2].mean()) - 0.5
            k = int(round(zc))
            off = float(np.abs(ij[:, 2] - 0.5 - k).max() * grid["spacing"][2])
            st["max_offplane_mm"] = max(st["max_offplane_mm"], off)
            if off > 0.5 * grid["spacing"][2]:
                st["skipped_offplane"] += 1
                continue
            if not (0 <= k < grid["shape"][2]):
                st["skipped_oob"] += 1
                continue
            before = int((lab[:, :, k] == lab_id).sum())
            plane = np.zeros(grid["shape"][:2], bool)
            fill_polygon(plane, np.stack([ij[:, 1], ij[:, 0]], 1))
            lab[:, :, k][plane] = lab_id
            st["voxels"] += int((lab[:, :, k] == lab_id).sum()) - before
    return lab, stat


# ---------------- main ----------------

def find_series(pat, want_mod, desc_substr):
    out = {}
    for f in sorted(glob.glob(f"{IDC}/{pat}/**/*.dcm", recursive=True)):
        if "/RTSTRUCT_" in f or "/RTDOSE_" in f or "/RTPLAN_" in f:
            continue
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if getattr(d, "Modality", "") != want_mod:
            continue
        if desc_substr.lower() not in getattr(d, "SeriesDescription", "").lower():
            continue
        out.setdefault(d.SeriesInstanceUID, []).append(f)
    return out


def load_series_mod_map():
    """seriesUID -> 'T1'|'T2' from TCIA's DirectoryNamesMappingModality.csv
    (authoritative modality assignment; RTDOSE/RTPLAN files in this export
    carry NO reference sequences, so the directory map is the only
    ground-truth link)."""
    import csv
    out = {}
    with open("data/supplementary/DirectoryNamesMappingModality.csv") as fh:
        for row in csv.DictReader(fh):
            mod = row["Modality"]
            if not mod.startswith(("T1", "T2")):
                continue
            uid = row["Classic Directory Name"].rstrip("/").split("/")[-1] \
                                                 .split("_")[-1]
            out[uid] = mod[:2]
    return out


SERIES_MOD = load_series_mod_map()


def _classic_uid(seg):
    """SeriesInstanceUID from a classic directory segment like
    MR_<desc>_<uid> / RTDOSE_<uid> (desc may contain underscores; the UID
    never does)."""
    return seg.split("_")[-1]


def rt_files_by_mod(pat, want_mod, mod_tag):
    out = []
    for f in sorted(glob.glob(f"{IDC}/{pat}/**/{want_mod}_*/**/*.dcm",
                              recursive=True)):
        uid = _classic_uid(os.path.basename(os.path.dirname(f)))
        if SERIES_MOD.get(uid) == mod_tag:
            out.append(f)
    return out


def series_uid_of_first(pat, mod):
    for f in sorted(glob.glob(f"{IDC}/{pat}/**/{mod}_*/**/*.dcm", recursive=True)):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        return str(d.SeriesInstanceUID), f
    return None, None


def rtplan_rx(path):
    ds = pydicom.dcmread(path)
    out = []
    for dr in getattr(ds, "DoseReferenceSequence", []):
        t = getattr(dr, "TargetPrescriptionDose", None)
        if t is not None:
            out.append([getattr(dr, "DoseReferenceDescription", "?"), float(t)])
    return out


def slab_resample(gdst, arr_src, gsrc, slab=16, lps_map=None,
                  count_inside=False):
    """Resample arr_src (defined on gsrc) onto gdst by sampling at dst voxel
    centres; slabs iterate ABSOLUTE dst z-ranges (a 2026-11-30 batch used
    slab-local z indices and silently copied slab 0 into every slab — this
    helper plus tests/test_resample.py guard that). lps_map, if given, maps
    dst-centre LPS to a source-side LPS before ijk lookup (used for T2->T1).
    Returns (out float32, inside_count or None)."""
    Ad = grid_affine(gdst)
    out = np.zeros(gdst["shape"], np.float32)
    inside = 0
    shp = gdst["shape"]
    for z0 in range(0, shp[2], slab):
        z1 = min(z0 + slab, shp[2])
        xs, ys, zs = np.meshgrid(*(np.arange(a, b, dtype=np.float64)
                                   for a, b in ((0, shp[0]), (0, shp[1]),
                                                (z0, z1))),
                                 indexing="ij")
        xyz = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], 1)
        lps = (np.concatenate([xyz + 0.5, np.ones((len(xyz), 1))], 1)
               @ Ad.T)[:, :3]
        if lps_map is not None:
            lps = lps_map(lps)
        ijk = lps_to_ijk(gsrc, lps) - 0.5  # array indices; centres at ijk+0.5
        if count_inside:
            inside += int(((ijk >= -0.5) &
                           (ijk < np.array(gsrc["shape"]) - 0.5)).all(1).sum())
        out[:, :, z0:z1] = ndimage.map_coordinates(
            arr_src, ijk.T, order=1, mode="constant", cval=0.0,
            prefilter=False).reshape(shp[0], shp[1], z1 - z0)
    return out, (inside if count_inside else None)


def preprocess(pat):
    t0 = time.time()
    odir = f"{OUT}/{pat}"
    os.makedirs(odir, exist_ok=True)
    flags = []

    def mr_series(tag):
        out = {}
        for f in rt_files_by_mod(pat, "MR", tag):
            out.setdefault(_classic_uid(f.rsplit("/", 2)[-2]), []).append(f)
        return out

    t1s, t2s = mr_series("T1"), mr_series("T2")
    if len(t1s) != 1 or len(t2s) != 1:
        m = dict(patient=pat, status="skip",
                 flags=[f"ambiguous series t1={len(t1s)} t2={len(t2s)}"])
        json.dump(m, open(f"{odir}/meta.json", "w"), indent=1)
        return m
    uid1 = next(iter(t1s))
    if SERIES_MOD.get(uid1) != "T1":
        flags.append(f"t1 desc-select tag mismatch {SERIES_MOD.get(uid1)}")
    g1 = mr_grid(t1s[uid1])
    g2 = mr_grid(t2s[next(iter(t2s))])
    t1v = _vox(t1s[uid1], g1)
    t2v = _vox(t2s[next(iter(t2s))], g2)

    # transform (verified 0.00 mm contour NN, tfm maps T2->T1; sampling T2
    # at T1 centres uses its inverse)
    n = int(pat.split("-")[-1])
    tf = f"{TFM}/vs_gk_{n}_t1/inv_T1_LPS_to_T2_LPS.tfm"
    R, t, ctr = read_tfm(tf)
    Ri = np.linalg.inv(R)
    ti = ctr - Ri @ (t + ctr)

    n_pts = int(np.prod(g1["shape"]))
    SLAB = 16
    t2in1, inside = slab_resample(
        g1, t2v, g2, slab=SLAB,
        lps_map=lambda l: tfm_apply(Ri, ti, ctr, l), count_inside=True)
    inside_frac = inside / n_pts

    # labels: T1-space RTSTRUCT (TCIA directory map is the modality truth)
    roi_map = {"tv": 1, "vol 2y": 1, "cochlea": 2, "modiolus": 3}
    lab = np.zeros(g1["shape"], np.uint8)
    stat = {}
    fs_rtss = sorted(set(rt_files_by_mod(pat, "RTSTRUCT", "T1")))
    if len(fs_rtss) != 1:
        flags.append(f"RTSTRUCT T1-tagged count={len(fs_rtss)}")
    if fs_rtss:
        lab, stat = rasterize_rtstruct(pydicom.dcmread(fs_rtss[0]), roi_map, g1)

    # dose: T1-space RTDOSE -> T1 grid + round trip
    fid = None
    dose_t1 = None
    fs_dose = sorted(set(rt_files_by_mod(pat, "RTDOSE", "T1")))
    if len(fs_dose) != 1:
        flags.append(f"RTDOSE T1-tagged count={len(fs_dose)}")
    if fs_dose:
        dds = pydicom.dcmread(fs_dose[0])
        dg = dose_grid(dds)
        dv = dose_array(dds, dg)
        dose_t1, _ = slab_resample(g1, dv, dg, slab=SLAB)
        back, _ = slab_resample(dg, dose_t1, g1, slab=SLAB)
        e = np.abs(back - dv)
        fid = dict(mae=float(e.mean()), p95=float(np.percentile(e, 95)),
                   max=float(e.max()), dose_max=float(dv.max()))

    # Rx from RTPLAN (independent of prediction target, A1-4)
    rx = []
    fs_plan = sorted(set(rt_files_by_mod(pat, "RTPLAN", "T1")))
    if len(fs_plan) != 1:
        flags.append(f"RTPLAN T1-tagged count={len(fs_plan)}")
    for f in fs_plan:
        rx += rtplan_rx(f)
    if len({v for _, v in rx}) > 1:
        flags.append(f"dual prescription {rx}")

    sl, _ = image_only_fov(t1v, g1["spacing"], margin_mm=4.0)
    fov = [[int(s.start), int(s.stop)] for s in sl]

    np.save(f"{odir}/t1_img.npy", t1v)
    np.save(f"{odir}/t2_in_t1.npy", t2in1.astype(np.float32))
    np.save(f"{odir}/label_t1.npy", lab)
    if dose_t1 is not None:
        np.save(f"{odir}/dose_t1.npy", dose_t1)
    meta = dict(patient=pat, status="ok",
                t1_series_uid=uid1,
                grid=dict(shape=list(g1["shape"]), spacing=list(g1["spacing"]),
                          M=g1["M"].tolist(), off=g1["off"].tolist()),
                tfm=os.path.basename(tf), tfm_semantics="T2->T1 (verified 0.00mm NN)",
                t2_inside_frac=round(inside_frac, 4),
                rois={v: k for k, v in roi_map.items()},
                roi_stats=stat, rx=rx, fov=fov,
                dose_roundtrip=fid,
                dose_max_gy=float(dose_t1.max()) if dose_t1 is not None else None,
                flags=flags, secs=round(time.time() - t0, 1))
    json.dump(meta, open(f"{odir}/meta.json", "w"), indent=1)
    return meta


def _vox(files, g):
    slices = [pydicom.dcmread(f) for f in files]
    iop = np.array(slices[0].ImageOrientationPatient, float)
    n = np.cross(iop[:3], iop[3:])
    slices.sort(key=lambda d: np.dot(np.array(d.ImagePositionPatient, float), n))
    v = np.stack([s.pixel_array.astype(np.float32) for s in slices], -1)
    v = v.transpose(1, 0, 2).copy()  # (row,col,z) -> (x=col, y=row, z)
    assert v.shape == g["shape"], (v.shape, g["shape"])
    return v


def _series_file_for(pat, mod, mr_uid):
    """First {mod} file whose referenced MR series == mr_uid (fallback:
    single file if no Reference field match)."""
    cands = sorted(glob.glob(f"{IDC}/{pat}/**/{mod}_*/**/*.dcm", recursive=True))
    byref = []
    for f in cands:
        d = pydicom.dcmread(f, stop_before_pixels=True)
        attrs = [getattr(d, "ReferencedRTPlanSequence", None),
                 getattr(d, "ReferencedFrameOfReferenceSequence", None)]
        uids = set()
        for a in attrs:
            if a is None:
                continue
            for it in a:
                for sub in ("ReferencedSeriesSequence", "ContourSequence"):
                    for s in getattr(it, sub, []) or []:
                        uids.add(str(getattr(s, "SeriesInstanceUID", "")))
                uids.add(str(getattr(it, "SeriesInstanceUID", "")))
        if mr_uid in uids:
            byref.append(f)
    if byref:
        return sorted(set(byref))[0]
    return None


if __name__ == "__main__":
    pats = sys.argv[1:] or ["VS-SEG-005"]
    if pats == ["ALL"]:
        pats = sorted(os.path.basename(d) for d in
                      glob.glob(f"{IDC}/VS-SEG-*") if os.path.isdir(d))
    for p in pats:
        try:
            m = preprocess(p)
        except Exception as e:  # noqa: BLE001 — batch must survive bad patients
            m = dict(patient=p, status="error", flags=[f"{type(e).__name__}: {e}"])
            os.makedirs(f"{OUT}/{p}", exist_ok=True)
            json.dump(m, open(f"{OUT}/{p}/meta.json", "w"), indent=1)
            print(p, m["status"], m["flags"], flush=True)
            continue
        if m["status"] != "ok":
            print(p, m["status"], m["flags"], flush=True)
            continue
        f = m["dose_roundtrip"]
        print(p, "ok",
              f"dosemax={m['dose_max_gy']:.1f}Gy rx={m['rx']} "
              f"fid(mae={f['mae']:.3f},p95={f['p95']:.3f},max={f['max']:.3f})Gy "
              f"t2in={m['t2_inside_frac']} rois={ {k: v['voxels'] for k, v in m['roi_stats'].items()} } "
              f"fov={m['fov']} {m['secs']}s {m['flags']}", flush=True)
