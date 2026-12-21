"""Moved unchanged from experiments/04_surface_shape_features/surface_shape_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

import numpy as np
from cochlear_dose.dicom_io import TUMOUR_NAMES


ISO_SPACING_MM = 0.5
PAD_MM = 4.0
SMOOTH_SIGMA_MM = 0.6
COCH_SMOOTH_SIGMA_MM = 0.25


def _compute_sdf_normals_curv(mask, spacing_mm=ISO_SPACING_MM, smooth_sigma_mm=SMOOTH_SIGMA_MM):
    """Build smoothed SDF (mm), outward unit normals (z,y,x), and mean curvature H = 0.5*div(n)."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    h = float(spacing_mm)
    sdf = distance_transform_edt(~mask, sampling=(h, h, h)) - distance_transform_edt(mask, sampling=(h, h, h))
    phi = gaussian_filter(sdf.astype(np.float64), sigma=smooth_sigma_mm / h)

    gz, gy, gx = np.gradient(phi, h, h, h)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
    valid = gmag > 1e-3
    denom = np.where(valid, gmag, 1.0)
    nz = np.where(valid, gz / denom, 0.0)
    ny = np.where(valid, gy / denom, 0.0)
    nx = np.where(valid, gx / denom, 0.0)

    # For outward unit normal of a sphere of radius R, div(n) = 2/R, so H = 1/R.
    dnz_dz = np.gradient(nz, h, axis=0)
    dny_dy = np.gradient(ny, h, axis=1)
    dnx_dx = np.gradient(nx, h, axis=2)
    mean_curv = 0.5 * (dnz_dz + dny_dy + dnx_dx)
    mean_curv = np.where(valid, mean_curv, 0.0)

    return phi, np.stack([nz, ny, nx], axis=-1), mean_curv


def _extract_surface_marching_cubes(phi, normals_grid, curv_grid, origin_xyz, spacing_mm):
    """Extract surface centroids, triangle areas, outward normals, and mean curvature via marching_cubes."""
    from scipy.interpolate import RegularGridInterpolator
    from skimage.measure import marching_cubes

    h = float(spacing_mm)
    verts_zyx, faces, _, _ = marching_cubes(phi, level=0.0, spacing=(h, h, h))
    tri_zyx = verts_zyx[faces]  # (F, 3, 3) in local mm coords (z, y, x)
    centroids_zyx = tri_zyx.mean(axis=1)
    e1 = tri_zyx[:, 1] - tri_zyx[:, 0]
    e2 = tri_zyx[:, 2] - tri_zyx[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    z_ax = np.arange(phi.shape[0], dtype=np.float64) * h
    y_ax = np.arange(phi.shape[1], dtype=np.float64) * h
    x_ax = np.arange(phi.shape[2], dtype=np.float64) * h

    interp_n = RegularGridInterpolator((z_ax, y_ax, x_ax), normals_grid, bounds_error=False, fill_value=0.0)
    interp_h = RegularGridInterpolator((z_ax, y_ax, x_ax), curv_grid, bounds_error=False, fill_value=0.0)

    n_zyx = interp_n(centroids_zyx)
    n_norm = np.linalg.norm(n_zyx, axis=1, keepdims=True)
    n_zyx = n_zyx / np.maximum(n_norm, 1e-8)
    h_vals = interp_h(centroids_zyx)

    # Convert (z, y, x) -> patient LPS (x, y, z)
    x0, y0, z0 = origin_xyz
    pts_xyz = np.column_stack([x0 + centroids_zyx[:, 2], y0 + centroids_zyx[:, 1], z0 + centroids_zyx[:, 0]])
    n_xyz = np.column_stack([n_zyx[:, 2], n_zyx[:, 1], n_zyx[:, 0]])
    return pts_xyz, areas, n_xyz, h_vals, "marching_cubes"


def _extract_surface_flux_faces(phi, normals_grid, curv_grid, origin_xyz, spacing_mm):
    """Exact flux-weighted zero-crossing fallback when skimage is unavailable.

    Integrates dA = h^2 * |n_axis| at interpolated zero-crossings along all 3 axes.
    By identity sum_axes n_axis^2 = 1, the summed area equals the exact surface area.
    """
    from scipy.interpolate import RegularGridInterpolator

    h = float(spacing_mm)
    inside = phi <= 0.0
    pts_list = []
    axis_list = []

    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        s0, s1 = tuple(sl0), tuple(sl1)

        cross = inside[s0] != inside[s1]
        idx = np.argwhere(cross)
        if len(idx) == 0:
            continue
        p0 = phi[s0][cross]
        p1 = phi[s1][cross]
        denom = p1 - p0
        t = np.where(np.abs(denom) > 1e-12, -p0 / denom, 0.5)
        t = np.clip(t, 0.0, 1.0)

        coords = idx.astype(np.float64)
        coords[:, axis] += t
        pts_list.append(coords * h)
        axis_list.append(np.full(len(idx), axis, dtype=np.int32))

    if not pts_list:
        raise ValueError("no zero-crossing surface elements found")

    pts_zyx = np.vstack(pts_list)
    axes = np.concatenate(axis_list)

    z_ax = np.arange(phi.shape[0], dtype=np.float64) * h
    y_ax = np.arange(phi.shape[1], dtype=np.float64) * h
    x_ax = np.arange(phi.shape[2], dtype=np.float64) * h

    interp_n = RegularGridInterpolator((z_ax, y_ax, x_ax), normals_grid, bounds_error=False, fill_value=0.0)
    interp_h = RegularGridInterpolator((z_ax, y_ax, x_ax), curv_grid, bounds_error=False, fill_value=0.0)

    n_zyx = interp_n(pts_zyx)
    n_norm = np.linalg.norm(n_zyx, axis=1, keepdims=True)
    n_zyx = n_zyx / np.maximum(n_norm, 1e-8)
    h_vals = interp_h(pts_zyx)

    n_axis_abs = np.abs(n_zyx[np.arange(len(axes)), axes])
    areas = (h * h) * n_axis_abs

    x0, y0, z0 = origin_xyz
    pts_xyz = np.column_stack([x0 + pts_zyx[:, 2], y0 + pts_zyx[:, 1], z0 + pts_zyx[:, 0]])
    n_xyz = np.column_stack([n_zyx[:, 2], n_zyx[:, 1], n_zyx[:, 0]])
    return pts_xyz, areas, n_xyz, h_vals, "flux_faces"


def extract_surface(mask, origin_xyz, spacing_mm=ISO_SPACING_MM, smooth_sigma_mm=SMOOTH_SIGMA_MM, backend="auto"):
    """Extract surface elements (pts_xyz, areas_mm2, normals_xyz, mean_curv, phi_vol_mm3, backend_used)."""
    phi, normals_grid, curv_grid = _compute_sdf_normals_curv(mask, spacing_mm, smooth_sigma_mm)
    phi_vol_mm3 = float((phi <= 0.0).sum()) * (float(spacing_mm) ** 3)
    if backend == "auto":
        try:
            import skimage.measure  # noqa: F401
            out = _extract_surface_marching_cubes(phi, normals_grid, curv_grid, origin_xyz, spacing_mm)
        except ImportError:
            out = _extract_surface_flux_faces(phi, normals_grid, curv_grid, origin_xyz, spacing_mm)
    elif backend == "marching_cubes":
        out = _extract_surface_marching_cubes(phi, normals_grid, curv_grid, origin_xyz, spacing_mm)
    elif backend == "flux_faces":
        out = _extract_surface_flux_faces(phi, normals_grid, curv_grid, origin_xyz, spacing_mm)
    else:
        raise ValueError(f"unknown backend: {backend}")
    pts_xyz, areas, n_xyz, h_vals, be_used = out
    return pts_xyz, areas, n_xyz, h_vals, phi_vol_mm3, be_used


def mask_centroid_xyz(mask, origin_xyz, spacing_mm=ISO_SPACING_MM):
    """Volume centroid of a binary (z, y, x) mask in patient LPS (x, y, z) mm."""
    iz, iy, ix = np.nonzero(mask)
    if len(iz) == 0:
        raise ValueError("empty mask for centroid")
    h = float(spacing_mm)
    x0, y0, z0 = origin_xyz
    return np.array([x0 + ix.mean() * h, y0 + iy.mean() * h, z0 + iz.mean() * h], dtype=np.float64)


def pick_struct_mask_only(files):
    """Select RTSTRUCT containing both tumour and cochlea (prefer T2 frame, fallback T1).

    Reads only RTSTRUCT metadata and MR series description strings; never opens MR pixels or RTDOSE.
    """
    import pydicom

    mr_desc = {f["series_uid"]: f["desc"].lower() for f in files if f["modality"] == "MR"}
    found = {}
    for f in files:
        if f["modality"] != "RTSTRUCT":
            continue
        rs = pydicom.dcmread(f["path"], stop_before_pixels=True)
        try:
            ser = str(rs.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                      .RTReferencedSeriesSequence[0].SeriesInstanceUID)
        except (AttributeError, IndexError):
            continue
        names = {str(r.ROIName).lower() for r in rs.StructureSetROISequence}
        if not (names & TUMOUR_NAMES and any(n.startswith("cochlea") for n in names)):
            continue
        desc = mr_desc.get(ser, "")
        seq = "T2" if desc.startswith("t2") else ("T1" if desc.startswith("t1") else "UNK")
        found.setdefault(seq, f["path"])
    for key in ("T2", "T1", "UNK"):
        if key in found:
            return key, found[key]
    raise ValueError("no RTSTRUCT with tumour + cochlea contours found")
