import glob, json, collections, numpy as np, pydicom as dicom

# P0-6 audit v3: real dose statistics per RTDOSE (484 = 2 per patient; both copies of same plan).
files = [f for f in sorted(glob.glob("data/idc/vestibular_schwannoma_seg/*/*/*/*"))
         if f.rsplit("/", 2)[-2].startswith("RTDOSE")]
recs = []
for f in files:
    pid = next(p for p in f.split("/") if p.startswith("VS-SEG"))
    d = dicom.dcmread(f)
    vox_mm3 = float(d.PixelSpacing[0]) * float(d.PixelSpacing[1]) * float(d.GridFrameOffsetVector[2])
    a = d.pixel_array.astype(np.float32) * float(d.DoseGridScaling)
    q = np.percentile(a, [50, 95, 99, 99.5, 100])
    recs.append(dict(pid=pid, dmax=float(a.max()), d99_5=float(q[3]), d99=float(q[2]),
                     d95=float(q[1]), d50=float(q[0]),
                     vol_gt_1Gy_mm3=float((a > 1).sum() * vox_mm3),
                     shape=list(a.shape), spacing=[float(x) for x in d.PixelSpacing],
                     thick=float(d.GridFrameOffsetVector[2]), series=f.split("/")[-2],
                     scaling=float(d.DoseGridScaling)))
json.dump(recs, open("data/audit/dose_range.json", "w"), indent=1)
dm = np.array([r["dmax"] for r in recs])
print("files:", len(recs))
print("dmax Gy: min %.1f p05 %.1f med %.1f p95 %.1f max %.1f" % (
    dm.min(), np.percentile(dm, 5), np.median(dm), np.percentile(dm, 95), dm.max()))
byp = collections.defaultdict(list)
for r in recs: byp[r["pid"]].append(r)
print("per-patient counts:", dict(collections.Counter(len(v) for v in byp.values())))
dd = np.array([abs(v[0]["dmax"] - v[1]["dmax"]) for v in byp.values() if len(v) == 2])
print("intra-patient dmax abs diff between the two RTDOSE grids: max %.4f Gy (n=%d)" % (dd.max(), len(dd)))
shp = collections.Counter(tuple(r["shape"]) for r in recs)
gr = collections.Counter((round(r["spacing"][0], 2), round(r["spacing"][1], 2), round(r["thick"], 2)) for r in recs)
print("grid shapes top:", dict(list(shp.items())[:5]))
print("grid spacings top:", dict(list(gr.items())[:8]))
