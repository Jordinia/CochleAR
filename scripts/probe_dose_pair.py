import json, glob, collections, numpy as np, pydicom as dicom
smap = json.load(open("data/audit/rt_space_map.json"))  # rtstruct spaces known; use RTDOSE's ReferencedRTStruct? use DoseGridGeometry instead
files = [f for f in sorted(glob.glob("data/idc/vestibular_schwannoma_seg/*/*/*/*"))
         if f.rsplit("/", 2)[-2].startswith("RTDOSE")]
byp = collections.defaultdict(list)
for f in files:
    pid = next(p for p in f.split("/") if p.startswith("VS-SEG"))
    d = dicom.dcmread(f)
    a = d.pixel_array.astype(np.float32) * float(d.DoseGridScaling)
    byp[pid].append(dict(
        f=f.split("/")[-2][:28], dmax=float(a.max()), dmean=float(a.mean()),
        nz_frac=float((a > 0.5).mean()), shape=list(a.shape),
        ipp=[round(float(x), 1) for x in d.ImagePositionPatient],
        iop=[round(float(x), 2) for x in d.ImageOrientationPatient],
        gfo=[round(float(x), 2) for x in d.GridFrameOffsetVector], scaling=float(d.DoseGridScaling),
        refrt=[str(s.ReferencedSOPInstanceUID)[-12:] for s in getattr(d, "DoseGridStructureSetSequence", [])]))
for pid in ["VS-SEG-001", "VS-SEG-174", "VS-SEG-222"]:
    print(pid)
    for r in byp[pid]:
        print("  ", json.dumps(r))
# global: does dmax differ by frame-of-reference (IPP z sign/orient)? count distinct dmax per patient
diff = [(p, sorted(x["dmax"] for x in v)) for p, v in byp.items() if abs(v[0]["dmax"] - v[1]["dmax"]) > 0.5]
print("patients with >0.5 Gy dmax diff between copies:", len(diff), diff[:5])
