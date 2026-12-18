import glob, json, collections, pydicom as dicom

# RT objects are the only files with type prefixes; read just those (~1452), not the 48k MR slices
files = [f for f in sorted(glob.glob("data/idc/vestibular_schwannoma_seg/*/*/*/*"))
         if f.rsplit("/", 2)[-2].split("_")[0] in ("RTDOSE", "RTPLAN", "RTSTRUCT")]
print("RT files:", len(files))
rx, mods = {}, collections.Counter()
read_fail = 0
for f in files:
    pid = next(p for p in f.split("/") if p.startswith("VS-SEG"))
    try:
        d = dicom.dcmread(f, stop_before_pixels=True)
    except Exception as ex:
        read_fail += 1
        print("READ FAIL", f, ex)
        continue
    m = d.Modality
    mods[m] += 1
    e = rx.setdefault(pid, {})
    if m == "RTSTRUCT":
        e["rx_struct_0008_0056"] = str(getattr(d, "PrescriptionDose", ""))
    elif m == "RTPLAN":
        e["dr"] = [(getattr(dr, "DoseReferenceStructureType", ""),
                    getattr(dr, "DoseReferenceType", ""),
                    str(getattr(dr, "TargetPrescriptionDose", "")),
                    getattr(dr, "DoseReferenceDescription", None))
                   for dr in getattr(d, "DoseReferenceSequence", [])]
        e["fg"] = [str(getattr(rd, "TargetPrescriptionDose", ""))
                   for g in getattr(d, "FractionGroupSequence", [])
                   for rd in getattr(g, "ReferencedDoseReferenceSequence", [])]
        e["label"] = getattr(d, "RTPlanLabel", "")
    elif m == "RTDOSE":
        e["rx_dose_0008_0056"] = str(getattr(d, "PrescriptionDose", ""))
        e["dose_comment"] = getattr(d, "DoseComment", "")
        e["dst"] = getattr(d, "DoseSummationType", "")
print("read failures:", read_fail)
print("modalities:", dict(mods))
pts = sorted(rx)
def has_dr(p): return any(v[2] not in ("", "None") for v in rx[p].get("dr", []))
print("patients:", len(pts), "| with TargetPrescriptionDose (DoseReferenceSequence):", sum(has_dr(p) for p in pts))
vals = collections.Counter(v[2] for p in pts for v in rx[p].get("dr", []) if v[2] not in ("", "None"))
print("Rx values:", sorted(vals.items(), key=lambda x: -float(x[0]))[:20])
print("DR structure types:", collections.Counter(v[0] for p in pts for v in rx[p].get("dr", [])))
print("DR ref types:", collections.Counter(v[1] for p in pts for v in rx[p].get("dr", [])))
print("RTSTRUCT PrescriptionDose populated:", sum(rx[p].get("rx_struct_0008_0056", "") not in ("", "None") for p in pts))
print("RTDOSE PrescriptionDose populated:", sum(rx[p].get("rx_dose_0008_0056", "") not in ("", "None") for p in pts))
print("sample:", json.dumps({k: str(v) for k, v in rx[pts[0]].items()})[:500])
json.dump({p: {k: str(v) for k, v in rx[p].items()} for p in pts},
          open("data/audit/prescription_probe.json", "w"), indent=1)
