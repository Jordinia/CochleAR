import json, glob, pydicom as dicom, collections

# Strict re-parse: RTPLAN DoseReferenceSequence vs FractionGroupSequence agreement, per patient.
# Also record DoseReferenceDescription + referenced ROI names to understand multi-target plans.
files = [f for f in sorted(glob.glob("data/idc/vestibular_schwannoma_seg/*/*/*/*"))
         if f.rsplit("/", 2)[-2].startswith("RTPLAN")]
out = {}
for f in files:
    pid = next(p for p in f.split("/") if p.startswith("VS-SEG"))
    d = dicom.dcmread(f, stop_before_pixels=True)
    drs = []
    for dr in getattr(d, "DoseReferenceSequence", []):
        drs.append({"desc": str(getattr(dr, "DoseReferenceDescription", "")),
                    "type": str(getattr(dr, "DoseReferenceType", "")),
                    "struct": str(getattr(dr, "DoseReferenceStructureType", "")),
                    "rx": str(getattr(dr, "TargetPrescriptionDose", ""))})
    fgs = []
    for g in getattr(d, "FractionGroupSequence", []):
        for rd in getattr(g, "ReferencedDoseReferenceSequence", []):
            fgs.append({"num": str(getattr(rd, "ReferencedDoseNumber", "")),
                        "rx": str(getattr(rd, "TargetPrescriptionDose", ""))})
    frac = [str(getattr(g, "NumberOfFractions", "")) for g in getattr(d, "FractionGroupSequence", [])]
    out[pid] = {"drs": drs, "fgs": fgs, "nfrac": frac}

agree, mismatch = 0, []
for p, e in out.items():
    dr_rx = sorted(x["rx"] for x in e["drs"] if x["rx"] not in ("", "None"))
    fg_rx = sorted(x["rx"] for x in e["fgs"] if x["rx"] not in ("", "None"))
    if dr_rx == fg_rx: agree += 1
    else: mismatch.append((p, dr_rx, fg_rx))
print("patients:", len(out), "| DR/FG Rx agree:", agree, "| mismatch:", len(mismatch), mismatch[:5])
print("fraction counts:", collections.Counter(tuple(e["nfrac"]) for e in out.values()))
multi = {p: e["drs"] for p, e in out.items() if len(e["drs"]) > 1}
print("multi-dose-reference patients:", json.dumps(multi, indent=1))
odd = {p: e["drs"] for p, e in out.items() if any(x["rx"] not in ("12", "13", "14") for x in e["drs"])}
print("non-12/13 Rx patients:", json.dumps(odd, indent=1))
json.dump(out, open("data/audit/rtplan_dosereferences.json", "w"), indent=1)
