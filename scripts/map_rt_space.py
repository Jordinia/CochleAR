import glob, json, collections, pydicom as dicom

inv = json.load(open("data/audit/inventory.json"))
series_space = {}
for pid, v in inv.items():
    for uid, s in v["mr_series"].items():
        d = s["desc"].lower()
        if "t1" in d: series_space[(pid, uid)] = "t1"
        elif "t2" in d or "ciss" in d: series_space[(pid, uid)] = "t2"

# pass 1: RTSTRUCT -> space via referenced MR series + its own label
rtstruct_space = {}     # (pid, rtstruct_series_uid) -> space
rtstruct_by_sop = {}    # (pid, RTSTRUCT SOPInstanceUID) -> space
files = sorted(glob.glob("data/idc/vestibular_schwannoma_seg/*/*/*/*"))
for f in files:
    if not f.rsplit("/", 2)[-2].startswith("RTSTRUCT"): continue
    pid = next(p for p in f.split("/") if p.startswith("VS-SEG"))
    d = dicom.dcmread(f, stop_before_pixels=True)
    spaces = set()
    for fr in getattr(d, "ReferencedFrameOfReferenceSequence", []):
        for st in getattr(fr, "RTReferencedStudySequence", []):
            for se in getattr(st, "RTReferencedSeriesSequence", []):
                sp = series_space.get((pid, se.SeriesInstanceUID))
                if sp: spaces.add(sp)
    sp = spaces.pop() if len(spaces) == 1 else "?"
    ser = f.split("/")[-2]
    rtstruct_space[(pid, ser)] = sp
    for fr in getattr(d, "ReferencedFrameOfReferenceSequence", []):
        pass
    rtstruct_by_sop[(pid, str(d.SOPInstanceUID))] = sp
print("rtstruct spaces:", collections.Counter(rtstruct_space.values()))

# pass 2: RTDOSE/RTPLAN -> RTSTRUCT SOP references -> space
out = dict(rtstruct_space and {(p, f"rtstruct:{s}"): sp for (p, s), sp in rtstruct_space.items()})
unres = collections.Counter()
for f in files:
    obj = f.rsplit("/", 2)[-2].split("_")[0]
    if obj not in ("RTPLAN", "RTDOSE"): continue
    pid = next(p for p in f.split("/") if p.startswith("VS-SEG"))
    ser = f.split("/")[-2]
    d = dicom.dcmread(f, stop_before_pixels=True)
    sops = set()
    for dg in getattr(d, "DoseGridStructureSetSequence", []):
        sops.add(str(dg.ReferencedSOPInstanceUID))
    for fr in getattr(d, "ReferencedFrameOfReferenceSequence", []):
        for st in getattr(fr, "RTReferencedStudySequence", []):
            for se in getattr(st, "RTReferencedSeriesSequence", []):
                sp = series_space.get((pid, se.SeriesInstanceUID))
                if sp: spaces.add(sp)
                for ss in getattr(se, "RTReferencedStructureSetSequence", []):
                    sops.add(str(ss.ReferencedSOPInstanceUID))
                for cs in getattr(se, "ContourSequence", []):
                    for ci in getattr(cs, "ContourImageSequence", []):
                        sops.add(str(ci.ReferencedSOPInstanceUID))
    spaces = {rtstruct_by_sop.get((pid, s)) for s in sops} - {None}
    sp = spaces.pop() if len(spaces) == 1 else ("?" if not spaces else "multi")
    out[(pid, f"{obj.lower()}:{ser}")] = sp
    if sp in ("?", "multi"): unres[(obj, sp)] += 1
print("dose/plan spaces:", collections.Counter(v for k, v in out.items() if k[1].startswith(("rtdose", "rtplan"))))
print("unresolved:", dict(unres))
json.dump({p: {k[1]: v for k, v in out.items() if k[0] == p} for p in {k[0] for k in out}},
          open("data/audit/rt_space_map.json", "w"), indent=1)
