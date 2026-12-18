import json
inv = json.load(open("data/audit/inventory.json"))

def norm(n): return n.strip().lower()
TUM = {"tv", "an", "tumour", "tvt1", "rt an"}

# 1. patient without tumor
for p, r in inv.items():
    names = {norm(x) for s in r["rtstruct"] for x in s["rois"]}
    if not (names & TUM) and not any(n.startswith("vol") for n in names):
        print("NO-TUMOR patient:", p, "rois:", sorted(names))

# 2. cochlea c/d patient, modiolus patients, brainstem patient
for p, r in inv.items():
    names = {norm(x) for s in r["rtstruct"] for x in s["rois"]}
    if names & {"cochlea_c", "cochlea_d"}: print("c/d cochlea:", p, sorted(names))
    if "modiolus" in names: print("modiolus:", p, sorted(names))
    if "brainstem" in names: print("brainstem:", p, sorted(names))

# 3. 3T patients (series named 3T)
for p, r in inv.items():
    for uid, s in r["mr_series"].items():
        if "3T" in str(s["desc"]): print("3T-ish:", p, s["desc"], "field:", s.get("manuf"))

# 4. frame-of-reference structure inside one patient
p = "VS-SEQ-001"
r = inv["VS-SEG-001"]
print("FOR check", [( "rs", s["frame_ref"][:20], s["label"]) for s in r["rtstruct"]],
      [( "dose", d["frame_ref"][:20], d["pos"] if hasattr(d,"pos") else d.get("pos")) for d in r["rtdose"]],
      [( "plan", pl["frame_ref"][:20]) for pl in r["rtplan"]])

# 5. do the two RTSTRUCTs of one patient have identical ROI name sets?
diff = 0
for p, r in inv.items():
    sets = [tuple(sorted(norm(x) for x in s["rois"])) for s in r["rtstruct"]]
    if len(set(sets)) > 1: diff += 1
print("patients where 2 RTSTRUCTs differ in ROI names:", diff)

# 6. cochlea present AND both MR series AND tumor = core cohort
core = [p for p, r in inv.items()
        if {norm(x) for s in r["rtstruct"] for x in s["rois"]} & TUM
        and {norm(x) for s in r["rtstruct"] for x in s["rois"]} & {"cochlea", "cochlea_c", "cochlea_d", "modiolus"}
        and len(r["mr_series"]) >= 2]
print("CORE cohort (tumor+cochlea+2MR):", len(core))
json.dump(core, open("data/audit/core_cohort.json", "w"), indent=1)
