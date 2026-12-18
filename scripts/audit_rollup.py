import json, collections
inv = json.load(open("data/audit/inventory.json"))

def norm(n): return n.strip().lower()

pat_tumor = pat_coch = pat_bs = 0
mr2 = dose_pat = plan_pat = 0
nrt = collections.Counter()
dose_scaling = collections.Counter(); units = collections.Counter(); sumtype = collections.Counter()
mr_desc = collections.Counter(); thick = collections.Counter(); grid_ex = []
no_coch = []; tumor_names_seen = collections.Counter()
TUM = {"tv", "an", "tumour", "tvt1", "rt an"}
for p, r in inv.items():
    names = {norm(x) for s in r["rtstruct"] for x in s["rois"]}
    has_t = bool(names & TUM) or any(n.startswith("vol") for n in names)
    has_c = bool(names & {"cochlea", "cochlea_c", "cochlea_d", "modiolus"})
    has_b = bool(names & {"brainstem"})
    pat_tumor += has_t; pat_coch += has_c; pat_bs += has_b
    tumor_names_seen.update(n for n in names if n in TUM)
    if not has_c: no_coch.append(p)
    if len(r["mr_series"]) >= 2: mr2 += 1
    nrt[(len(r["rtstruct"]), len(r["rtdose"]), len(r["rtplan"]))] += 1
    dose_pat += bool(r["rtdose"]); plan_pat += bool(r["rtplan"])
    for d in r["rtdose"]:
        dose_scaling[d["scaling"]] += 1; units[d["units"]] += 1; sumtype[d["sumtype"]] += 1
    if len(grid_ex) < 3 and r["rtdose"]: grid_ex.append((p, r["rtdose"][0]))
    for s in r["mr_series"].values():
        mr_desc[(s["desc"], str(s["seq"]))] += 1
        thick[str(s["slice thick"])] += 1

print("patients:", len(inv), "| tumor:", pat_tumor, "| cochlea(any):", pat_coch, "| brainstem:", pat_bs)
print("tumor name variants seen:", dict(tumor_names_seen))
print("missing cochlea:", len(no_coch), no_coch[:12])
print("patients with >=2 MR series:", mr2)
print("(RTSTRUCT,RTDOSE,RTPLAN) histogram:", dict(nrt))
print("dose scalings:", dict(list(dose_scaling.items())[:8]))
print("units:", dict(units), "summation:", dict(sumtype))
print("MR desc:", dict(mr_desc))
print("slice thick:", dict(thick))
print("grid example:", json.dumps(grid_ex[0], default=str)[:400])
