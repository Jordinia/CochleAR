import json
old = set(json.load(open("data/audit/core_cohort.json")))
new = set(json.load(open("data/audit/core_cohort_v1.json")))
print("old", len(old), "new", len(new),
      "| in new only:", sorted(new - old), "| in old only:", sorted(old - new))
inv = json.load(open("data/audit/inventory.json"))
for p in sorted(new - old):
    r = inv[p]
    print(p, [s["rois"] for s in r["rtstruct"]])
# also list the 2 modiolus-only and VS-SEG-073 ROI sets for the ledger writeup
for p in ["VS-SEG-073", "VS-SEG-177", "VS-SEG-181"]:
    r = inv[p]
    print(p, [s["rois"] for s in r["rtstruct"]])
