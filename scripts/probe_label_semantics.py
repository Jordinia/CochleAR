"""Label-semantics probe: which patients rely on vol* ROIs as their only tumour
candidate, and exact cochlea-structure naming census. Read-only."""
import json
from collections import Counter

inv = json.load(open("data/audit/inventory.json"))
TUM = {"tv", "an", "tumour", "tvt1", "rt an"}

volonly = []
coch = Counter()
for p, r in inv.items():
    names = {x.strip().lower() for s in r["rtstruct"] for x in s["rois"]}
    if not (names & TUM) and any(n.startswith("vol") for n in names):
        volonly.append((p, sorted(n for n in names if n.startswith("vol"))))
    c = tuple(sorted(n for n in names if "cochle" in n or n == "modiolus"))
    if c:
        coch[c] += 1

print("patients whose ONLY tumour-ish ROI is a vol* variant:", volonly)
print("cochlea naming census:")
for k, v in coch.most_common():
    print("  ", k, v)
