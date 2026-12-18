import json, csv, collections
inv = json.load(open("data/audit/inventory.json"))

def norm(s): return s.strip().lower()
TUM = {"tv", "an", "tumour", "tvt1", "rt an"}
COCH_FULL = {"cochlea", "cochlea_c", "cochlea_d"}
MODIOLUS = {"modiolus"}

rows = []
sets = {}
for p, r in inv.items():
    names = {norm(x) for s in r["rtstruct"] for x in s["rois"]}
    has_t = bool(names & TUM) or any(n.startswith("vol") for n in names)
    tum_variants = sorted(names & TUM)
    coch_full = sorted(names & COCH_FULL)
    mod_only = bool(names & MODIOLUS) and not (names & COCH_FULL)
    has_c = bool(coch_full) or mod_only
    n_mr = len(r["mr_series"])
    t1 = any("t1" in str(s["desc"]).lower() for s in r["mr_series"].values())
    t2 = any("t2" in str(s["desc"]).lower() for s in r["mr_series"].values())
    dose = len(r["rtdose"]) == 2 and len(r["rtplan"]) == 2
    in_cohort = has_t and has_c and n_mr >= 2 and t1 and t2 and dose
    reason = []
    if not has_t: reason.append("no_tumour_roi")
    if not has_c: reason.append("no_cochlea_annotation")
    if mod_only: reason.append("modiolus_only_proxy")
    if n_mr < 2 or not (t1 and t2): reason.append("mr_pair_incomplete")
    if not dose: reason.append("rt_pair_incomplete")
    rows.append({"patient": p, "tumour": has_t, "tumour_variants": ";".join(tum_variants),
                 "cochlea_full": ";".join(coch_full), "modiolus_only": mod_only,
                 "n_mr": n_mr, "rt_pair_ok": dose, "in_cohort_v1": in_cohort,
                 "exclusion_reasons": ";".join(reason)})
    sets[p] = dict(t=has_t, c=has_c, m=(n_mr >= 2 and t1 and t2), d=dose)

with open("data/audit/exclusion_ledger.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

n = len(rows)
t = sum(r["tumour"] for r in rows)
c = sum(1 for r in rows if r["cochlea_full"] or r["modiolus_only"])
c_full = sum(1 for r in rows if r["cochlea_full"])
c_mod = sum(1 for r in rows if r["modiolus_only"])
cohort = [r for r in rows if r["in_cohort_v1"]]
strict = [r for r in cohort if not r["modiolus_only"]]
print(f"total {n} | tumour {t} | cochlea-any {c} (full {c_full}, modiolus-only {c_mod}) | cohort_v1 {len(cohort)} | cohort_v1.1_strict_full_cochlea {len(strict)}")
json.dump([r["patient"] for r in strict], open("data/audit/core_cohort_v1_1_strict.json", "w"), indent=1)
json.dump([r["patient"] for r in cohort if r["modiolus_only"]], open("data/audit/modiolus_proxy_patients.json", "w"), indent=1)
# intersection walk
import itertools
def cnt(**kw):
    out = 0
    for p, s in sets.items():
        if all(cond(s) for cond in kw.values()): out += 1
    return out
print("t only:", sum(1 for s in sets.values() if s["t"] and not s["c"]))
print("c only:", [p for p, s in sets.items() if s["c"] and not s["t"]])
print("t&c but fail mr/dose:", [p for p, s in sets.items() if s["t"] and s["c"] and not (s["m"] and s["d"])])
print("modiolus patients cohort?", [r["patient"] for r in cohort if r["modiolus_only"]])
json.dump([r["patient"] for r in cohort], open("data/audit/core_cohort_v1.json", "w"), indent=1)
