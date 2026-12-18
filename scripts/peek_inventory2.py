import json, collections
inv = json.load(open("data/audit/inventory.json"))
p = inv["VS-SEG-001"]
print("patient keys:", list(p.keys()))
for k in p:
    if k in ("patient", "mr_series"): continue
    print("--", k, ":", json.dumps(p[k], indent=1)[:700])
labels = collections.Counter()
for pid, v in inv.items():
    for r in v.get("rtstruct", []): labels[r["label"]] += 1
    for key in ("rtdose", "rtplan"):
        for r in v.get(key, []): labels[f"{key}:{r.get('label') or r.get('desc') or r.get('series')[:0]}"] += 1
print("labels:", dict(labels))
