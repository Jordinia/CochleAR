import json
inv=json.load(open("data/audit/inventory.json"))
r=inv["VS-SEG-063"]
print({k:(len(v) if hasattr(v,"__len__") else v) for k,v in r.items()})
print([ (s.get("series"), s.get("rois")) for s in r["rtstruct"] ]) | None
