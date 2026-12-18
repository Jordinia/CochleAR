import json
inv = json.load(open("data/audit/inventory.json"))
print(type(inv).__name__, "keys:", list(inv)[:3] if isinstance(inv, dict) else "list")
if isinstance(inv, dict):
    k = list(inv)[0]
    v = inv[k]
    print("sample pid:", k)
    print(json.dumps(v, indent=1)[:1200])
