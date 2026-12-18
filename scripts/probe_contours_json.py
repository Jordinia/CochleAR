import json, glob, os
f = 'data/supplementary/contours_json/contours/vs_gk_100_t1/contours.json'
d = json.load(open(f))
print(type(d).__name__, "len:", len(d))
c0 = d[0]
print("item keys:", list(c0.keys()))
for k in c0:
    if k != "controlPoints":
        print("  ", k, "=", str(c0[k])[:80])
cps = c0.get("controlPoints", [])
print("n points:", len(cps))
if cps:
    print("point keys:", list(cps[0].keys()))
    print("pt0:", {k: cps[0][k] for k in list(cps[0])[:5]})
for sp in ("t1", "t2"):
    p = f"data/supplementary/contours_json/contours/vs_gk_100_{sp}/contours.json"
    if os.path.exists(p):
        dd = json.load(open(p))
        print(sp, "names:", [x.get("name") for x in dd])
