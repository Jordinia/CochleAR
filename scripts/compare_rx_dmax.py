import json, numpy as np
rxp = json.load(open("data/audit/rtplan_rx_private_full.json"))
rx = {r["pid"]: r for r in rxp}  # dedupe already done upstream (243 items; VS-SEG-174 has 2 -> keep max rx item)
best = {}
for r in rxp:
    p = r["pid"]
    if p not in best or (r["rx"] or 0) > (best[p]["rx"] or 0): best[p] = r
d = json.load(open("data/audit/dose_range.json"))
by = {}
for r in d: by.setdefault(r["pid"], []).append(r)
rows = []
for p, r in best.items():
    if p not in by or not r["rx"] or not r["iso_pct"]: continue
    t1 = [x for x in by[p] if x["space"] == "t1"] or by[p]
    t2 = [x for x in by[p] if x["space"] == "t2"] or []
    d1, d2 = t1[0]["dmax"], (t2[0]["dmax"] if t2 else None)
    rows.append(dict(pid=p, rx=r["rx"], iso=r["iso_pct"], dmax_t1=d1, dmax_t2=d2,
                     implied=r["rx"]/(r["iso_pct"]/100)))
import statistics
r1 = np.array([x["dmax_t1"]/x["implied"] for x in rows if x["implied"]])
print("n compared:", len(rows))
print("actual_dmax / implied_dmax(Rx/iso%): min %.3f p10 %.3f med %.3f p90 %.3f max %.3f" % (
    r1.min(), np.percentile(r1, 10), np.median(r1), np.percentile(r1, 90), r1.max()))
worst = sorted(rows, key=lambda x: abs(x["dmax_t1"]/x["implied"]-1), reverse=True)[:6]
for w in worst: print("  worst:", {k: (round(v,3) if isinstance(v,float) else v) for k,v in w.items()})
dd = np.array([abs(x["dmax_t1"]-x["dmax_t2"]) for x in rows if x["dmax_t2"] is not None])
if len(dd): print("t1-space vs t2-space RTDOSE dmax abs diff: max %.3f Gy (n=%d)" % (dd.max(), len(dd)))
json.dump(rows, open("data/audit/rx_vs_dmax.json","w"), indent=1)
