"""summarize dose_offset_probe.jsonl -> offset stats + table for audit note."""
import json, sys
import numpy as np

rows = [json.loads(l) for l in open("data/audit/dose_offset_probe.jsonl")]
ok = [r for r in rows if r.get("offset_mm")]
err = [r for r in rows if "error" in r]
notv = [r for r in rows if "error" not in r and not r.get("offset_mm")]
print(f"rows={len(rows)} with_offset={len(ok)} no_tv_or_iso={len(notv)} errors={len(err)}")
if ok:
    offs = np.array([r["offset_mm"] for r in ok])
    norms = np.array([r["offset_norm_mm"] for r in ok])
    print("offset_mm mean:", np.round(offs.mean(0), 1),
          "std:", np.round(offs.std(0), 1))
    print("offset_norm mm: min", norms.min(), "median", np.median(norms),
          "max", norms.max())
    d0 = np.array([r["dice_zero_shift"] for r in ok])
    print("Dice@zero-shift: max", d0.max(), "median", float(np.median(d0)),
          "n>0.2:", int((d0 > 0.2).sum()))
    print("\nworst 5 offsets:")
    for r in sorted(ok, key=lambda r: -r["offset_norm_mm"])[:5]:
        print(" ", r["patient"], r["offset_mm"], r["offset_norm_mm"], "mm",
              "dice", r["dice_zero_shift"])
    print("best 5 (lowest norm):")
    for r in sorted(ok, key=lambda r: r["offset_norm_mm"])[:5]:
        print(" ", r["patient"], r["offset_mm"], r["offset_norm_mm"], "mm",
              "dice", r["dice_zero_shift"])
if err:
    print("\nerrors:")
    for r in err[:15]:
        print(" ", r["patient"], r["error"][:90])
