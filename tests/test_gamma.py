"""Synthetic gamma-index acceptance tests (P0-5, revision v3, 2026-12-01).

Validated findings encoded here (log: data/audit/gamma_tests.log):
  1. v1's T2/T3 thresholds were TEST-DESIGN errors, not metric bugs:
     a shift equal to the DTA tolerance has gamma = 1.0 analytically (always
     passes), and on smooth radial phantoms a 5 % global scaling is absorbed
     within a 2 mm radius at sigma <= ~20 mm — both at 4%/2 mm. Verified with
     brute-force min-gamma: our implementation and pymedphys both return
     PR = 1.0 for the scale case; both return ~0.53 for shift=4 mm > tolerance.
  2. Sensitive designs: shift 4 mm (> 2 mm DTA) on sigma = 6 mm phantom;
     scale x1.05 on a SHARP sigma = 2 mm phantom (peak error 0.65 Gy > 0.52 Gy
     tolerance and falloff escape over 2 mm ~ 0.04 Gy < tolerance).
  3. Systematic parity asymmetry, direction ours-stricter: pymedphys performs
     a CONTINUOUS 1D max-gradient scan (Low's algorithm, interp_fraction=10);
     we take the exact min over test GRID NEIGHBOURS (discrete gamma). The
     continuous scan can find gamma <= 1 between nodes. Gap is largest on
     coarse 1 mm cubes with large shifts (~3.5 pp on 24^3) and small on the
     protocol-like anisotropic grid (0.5/0.5/1.0 mm: <=1.2 pp). Declared
     convention: discrete-vs-interpolated parity tol 4 pp (24^3 worst case);
     1.5 pp on protocol-like anisotropic grids. Pass-rate DENOMINATORS
     (cutoff semantics) are asserted exact.
  4. pymedphys 0.41 global normalisation default = max(reference dose)
     (Options.global_dose_threshold, shell.py L230-237) — same convention as
     ours; explicit-normalisation case asserted on a sensitive pair (T6).
"""
import sys, os, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from gamma3d import gamma_3d, gamma_pass_rate
from pmp_bootstrap import get_gamma
pmp_gamma = get_gamma()  # pymedphys 0.41.0 gamma_shell (vendored wheel, see bootstrap)

spA = (0.5, 0.5, 1.0)   # protocol-like anisotropic (0.4-like in-plane, 1 mm slice)
sp1 = (1.0, 1.0, 1.0)
sp2 = (2.5, 2.5, 2.5)


def blob(shape, sp, peak=13.0, sigma=6.0):
    grids = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, sp)], indexing="ij")
    c = np.array([n * s / 2 for n, s in zip(shape, sp)])
    return peak * np.exp(-sum((g - ci) ** 2 for g, ci in zip(grids, c)) / (2 * sigma ** 2))


def pmp_run(ref, ref_sp, test, test_sp, dose_percent=4.0, distance_mm=2.0, cutoff=10.0, nrm=None):
    axr = tuple(np.arange(n) * s for n, s in zip(ref.shape, ref_sp))
    axt = tuple(np.arange(n) * s for n, s in zip(test.shape, test_sp))
    kw = dict(lower_percent_dose_cutoff=cutoff)
    if nrm is not None:
        kw["global_normalisation"] = nrm
    return pmp_gamma(axr, ref, axt, test, dose_percent, distance_mm, **kw)


def our(ref, ref_sp, test, test_sp, **kw):
    return gamma_3d(ref, ref_sp, tuple(0.0 for _ in ref.shape), test, test_sp,
                    tuple(0.0 for _ in test.shape), **kw)


def rate(g):
    return gamma_pass_rate(g)[0]


def nfin(g):
    return int(np.isfinite(g).sum())


results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)


t0 = time.time()
print(f"GAMMA_RUN {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())} pymedphys-parity-v3", flush=True)

shpA = (16, 32, 32)
refA = blob(shpA, spA)

# T1 identity -> 100 % both, exact (1 mm cube keeps pymedphys cheap)
shp1, ref1 = (24, 24, 24), blob((24, 24, 24), sp1)
g = our(ref1, sp1, ref1, sp1)
check("T1 identity ours PR=100%", abs(rate(g) - 1.0) < 1e-9, f"PR={rate(g):.4f}")
check("T1 identity pymedphys PR=100%", abs(rate(pmp_run(ref1, sp1, ref1, sp1)) - 1.0) < 1e-9)

# T2 SENSITIVE shift (4 mm > 2 mm DTA, sigma=6) on anisotropic protocol grid
t2 = np.roll(refA, 4, axis=2)
g2, p2 = our(refA, spA, t2, spA), pmp_run(refA, spA, t2, spA)
check("T2 shift-4mm sensitivity 0.05<PR<0.90", 0.05 < rate(g2) < 0.90, f"ours={rate(g2):.3f}")
check("T2 aniso parity <=1.5pp (discrete<=interp)", rate(g2) - rate(p2) <= 0.015, f"{rate(g2):.4f} vs {rate(p2):.4f}")
check("T2 analysed-count exact", nfin(g2) == nfin(p2), f"{nfin(g2)} vs {nfin(p2)}")

# T3 SENSITIVE peak-error case: hot tumour core (13 Gy, sigma=2) + colder
# shifted lobe (12 Gy) -> peak DD=0.65 Gy > 0.52 tolerance with no escape
# (neighbour falloff > 0.52). Scale-only perturbations are provably
# non-sensitive at 4%/2mm on smooth phantoms (finding #1 in docstring).
refS = blob(shpA, spA, sigma=2.0)
offS = np.roll(blob(shpA, spA, sigma=2.0) * (12.0 / 13.0), 2, axis=1)
g3, p3 = our(refS, spA, offS, spA), pmp_run(refS, spA, offS, spA)
check("T3 peak-error PR<0.998 (peak fails)", rate(g3) < 0.998, f"ours={rate(g3):.4f}")
check("T3 parity <=4pp", abs(rate(g3) - rate(p3)) <= 0.04, f"{rate(g3):.4f} vs {rate(p3):.4f}")

# T4 combined shift+scale, aniso grid
t4 = np.roll(refA * 1.05, 4, axis=2)
g4, p4 = our(refA, spA, t4, spA), pmp_run(refA, spA, t4, spA)
check("T4 combined aniso parity <=1.5pp", rate(g4) - rate(p4) <= 0.015, f"{rate(g4):.4f} vs {rate(p4):.4f}")

# T5 mixed resolution (1 mm ref vs 2.5 mm test), small grid
shp5 = (12, 16, 16)
ref5 = blob(shp5, sp1)
g5, p5 = our(ref5, sp1, blob(shp5, sp2), sp2), pmp_run(ref5, sp1, blob(shp5, sp2), sp2)
check("T5 mixed-grid parity <=3pp", abs(rate(g5) - rate(p5)) <= 0.03, f"{rate(g5):.4f} vs {rate(p5):.4f}")

# T6 explicit normalisation_dose=13 vs pymedphys global_normalisation=13,
# on the SENSITIVE T3 pair (a non-sensitive pair would pass at any norm).
g6 = our(refS, spA, offS, spA, normalisation_dose=13.0)
p6 = pmp_run(refS, spA, offS, spA, nrm=13.0)
check("T6 explicit-norm parity <=4pp", abs(rate(g6) - rate(p6)) <= 0.04, f"{rate(g6):.4f} vs {rate(p6):.4f}")
check("T6 analysed-count exact (10% cutoff semantics)", nfin(g6) == nfin(p6), f"{nfin(g6)} vs {nfin(p6)}")

# T7 worst-case declared parity bound: coarse 1 mm cube, shift 4 mm (24^3)
t7 = np.roll(ref1, 4, axis=2)
g7, p7 = our(ref1, sp1, t7, sp1), pmp_run(ref1, sp1, t7, sp1)
gap = rate(p7) - rate(g7)
check("T7 worst-case parity within declared 4pp, ours stricter", -0.002 <= gap <= 0.04,
      f"ours={rate(g7):.4f} pmp={rate(p7):.4f} gap={gap*100:.1f}pp")

bad = [r for r in results if not r[1]]
print(f"\n{len(results)-len(bad)}/{len(results)} passed in {time.time()-t0:.0f}s", flush=True)
sys.exit(1 if bad else 0)
