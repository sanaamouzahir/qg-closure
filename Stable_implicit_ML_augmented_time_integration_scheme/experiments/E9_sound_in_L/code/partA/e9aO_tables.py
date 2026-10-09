"""Scheme O vs the new scheme on the seeded plane waves: one table per n.  Pure python + numpy (no jax).
    python e9aO_tables.py [partA_entries_dir] [partA_O_entries_dir] [out.md]
Amplitude ratio a_{n+1}/a_n of the density Fourier mode of the wave; mean and range over steps >= 3; capped steps are
counted and marked, their ratios are still included.  Scalar rho(iy) (z_L = 0, z_N = iy) for the 16-cell wave:
new = e8_formulas.scalar_roots; O = e6b_cpu.rho(0, iy, pred='sbdf2', w4='const') (E6b scalar model of the earlier
scheme: exact-L SBDF2 predictor, slope and top rung at u^P, constant 7/1440).  Both imported read-only.
Slope = FD (c = 1e-7) in both schemes.
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
EXPS = os.path.dirname(E9)
sys.path.insert(0, HERE)
from e9a_gpu import NS, ytag  # noqa: E402
from e9aO_gpu import Y_O  # noqa: E402

ENT_A = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E9, "results", "partA", "entries")
ENT_O = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E9, "results", "partA_O", "entries")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(E9, "results", "partA_O", "tables_O.md")
PRED4 = {"O": (0.955, 0.918, 1.054, 1.47, 2.10), "new": (0.956, 0.914, 0.879, 0.847, 0.812)}


def ld(d, eid):
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def rho_funcs():
    try:
        sys.path.insert(0, os.path.join(EXPS, "E8_implicit_slope_first_march", "code"))
        import e8_formulas as FM
        sys.path.insert(1, os.path.join(EXPS, "E6b_stabilised_step", "code"))
        spec = importlib.util.spec_from_file_location("e6b_cpu_ro", os.path.join(EXPS, "E6b_stabilised_step", "code",
                                                                                   "e6b_cpu.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return (lambda y: float(max(abs(r) for r in FM.scalar_roots(0.0, 1j * y))),
                lambda y: float(m.rho(0.0, 1j * y, "sbdf2", "const")))
    except Exception as ex:
        print("rho unavailable: %s" % ex)
        return None, None


def stats(row):
    """(mean, min, max, n_used, capped steps, stalled steps, steps done, max inner, status) over steps >= 3."""
    if row is None:
        return None
    per = row.get("per_step")
    if per is None:
        return {"status": row.get("status")}
    use = [p for p in per if p["step"] >= 3 and p["amp_ratio"] is not None]
    ar = [p["amp_ratio"] for p in use]
    mi = [p["max_inner"] for p in per if p["max_inner"] is not None]
    mp = [p["min_p_over_p0"] for p in per if p.get("min_p_over_p0") is not None]
    return {"mean": sum(ar) / len(ar) if ar else None, "min": min(ar) if ar else None, "max": max(ar) if ar else None,
            "n": len(ar), "capped": sum(1 for p in per if p["capped"]),
            "capped_used": sum(1 for p in use if p["capped"]), "stalled": sum(1 for p in per if p.get("stalled")),
            "done": len(per), "max_inner": max(mi) if mi else None, "passes": [p["passes"] for p in per],
            "minp": (min(mp) - 1.0) if mp else None, "status": row.get("status")}


def fs(s):
    if s is None:
        return "missing"
    if "mean" not in s:
        return str(s.get("status"))
    if s["mean"] is None:
        return "no ratio (%d steps, %s)" % (s["done"], s["status"])
    mark = " **[%d capped]**" % s["capped_used"] if s["capped_used"] else ""
    return "%.4f [%.4f, %.4f]%s" % (s["mean"], s["min"], s["max"], mark)


rn, ro = rho_funcs()
L = ["# Scheme O vs the new scheme on the seeded plane waves (measured; slope = FD (c = 1e-7))", "",
     "Amplitude ratio a_{n+1}/a_n: mean over steps 3-20 [min, max]; [k capped] = k of those steps capped (ratio still "
     "included).  Wave: uniform gas at rest, kappa = 0, 64^3, amplitude 1e-4; y = M * y1 (Arnoldi).", ""]
for n in NS:
    L.append("## n = %d cells per wavelength\n" % n)
    hdr = ["y", "M", "acoustic CFL", "O: amplitude ratio", "new: amplitude ratio"]
    if n == 4:
        hdr += ["O predicted", "new predicted"]
    if n == 16:
        hdr += ["O scalar rho(iy)", "new scalar rho(iy)"]
    hdr += ["O: steps done / capped / stalled / max inner its", "new: steps done / capped / max inner its",
            "O: min p/p0 - 1", "new: min p/p0 - 1"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for i, y in enumerate(Y_O):
        o = ld(ENT_O, "O|n%d|y%s" % (n, ytag(y)))
        a = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        so, sa = stats(o), stats(a)
        ref = o if (o and "M" in o) else a
        cells = ["%g" % y, "%.3f" % ref["M"] if ref and "M" in ref else "-",
                 "%.3f" % ref["CFL_ac"] if ref and "CFL_ac" in ref else "-", fs(so), fs(sa)]
        if n == 4:
            cells += ["%.3f" % PRED4["O"][i], "%.3f" % PRED4["new"][i]]
        if n == 16:
            cells += ["%.4f" % ro(y) if ro else "-", "%.4f" % rn(y) if rn else "-"]

        def cnt(s, stalled):
            if not s or "done" not in s:
                return "-"
            return "%d / %d%s / %s" % (s["done"], s["capped"], (" / %d" % s["stalled"]) if stalled else "",
                                       s["max_inner"])
        cells += [cnt(so, True), cnt(sa, False),
                  "%.3e" % so["minp"] if so and so.get("minp") is not None else "-",
                  "%.3e" % sa["minp"] if sa and sa.get("minp") is not None else "-"]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    for y in Y_O:
        o = ld(ENT_O, "O|n%d|y%s" % (n, ytag(y)))
        if o and o.get("per_step"):
            L.append("- O, y = %g, per step (ratio / passes / inner its per pass / capped / stalled): %s" % (y, " ; ".join(
                "%s/%d/%s/%s/%s" % ("%.4f" % p["amp_ratio"] if p["amp_ratio"] is not None else "-", p["passes"],
                                    "-".join(str(x) for x in p["inner_its_per_pass"]), "C" if p["capped"] else "",
                                    "S" if p.get("stalled") else "") for p in o["per_step"])))
    L.append("")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT + ".tmp", "w", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
os.replace(OUT + ".tmp", OUT)
print("wrote %s" % OUT)
