"""E9 Part A tables from the recorded entries.  Pure python (no jax): safe anywhere.
    python e9a_tables.py [entries_dir] [out.md]
Defaults: ../../results/partA/entries -> ../../results/partA/tables.md.  Slope = FD (c = 1e-7) in every run.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from e9a_gpu import NS, Y_SPEC, Y_EXTRA, A2_M, A3_STATES, ytag  # noqa: E402  (pure python part of e9a_gpu)

ENT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E9, "results", "partA", "entries")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E9, "results", "partA", "tables.md")


def ld(eid):
    p = os.path.join(ENT, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def g(x, f="%.3g"):
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return f % x


def its_str(per):
    """Inner iterations per pass, compact: per step 'a/b/c'."""
    return " ; ".join("/".join(str(i) for i in p["inner_its_per_pass"]) or "-" for p in per)


L = []
w = L.append
w("# E9 Part A tables (measured; slope = FD (c = 1e-7), production scheme unchanged)\n")

# ------------------------------------------------------------------------------------------------ A1
w("## A1. Sound waves, uniform gas at rest, kappa = 0, 64^3, amplitude 1e-4\n")
w("| n (cells per wavelength) | wave mode kx | CFL_ac at h_RK3 | y1 Arnoldi | y1 linear formula | rel. diff | Arnoldi residual |")
w("|---|---|---|---|---|---|---|")
builds = {}
for n in NS:
    b = ld("A1|build|n%d" % n)
    builds[n] = b
    if not b or b.get("status") != "ok":
        w("| %d | build: %s | | | | | |" % (n, (b or {}).get("status", "missing")))
        continue
    w("| %d | %d | %.5f | %.5f | %.5f | %.2e | %.2e |" % (n, b["wave_kx"], b["CFL_ac_RK3"], b["y1_arnoldi"],
                                                     b["y1_lin"], b["y1_rel_diff"], b["arnoldi_residual"]))
    if n == 16 and b.get("e8_wave_comparison"):
        c = b["e8_wave_comparison"]
        w("\n(n = 16 against E8's wave state: identical u = %s; E8 y1 = %s.)\n" % (c.get("identical_u"),
                                                                               c.get("E8_wave_z1x")))
w("")
caps = {}
for n in NS:
    b = builds.get(n)
    w("### n = %d\n" % n)
    w("| y (Arnoldi y1) | y (linear y1) | M | acoustic CFL | steps done | passes per step | max inner its per pass "
      "| steps >50 its | capped steps | amp ratio per step: mean [min, max] | RK3 ref amp ratio mean | min p / p0 - 1 "
      "(min over steps) | status |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    first_fail, last_pass = None, None
    for y in sorted(Y_EXTRA + Y_SPEC):
        r = ld("A1|n%d|y%s" % (n, ytag(y)))
        if r is None:
            w("| %g | | | | missing | | | | | | | | |" % y)
            continue
        if "per_step" not in r:
            w("| %g | | | | | | | | | | | | %s |" % (y, r.get("status")))
            continue
        per = r["per_step"]
        ps = [p["passes"] for p in per]
        mi = [p["max_inner"] for p in per if p["max_inner"] is not None]
        ar = [p["amp_ratio"] for p in per if p["amp_ratio"] is not None]
        arr = [p["amp_ratio_ref"] for p in per if p["amp_ratio_ref"] is not None]
        mp = [p["min_p_over_p0"] for p in per if p["min_p_over_p0"] is not None]
        n50 = sum(1 for p in per if p["over50"])
        ncap = sum(1 for p in per if p["capped"])
        w("| %g | %.3f | %.3f | %.3f | %d/%d | %s | %s | %d | %d | %s [%s, %s] | %s | %s | %s |" % (
            y, r["y_lin"], r["M"], r["CFL_ac"], len(per), 20, "/".join(str(x) for x in ps), max(mi) if mi else "-",
            n50, ncap, g(sum(ar) / len(ar) if ar else None, "%.6f"), g(min(ar) if ar else None, "%.6f"),
            g(max(ar) if ar else None, "%.6f"), g(sum(arr) / len(arr) if arr else None, "%.6f"),
            g(min(mp) - 1.0 if mp else None, "%.3e"), r.get("status")))
        if r["fail_flag"]:
            first_fail = y if first_fail is None else first_fail
        elif first_fail is None:
            last_pass = y
    cfl = b["CFL_ac_RK3"] if b and b.get("status") == "ok" else None
    caps[n] = (last_pass, first_fail)
    if cfl:
        def tocfl(y):
            return None if y is None else y / b["y1_arnoldi"] * cfl
        w("\nCap (n = %d): last passing y = %s (acoustic CFL %s), first failing y = %s (acoustic CFL %s); "
          "fail = a step with > 50 inner iterations in a pass, a capped step, or a non-finite step.\n" % (
              n, g(last_pass), g(tocfl(last_pass)), g(first_fail), g(tocfl(first_fail))))
    w("Inner iterations per pass, every step (step ; step ; ...):\n")
    for y in sorted(Y_EXTRA + Y_SPEC):
        r = ld("A1|n%d|y%s" % (n, ytag(y)))
        if r and "per_step" in r:
            w("- y = %g: %s" % (y, its_str(r["per_step"])))
    w("")

# ------------------------------------------------------------------------------------------------ A2
w("## A2. Taylor-Green 64^3, present scheme, 10 steps\n")
w("| M | steps done | passes per step | max inner its per pass | capped steps | stop rule per step | status |")
w("|---|---|---|---|---|---|---|")
for M in A2_M:
    r = ld("A2|TGVr_64|M%d" % M)
    if r is None or "per_step" not in r:
        w("| %d | %s | | | | | |" % (M, "missing" if r is None else r.get("status")))
        continue
    per = r["per_step"]
    mi = [p["max_inner"] for p in per if p["max_inner"] is not None]
    w("| %d | %d/10 | %s | %s | %d | %s | %s |" % (M, len(per), "/".join(str(p["passes"]) for p in per),
                                                   max(mi) if mi else "-", sum(1 for p in per if p["capped"]),
                                                   ", ".join(str(p["stop"]) for p in per), r.get("status")))
w("")
for M in A2_M:
    r = ld("A2|TGVr_64|M%d" % M)
    if r and "per_step" in r:
        w("M = %d, inner its per pass: %s\n" % (M, its_str(r["per_step"])))
        w("M = %d, |G| history (|G_k|/|G_0| per pass, per step):\n" % M)
        for p in r["per_step"]:
            gn = p["G_norms"] or []
            g0 = gn[0] if gn else None
            w("- step %d: |G0| = %s; %s" % (p["step"], g(g0, "%.3e"), " ".join(
                g(x / g0, "%.2e") if (g0 and x is not None) else "-" for x in gn[1:])))
        w("")

# ------------------------------------------------------------------------------------------------ A3
w("## A3. Acoustic extremes: 40-vector Arnoldi on h_RK3 (J - L), stored states\n")
w("| state | route | steps | largest abs(lambda) (Re, Im) | rel. res. | largest abs(Re) (Re, Im) | rel. res. "
  "| largest abs(Im) (Re, Im) | rel. res. | E8 gate extreme (same seed) | diff |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for st, gr in A3_STATES:
    r = ld("A3|%s_%d" % (st, gr))
    if r is None or "routes" not in r:
        w("| %s_%d | | | %s | | | | | | | |" % (st, gr, "missing" if r is None else r.get("status")))
        continue
    for rt, d in r["routes"].items():
        cmp_ = (r.get("E8_gate_comparison") or {}).get(rt) or {}
        w("| %s_%d | %s | %d | (%.4g, %.4g) | %.2e | (%.4g, %.4g) | %.2e | (%.4g, %.4g) | %.2e | %s | %s |" % (
            st, gr, rt, d["steps"], d["max_abs"]["lambda"][0], d["max_abs"]["lambda"][1], d["max_abs"]["rel_residual"],
            d["max_re"]["lambda"][0], d["max_re"]["lambda"][1], d["max_re"]["rel_residual"],
            d["max_im"]["lambda"][0], d["max_im"]["lambda"][1], d["max_im"]["rel_residual"],
            ("(%.4g, %.4g)" % tuple(cmp_["E8_extreme"])) if cmp_ else "-", g(cmp_.get("abs_diff"), "%.1e")))
w("")
w("Region of each extreme mode (Ritz vector; fields scaled rho/max rho, m/(max rho max c), E/max E):\n")
w("| state | route | mode | abs Ritz residual | argmax cell | energy in 9^3 cube | frac cells for 50% | dominant field "
  "| dominant wavevector (cells/wavelength) | local T/median | local Mach | local c/max c | dist to hottest cell "
  "| dist to max grad p cell |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
FN = ["rho", "mx", "my", "mz", "E"]
for st, gr in A3_STATES:
    r = ld("A3|%s_%d" % (st, gr))
    if r is None or "routes" not in r:
        continue
    for rt, d in r["routes"].items():
        for nm in ("max_abs", "max_re", "max_im"):
            q = d[nm]
            rg = q.get("region") or {}
            if "argmax_cell" not in rg:
                w("| %s_%d | %s | %s | %.2e | region error | | | | | | | | | |" % (st, gr, rt, nm, q["residual"]))
                continue
            lc = rg["local"]
            w("| %s_%d | %s | %s | %.2e | %s | %.3f | %.2e | %s (%.2f) | %s (%s) | %.3g | %.3g | %.3g | %.1f | %.1f |" % (
                st, gr, rt, nm, q["residual"], rg["argmax_cell"], rg["energy_in_9cube"], rg["frac_cells_for_50pct"],
                FN[rg["dominant_field"]], rg["field_share"][rg["dominant_field"]], rg["dominant_wavevector"],
                g(rg["dominant_cells_per_wavelength"]), lc["T_over_median"], lc["mach"], lc["c_over_max_c"],
                rg["dist_to_hottest_cells"], rg["dist_to_max_gradp_cells"]))
w("")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
tmp = OUT + ".tmp"
with open(tmp, "w", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
os.replace(tmp, OUT)
print("wrote %s" % OUT)
