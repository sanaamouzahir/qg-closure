"""E31 DXA grid-check verdict tables (read-only, local, pure numpy/json, float64).  Opus judge 2026-10-16.

Reads (never writes) the landed files:
  results/R/dxa/dx_diff_<case>.json          d = R(u_fine) - u_coarse, scheme norm, per time (ORCD job 25946272 / 25946271)
  results/DH/entries/REFCHK*__<case>.json    reference temporal bars (DH lane; HOT_128 h/8 from job 25953686)
  results/R/rescore/OURS__<case>__x<M>__<mode>.json + entries/   our scheme's time error vs the SAME-grid reference
Writes results/R/dxa/gridcheck_verdict_20261016.json and prints the per-cell tables (never pooled).

Per case and per time point, three ratios:
  R_ref = d / (largest reference bar involved)   >> 1  => d is a real grid difference, not reference time error
  R_t   = e_time / (bar of the reference e_time is scored against)   >= 10 => time error not reference-limited
  R_dt  = d / e_time                             > 1  => grid difference exceeds the time error at that rung:
          the number is time-integration error vs the same-grid reference, not PDE error.
    python dxa_gridcheck_verdict.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
DXA = os.path.join(E31, "results", "R", "dxa")
DH = os.path.join(E31, "results", "DH", "entries")
RS = os.path.join(E31, "results", "R", "rescore")
EN = os.path.join(E31, "results", "R", "entries")
OUT = os.path.join(DXA, "gridcheck_verdict_20261016.json")

# E31-grid cells (base/ext + e36, linear upwind-5) whose time errors the grid check must not contaminate.
# grid = "coarse" (E31 case is the 64^3 member of the pair) or "fine" (E31 case is the 128^3 member).
CELLS = {
    "KHr": ("coarse", "KHr_64", ["x1__base+e36", "x2__base+e36", "x5__base+e36", "x10__base+e36", "x20__base+e36",
                                  "x50__base+e36", "x61__base+e36", "x75__base+e36", "x100__base+e36"]),
    "B2": ("coarse", "B2_64", ["x1__base+e36+lin", "x2__base+e36+lin", "x5__base+e36+lin", "x10__base+e36+lin"]),
    "TGVL": ("coarse", "TGVL_64", ["x2__base+e36", "x5__base+e36", "x10__ext+e36", "x20__ext+e36", "x40__ext+e36",
                                    "x80__ext+e36", "x98__ext+e36", "x120__ext+e36"]),
    "H1": ("fine", "H1_128", ["x10__base+e36", "x20__base+e36", "x50__base+e36", "x90__base+e36", "x450__base+e36",
                               "x1000__ext+e36", "x1500__ext+e36", "x2250__ext+e36", "x2600__ext+e36",
                               "x3000__ext+e36"]),
    "Q1a": ("fine", "Q1a_128", ["x10__base+e36+lin", "x20__base+e36+lin", "x50__base+e36+lin", "x90__base+e36+lin",
                                 "x300__base+e36+lin", "x400__ext+e36+lin", "x540__ext+e36+lin"]),
    "HOT": ("coarse", "HOT_64", ["x50__base+e36", "x100__base+e36", "x200__base+e36", "x500__base+e36",
                                  "x1000__base+e36", "x2000__base+e36", "x2450__base+e36", "x3000__base+e36"]),
}
FINE_BAR_STAGE0 = {"TGVL": (6.52e-14, "stage-0 Table B TGVL_128 e_ref at T")}   # KHr_128 / B2_128: not fetched


def jl(p):
    with open(p) as fh:
        return json.load(fh)


def hot_fine_bar():
    """HOT_128 temporal bar per fine c: e(h/4 vs h/8) measured directly (REFCHK8, job 25953686) + coherence."""
    rows = jl(os.path.join(DH, "REFCHK8__HOT_128.json"))["row"]["rows"]
    out = {}
    for r in rows:
        out[int(r["c"])] = dict(e_h4_vs8=float(r["e_h4_vs8"]), e_ref_rich=r.get("e_ref"), p=r.get("p"),
                                coh=(r.get("consistency") or {}).get("e_h4_vs8_over_eref_h4"))
    return out


def cell_errors(case_e31, cid):
    e = jl(os.path.join(RS, "OURS__%s__%s.json" % (case_e31, cid)))["errs"]
    row = jl(os.path.join(EN, "OURS__%s__%s.json" % (case_e31, cid)))["row"]
    errs = {}
    for k, v in e.items():
        tag, u = k.split("@")
        errs[(tag, float(u))] = float(v)
    return row["status"], row.get("failed_at_step"), row.get("fail_clause"), errs


def nearest(rows, key, x):
    return min(rows, key=lambda r: abs(r[key] - x))


def main():
    hot8 = hot_fine_bar()
    res = {}
    for case, (side, ce, cids) in CELLS.items():
        dx = jl(os.path.join(DXA, "dx_diff_%s.json" % case))
        arm = dx["arms"]["linear upwind-5"]
        pts = []
        for r in arm["rows"]:
            assert r["status"] == "ok", (case, r["c_fine"])
            used = r.get("interp") or r["nearest"]
            d = float(used["scheme_norm"])
            fb, fsrc = None, "not local"
            if case in ("H1", "Q1a"):
                fb, fsrc = float(dx["e_ref_fine_T"]), "fine h/8 bar at T (stage-0 Table B)"
            elif case == "HOT":
                c = r["c_fine"]
                if c in hot8:
                    fb, fsrc = hot8[c]["e_h4_vs8"], "REFCHK8 HOT_128 c=%d e(h/4 vs h/8)" % c
                elif c == 0:
                    fb, fsrc = 0.0, "t=0 (initial state, no stepping)"
                else:
                    k = min(hot8, key=lambda q: abs(q - c))
                    fb, fsrc = hot8[k]["e_h4_vs8"], "REFCHK8 HOT_128 nearest c=%d" % k
            elif case in FINE_BAR_STAGE0:
                fb, fsrc = FINE_BAR_STAGE0[case]
            cb = r.get("e_ref_coarse")
            bars = [b for b in (cb, fb) if isinstance(b, float) and b > 0]
            pts.append(dict(c_fine=r["c_fine"], x_coarse=float(r["x_coarse"]), t=r["t"], d=d,
                            coarse_bar=cb, coarse_bar_src=r.get("e_ref_src"), fine_bar=fb, fine_bar_src=fsrc,
                            R_ref=(d / max(bars)) if bars else None,
                            identity=r["identity_restriction_totals_rel"]))
        cells = []
        for cid in cids:
            st, fstep, fcl, errs = cell_errors(ce, cid)
            for (tag, u), e in sorted(errs.items(), key=lambda kv: kv[0][1]):
                key = "x_coarse" if side == "coarse" else "c_fine"
                p = nearest(pts, key, u)
                off = abs(p[key] - u)
                span = max(q[key] for q in pts) - min(q[key] for q in pts)
                inside = min(q[key] for q in pts) - 1e-9 <= u <= max(q[key] for q in pts) + 1e-9
                bar = p["coarse_bar"] if side == "coarse" else p["fine_bar"]
                cells.append(dict(cell=cid, status=st, failed_at_step=fstep, fail_clause=fcl, tag=tag, unit=u,
                                  e_time=e, d_at=p["d"], d_point=p[key], d_offset=off, inside_dx_window=inside,
                                  dx_window_span=span, bar=bar,
                                  R_t=(e / bar) if isinstance(bar, float) and bar > 0 else None,
                                  R_dt=p["d"] / e))
        res[case] = dict(e31_grid=ce, side=side, points=pts, cells=cells,
                         d_min=min(p["d"] for p in pts), d_max=max(p["d"] for p in pts),
                         identity_max=max(p["identity"] for p in pts))
    # HOT reference coherence (L003): e(h/4 vs h/8) ~ (1 - 2^-p) e_ref(h/4) where p ~ 3
    res["HOT_ref_coherence"] = {str(c): v for c, v in sorted(hot8.items())}
    with open(OUT + ".tmp", "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    os.replace(OUT + ".tmp", OUT)
    g = lambda z: ("%.3g" % z) if isinstance(z, (int, float)) and z is not None and math.isfinite(z) else "-"
    for case in CELLS:
        o = res[case]
        print("\n## %s (E31 grid %s; d %s..%s; identity %s)" % (case, o["e31_grid"], g(o["d_min"]), g(o["d_max"]),
                                                                g(o["identity_max"])))
        print("| c_fine | x_coarse | d | coarse bar (src) | fine bar (src) | R_ref |")
        for p in o["points"]:
            print("| %d | %.1f | %s | %s (%s) | %s (%s) | %s |" % (p["c_fine"], p["x_coarse"], g(p["d"]),
                  g(p["coarse_bar"]), p["coarse_bar_src"], g(p["fine_bar"]), p["fine_bar_src"], g(p["R_ref"])))
        print("| cell | status | err@unit | e_time | d (at point, offset) | in window | bar | R_t | R_dt |")
        for c in o["cells"]:
            print("| %s | %s%s | %s@%g | %s | %s (%g, %g) | %s | %s | %s | %s |" % (
                c["cell"], c["status"], ("@%s %s" % (c["failed_at_step"], c["fail_clause"])) if c["failed_at_step"]
                else "", c["tag"], c["unit"], g(c["e_time"]), g(c["d_at"]), c["d_point"], c["d_offset"],
                c["inside_dx_window"], g(c["bar"]), g(c["R_t"]), g(c["R_dt"])))
    print("\n## HOT_128 reference coherence")
    for c, v in sorted(hot8.items()):
        print("c=%d e(h/4 vs h/8)=%s e_ref(Richardson)=%s p=%s ratio=%s (expect 0.875 at p=3)" % (
            c, g(v["e_h4_vs8"]), g(v["e_ref_rich"]), g(v["p"]), g(v["coh"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
