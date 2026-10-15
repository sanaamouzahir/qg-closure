"""E31 DXA dx-difference diagnostic (pure numpy, CPU job; no jax).  Generalisation of code/CDX/cdx_dx_diff.py (the same
rule; restrict2 / totals / rel_l2_per_var / norm_err reused) to every DXA pair (code/DXA/dxa_state.py PAIRS):
    d = R(u_fine(t)) - u_coarse(t),   R = conservative 2x2x2 average
  u_fine   = the fine grid's RK3 h/4 reference state at fine index c (t = t0_f + c h_f), saved by its lane driver;
  u_coarse = the coarse grid's RK3 h/4 reference at the SAME physical time: linear interpolation in time between the
             two saved coarse states bracketing it (the nearest saved state and its time offset are reported beside
             it: a check that the interpolation does not decide the number); hot bump: exact (c_f = 4 c_c, no
             interpolation).  A time before the coarse t0 or after its last state: nearest only.
Reported per time: relative L2 per conserved variable |d_i| / |u_coarse,i|, the scheme norm (e8_scheme.Norm with the
coarse state's scales = e31_rescore.norm_err, the norm of every E31 error), the coarse grid's temporal error bar e_ref
(stage-0 value at T, or the coarse REFCHK row nearest in time for the DXA heaters / hot bump) and the ratio
dx-difference / e_ref; plus the identity sum R(u) (2dx)^3 = sum u dx^3.
Pair-specific: H1 / Q1a are the 64^3 -> 128^3 pair (no 256^3 run exists): the difference is mostly the 64^3 grid's
error; the 128^3 temporal bar is listed too.  TGVL is a restriction diff only (existing references).
    python dxa_dx_diff.py [--cases KHr,B2,TGVL,H1,Q1a,HOT]
      -> results/R/dxa/dx_diff_<case>.json per case; report/dxa_dx_diff.md rebuilt from every per-case json present
Exit 0 when every requested (required) arm is complete; 3 when a reference file is missing (rerun after the refs).
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
import dxa_state as DXA  # noqa: E402
from e31_rescore import norm_err  # noqa: E402

OUTD = os.path.join(E31, "results", "R", "dxa")
REP = os.path.join(E31, "report", "dxa_dx_diff.md")
DH_ENT = os.path.join(E31, "results", "DH", "entries")
TITLE = {"KHr": "Kelvin-Helmholtz (lowest stiffness), 128^3 restricted to 64^3",
         "B2": "blast, 128^3 restricted to 64^3",
         "TGVL": "Taylor-Green, 128^3 restricted to 64^3 (existing references)",
         "H1": "strong heater, 128^3 restricted to 64^3 (coarser pair: no 256^3 run)",
         "Q1a": "weak heater, 128^3 restricted to 64^3 (coarser pair: no 256^3 run)",
         "HOT": "hot conduction bump, 128^3 restricted to 64^3 (exact times, c_128 = 4 c_64)"}


def load(d, c, tag="h4"):
    p = os.path.join(d, "%s_%06d.npy" % (tag, c))
    if not os.path.exists(p):
        return None, p
    a = np.load(p)
    assert a.dtype == np.float64 and a.ndim == 4 and a.shape[0] == 5, (p, a.dtype, a.shape)
    return a, p


def compare(ur, uc):
    return {"rel_l2_per_var": DXA.rel_l2_per_var(ur, uc), "scheme_norm": norm_err(ur, uc)}


def refchk_rows(case):
    """(c, e_ref) rows of the coarse case's DH reference check (REFCHK8 preferred: the h/8 bar where present)."""
    out = {}
    for kind in ("REFCHK", "REFCHK8"):
        p = os.path.join(DH_ENT, "%s__%s.json" % (kind, case))
        if not os.path.exists(p):
            continue
        for r in json.load(open(p))["row"].get("rows") or []:
            e = r.get("e_ref_h4_from_h8") if kind == "REFCHK8" else r.get("e_ref")
            if e is None and kind == "REFCHK8":
                e = r.get("e_h4_vs8")
            if e is not None:
                out[int(r["c"])] = (float(e), kind)
    return out


def eref_at(P, x, rows):
    if not P.get("refchk_coarse"):
        return None, "stage-0 at T"
    if not rows:
        return None, "no REFCHK rows"
    c = min(rows, key=lambda k: abs(k - x))
    return rows[c][0], "%s c=%d" % (rows[c][1], c)


def one_point(P, d_f, d_c, cf, rows, eref_const):
    fine, coarse = P["fine"], P["coarse"]
    t0f, hf = DXA.ST_[fine]
    t = t0f + cf * hf
    uf, pf = load(d_f, cf)
    if uf is None:
        return {"c_fine": cf, "t": t, "status": "missing_fine_ref", "file": pf}
    n = uf.shape[1]
    ur = DXA.restrict2(uf)
    tr, tu = DXA.totals(ur, 2.0 / n), DXA.totals(uf, 1.0 / n)
    rec = {"c_fine": cf, "t": t, "file_fine": pf,
           "identity_restriction_totals_rel": max(abs(tr[k] - tu[k]) / abs(tu[k]) for k in ("mass", "E_total"))}
    if P["exact"]:
        assert cf % P["ratio"] == 0, cf
        x = cf // P["ratio"]
    else:
        x = DXA.map_time(fine, coarse, cf)
    rec["x_coarse"] = x
    cn = int(min(max(round(x), 0), P["Kc"]))
    un, pn = load(d_c, cn)
    if un is None:
        rec.update(status="missing_coarse_ref", file_coarse=pn)
        return rec
    t0c, hc = DXA.ST_[coarse]
    rec["nearest"] = dict(compare(ur, un), c_coarse=cn, t_offset=t - (t0c + cn * hc))
    if P["exact"]:
        rec["interp"] = None
        rec["exact_time"] = True
    elif 0.0 <= x <= P["Kc"]:
        a = int(math.floor(x + 1e-12))
        b = min(a + 1, P["Kc"])
        w = x - a
        ua, pa = load(d_c, a)
        ub, pb = load(d_c, b) if b != a else (ua, pa)
        if ua is None or ub is None:
            rec.update(status="missing_coarse_ref", file_coarse=pa if ua is None else pb)
            return rec
        rec["interp"] = dict(compare(ur, (1.0 - w) * ua + w * ub), c_coarse=[a, b], w=w)
        rec["coarse_one_unit_change_scheme"] = norm_err(ub, ua) if b != a else None
    else:
        rec["interp"] = None
        rec["interp_note"] = "t outside the coarse reference window: nearest only"
    e, src = eref_at(P, x, rows)
    rec["e_ref_coarse"] = e if e is not None else eref_const
    rec["e_ref_src"] = src
    use = rec.get("interp") or rec["nearest"]
    rec["used"] = "interp" if rec.get("interp") else ("exact" if P["exact"] else "nearest")
    rec["ratio_to_e_ref"] = (use["scheme_norm"] / rec["e_ref_coarse"]) if rec["e_ref_coarse"] else None
    rec["status"] = "ok"
    return rec


def run_case(case):
    P = DXA.PAIRS[case]
    rows = refchk_rows(P["refchk_coarse"]) if P.get("refchk_coarse") else {}
    out = {"case": case, "title": TITLE[case], "fine": "%s_%d" % P["fine"], "coarse": "%s_%d" % P["coarse"],
           "t0_fine": DXA.ST_[P["fine"]][0], "h_fine": DXA.ST_[P["fine"]][1], "t0_coarse": DXA.ST_[P["coarse"]][0],
           "h_coarse": DXA.ST_[P["coarse"]][1], "points_fine": DXA.PTS[case], "e_ref_fine_T": P.get("e_ref_fine"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "job": os.environ.get("SLURM_JOB_ID"), "arms": {}}
    complete = True
    for arm, (d_f, d_c, eref) in P["arms"].items():
        optional = arm in P.get("optional_arms", ())
        if optional and not os.path.isdir(d_f):
            out["arms"][arm] = {"status": "arm_not_run (optional; no fine reference folder)", "dir_fine": d_f}
            continue
        rr = [one_point(P, d_f, d_c, c, rows, eref) for c in DXA.PTS[case]]
        ok = all(r.get("status") == "ok" for r in rr)
        complete = complete and ok
        out["arms"][arm] = {"dir_fine": d_f, "dir_coarse": d_c, "e_ref_coarse_T_stage0": eref, "rows": rr,
                            "complete": ok}
    good = [r for a in out["arms"].values() for r in a.get("rows", []) if r.get("status") == "ok"]
    idv = [r["identity_restriction_totals_rel"] for r in good]
    bad = [v for v in idv if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(v)]
    if bad:                                           # L016: a NaN identity is never hidden behind a finite max
        print("L016 NON-FINITE identity_restriction_totals_rel in %d of %d states" % (len(bad), len(idv)),
              file=sys.stderr)
    out["identity_max"] = float("nan") if bad else max(idv, default=None)  # lesson-ok: L016 non-finite -> NaN above
    out["complete"] = complete
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    os.makedirs(OUTD, exist_ok=True)
    p = os.path.join(OUTD, "dx_diff_%s.json" % case)
    with open(p + ".tmp", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(p + ".tmp", p)
    return out


def f3(z):
    return "%.3g" % z if isinstance(z, (int, float)) else "-"


def report():
    L = ["# E31 DXA: grid differences, fine grid restricted to the coarse grid vs the coarse grid",
         "",
         "Both RK3 h/4 references, same reconstruction; the fine state conservatively averaged (2x2x2) to the coarse "
         "grid; the coarse reference interpolated linearly in time to the fine time (nearest saved state beside it; hot "
         "bump: exact times). Relative L2 per conserved variable; scheme norm = the norm of every E31 error (coarse "
         "scales). e_ref = the coarse reference's temporal error bar; ratio = scheme-norm difference / e_ref.", ""]
    for case in DXA.PAIRS:
        p = os.path.join(OUTD, "dx_diff_%s.json" % case)
        if not os.path.exists(p):
            L += ["## %s: not computed yet" % case, ""]
            continue
        o = json.load(open(p))
        L += ["## %s (%s -> %s)" % (o["title"], o["fine"], o["coarse"]), "",
              "t0 fine %.10g, h fine %.5g; t0 coarse %.10g, h coarse %.5g%s." % (
                  o["t0_fine"], o["h_fine"], o["t0_coarse"], o["h_coarse"],
                  ("; fine-grid temporal bar at T %.3g" % o["e_ref_fine_T"]) if o.get("e_ref_fine_T") else ""), ""]
        for arm, a in o["arms"].items():
            if "rows" not in a:
                L += ["### %s: %s" % (arm, a["status"]), ""]
                continue
            L += ["### %s" % arm, "",
                  "| c fine | t | scheme norm (used) | nearest (offset) | rho | rho u | rho v | rho w | E | e_ref (src) | "
                  "ratio |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in a["rows"]:
                if r.get("status") != "ok":
                    L.append("| %d | %.8g | %s | | | | | | | | |" % (r["c_fine"], r["t"], r.get("status")))
                    continue
                src = r.get("interp") or r["nearest"]
                v = src["rel_l2_per_var"]
                L.append("| %d | %.8g | %s (%s) | %s (%.2g) | %s | %s | %s | %s | %s | %s (%s) | %s |" % (
                    r["c_fine"], r["t"], f3(src["scheme_norm"]), r["used"], f3(r["nearest"]["scheme_norm"]),
                    r["nearest"]["t_offset"], f3(v["rho"]), f3(v["rho_u"]), f3(v["rho_v"]), f3(v["rho_w"]), f3(v["E"]),
                    f3(r["e_ref_coarse"]), r["e_ref_src"], f3(r["ratio_to_e_ref"])))
            L.append("")
        L += ["Identity (restriction preserves mass and E_total): max relative %s." % o["identity_max"], ""]
    os.makedirs(os.path.dirname(REP), exist_ok=True)
    with open(REP + ".tmp", "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(REP + ".tmp", REP)
    return L


def main():
    cases = list(DXA.PAIRS)
    if "--cases" in sys.argv:
        cases = sys.argv[sys.argv.index("--cases") + 1].split(",")
        assert all(c in DXA.PAIRS for c in cases), cases
    res = {c: run_case(c) for c in cases}
    print("\n".join(report()))
    for c, o in res.items():
        print("== %s complete=%s identity_max=%s" % (c, o["complete"], o["identity_max"]))
    return 0 if all(o["complete"] for o in res.values()) else 3


if __name__ == "__main__":
    sys.exit(main())
