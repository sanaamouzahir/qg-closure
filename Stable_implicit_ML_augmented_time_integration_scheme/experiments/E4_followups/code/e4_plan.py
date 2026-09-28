"""E4 master plan: every planned entry (every planned entry appears in its launch's results.csv with a status).

Pure python (no jax): safe on the login node.  `python e4_plan.py [--list]` prints counts.

Entry key = (launch, measurement, state, grid, term_set, limiters, variant, h_mult) -> entry_id joined by '|'.
A GROUP = the entries one fresh worker process measures; gid's first field = the measurement kind the worker
dispatches on.  Groups are listed in execution priority: the checks/validations first (L1 product check, complex
GMRES validation, L3 h->0 and L = 0 checks, BiCGStab validation), then the L4/L7 state builds, then production
L1 -> L3 -> L2 -> L4 -> L6 -> L7 (L5 is a CPU assembly from results files: e4_l5.py).
Gates: a production group runs only after every entry in its "requires" list is recorded with count_detail.pass
True; groups on an E4-built state run only after its state.json says verified.
"""
import json
import os
import sys
from collections import OrderedDict, Counter

from e4_paths import (H_MULTS, GRIDS, E3_ROOT, l4_state_order, all_states)

ST = "_stable_tangent"
L1_STATES = ("H1", "H2", "B1", "B2")
L3_FIRST = ("H1", "B2")
L3_THEN = ("H2", "B1")
RHS = ("hf", "rand")
L3_VARIANTS = ("unprec", "fprec_1e-10", "fprec_1e-6", "prec_1e-10", "prec_1e-6")   # fprec = FGMRES (primary), prec = plain right-prec (comparison)
L2_STATES = ("H1", "B2")
L2_OPS = ("a", "b", "f1", "f2", "f3", "f4")
L2_SOLVERS = ("gmres5", "gmres10", "gmres30ref", "bicgstab")
L2_TOLS = ("1e-8", "1e-12")
L2_H = (5, 20)
M5_OPS = ("a", "b", "c")
M6_OPS = ("am4", "bdf4")
L6_CASES = ("Q1", "K1", "G125", "K0", "SLAB", "KH", "C3v")
L7_ORDER = ("Q1a", "Q1b")


def entry(launch, measurement, state, grid, term_set, limiters, variant, h_mult="-", jvp=None):
    e = OrderedDict(launch=launch, measurement=measurement, state=state, grid=int(grid) if grid != "-" else "-",
                    term_set=term_set, limiters=limiters, variant=variant, h_mult=h_mult)
    e["entry_id"] = "|".join(str(e[k]) for k in ("launch", "measurement", "state", "grid", "term_set", "limiters",
                                                  "variant", "h_mult"))
    if jvp:
        e["jvp_rule_expected"] = jvp
    return e


def _l6_nout(case):
    try:
        return int(json.load(open(os.path.join(E3_ROOT, "setup", case, "plan.json")))["n_out"])
    except Exception:
        return None


def build_plan():
    G = []

    def group(gid, entries, device="gpu", requires=(), **params):
        for e in entries:
            e["group_id"] = gid
        G.append({"gid": gid, "device": device, "params": params, "entries": entries, "requires": list(requires)})

    # ------------------------------------------------------------------ coordinator L003 diagnostic (TGVr_128 set G)
    group("DIAG|TGVr", [entry("L4", "DIAG", "TGVr", 128, "G", "on", "G_mismatch_over_face_flux_sum")],
          state="TGVr", grid=64)
    # ------------------------------------------------------------------ checks and validations (first)
    l1chk = [entry("L1", "CHK", "H1", 64, "G", "on", "scalar_factorization")] + \
            [entry("L1", "CHK", "H1", 64, "G", "on", "product_vs_horner", m) for m in (1, 5, 20)]
    group("L1chk|H1|64", l1chk, state="H1", grid=64)
    l1val = [entry("L1", "CHK", "H1", 64, "G", "on", "gmres_complex_code_vs_e2_real", 1),
             entry("L1", "CHK", "H1", 64, "G", "on", "gmres_complex_vs_jax_scipy", 5)]
    group("L1val|H1|64", l1val, state="H1", grid=64)
    L1_GATE = [e["entry_id"] for e in l1chk + l1val]
    l3chk_ids = []
    for rhs in RHS:
        es = [entry("L3", "CHK", "H1", 64, "E+G", "on", "h0_unprec_%s" % rhs, 0.001, jvp="stable_tangent")]
        group("L3chk|H1|64|h0|%s" % rhs, es, requires=L1_GATE, state="H1", grid=64, variant="h0", rhs=rhs,
              stable_tangent=True)
        l3chk_ids += [e["entry_id"] for e in es]
        es = [entry("L3", "CHK", "H1", 64, "C", "on", "L0_am4_%s" % rhs, m, jvp="stable_tangent") for m in H_MULTS]
        group("L3chk|H1|64|L0|%s" % rhs, es, requires=L1_GATE, state="H1", grid=64, variant="L0", rhs=rhs,
              stable_tangent=True)
        l3chk_ids += [e["entry_id"] for e in es]
    L3_GATE = L1_GATE + l3chk_ids
    l3val = [entry("L3", "CHK", "H1", 64, "E+G", "on", "fgmres_validation_%s" % v, 5, jvp="stable_tangent")
             for v in ("inner1e-10", "inner1e-13_vs_rightprec")]
    group("L3val|H1|64", l3val, requires=L3_GATE, state="H1", grid=64, stable_tangent=True)
    L3F_GATE = L3_GATE + [e["entry_id"] for e in l3val]
    l2val = [entry("L2", "CHK", "H1", 64, "G", "on", "bicgstab_vs_jax_scipy", 5)]
    group("L2val|H1|64", l2val, state="H1", grid=64)
    L2_GATE = L1_GATE + [e["entry_id"] for e in l2val]

    # ------------------------------------------------------------------ state builds (L4 P3 states, L7 Q1 states)
    for launch, order in (("L4", l4_state_order()), ("L7", L7_ORDER)):
        for s in order:
            for n in GRIDS:
                group("BUILD|%s|%s|%d" % (launch, s, n), [entry(launch, "STATE", s, n, "-", "on", "build")],
                      state=s, grid=n, build=True)

    # ------------------------------------------------------------------ L1 production
    for s in L1_STATES:
        for n in GRIDS:
            for rhs in RHS:
                group("L1|%s|%d|%s" % (s, n, rhs),
                      [entry("L1", "L1", s, n, "G", "on", "t4fact_%s" % rhs, m) for m in H_MULTS],
                      requires=L1_GATE, state=s, grid=n, rhs=rhs, launch="L1")

    # ------------------------------------------------------------------ L3 production (H1, B2 first, then H2, B1)
    def l3_groups(launch, s, n):
        for var in L3_VARIANTS:
            for rhs in RHS:
                group("L3|%s|%s|%d|%s|%s" % (launch, s, n, var, rhs),
                      [entry(launch, "L3", s, n, "E+G", "on", "%s_%s" % (var, rhs), m, jvp="stable_tangent")
                       for m in H_MULTS],
                      requires=(L3F_GATE if var.startswith("fprec") else L3_GATE), state=s, grid=n, variant=var,
                      rhs=rhs, stable_tangent=True, launch=launch)

    for s in L3_FIRST + L3_THEN:
        for n in GRIDS:
            l3_groups("L3", s, n)

    # ------------------------------------------------------------------ L2 production
    for s in L2_STATES:
        for op in L2_OPS:
            es = [entry("L2", "L2", s, 128, "G", "on", "%s_%s_tol%s" % (op, sv, tl), m)
                  for m in L2_H for sv in L2_SOLVERS for tl in L2_TOLS]
            group("L2|%s|128|%s" % (s, op), es, requires=L2_GATE, state=s, grid=128, op=op)

    # ------------------------------------------------------------------ L4 / L7: E2 measurements + L1 + L3
    def e2_set(launch, s, n):
        lim = "on"
        group("M4a|%s|%s|%d" % (launch, s, n),
              [entry(launch, "M4", s, n, "G", lim, "power_JG")] +
              [entry(launch, "M4", s, n, "G", lim, "zL", m) for m in H_MULTS],
              state=s, grid=n, term_set="G", limiters=lim, launch=launch)
        group("M4b|%s|%s|%d" % (launch, s, n),
              [entry(launch, "M4", s, n, "E", lim, "arnoldi_JE_%d%s" % (k, ST), jvp="stable_tangent") for k in (40, 60)]
              + [entry(launch, "M4", s, n, "E", lim, "zN" + ST, m, jvp="stable_tangent") for m in H_MULTS],
              state=s, grid=n, term_set="E", limiters=lim, stable_tangent=True, launch=launch)
        group("M4c|%s|%s|%d" % (launch, s, n),
              [entry(launch, "M4", s, n, "C", lim, "arnoldi_JC_%d%s" % (k, ST), jvp="stable_tangent") for k in (40, 60)]
              + [entry(launch, "M4", s, n, "C", lim, "zC" + ST, m, jvp="stable_tangent") for m in H_MULTS],
              state=s, grid=n, term_set="C", limiters=lim, stable_tangent=True, launch=launch)
        for op in M5_OPS:
            for rhs in RHS:
                group("M5|%s|%s|%d|%s_%s" % (launch, s, n, op, rhs),
                      [entry(launch, "M5", s, n, "G", lim, "%s_%s" % (op, rhs), m) for m in H_MULTS],
                      state=s, grid=n, term_set="G", limiters=lim, op=op, rhs=rhs, launch=launch)
        for op in M6_OPS:
            for rhs in RHS:
                group("M6|%s|%s|%d|%s_%s" % (launch, s, n, op, rhs),
                      [entry(launch, "M6", s, n, "C", lim, "%s_%s%s" % (op, rhs, ST), m, jvp="stable_tangent")
                       for m in H_MULTS],
                      state=s, grid=n, term_set="C", limiters=lim, op=op, rhs=rhs, stable_tangent=True, launch=launch)
        for rhs in RHS:
            group("L1|%s|%s|%d|%s" % (launch, s, n, rhs),
                  [entry(launch, "L1", s, n, "G", lim, "t4fact_%s" % rhs, m) for m in H_MULTS],
                  requires=L1_GATE, state=s, grid=n, rhs=rhs, launch=launch)
        l3_groups(launch, s, n)

    for s in l4_state_order():
        for n in GRIDS:
            e2_set("L4", s, n)

    # ------------------------------------------------------------------ L6 (E3 add-on norms)
    for c in L6_CASES:
        nout = _l6_nout(c)
        ks = list(range(1, nout + 1)) if nout else ["-"]
        group("L6|%s" % c, [entry("L6", "L6", c, 64, "G", "on", "norms", k) for k in ks], case=c)

    # ------------------------------------------------------------------ L7 (Q1 bridge)
    for s in L7_ORDER:
        for n in GRIDS:
            e2_set("L7", s, n)

    ids = [e["entry_id"] for g in G for e in g["entries"]]
    assert len(ids) == len(set(ids)), "duplicate entry ids"
    gids = [g["gid"] for g in G]
    assert len(gids) == len(set(gids)), "duplicate group ids"
    return G


def all_entries(plan=None):
    plan = plan or build_plan()
    return [e for g in plan for e in g["entries"]]


if __name__ == "__main__":
    P = build_plan()
    c = Counter(e["launch"] + "/" + e["measurement"] for e in all_entries(P))
    cg = Counter(g["gid"].split("|")[0] for g in P)
    for m in sorted(c):
        print("%-10s entries %5d" % (m, c[m]))
    for m in sorted(cg):
        print("group kind %-6s %4d" % (m, cg[m]))
    print("states:", sorted(all_states()))
    print("total groups %d entries %d" % (len(P), sum(c.values())))
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        for g in P:
            print(g["gid"], len(g["entries"]), "requires %d" % len(g["requires"]))
