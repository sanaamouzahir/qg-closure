"""E2 master plan: every planned entry (spec section 8: every planned entry appears in results.csv with a status).

Pure python (no jax): safe on the login node.  `python e2_plan.py` prints counts per measurement.

Entry key = (measurement, state, grid, term_set, limiters, variant, h_mult) -> entry_id joined by '|'.
A GROUP = the entries one fresh worker process measures (decision 8: fresh process per (state, grid, term set,
limiter, measurement) group, so peak_bytes_in_use is per group).  Groups are listed in spec order M1..M9.
"""
import sys
from collections import OrderedDict, Counter

from e2_paths import STATES, STATE_ORDER, GRIDS, TIMING_GRID

TERM_SET_ORDER = ("C", "E", "G", "A", "V")
H_MULTS = (1, 2, 5, 10, 20)
M5_STATES = ("H1", "H2", "B1", "B2")
M7_STATES = ("H1", "B1")
M7_H_MULTS = (1, 5, 20)
M5_OPS = ("a", "b", "c")        # a: I - h/4 J_G ; b: 25/12 I - h J_G ; c: T4(-h J_G) (Horner, 4 J_G per product)
M6_OPS = ("am4", "bdf4")        # I - 3/8 h f' ; I - 12/25 h f'
RHS = ("hf", "rand")            # b = h f(u) (same set as the operator) ; random unit-norm b
M8_RESTARTS = (20, 30, 50)
# M9 (CPU, no new runs): lane label -> [(case folder, run folder)]
M9_LANES = OrderedDict([
    ("Q10", [("blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2", "N64_t1.2"),
             ("blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2", "N128_t1.1")]),
    ("Q1", [("blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3", "N64_t1.2"),
            ("blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3", "N128_t1.2")]),
    ("C3_mu1em6", [("blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", "N64_t1.2"),
                   ("blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", "N128_t1.2")]),
    ("C03", [("blast_g1.667_kappa0.0216T3_mu1.008e-2_T01e-3", "N64_t1.2")]),
    ("C03_mu1em6", [("blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3", "N64_t1.2")]),
    ("S", [("blast_g1.667_kappa0_mu1e-6_T01e-3", "N64_t1.2"),
           ("blast_g1.667_kappa0_mu1e-6_T01e-3", "N128_t1.2")]),
])


def limiter_settings(state, term_set):
    if STATES[state]["limiters"] == "none":
        return ["none"]
    return ["on", "off"] if term_set in ("C", "E", "A") else ["on"]


def lane_lim(state):
    return STATES[state]["limiters"]


def entry(measurement, state, grid, term_set, limiters, variant, h_mult="-"):
    e = OrderedDict(measurement=measurement, state=state, grid=int(grid) if grid != "-" else "-",
                    term_set=term_set, limiters=limiters, variant=variant, h_mult=h_mult)
    e["entry_id"] = "|".join(str(e[k]) for k in ("measurement", "state", "grid", "term_set", "limiters",
                                                  "variant", "h_mult"))
    return e


def build_plan():
    """-> list of groups: {gid, measurement, device, params, entries[]} in execution order."""
    G = []

    def group(gid, measurement, entries, device="gpu", **params):
        for e in entries:
            e["group_id"] = gid
        G.append({"gid": gid, "measurement": measurement, "device": device, "params": params,
                  "entries": entries})

    N = TIMING_GRID
    ST = "_stable_tangent"
    # M0 -- pre-flight unit test of the stable-tangent WENO5-Z JVP (coordinator decision 2026-09-26); gates
    # every group with params stable_tangent=True (e2_driver.stable_ready)
    for s in ("H1", "B1"):
        group("M0|%s|64" % s, "M0", [entry("M0", s, 64, "A,E,C", lane_lim(s), "unit_test" + ST)],
              state=s, grid=64)
    # M1 -- time of f, every term set, every state, 128^3
    for s in STATE_ORDER:
        for ts in TERM_SET_ORDER:
            for lim in limiter_settings(s, ts):
                vs = ["f", "f_noheater"] if (STATES[s]["heater"] and ts == "C") else ["f"]
                group("M1|%s|%d|%s|%s" % (s, N, ts, lim), "M1",
                      [entry("M1", s, N, ts, lim, v) for v in vs], state=s, grid=N, term_set=ts, limiters=lim)
    # M2 -- JVP cost: (i) fresh jax.jvp, (ii) jax.linearize once + f_lin(v); v = f(u) and random unit v
    for s in STATE_ORDER:
        for ts in TERM_SET_ORDER:
            for lim in limiter_settings(s, ts):
                group("M2i|%s|%d|%s|%s" % (s, N, ts, lim), "M2",
                      [entry("M2", s, N, ts, lim, v) for v in ("jvp_fu", "jvp_rand")],
                      state=s, grid=N, term_set=ts, limiters=lim, way="i")
                group("M2ii|%s|%d|%s|%s" % (s, N, ts, lim), "M2",
                      [entry("M2", s, N, ts, lim, v) for v in ("linearize", "linapply_fu", "linapply_rand")],
                      state=s, grid=N, term_set=ts, limiters=lim, way="ii")
    # M2 stable -- same protocol, sets with a convective flux, stable-tangent JVP (the default from 2026-09-26;
    # the stock rows above are the comparison variant stock_jvp)
    for s in STATE_ORDER:
        for ts in ("C", "E", "A"):
            for lim in limiter_settings(s, ts):
                group("M2iST|%s|%d|%s|%s" % (s, N, ts, lim), "M2",
                      [entry("M2", s, N, ts, lim, v + ST) for v in ("jvp_fu", "jvp_rand")],
                      state=s, grid=N, term_set=ts, limiters=lim, way="i", stable_tangent=True)
                group("M2iiST|%s|%d|%s|%s" % (s, N, ts, lim), "M2",
                      [entry("M2", s, N, ts, lim, v + ST) for v in ("linearize", "linapply_fu", "linapply_rand")],
                      state=s, grid=N, term_set=ts, limiters=lim, way="ii", stable_tangent=True)
    # M3 -- correctness (double): FD vs JVP, f_lin vs jvp, finiteness per set; additivity per limiter setting
    for s in STATE_ORDER:
        for ts in TERM_SET_ORDER:
            for lim in limiter_settings(s, ts):
                group("M3|%s|%d|%s|%s" % (s, N, ts, lim), "M3",
                      [entry("M3", s, N, ts, lim, v) for v in ("fd_vs_jvp", "lin_vs_jvp", "jvp_linearity", "finite")],
                      state=s, grid=N, term_set=ts, limiters=lim)
        for lim in (["none"] if lane_lim(s) == "none" else ["on", "off"]):
            group("M3add|%s|%d|%s" % (s, N, lim), "M3",
                  [entry("M3", s, N, "C=E+G", lim, "additivity"), entry("M3", s, N, "E=A+V", lim, "additivity")],
                  state=s, grid=N, limiters=lim)
    # M3 stable -- the checks of the stable-tangent JVP for the convective sets
    for s in STATE_ORDER:
        for ts in ("C", "E", "A"):
            for lim in limiter_settings(s, ts):
                group("M3ST|%s|%d|%s|%s" % (s, N, ts, lim), "M3",
                      [entry("M3", s, N, ts, lim, v + ST)
                       for v in ("fd_vs_jvp", "lin_vs_jvp", "jvp_linearity", "finite")],
                      state=s, grid=N, term_set=ts, limiters=lim, stable_tangent=True)
    # M4 -- eigenvalues, every state, 64^3 and 128^3, lane limiter setting, via the M2 linearizations
    for s in STATE_ORDER:
        for n in GRIDS:
            lim = lane_lim(s)
            group("M4a|%s|%d" % (s, n), "M4",
                  [entry("M4", s, n, "G", lim, "power_JG")]
                  + [entry("M4", s, n, "G", lim, "zL", m) for m in H_MULTS],
                  state=s, grid=n, term_set="G", limiters=lim)
            group("M4b|%s|%d" % (s, n), "M4",
                  [entry("M4", s, n, "E", lim, "arnoldi_JE_%d%s" % (k, ST)) for k in (40, 60)]
                  + [entry("M4", s, n, "E", lim, "zN" + ST, m) for m in H_MULTS],
                  state=s, grid=n, term_set="E", limiters=lim, stable_tangent=True)
            group("M4c|%s|%d" % (s, n), "M4",
                  [entry("M4", s, n, "C", lim, "arnoldi_JC_%d%s" % (k, ST)) for k in (40, 60)]
                  + [entry("M4", s, n, "C", lim, "zC" + ST, m) for m in H_MULTS],
                  state=s, grid=n, term_set="C", limiters=lim, stable_tangent=True)
    # M5 -- GMRES on conduction operators (J_G), restart 30, rel tol 1e-12, 3000 its / 30 min per solve
    group("M5val|H1|64", "M5", [entry("M5", "H1", 64, "G", lane_lim("H1"), "a_hf_validate_jax_scipy", 1)],
          state="H1", grid=64, term_set="G", limiters=lane_lim("H1"))
    for s in M5_STATES:
        for n in GRIDS:
            for op in M5_OPS:
                for b in RHS:
                    v = "%s_%s" % (op, b)
                    group("M5|%s|%d|%s" % (s, n, v), "M5",
                          [entry("M5", s, n, "G", lane_lim(s), v, m) for m in H_MULTS],
                          state=s, grid=n, term_set="G", limiters=lane_lim(s), op=op, rhs=b)
    # M6 -- same protocol with the full Jacobian f' (set C)
    for s in M5_STATES:
        for n in GRIDS:
            for op in M6_OPS:
                for b in RHS:
                    v = "%s_%s" % (op, b)
                    group("M6|%s|%d|%s" % (s, n, v), "M6",
                          [entry("M6", s, n, "C", lane_lim(s), v + ST, m) for m in H_MULTS],
                          state=s, grid=n, term_set="C", limiters=lane_lim(s), op=op, rhs=b,
                          stable_tangent=True)
    # route comparison (coordinator ruling 2026-09-26): on H1_64 and B1_64 repeat M4b, M4c and M6 (h x 1, 5, 20;
    # both operators, both RHS) with the jvp route forced; the linearize-route counterparts are the production
    # rows of the same state/grid (operator_mode recorded in every row)
    for s in ("H1", "B1"):
        lim = lane_lim(s)
        group("M4bJ|%s|64" % s, "M4", [entry("M4", s, 64, "E", lim, "arnoldi_JE_%d_jvproute%s" % (k, ST))
                                       for k in (40, 60)],
              state=s, grid=64, term_set="E", limiters=lim, stable_tangent=True, route="jvp")
        group("M4cJ|%s|64" % s, "M4", [entry("M4", s, 64, "C", lim, "arnoldi_JC_%d_jvproute%s" % (k, ST))
                                       for k in (40, 60)],
              state=s, grid=64, term_set="C", limiters=lim, stable_tangent=True, route="jvp")
        for op in M6_OPS:
            for b in RHS:
                v = "%s_%s" % (op, b)
                group("M6J|%s|64|%s" % (s, v), "M6",
                      [entry("M6", s, 64, "C", lim, v + "_jvproute" + ST, m) for m in (1, 5, 20)],
                      state=s, grid=64, term_set="C", limiters=lim, op=op, rhs=b, stable_tangent=True, route="jvp")
    # M7 -- Newton for y - h/4 G(y) = r, r = u + h/4 G(u); H1 and B1 at 128^3
    for s in M7_STATES:
        for m in M7_H_MULTS:
            group("M7|%s|%d|%d" % (s, N, m), "M7", [entry("M7", s, N, "G", lane_lim(s), "newton", m)],
                  state=s, grid=N, term_set="G", limiters=lane_lim(s), h_mult=m)
    # M8 -- vector ops and GMRES overhead at 128^3 (one state vector: H1_128)
    group("M8vec|H1|%d" % N, "M8",
          [entry("M8", "H1", N, "-", "-", v) for v in ("axpy", "dot", "norm", "lincomb4", "cheap_operator")],
          state="H1", grid=N)
    for r in M8_RESTARTS:
        group("M8gm|H1|%d|r%d" % (N, r), "M8", [entry("M8", "H1", N, "-", "-", "gmres_overhead_r%d" % r)],
              state="H1", grid=N, restart=r)
    # M9 -- explicit baseline from existing runs (CPU)
    m9 = []
    for lane, runs in M9_LANES.items():
        for case, run in runs:
            n = int(run.split("_")[0][1:])
            m9.append(entry("M9", lane, n, "C", "lane", "rk3_baseline:%s/%s" % (case, run)))
    group("M9|all", "M9", m9, device="cpu")
    ids = [e["entry_id"] for g in G for e in g["entries"]]
    assert len(ids) == len(set(ids)), "duplicate entry ids"
    return G


def all_entries(plan=None):
    plan = plan or build_plan()
    return [e for g in plan for e in g["entries"]]


if __name__ == "__main__":
    P = build_plan()
    c = Counter(e["measurement"] for e in all_entries(P))
    cg = Counter(g["measurement"] for g in P)
    for m in sorted(c):
        print("%-3s groups %4d  entries %4d" % (m, cg[m], c[m]))
    print("total groups %d entries %d" % (len(P), sum(c.values())))
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        for g in P:
            print(g["gid"], len(g["entries"]))
