"""KB master plan.  Pure python (no jax): safe on the login node.   python kb_plan.py [--list]

Entry id = KB|<op>|<state>|<grid>|<solver>|<restart>|<tol>|<h_mult>   (restart '-' for BiCGStab)
  op:     heat_a  (I - h/4 J_G)        heat_b (25/12 I - h J_G)      [E2 M5 (a), (b); b = h f_G(u)]
          am4     (I - 3/8 h J_C, stable-tangent WENO5-Z)            [E2 M6 am4;      b = h f_C(u)]
          diag    (I + diag(d), d ~ U(0, 1e3))                       [E2 M8 cheap operator; b = random unit]
          tarm_*  temperature-only arm (m_tarm.py): tarm_val, tarm_asym, tarm_lin (scalar frozen-kappa system with
                  jax cg / gmres / bicgstab), tarm_stage (picard_cg, newton_gmres, fivefield_newton)
          chk     gate checks (built-in vs ours; counting run vs timed program; count structure)
  solver: own_gmres (E2 e2_krylov.gmres, MGS)      own_bicgstab (E4 e4_krylov.bicgstab)
          jax_gmres_inc / jax_gmres_bat (jax.scipy.sparse.linalg.gmres, solve_method incremental / batched)
          jax_bicgstab (jax.scipy.sparse.linalg.bicgstab)
  tol:    1e-8, 1e-12 (relative; built-in atol = 0); 'fixed300' = tol 0, 300 iterations (diag, GMRES only)
GROUP = (op, state, grid, solver, restart): one fresh worker process (peak memory per solver).  Gate: every
production group requires the chk entries recorded ok with count_detail.pass True.
"""
import sys
from collections import Counter, OrderedDict

LAUNCH = "KB"
SOLVERS = (("own_gmres", 30), ("own_gmres", 10), ("jax_gmres_inc", 30), ("jax_gmres_inc", 10),
           ("jax_gmres_bat", 30), ("jax_gmres_bat", 10), ("own_bicgstab", "-"), ("jax_bicgstab", "-"))
TOLS = ("1e-8", "1e-12")
HEAT_STATES = ("H1", "Q1a", "B2", "KHr")
AM4_STATES = ("B2", "KHr", "H1", "T1")
H_MULTS = (5, 20)
T1_H_MULTS = (1, 5, 20)
GRIDS = (64, 128)
TA_STATES = ("H1", "Q1a", "B2", "KHr")
TA_SOLVERS = (("jax_cg", "-"), ("jax_gmres_inc", 30), ("jax_gmres_inc", 10), ("jax_gmres_bat", 30),
              ("jax_gmres_bat", 10), ("jax_bicgstab", "-"))
TA_METHODS = ("picard_cg", "newton_gmres", "fivefield_newton")
# addendum 2 (coordinator, 2026-09-30): D = rho c_v scaling test + Jacobi-preconditioned Picard-CG (new rows only)
TAX_CASES = (("H1", 64), ("B1", 128))
TAX_METHODS = ("newton_gmres_e", "picard_cg_jacobi")


def entry(op, state, grid, solver, restart, tol, h_mult):
    e = OrderedDict(launch=LAUNCH, op=op, state=state, grid=int(grid), solver=solver, restart=restart, tol=tol,
                    h_mult=h_mult)
    e["entry_id"] = "|".join(str(e[k]) for k in ("launch", "op", "state", "grid", "solver", "restart", "tol",
                                                  "h_mult"))
    return e


def build_plan():
    G = []

    def group(gid, entries, requires=(), **params):
        for e in entries:
            e["group_id"] = gid
        G.append({"gid": gid, "device": "gpu", "params": params, "entries": entries, "requires": list(requires)})

    # ---------------------------------------------------------------- gate checks (built-in vs ours, one row each)
    chk = []
    for (st, op, stable) in (("H1", "heat_a", False), ("B2", "am4", True)):
        es = [entry("chk", st, 64, "%s_vs_own" % sv, r, "1e-12", 5) for sv, r in SOLVERS if sv.startswith("jax")]
        for e in es:
            e["chk_op"] = op
        group("CHK|%s|64|%s" % (st, op), es, state=st, grid=64, op=op, stable_tangent=stable, check=True)
        chk += [e["entry_id"] for e in es]

    # ---------------------------------------------------------------- M8 cheap diagonal operator (128^3, H1 shape)
    for sv, r in SOLVERS:
        tols = TOLS + (("fixed300",) if "gmres" in sv else ())
        group("diag|H1|128|%s|%s" % (sv, r), [entry("diag", "H1", 128, sv, r, t, "-") for t in tols],
              requires=chk, state="H1", grid=128, op="diag", solver=sv, restart=r)

    # ---------------------------------------------------------------- temperature-only arm (coordinator addition)
    for n in GRIDS:
        for s in TA_STATES + (("B1",) if n == 128 else ()):
            val = entry("tarm_val", s, n, "-", "-", "-", "-")
            group("TAval|%s|%d" % (s, n), [val] + [entry("tarm_asym", s, n, "-", "-", "-", m) for m in H_MULTS],
                  state=s, grid=n)
            if s in TA_STATES:
                for sv, r in TA_SOLVERS:
                    group("TAlin|%s|%d|%s|%s" % (s, n, sv, r),
                          [entry("tarm_lin", s, n, sv, r, t, m) for m in H_MULTS for t in TOLS],
                          requires=[val["entry_id"]], state=s, grid=n, solver=sv, restart=r)
            for meth in TA_METHODS:
                group("TAstage|%s|%d|%s" % (s, n, meth),
                      [entry("tarm_stage", s, n, meth, "-", "1e-12", m) for m in H_MULTS],
                      requires=[val["entry_id"]], state=s, grid=n, method=meth)

    # ---------------------------------------------------------------- T-arm addendum 2: scaling test (TAstageX)
    for s, n in TAX_CASES:
        for meth in TAX_METHODS:
            group("TAstageX|%s|%d|%s" % (s, n, meth),
                  [entry("tarm_stage", s, n, meth, "-", "1e-12", m) for m in H_MULTS],
                  requires=["|".join(("KB", "tarm_val", s, str(n), "-", "-", "-", "-"))], state=s, grid=n,
                  method=meth)

    # ---------------------------------------------------------------- heat operators (a), (b)
    for n in GRIDS:
        for s in HEAT_STATES:
            for op in ("heat_a", "heat_b"):
                for sv, r in SOLVERS:
                    group("%s|%s|%d|%s|%s" % (op, s, n, sv, r),
                          [entry(op, s, n, sv, r, t, m) for m in H_MULTS for t in TOLS],
                          requires=chk, state=s, grid=n, op=op, solver=sv, restart=r)

    # ---------------------------------------------------------------- full-Jacobian AM4 (stable tangent)
    for n in GRIDS:
        for s in AM4_STATES:
            hm = T1_H_MULTS if s == "T1" else H_MULTS
            for sv, r in SOLVERS:
                group("am4|%s|%d|%s|%s" % (s, n, sv, r),
                      [entry("am4", s, n, sv, r, t, m) for m in hm for t in TOLS],
                      requires=chk, state=s, grid=n, op="am4", solver=sv, restart=r, stable_tangent=True)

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
    c = Counter(e["op"] for e in all_entries(P))
    cg = Counter(g["gid"].split("|")[0] for g in P)
    for m in sorted(c):
        print("%-10s entries %5d" % (m, c[m]))
    for m in sorted(cg):
        print("group kind %-8s %4d" % (m, cg[m]))
    print("total groups %d entries %d" % (len(P), sum(c.values())))
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        for g in P:
            print(g["gid"], len(g["entries"]), "requires %d" % len(g["requires"]))
