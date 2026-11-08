"""n2sf_nk_diag.py -- TEST ONLY: why does the target solve stall on the toy at dt = 10 h_RK3 (dry 28351675: data.ustar_of ended
'maxit', residual 1.4e-11 three-step / 3.2e-12 pieces, above NK_TOL 1e-12)?  Nothing on a number path is edited.
It runs n2sf.py's real gen path on the dry toy (as n2sf_dry_pieces.py) with data.ustar_of wrapped: at the first three-step context
and the first fallback-piece context reached by write_run it runs Newton-Krylov (a loop identical to rhem3.fixed_point_full_nk /
onestep_full_nk, kept here so the residual of EVERY iteration is seen; NK tol 1e-13, maxit 16, GMRES rtol 1e-8, gmres_max as the
data lane) on the SAME context in these variants, from the same predictor:
  fd            as the data lane now (jf 'fd')
  exact         J.f exact in the step equation
  fd eps x0.1 / fd eps x10      the FD step scaled
  fd + solves 1e-14 / exact + solves 1e-14      the shifted solves tightened (a second suspect: their relative tolerance 1e-12)
HOW A SWITCH TAKES EFFECT.  rhem3.jvp dispatches in Python on sch._fcache at every call (None = exact); sch.o['jf'] is set with it,
for the record.  rhem3.FD_EPS and jaxfluids_heat.SOLVE_TOL are module globals read at each call; none of the three is inside a
jitted kernel, so no kernel recompile or cache clear is needed.  The f cache and the warm-start store (sch._ws) are emptied before
every variant.  Everything is restored afterwards.  Proof printed per variant: the count of FD J.f calls (fdjv['n_jv_fd']): 0 in
the exact variants, > 0 in the FD ones.
WHAT STAYS FIXED.  Three-step: the stored history (S['Jf'] etc.) is the march's, computed with FD J.f, in every variant: only the
J.f of the iterate changes.  One-step piece: the operators are rebuilt per variant, so the start term J f(u0) follows the variant.
Printed: residual per iteration; |u*_exact - u*_fd| / (1 + |u|); the residual of the exact root in the FD equation; |d_k| for k = 1..6
of plain Picard from the predictor vs the root difference; one verdict line per context and a final one.
    N2SF_DRY=1 python -B n2sf_nk_diag.py gen --phase out --case TGV16      (N2SF_DRY_WINDOW, N2SF_DRY_STEPS: default 60, 6)
    python -B n2sf_nk_diag.py --selftest                                    (laptop: the logic on stubs, numpy only, no sim)"""
import math
import os
import sys
import time
import types

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
while SI in sys.path:                                  # the stamped tree FIRST, as every entry point of the job
    sys.path.remove(SI)
sys.path.insert(0, SI)
if CODE not in sys.path:
    sys.path.insert(1, CODE)

TOL, MAXIT, RTOL, NPIC = 1e-13, 16, 1e-8, 7
VARIANTS = (("fd", dict(jf="fd")), ("exact", dict(jf="exact")), ("fd eps x0.1", dict(jf="fd", eps=0.1)), ("fd eps x10", dict(jf="fd", eps=10.0)),
            ("fd + solves 1e-14", dict(jf="fd", stol=1e-14)), ("exact + solves 1e-14", dict(jf="exact", stol=1e-14)))
BETTER = 10.0                                          # a variant 'removes' the stall when its best residual is this much lower


class Applied:
    """one variant on the live scheme, restored on exit"""

    def __init__(self, sch, spec, R, JH):
        self.sch, self.spec, self.R, self.JH = sch, spec, R, JH

    def __enter__(self):
        s, sp = self.sch, self.spec
        self.keep = (s._fcache, s.o["jf"], self.R.FD_EPS, self.JH.SOLVE_TOL, s.gmres_max)
        s._fcache = [] if sp["jf"] == "fd" else None
        s.o["jf"] = sp["jf"]
        self.R.FD_EPS = self.keep[2] * float(sp.get("eps", 1.0))
        self.JH.SOLVE_TOL = float(sp.get("stol", self.keep[3]))
        s._ws.clear()
        s.gmres_max = self.gmres_max
        self.n0 = int(s.fdjv.get("n_jv_fd", 0))
        return self

    gmres_max = 400

    def fd_calls(self):
        return int(self.sch.fdjv.get("n_jv_fd", 0)) - self.n0

    def __exit__(self, *_e):
        s = self.sch
        s._fcache, s.o["jf"], self.R.FD_EPS, self.JH.SOLVE_TOL, s.gmres_max = self.keep
        s._ws.clear()
        return False


def ops_of(sch, c, D):
    """(start, step(u) -> (rhs, operator, residual vector)): the residual d with u + x solving A x = d, as the two NK loops"""
    xp = sch.p.xp
    if c["kind"] == "three":
        S, h = D._hist(xp, c), float(c["h"])

        def res(u):
            _Phi, d, A = sch.pass_map_full(S, h, u)
            return d, A
        return xp.asarray(c["u_pred"]), res
    G1, J = sch.onestep_full_ops(xp.asarray(c["u0"]), float(c["t0"]), float(c["h"]))

    def res1(u):
        g = G1(u)
        return -1.0 * g, (lambda v: J(u, v))
    return xp.asarray(c["uP"]), res1


def nk(sch, start, res):
    """the NK loop of the data lane, with the residual history: (u, [res_0, res_1, ...], gmres list, reason)"""
    p = sch.p
    u, hist, gm, reason = start, [], [], "maxit"
    for it in range(MAXIT + 1):
        d, A = res(u)
        nd, nu = float(p.norm(d)), 1.0 + float(p.norm(u))
        hist.append(nd / nu)
        if not math.isfinite(nd):
            reason = "nonfinite residual"
            break
        if nd <= TOL * nu:
            reason = "converged"
            break
        if it == MAXIT:
            break
        x, gi = sch.gmres(A, d, RTOL)
        gm.append((int(gi.get("its", 0)), gi.get("rel")))
        if x is None or gi.get("status") in ("nonfinite", "nonfinite_rhs"):
            reason = "gmres %s" % gi.get("status")
            break
        u = u + x
    return u, hist, gm, reason


def best(h):
    v = [x for x in h if math.isfinite(x)]
    return min(v) if v else float("inf")


def judge(R_):
    """(line, fd is the cause?) from {variant: best residual}"""
    fd, ex, sf, se = (R_.get(k, float("inf")) for k in ("fd", "exact", "fd + solves 1e-14", "exact + solves 1e-14"))
    ex_b, sf_b = ex * BETTER <= fd, sf * BETTER <= fd
    if ex_b and not sf_b:
        return "FD J.f IS the cause: exact J.f lowers the best residual %.1e -> %.1e, tighter solves do not (%.1e)" % (fd, ex, sf), True
    if sf_b and not ex_b:
        return "FD J.f is NOT the cause: the shifted solves are: 1e-14 lowers it %.1e -> %.1e, exact J.f does not (%.1e)" % (fd, sf, ex), False
    if ex_b and sf_b:
        return "both act: exact J.f %.1e, tighter solves %.1e, from %.1e" % (ex, sf, fd), True
    if se * BETTER <= fd:
        return "FD J.f alone is NOT the cause: only exact J.f + tighter solves together lower it (%.1e -> %.1e)" % (fd, se), False
    return ("FD J.f is NOT the cause: no variant lowers it %dx (fd %.1e, exact %.1e, solves %.1e, both %.1e): look at the evaluation of "
            "the residual itself (round-off of f / L at this h) or, for a piece, the central-difference J" % (BETTER, fd, ex, sf, se)), False


def diagnose(label, sch, c, D, R, JH, orig=None, key=None, log=print):
    """the variants on one context; returns (verdict line, FD the cause?)"""
    p, t0, out = sch.p, time.time(), {}
    log("== context %s: kind %s, h %r" % (label, c["kind"], float(c["h"])))
    if orig is not None:
        try:
            _u, inf = orig(sch, c, {}, key)
            tr = inf.get("tried")
            i0 = tr[0] if isinstance(tr, list) and tr else inf         # no root: the numbers are in the tried list
            log("data lane as is (data.ustar_of): converged %s, res %s, its %s, reason %s" % (inf.get("converged"), i0.get("res"), i0.get("its"),
                                                                                             i0.get("reason")))
        except Exception as ex:                        # noqa: BLE001
            log("data lane as is: raised %s: %s" % (type(ex).__name__, ex))
    log("%-22s | %-11s | %-9s | %-9s | %s" % ("variant", "reason", "best res", "FD J.f", "residual per Newton iteration; GMRES its"))
    for name, spec in VARIANTS:
        with Applied(sch, spec, R, JH) as a:
            try:
                st, res = ops_of(sch, c, D)
                u, h, gm, why = nk(sch, st, res)
                out[name] = dict(u=u, h=h, why=why)
                log("%-22s | %-11s | %-9.2e | %-9d | %s ; %s" % (name, why[:11], best(h), a.fd_calls(), " ".join("%.1e" % x for x in h),
                                                                 [x[0] for x in gm]))
            except Exception as ex:                    # noqa: BLE001  a variant's failure is a row
                out[name] = dict(u=None, h=[], why="raised")
                log("%-22s | raised %s: %s" % (name, type(ex).__name__, str(ex)[:200]))
    uf, ue = (out.get("fd") or {}).get("u"), (out.get("exact") or {}).get("u")
    dr = None
    if uf is not None and ue is not None:
        dr = float(p.norm(ue - uf)) / (1.0 + float(p.norm(uf)))
        log("|u*_exact - u*_fd| / (1 + |u|) = %.3e  (fd %s, exact %s: the last iterates when not converged)" % (dr, out["fd"]["why"], out["exact"]["why"]))
        with Applied(sch, dict(jf="fd"), R, JH):
            _s, res = ops_of(sch, c, D)
            d, _A = res(ue)
            log("residual of the exact root in the FD equation: %.3e" % (float(p.norm(d)) / (1.0 + float(p.norm(ue)))))
    with Applied(sch, dict(jf="fd"), R, JH):           # label noise: plain Picard from the predictor, the same residual map
        try:
            u, res = ops_of(sch, c, D)
            rows, nu = [], 1.0 + float(p.norm(u))
            for k in range(NPIC):
                d, _A = res(u)
                nd = float(p.norm(d)) / nu
                if k >= 1:
                    rows.append((k, nd, (dr / nd) if (dr is not None and nd > 0) else None))
                if not math.isfinite(nd):
                    break
                u = u + d
            log("label noise (plain Picard, |d_k| / (1 + |u|); root difference / |d_k|): " + "; ".join(
                "k %d: %.2e, %s" % (k, x, "-" if y is None else "%.1e" % y) for k, x, y in rows))
        except Exception as ex:                        # noqa: BLE001
            log("label noise: raised %s: %s" % (type(ex).__name__, str(ex)[:200]))
    line, fdc = judge({k: best(v["h"]) for k, v in out.items()})
    log("VERDICT %s: %s  (%.0f s)" % (label, line, time.time() - t0))
    return line, fdc


# ------------------------------------------------------------------------------------------------ the real gen path
def real():
    import n2sf as N
    import n2sf_data as ND
    from integrators.scheme import rhem3 as R
    from integrators.rhs import jaxfluids_heat as JH
    D = ND.D
    N.DRY_W = int(os.environ.get("N2SF_DRY_WINDOW", "60"))
    N.DRY_N = int(os.environ.get("N2SF_DRY_STEPS", "6"))
    orig = D.ustar_of
    seen, res = {}, {}
    say = lambda s: print("[nk_diag] %s" % s, flush=True)                 # noqa: E731

    def wrapped(sch, c, cache, key):
        k_ = c["kind"]
        if k_ not in seen:
            seen[k_] = key
            res[k_] = diagnose("three-step" if k_ == "three" else "fallback piece", sch, c, D, R, JH, orig, key, say)
            if len(res) == 2:
                final()
                sys.exit(0)
        return orig(sch, c, cache, key)

    def final():
        say("FINAL: is FD J.f the cause: %s  (three-step: %s; fallback piece: %s)" % (
            "yes" if all(v[1] for v in res.values()) else ("partly" if any(v[1] for v in res.values()) else "no"),
            "yes" if res.get("three", (0, False))[1] else "no", "yes" if res.get("one", (0, False))[1] else "no"))
    D.ustar_of = wrapped
    rc = N.main()
    say("the gen path ended (rc %s) with contexts reached: %s" % (rc, sorted(seen)))
    if res:
        final()
    return rc


# ------------------------------------------------------------------------------------------------ laptop stubs
class StubP:
    import numpy as xp

    @staticmethod
    def norm(x):
        import numpy as np
        return float(np.sqrt(np.mean(np.square(x))))


class StubSch:
    """a linear residual d = x* - u + noise; noise = 1e-11 with FD J.f (if fd_noise) else 1e-16, + 1e-11 if solves at 1e-12 (if solve_noise)"""
    p = StubP()

    def __init__(self, fd_noise, solve_noise, JH):
        self.fd_noise, self.solve_noise, self.JH = fd_noise, solve_noise, JH
        self._fcache, self.o, self._ws, self.gmres_max, self.fdjv = [], {"jf": "fd"}, {}, 50, {"n_jv_fd": 0}
        self.star, self.rng = None, __import__("numpy").random.default_rng(0)

    def _d(self, u):
        import numpy as np
        if self.star is None:
            self.star = np.full(u.shape, 2.0)
        n = 1e-16
        if self._fcache is not None:
            self.fdjv["n_jv_fd"] += 1
            if self.fd_noise:
                n = max(n, 1e-11)
        if self.solve_noise and self.JH.SOLVE_TOL > 1e-13:
            n = max(n, 1e-11)
        return (self.star - u) + n * self.rng.standard_normal(u.shape)

    def pass_map_full(self, S, h, u):
        return None, self._d(u), (lambda v: v)

    def onestep_full_ops(self, u0, t0, h):
        return (lambda u: -self._d(u)), (lambda u, v: v)

    def gmres(self, A, d, rtol):
        return d, dict(its=1, rel=1e-9)


def selftest():
    import numpy as np
    R, JH = types.SimpleNamespace(FD_EPS=1.5e-8), types.SimpleNamespace(SOLVE_TOL=1e-12)
    xp = np
    D = types.SimpleNamespace(_hist=lambda xp_, c: {})
    c3 = dict(kind="three", h=np.float64(0.1), u_pred=np.ones((5, 2, 2, 2)))
    c1 = dict(kind="one", h=np.float64(0.05), t0=np.float64(0.0), u0=np.ones((5, 2, 2, 2)), uP=np.ones((5, 2, 2, 2)))
    assert xp is np
    ok = []
    quiet = lambda s: None                              # noqa: E731
    a, fa = diagnose("x", StubSch(True, False, JH), c3, D, R, JH, log=quiet)
    ok.append(("FD noise only -> FD is the cause: %s" % a[:40], fa and "IS the cause" in a))
    a, fa = diagnose("x", StubSch(False, True, JH), c1, D, R, JH, log=quiet)
    ok.append(("solve noise only -> not FD, the shifted solves: %s" % a[:50], not fa and "shifted solves" in a))
    a, fa = diagnose("x", StubSch(True, True, JH), c3, D, R, JH, log=quiet)
    ok.append(("both noises -> neither alone; both together: %s" % a[:60], not fa and "together" in a))
    a, fa = diagnose("x", StubSch(False, False, JH), c3, D, R, JH, log=quiet)
    ok.append(("no noise -> no variant helps, not FD: %s" % a[:40], not fa))
    s = StubSch(True, False, JH)
    with Applied(s, dict(jf="exact", eps=0.1, stol=1e-14), R, JH) as ap:
        ok.append(("exact: _fcache None, o['jf'] exact, globals set", s._fcache is None and s.o["jf"] == "exact" and R.FD_EPS == 1.5e-9
                   and JH.SOLVE_TOL == 1e-14 and ap.fd_calls() == 0))
    ok.append(("everything restored", s._fcache == [] and s.o["jf"] == "fd" and R.FD_EPS == 1.5e-8 and JH.SOLVE_TOL == 1e-12 and s.gmres_max == 50))
    for k, v in ok:
        print("%s %s" % ("OK  " if v else "FAIL", k))
    good = all(v for _k, v in ok)
    print("ALL OK (%d checks)" % len(ok) if good else "SELFTEST FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else real())
