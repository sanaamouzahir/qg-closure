"""rc_chain.py -- the radiative-conduction slab cases wired into lk_chain's production chain UNCHANGED on disk.  `apply()` re-points, in
memory and in THIS process only, the few names that carry the conductivity law or the case set:
  lk_phys   CHIS -> rc_phys.LAMS, GRIDS_SWEEP -> rc_phys.GRIDS, case_json -> rc_phys.case_json (only the K law differs)
  lk_patch  install_all -> rc_patch.install_all (mu = nu rho as before; K = lambda T^3 / rho; RScalar; x-y MG)
  lk_chain  label / all_cases / cases / is_lk -> the LKHr<lambda>_<N> labels; identity_check + the radiative keys
            (law, RScalar); POST hooks: cs_case (words), ljc (the setup record's kappa_max = max K / (rho c_v)
            instead of lk_chain.setup's chi / c_v), sfc (reference storage rule, below)
  reference storage (declared, record-only for the numerics): the reference saves its state every 100 h_RK3 (sfc.GRID_EVERY);
            with K = lambda T^3 / rho the window W = 1 / h_RK3 grows to 1e5 .. 4e7 steps.  The grid is
            kept at 100 h_RK3 inside the self-convergence sub-window (c <= 2000, cs_ref's legs) and thinned beyond it to at
            most SPARSE_MAX points + T; every run's error is still measured at T on the same reference (hfa: 'the common
            grid only (+ T, which is on it)').  W <= 4000: the stock grid exactly.
Every child of the job is launched as `rc_chain.py entry SCRIPT ARGS` (lk_chain.entry after apply());
`rc_chain.py setup|spinsmoke|identity` likewise."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import rc_phys as VP  # noqa: E402
import lk_phys as PH  # noqa: E402
import lk_chain as LKC  # noqa: E402

SPARSE_MAX = 40
SUB = 2000                          # cs_ref.SUB_WINDOW (checked in test_vp)
STATE = {"applied": False}


def ref_grid(window, every=100):
    """the thinned reference grid (see the header); window <= 4000 -> sfc.grid_of's stock grid"""
    W = int(window)
    ev = int(every) * max(1, int(math.ceil(W / float(int(every) * SPARSE_MAX))))
    sub = set(range(int(every), min(SUB, W) + 1, int(every)))
    sparse = set(range(ev, W + 1, ev))
    return sorted(sub | sparse | {W})


def all_cases(grids=None, chis=None):
    out = {}
    for N in (VP.GRIDS if grids is None else grids):
        for lam in (VP.LAMS if chis is None else chis):
            out[VP.label(N, lam)] = dict(flow=LKC.FLOW, kappa0=float(lam), chi=float(lam), lam=float(lam), N=int(N),
                                         lk=True, radiative=True, lk_phys_label=PH.label(N, lam))
    return out


def cases():
    c = all_cases()
    v = os.environ.get("LK_CHAIN_TEST_GRIDS")
    if v:
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("rc_chain: LK_CHAIN_TEST_GRIDS is a laptop-test switch; refused inside Slurm")
        c.update(all_cases(tuple(int(x) for x in v.split(","))))
    return c


def is_lk(lab):
    return str(lab).startswith("LKHr") and lab in cases()


def kappa_max_cv(u, lam):
    """max over cells of K / (rho c_v) = lam T^3 / (rho^2 c_v), T = p / (rho R), R = 1 (numpy)"""
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    g = PH.PAPER["gamma"]
    rho = a[0]
    p = (g - 1.0) * (a[4] - 0.5 * (a[1] ** 2 + a[2] ** 2 + a[3] ** 2) / rho)
    T = p / (rho * PH.PAPER["R"])
    return float(np.max(float(lam) * T ** 3 / (rho * rho * VP.CV)))


def _post_cs_case(CC, reg0):
    reg0(CC)
    CC.FLOWS[LKC.FLOW] = dict(CC.FLOWS[LKC.FLOW], kappas=tuple(VP.LAMS),
                              words="Lecoanet 2016 KH slab (Re 1e5, radiative conduction K = lambda T^3 / rho), lambda %r")


def _post_ljc(L, reg0):
    reg0(L)
    if getattr(L._numbers, "_rc", False):
        return
    n0 = L._numbers

    def _numbers(label, cx, u, kmax_lam0, W_rule):
        if not is_lk(label):
            return n0(label, cx, u, kmax_lam0, W_rule)
        lam = LKC.case_of_label(label)["lam"]
        k0 = L._kappa_max_cv
        L._kappa_max_cv = lambda uu, _l: kappa_max_cv(uu, lam)
        try:
            return n0(label, cx, u, kmax_lam0, W_rule)
        finally:
            L._kappa_max_cv = k0
    _numbers._rc = True
    L._numbers = _numbers


def _post_sfc(S):
    if getattr(S.grid_of, "_rc", False):
        return
    g0 = S.grid_of

    def grid_of(window, every=S.GRID_EVERY):
        if int(window) <= 4000:
            return g0(window, every)
        return ref_grid(window, every)
    grid_of._rc = True
    grid_of._stock = g0
    S.grid_of = grid_of
    LKC.STATE["installed"].add("sfc")


def identity_check(idir):
    """lk_chain.identity_check (slab shape, dz / dx, mu law, MG, production flux at build, nu, R, gamma, per-case lambda)
    + every record carries the radiative law and the RScalar"""
    r = STATE["identity0"](idir)
    bad = []
    for f in sorted(os.listdir(idir)) if os.path.isdir(idir) else []:
        if not f.endswith(".json"):
            continue
        try:
            rec = json.load(open(os.path.join(idir, f)))
        except ValueError:
            continue
        v = rec.get("radiative") or {}
        if v.get("law") != VP.LAW or "RScalar" not in str(rec.get("scalar")) or v.get("lam") != rec.get("chi"):
            bad.append(dict(task=rec.get("task"), radiative=v, scalar=rec.get("scalar")))
    r["radiative_bad"] = bad
    r["ok"] = bool(r["ok"] and not bad)
    r["rule"] = r["rule"] + "; radiative: law %r and RScalar in every record" % VP.LAW
    return r


def _record_identity(cx):
    rec = STATE["record0"](cx)
    import lk_patch as LP
    rec["radiative"] = dict(LP.STATE.get("radiative") or {})
    return rec


def apply():
    if STATE["applied"]:
        return STATE
    PH.CHIS = tuple(VP.LAMS)
    PH.GRIDS_SWEEP = tuple(VP.GRIDS)
    PH.case_json = VP.case_json
    import lk_patch as LP
    import rc_patch as VPP
    LP.install_all = VPP.install_all
    LKC.label = VP.label
    LKC.all_cases = all_cases
    LKC.cases = cases
    LKC.is_lk = is_lk
    STATE["identity0"] = LKC.identity_check
    LKC.identity_check = identity_check
    STATE["record0"] = LKC.record_identity
    LKC.record_identity = _record_identity
    r_cs, r_ljc = LKC.POST["cs_case"], LKC.POST["ljc"]
    LKC.POST["cs_case"] = lambda CC: _post_cs_case(CC, r_cs)
    LKC.POST["ljc"] = lambda L: _post_ljc(L, r_ljc)
    LKC.POST["sfc"] = _post_sfc
    STATE.update(applied=True, law=VP.LAW, lams=list(VP.LAMS), grids=list(VP.GRIDS))
    return STATE


def main(argv=None):
    apply()
    return LKC.main(argv)


if __name__ == "__main__":
    sys.exit(main())
