"""rc_chain.py -- the radiative-conduction slab cases wired into lk_chain's production chain UNCHANGED on disk.  `apply()` re-points, in
memory and in THIS process only, the few names that carry the conductivity law or the case set:
  lk_phys   CHIS -> rc_phys.LAMS, GRIDS_SWEEP -> rc_phys.GRIDS, case_json -> rc_phys.case_json (only the K law differs)
  lk_patch  install_all -> rc_patch.install_all (mu = nu rho as before; K = lambda T^3 / rho; RScalar; x-y MG)
  lk_chain  label / all_cases / cases / is_lk -> the LKHr<lambda>_<N> labels; identity_check + the radiative keys
            (law, RScalar); POST hooks: cs_case (words), ljc (the setup record's kappa_max = max K / (rho c_v)
            instead of lk_chain.setup's chi / c_v), sfc (reference storage rule, below), wp_table (rc_arith: the
            flagged arith net price 'unavailable' on a non-positive axpy slope, never a crash; rc fix5)
  rulings (TO_LANE_2D_001..004): cs_case.spinup_adaptive -> rc_legs' ARK3 spin-up (ruling 1); ljc.window_rule never
            shortens (ruling 6); sfc.grid_of -> [W] and the reference legs -> rc_legs' ARK4 legs A / B / C (Sanaa's
            ARK4 ruling, TO_LANE_2D_002), price-table states along leg B (ruling 5).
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

STATE = {"applied": False}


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
    import rc_legs as RL
    if not getattr(CC.spinup_adaptive, "_rc", False):
        CC.spinup_adaptive = RL.make_spinup(CC)            # ruling 1: ARK3 spin-up for the LKHr labels only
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
    w0 = L.window_rule

    def window_rule(T_phys, h, cap=None):                   # ruling 6: the window stays t0 -> t0 + 1 (never shortened)
        out = w0(T_phys, h, None)
        out["rc_rule"] = "TO_LANE_2D_001 ruling 6: never shortened (cap %r ignored)" % (cap,)
        return out
    L.window_rule = window_rule


def _post_sfc(S):
    """the reference grid is [W] (T only: leg B's steps do not land on the h_RK3 grid; every error is read at T, hfa's
    'common grid only (+ T)'); sfc.fingerprint keeps the smooth-flux problem for the ARK4 legs (rc_legs)"""
    if getattr(S.grid_of, "_rc", False):
        return
    g0 = S.grid_of

    def grid_of(window, every=S.GRID_EVERY):
        return [int(window)]
    grid_of._rc = True
    grid_of._stock = g0
    S.grid_of = grid_of
    import rc_legs as RL
    RL.install_fingerprint(S)
    LKC.STATE["installed"].add("sfc")


def _post_cs_ref(CR):
    """cs_ref.install(L) (called by cs_ltj in the ref process) -> then rc_legs.install_ref(L): ARK4 legs for LKHr"""
    if getattr(CR.install, "_rc", False):
        return
    i0 = CR.install

    def install(L):
        out = i0(L)
        import rc_legs as RL
        RL.install_ref(L)
        return out
    install._rc = True
    CR.install = install
    LKC.STATE["installed"].add("cs_ref")


def _post_wp_table(W):
    """wp16/wp_table (the V2 price table, unchanged on disk): rc_arith.install -- a non-positive / non-finite axpy slope
    makes the flagged ARITHMETIC net price of that state 'unavailable' (recorded with the reason), never a crash
    (job 31385907: the lambda 0.05 table failed twice on it); the measured price is untouched (rc fix5, Sanaa 3 Dec)"""
    import rc_arith as RA
    RA.install(W)
    LKC.STATE["installed"].add("wp_table")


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
    for _d in (LKD, HERE):                    # NOT at index 0: lk_chain.entry overwrites sys.path[0] with the script's dir
        if _d not in sys.path[1:]:
            sys.path.insert(1, _d)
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
    LKC.POST["cs_ref"] = _post_cs_ref
    LKC.POST["wp_table"] = _post_wp_table          # rc fix5 (a): arith price 'unavailable' on a non-positive slope
    STATE.update(applied=True, law=VP.LAW, lams=list(VP.LAMS), grids=list(VP.GRIDS))
    return STATE


def main(argv=None):
    apply()
    return LKC.main(argv)


if __name__ == "__main__":
    sys.exit(main())
