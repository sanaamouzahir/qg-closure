"""tg2_chain.py -- the 2-D TGV slab cases (tg2_phys) wired into lk_chain's production chain UNCHANGED on disk (rc_chain's
pattern).  `apply()` re-points, in memory and in THIS process only, the names that carry the case set, the geometry and
the conductivity law:
  lk_phys   shape_of / dx_of (N x N x 5, dz = 4 dx), case_json / strip_lk / label (the 2-D TGV case), PAPER['R'] = 0.6,
            PAPER['Ly'] = 1, NU = 1e-6 (the constant mu; lk_chain's identity reads it), CHIS = the five kappa0,
            GRIDS_SWEEP = (64,)
  lk_patch  install_all -> tg2_patch.install_all (no transport swap: the case JSON's mu = 1e-6, K = kappa0 T^3; TScalar;
            x-y MG)
  lk_chain  FLOW 'TG2', T0 1.2, T_PHYS = 2000 x 4.0801502738578e-4 (the 3-D TGV window), CV = R / (gamma - 1) = 0.9;
            label / all_cases / cases / is_lk / cells_of -> the TG2k<kappa0>_<N> labels; record_identity (+ the tg2
            block, shape rule N x N x 5) and identity_check (+ law, TScalar, R 0.6); POST hooks: cs_case (FLOWS['TG2']
            words / kappas), ljc (_numbers: kappa_max = max kappa0 T^3 / (rho c_v), the setup record's heat numbers),
            cs (QRUNGS['TG2'] = QRUNGS['TGV']), cs_spinguard2 (the KH high-k spin-up guard leaves out the symmetry-zero
            z momentum for TG2 labels: its round-off is all high-k)
Every child of the job is launched as `tg2_chain.py entry SCRIPT ARGS` (lk_chain.entry after apply());
`tg2_chain.py setup|spinsmoke|labels|identity` likewise (lk_chain.main after apply())."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import tg2_phys as TP  # noqa: E402
import lk_phys as PH  # noqa: E402
import lk_chain as LKC  # noqa: E402

STATE = {"applied": False}


def all_cases(grids=None, chis=None):
    out = {}
    for N in ((TP.N_GRID,) if grids is None else grids):
        for k in (TP.KAPPAS if chis is None else chis):
            out[TP.label(N, k)] = dict(flow=TP.FLOW, kappa0=float(k), chi=float(k), N=int(N), lk=True, tg2=True,
                                       split=TP.split_of(k), lk_phys_label=TP.phys_label(N, k))
    return out


def cases():
    c = all_cases()
    v = os.environ.get("LK_CHAIN_TEST_GRIDS")
    if v:
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("tg2_chain: LK_CHAIN_TEST_GRIDS is a laptop-test switch; refused inside Slurm")
        c.update(all_cases(tuple(int(x) for x in v.split(","))))
    return c


def is_lk(lab):
    return str(lab).startswith(TP.FLOW + "k") and lab in cases()


def cells_of(lab):
    return TP.cells_of_N(LKC.case_of_label(lab)["N"])


def kappa_max_cv(u, k):
    """max over cells of K / (rho c_v) = kappa0 T^3 / (rho c_v), T = p / (rho R) (numpy)"""
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    rho = a[0]
    p = (TP.GAMMA - 1.0) * (a[4] - 0.5 * (a[1] ** 2 + a[2] ** 2 + a[3] ** 2) / rho)
    T = p / (rho * TP.R)
    return float(np.max(float(k) * T ** 3 / (rho * TP.CV)))


def _post_cs_case(CC, reg0):
    reg0(CC)
    CC.FLOWS[TP.FLOW] = dict(CC.FLOWS[TP.FLOW], kappas=tuple(TP.KAPPAS), parent="2-D TGV slab (tg2_phys)",
                             words="2-D Taylor-Green slab (mu 1e-6, K = kappa0 T^3), kappa0 %r")


def _post_cs(CSM, reg0):
    CSM.QRUNGS.setdefault(TP.FLOW, CSM.QRUNGS["TGV"])
    reg0(CSM)


def _post_ljc(L, reg0):
    reg0(L)
    if getattr(L._numbers, "_tg2", False):
        return
    n0 = L._numbers

    def _numbers(label, cx, u, kmax_lam0, W_rule):
        if not is_lk(label):
            return n0(label, cx, u, kmax_lam0, W_rule)
        k = LKC.case_of_label(label)["kappa0"]
        k0 = L._kappa_max_cv
        L._kappa_max_cv = lambda uu, _l: kappa_max_cv(uu, k)
        try:
            return n0(label, cx, u, kmax_lam0, W_rule)
        finally:
            L._kappa_max_cv = k0
    _numbers._tg2 = True
    L._numbers = _numbers


SYMMETRY_ZERO = (3,)


def _post_spinguard2(G2):
    """cs_spinguard2's absolute high-k guard (5e-2, the KH rule; lk_chain.setup / spinsmoke switch it on for every slab
    case): for a TG2 label the z momentum (field 3, zero by symmetry, lk_chain.S6Slab.SYMMETRY_ZERO) is left out of the
    test -- its round-off (1.8e-17 on the laptop 16^2 slab) is all high-k (fraction 0.53) and tripped the guard (lk_chain's
    reg_cmp20 fix for the same round-off).  Fields 0, 1, 2, 4 keep the absolute 5e-2; every check is still recorded."""
    if getattr(G2.abs_guard, "_tg2", False):
        return
    g0 = G2.abs_guard

    def abs_guard(hf, thr=G2.ABS_THR):
        if is_lk(G2.STATE.get("label")):
            hf = [0.0 if i in SYMMETRY_ZERO else x for i, x in enumerate(hf)]
        return g0(hf, thr)
    abs_guard._tg2 = True
    G2.abs_guard = abs_guard
    LKC.STATE["installed"].add("cs_spinguard2")


def _record_identity(cx):
    rec = STATE["record0"](cx)
    import lk_patch as LP
    rec["shape_rule"] = "N x N x %d" % TP.NZ
    rec["tg2"] = dict(LP.STATE.get("tg2") or {}, flow=TP.FLOW, R=TP.R, gamma=TP.GAMMA, mu=TP.MU)
    return rec


def identity_check(idir):
    """lk_chain.identity_check (slab shape N x N x 5, dz / dx 4, dy / dx 1, nu = the constant mu, chi = the label's kappa0,
    x-y MG, production flux at build, identical method-independent fields) + every record carries the tg2 law, the
    TScalar and R 0.6"""
    r = STATE["identity0"](idir)
    bad = []
    for f in sorted(os.listdir(idir)) if os.path.isdir(idir) else []:
        if not f.endswith(".json"):
            continue
        try:
            rec = json.load(open(os.path.join(idir, f)))
        except ValueError:
            continue
        t = rec.get("tg2") or {}
        if (rec.get("transport") != TP.LAW or "TScalar" not in str(rec.get("scalar")) or rec.get("R") != TP.R
                or t.get("kappa0") != rec.get("chi") or rec.get("shape_rule") != "N x N x %d" % TP.NZ):
            bad.append(dict(task=rec.get("task"), transport=rec.get("transport"), scalar=rec.get("scalar"),
                            R=rec.get("R"), tg2=t))
    r["tg2_bad"] = bad
    r["ok"] = bool(r["ok"] and not bad)
    r["rule"] = r["rule"] + "; tg2: law %r, TScalar, R %r, shape rule N x N x %d in every record" % (TP.LAW, TP.R, TP.NZ)
    return r


def apply():
    for _d in (LKD, HERE):                    # NOT at index 0: lk_chain.entry overwrites sys.path[0] with the script's dir
        if _d not in sys.path[1:]:
            sys.path.insert(1, _d)
    if STATE["applied"]:
        return STATE
    PH.shape_of = TP.shape_of
    PH.dx_of = TP.dx_of
    PH.case_json = TP.case_json
    PH.strip_lk = TP.strip_lk
    PH.label = TP.phys_label
    PH.PAPER = dict(PH.PAPER, R=TP.R, gamma=TP.GAMMA, Lx=TP.L, Ly=TP.L, tg2=True)
    PH.NU = TP.MU
    PH.CHIS = tuple(TP.KAPPAS)
    PH.GRIDS_SWEEP = (TP.N_GRID,)
    import lk_patch as LP
    import tg2_patch as TPP
    LP.install_all = TPP.install_all
    LKC.FLOW = TP.FLOW
    LKC.T0 = TP.T0
    LKC.T_PHYS = TP.T_PHYS
    LKC.CV = TP.CV
    LKC.label = TP.label
    LKC.all_cases = all_cases
    LKC.cases = cases
    LKC.is_lk = is_lk
    LKC.cells_of = cells_of
    STATE["identity0"] = LKC.identity_check
    LKC.identity_check = identity_check
    STATE["record0"] = LKC.record_identity
    LKC.record_identity = _record_identity
    r_cs_case, r_ljc, r_cs = LKC.POST["cs_case"], LKC.POST["ljc"], LKC.POST["cs"]
    LKC.POST["cs_case"] = lambda CC: _post_cs_case(CC, r_cs_case)
    LKC.POST["ljc"] = lambda L: _post_ljc(L, r_ljc)
    LKC.POST["cs"] = lambda CSM: _post_cs(CSM, r_cs)
    LKC.POST["cs_spinguard2"] = _post_spinguard2
    STATE.update(applied=True, law=TP.LAW, kappas=list(TP.KAPPAS), grid=TP.N_GRID, flow=TP.FLOW)
    return STATE


def main(argv=None):
    apply()
    return LKC.main(argv)


if __name__ == "__main__":
    sys.exit(main())
