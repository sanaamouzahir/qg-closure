"""lqc.py -- the NEW low-q cases that PASSED the stage-1 screening (lowq_new_cases/PLAN.md section 3) in the full
comparison of the combined 3-D job (combined_3d/PLAN.md section 4): plain Picard (g10, halves) and every competitor
(RK3, RK4 to their stability limits, ARK3 / ARK4 cold + warm, exact searches both norms), records and last fields,
under the flux of THIS tree (smooth_flux_cmp/code/sfc.py: 2ad0550d smooth local wave speed, or 67a570ea frozen alpha0).

sfc.py / foc.py / hfa.py / lowq.py / sfc_report.py are wrapped in-process, never edited.  What a new case needs that the
E31 cases have from the E31 runner, and how it is supplied here (record only; no number path changes):
  case       lq_cases.build (ctx16.make_ctx, the screening's own builder: the analytic state at t = 0, h_RK3 =
             0.9 x 2.51 / |lambda_max(J(u0))|) under the comparison label <LQn>_64 (cost3d.grid_of reads the trailing
             64); s5_run's spec (cend = the window, start rule ramp4 = HOT_64's); h_RK3 must equal the screening record's
             to 1e-12 (relative)
  registry   foc / lowq case tables (window, rungs, dt, h_RK3) = the rule below; the scope is cut to the passing cases
  stock ref  the production-flux trajectory the sfc ref stage samples for alpha0 (frozen-alpha0 tree: THE flux
             constant; smooth-speed tree: a record): RK3 at h_RK3/4 from u(0) over the window, the production f, saved
             at c 0 (= u0 bit for bit), every 100 h_RK3 and T, under <root>/stock_ref/<case> (hfa.BASE_DIRS points
             there; the E31 'R31' handle of the case is a stand-in holding only the scheme norm and this folder)
  refs.json  hfa.refs_json_check returns 'new low-q case: no E31 runner' (there is no E31 registry entry to check)
  prices     prices3d.build_price_table at u(0) under the production f (the rule of the locked tables: production f,
             one L40S, ALONE on the GPU; the combined job runs this stage before any stage-2 process), c3d.price_extras
             (dL_apply, axpy n/2, n/4, n/8; no nets), dt = the middle rung's
Rule for the window and the rungs (written before the run; constants here): m0 = the screening record's m0 (acoustic
CFL 0.04 per step at u(0)); window W = WIN_M0 x m0 h_RK3 = 128 m0; rungs N = 16, 24, 32, 48, 64, 96, 128 (dt / h_RK3 =
8 m0 ... m0 = acoustic CFL ~0.32 ... ~0.04; the screening verified q < 0.2 up to 4 m0).
Commands (sfc.py's plus):  caselist | stockref --case C | ref ... (stock ref first, then sfc ref) | prices --case C
--price-root P | report <sfc_report options>.  Environment: C3D_LQ_SCREEN (the screening OUT), C3D_LQ_CASES (comma
list of passing lq names, e.g. LQ1,LQ3), C3D_LQ_ROOT (this chain's setup + stock-reference folder)."""
import json
import os
import sys
import time
import types

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
for _d in (os.path.join(S5, "lowq_new_cases", "code"), os.path.join(S5, "smooth_flux_cmp", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import sfc as S  # noqa: E402  (foc -> lowq -> hfa ... before any jax; no jax here)
import lq_cases as LC  # noqa: E402  (pure python at import)

F, H, Q = S.F, S.H, S.Q
WIN_M0 = 128
RUNGS = (128, 96, 64, 48, 32, 24, 16)
H_TOL = 1e-12
LABEL = "%s_64"
ENV_SCREEN, ENV_CASES, ENV_ROOT = "C3D_LQ_SCREEN", "C3D_LQ_CASES", "C3D_LQ_ROOT"
_ORIG = {}
_CFG = {}


class Refused(Exception):
    pass


def say(msg):
    print("[lqc %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def lq_of(label):
    return label[:-3] if label.endswith("_64") else label


def screen_record(lq, screen=None):
    """the screening's stock-flux record of the case (h_RK3, m0): complete, else refused"""
    screen = screen or os.environ.get(ENV_SCREEN)
    if not screen:
        raise Refused("%s is not set (the screening OUT)" % ENV_SCREEN)
    p = os.path.join(screen, "json", "lq_%s_stock.json" % lq)
    try:
        r = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        raise Refused("%s: no readable screening record %s" % (lq, p))
    if not r.get("complete") or not r.get("m0") or not r.get("h_rk3"):
        raise Refused("%s: the screening record %s is not complete (m0 / h_RK3)" % (lq, p))
    return r, p


def config(lq, screen=None):
    r, p = screen_record(lq, screen)
    m0, h = int(r["m0"]), float(r["h_rk3"])
    W = WIN_M0 * m0
    return dict(window=W, rungs=tuple(RUNGS), words="new low-q case %s: %s" % (lq, LC.CASES[lq]["name"]),
                dt=tuple(W * h / N for N in RUNGS), h_rk3=h, m0=m0, screen_record=p, lq=lq,
                rule="window = %d m0 h_RK3, m0 = %d (screening: acoustic CFL 0.04 per step at u(0)); rungs N %s" % (
                    WIN_M0, m0, list(RUNGS)))


def passing(env=None):
    v = (env if env is not None else os.environ.get(ENV_CASES, "")).strip()
    out = [x for x in (s.strip() for s in v.split(",")) if x]
    bad = [x for x in out if x not in LC.CASES]
    if bad or not out:
        raise Refused("%s must list passing screening cases from %s (got %r)" % (ENV_CASES, sorted(LC.CASES), v))
    return out


def root():
    r = os.environ.get(ENV_ROOT)
    if not r:
        raise Refused("%s is not set" % ENV_ROOT)
    return r


def stock_dir(label):
    return os.path.join(root(), "stock_ref", label)


def register(cases, screen=None):
    """foc / lowq registries: the new cases added, every other case removed (scope)"""
    for lq in cases:
        cfg = config(lq, screen)
        lab = LABEL % lq
        _CFG[lab] = cfg
        Q.CASES[lab] = dict(window=cfg["window"], rungs=cfg["rungs"], words=cfg["words"], dt=cfg["dt"],
                            h_rk3=cfg["h_rk3"])
    keep = set(_CFG)
    for reg in (F.LOWQ, F.ALL, F.HIGHQ, F.PART_OF):       # lowq's own table keeps its cases (the stock gate's H1_64)
        for k in [k for k in reg if k not in keep]:
            reg.pop(k)
    for lab in keep:
        F.LOWQ[lab] = dict(Q.CASES[lab])
        F.ALL[lab] = dict(Q.CASES[lab])
        F.PART_OF[lab] = "lowq"
    if sorted(F.ALL) != sorted(keep):
        raise Refused("scope: foc's cases are %s, not %s" % (sorted(F.ALL), sorted(keep)))


# ------------------------------------------------------------------------------------------------ the case
class _R31Lite:
    """stand-in for the E31 runner handle: the scheme norm and the stock-reference folder only"""

    def __init__(self, cx, label):
        self.Z = types.SimpleNamespace(S6=types.SimpleNamespace(Norm=cx.S6.Norm))
        self.label = label
        self.RES = None
        self.note = "new low-q case (lq_cases.py analytic start): no E31 runner; stock reference built by lqc stockref"

    def ref_path(self, name, c):
        if name != self.label or abs(c - round(c)) > 1e-9:
            return None
        p = os.path.join(stock_dir(name), "h4_%06d.npy" % int(round(c)))
        return p if os.path.exists(p) else None

    def ref_key(self, name):
        return None


def build_case(label, cend=None):
    import jax
    jax.config.update("jax_enable_x64", True)
    cfg = _CFG[label]
    cs = LC.build(cfg["lq"], os.path.join(root(), "setup"), N=64)
    h = float(cs.h)
    if abs(h - cfg["h_rk3"]) > H_TOL * cfg["h_rk3"]:
        raise Refused("%s: h_RK3 %r differs from the screening record's %r by more than %g (relative)" % (
            label, h, cfg["h_rk3"], H_TOL))
    for reg in (Q.CASES, F.LOWQ, F.ALL):                 # the built value (sfc.ref checks 1e-15 against it)
        reg[label]["h_rk3"] = h
    u0chk = LC.check_u0(cs)                              # JAX-Fluids' u0 vs the numpy IC (cs.name = the lq name here)
    if u0chk["max"] > 1e-12:
        raise Refused("%s: u(0) differs from the IC formula by %.3g" % (label, u0chk["max"]))
    cs.name = label
    cs.spec = dict(M=[cfg["window"] / float(N) for N in cfg["rungs"][:2]], cend=float(cend or cfg["window"]),
                   start="ramp4", name=cfg["words"])
    cs.R31 = _R31Lite(cs.cx, label)
    cs.info = dict(cs.info, h_rk3=h, t0=float(cs.t0), dx=cs.dx, N=64, label=label, lq=cfg["lq"],
                   h_rk3_screening=cfg["h_rk3"], rule=cfg["rule"], context_note=cs.R31.note,
                   u0_vs_numpy_ic=u0chk)
    return cs


def case_of_x(name, cend=None):
    import nnj as NJ
    if name not in _CFG:
        return _ORIG["case_of"](name, cend)
    if name not in NJ._CASE:
        if NJ._CASE:
            raise RuntimeError("one case per process: have %s, asked %s" % (list(NJ._CASE), name))
        NJ._CASE[name] = build_case(name, cend)
    return NJ._CASE[name]


def refs_json_check_x(case):
    if getattr(case, "name", None) in _CFG:
        return dict(path=None, note=case.R31.note)
    return _ORIG["refs_json_check"](case)


def wire(cases=None, screen=None):
    if _ORIG:
        return
    import nnj as NJ                                    # FIRST (no jax before it)
    register(cases if cases is not None else passing(), screen)
    for lab in _CFG:
        H.BASE_DIRS[lab] = stock_dir(lab)
    _ORIG.update(case_of=NJ.case_of, refs_json_check=H.refs_json_check)
    NJ.case_of = case_of_x                              # under sfc's own wrapper (sfc.patch captures this one)
    H.refs_json_check = refs_json_check_x


# ------------------------------------------------------------------------------------------------ stages
def stockref(label):
    """the production-flux RK3 h/4 trajectory over the window from u(0): c 0 (= u0), every GRID_EVERY, T"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    import nnj as NJ
    d = stock_dir(label)
    fin = os.path.join(d, "stockref.json")
    if os.path.exists(fin) and json.load(open(fin)).get("complete"):
        say("stockref %s: done" % label)
        return 0
    case = NJ.case_of(label)
    rsol = case.cx.ops.RC.ss.convective_flux_solver.riemann_solver
    if getattr(rsol, "_sfc_d", None) is not None or getattr(rsol, "_sfc_alpha0", None) is not None:
        raise Refused("%s: the stock reference needs the production flux (a smooth flux is installed)" % label)
    W = int(_CFG[label]["window"])
    grid = set(S.grid_of(W))
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    H._save_npy(os.path.join(d, "h4_%06d.npy" % 0), case.u0)
    t1 = time.perf_counter()
    u = case.u0
    for c in range(1, W + 1):
        for _ in range(S.SUB_REF):
            u = step(u, case.h / S.SUB_REF)
        if c in grid:
            if not bool(jnp.all(jnp.isfinite(u))):
                raise Refused("%s: the production-flux trajectory is non-finite at c %d" % (label, c))
            H._save_npy(os.path.join(d, "h4_%06d.npy" % c), u)
    jax.block_until_ready(u)
    a0 = np.load(os.path.join(d, "h4_%06d.npy" % 0))
    if not np.array_equal(a0, np.asarray(case.u0)):
        raise Refused("%s: the saved c 0 file is not u0" % label)
    H.wjson(fin, dict(case=label, window=W, grid=sorted(grid | {0}), h_rk3=float(case.h), sub=S.SUB_REF,
                      rule="RK3 (integrators/baseline/rk3.make_rk3) at h_RK3/%d from u(0) under the PRODUCTION flux; "
                           "the states the sfc ref stage samples for alpha0" % S.SUB_REF,
                      wall_s=time.perf_counter() - t1, files={str(c): H.sha256_file(os.path.join(
                          d, "h4_%06d.npy" % c)) for c in sorted(grid | {0})}, info=case.info,
                      code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"), complete=True))
    say("stockref %s: %d h_RK3 in %.0f s" % (label, W, time.perf_counter() - t1))
    return 0


def prices(label, price_root):
    """the L40S price table of the new case (production f at u(0)); skipped when it exists"""
    from integrators.tools import prices3d as PZ, ledger3d as LG
    import c3d
    import nnj as NJ
    gpu = PZ.gpu_model()
    path = LG.price_table_path(price_root, label, 64, gpu)
    if os.path.exists(path):
        say("prices %s: table %s exists" % (label, path))
        return 0
    case = NJ.case_of(label)
    fl = NJ.fields_of(case)
    rg = _CFG[label]["rungs"]
    dt = _CFG[label]["window"] * float(case.h) / rg[len(rg) // 2]
    extra = c3d.price_extras(dict(prob=case.prob, u0=case.u0, fields=fl, dt=dt, h_rk3=float(case.h)), [])
    p, res = PZ.build_price_table(case.prob, case.u0, dt, label, 64, price_root, fields=fl, extra=extra,
                                  note="combined_3d lqc: new low-q case %s, production f at u(0), dt = middle rung" % label,
                                  state=dict(t=float(case.t0), rule="u(0), the analytic start"))
    say("prices %s: table %s (f %.4g s)" % (label, p, res.get("f", float("nan"))))
    return 0


def caselist():
    for c in F.ALL:
        print("%s %d %s" % (c, F.win_of(c), ",".join(str(n) for n in F.ALL[c]["rungs"])))
    return 0


def _arg(argv, k):
    for i, x in enumerate(argv):
        if x == k and i + 1 < len(argv):
            return argv[i + 1]
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else None
    try:
        wire()
        if cmd == "caselist":
            return caselist()
        if cmd == "report":
            import sfc_report as SR
            return SR.main(argv[1:])
        if cmd in ("stockref", "prices", "ref"):
            c = _arg(argv, "--case")
            if c not in _CFG:
                raise Refused("--case %s is not a passing new case %s" % (c, sorted(_CFG)))
            if cmd == "prices":
                pr = _arg(argv, "--price-root")
                if not pr:
                    raise Refused("prices needs --price-root")
                return prices(c, pr)
            rc = stockref(c)
            if rc or cmd == "stockref":
                return rc
        return S.main(argv)
    except (Refused, S.Refused, F.Refused, H.Refused, Q.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
