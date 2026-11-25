"""lk_chain.py -- the Lecoanet slab cases (N x 2N x 5, dz = 4 dx, K = chi rho, mu = nu rho, x-y multigrid) wired into the
SAME production chain as the 3-D TGV sweep and the six KH conductions (cs16 build -> sfc / cs_ltj reference -> V2 table
-> locked HERM via bn_lock_run -> cmp20 comparators -> hl_price10i / hl_price10kb -> delivery).  ADDITIVE: no existing
file changes.  Every child process is launched through `lk_chain.py entry SCRIPT ARGS` (bn_khk.entry's pattern): an
import hook registers the slab labels IN MEMORY in the modules that hold the cubic / T^3 assumptions, right after each
module's own body ran:
  cs_case   CASES[<label>] = {flow 'LKH', kappa0 = chi, N, lk}; FLOWS['LKH'] (t0 2.0, T_phys 1.0: W = round(1 / h_RK3));
            hf_fraction -> the anisotropic one (lk_patch.hf_fraction, |k| > (24/64) / dx_x; the cube unchanged)
  ljc       _make_ctx(label) -> lk_ctx.make_ctx(N, chi, flux 'hllc' = the production f) after checking the setup files
            == lk_phys.case_json / the KH numerical setup; ic_rel_diff -> Eq. 8 on the slab's cell centres (any shape);
            _case -> case.N = N (the x cells; ljc pins 64); check_start -> T = p / (rho R) with the slab's R = 1 recorded
  cs        QRUNGS['LKH'] = QRUNGS['KH'] (the V2 table's three HERMES dts: the KH six's rule)
  cost3d    grid_of unchanged: the labels END in _<N> (LKHc<chi>_<N>), so the trailing-digit parse gives N everywhere;
            cells_of(label) = N x 2N x 5 is lk_chain's (records)
The slab's numerics (transport patch, LKScalar, x-y MG) are installed by lk_ctx.make_ctx -> lk_patch.install_all in the
process that builds the case, BEFORE any operator exists, for every method alike.  Each child writes
RUN/identity/<task>.json at exit (lk_patch.summary(), slab shape, dx, transport law, MG mode + x3 sha, smooth-flux d when
installed): the machine check `identity_check` asserts they agree across ALL methods and runs.
Labels: LKHc<chi>_<N> (e.g. LKHc2em05_128); lk_phys.label(N, chi) recorded beside it.
Case build (`setup`, = cs_case.setup's record format, so ljc.wire / config_of / build_case read it unchanged): the
paper's u(0) (Eq. 8, checked against numpy to 1e-12), RK3 from t = 0 to t0 = 2.0 by cs_case.spinup_adaptive UNCHANGED
(production f, v2 step 0.9 sqrt(3) / |lambda|, re-measured every 1000 steps, resumable) under cs_spinguard2's absolute
high-k guard (5e-2, the KH rule), h_RK3 = 0.9 x 2.51 / |lambda_max| at t0 (ljc._ctx_at), W = round(1.0 / h_RK3)
(ljc.window_rule), rungs / heat numbers by ljc's rules with kappa = K / (rho c_v) = chi / c_v (c_v = R / (gamma - 1),
R = 1).  The smooth flux, warm-up (48 h_RK3) and reference come after, in sfc's ref stage, unchanged.
    <jax py> -B lk_chain.py entry SCRIPT [ARGS...]
    <jax py> -B lk_chain.py setup --case LABEL --root R
    python -B lk_chain.py labels | identity --out RUN"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
ME = os.path.abspath(__file__)
if HERE not in sys.path:
    sys.path.insert(1, HERE)
import lk_phys as PH  # noqa: E402

FLOW = "LKH"
T0 = 2.0
T_PHYS = 1.0
CV = PH.PAPER["R"] / (PH.PAPER["gamma"] - 1.0)
IDENTITY_KEYS = ("norm", "shape_rule", "dz_over_dx", "dy_over_dx", "transport", "scalar", "mg", "flux_kind", "nu", "R", "gamma")
STATE = {"installed": set(), "identity": None}


def chi_tag(chi):
    return ("%.0e" % float(chi)).replace("-0", "m").replace("+0", "p").replace("-", "m")


def label(N, chi):
    """LKHc<chi>_<N>: the trailing _<N> is what cost3d.grid_of / every trailing-digit parse reads (= the x cells)"""
    return "LKHc%s_%d" % (chi_tag(chi), int(N))


def all_cases(grids=PH.GRIDS_SWEEP, chis=PH.CHIS):
    out = {}
    for N in grids:
        for c in chis:
            out[label(N, c)] = dict(flow=FLOW, kappa0=float(c), chi=float(c), N=int(N), lk=True,
                                    lk_phys_label=PH.label(N, c))
    return out


def extra_cases():
    """laptop tests only: LK_CHAIN_TEST_GRIDS = '16,32' adds those grids (every chi); refused inside Slurm"""
    v = os.environ.get("LK_CHAIN_TEST_GRIDS")
    if not v:
        return {}
    if os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("lk_chain: LK_CHAIN_TEST_GRIDS is a laptop-test switch; refused inside Slurm")
    return all_cases(tuple(int(x) for x in v.split(",")))


def cases():
    c = all_cases()
    c.update(extra_cases())
    return c


def case_of_label(lab):
    c = cases().get(lab)
    if c is None:
        raise KeyError("lk_chain: %s is not a slab label" % lab)
    return c


def is_lk(lab):
    return str(lab).startswith("LKHc") and lab in cases()


def cells_of(lab):
    N = case_of_label(lab)["N"]
    return N * 2 * N * PH.NZ


def say(m):
    print("[lk_chain %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ------------------------------------------------------------------------------------------------ registrations
def reg_cs_case(CC):
    for lab, c in cases().items():
        old = CC.CASES.get(lab)
        if old is not None and not old.get("lk"):
            raise SystemExit("lk_chain: %s already registered as %s" % (lab, old))
        CC.CASES[lab] = dict(c)
    KH = CC.FLOWS["KH"]
    CC.FLOWS[FLOW] = dict(rel=KH["rel"], case=None, t0=T0, win=1, h_parent=T_PHYS, kappa_parent=None,
                          parent="Lecoanet et al. 2016 (MNRAS 455:4274) Re 1e5, drho 0, slab N x 2N x 5",
                          kappas=tuple(PH.CHIS), words="Lecoanet 2016 KH slab (Re 1e5, K = chi rho), chi %r")
    if not getattr(CC.hf_fraction, "_lk", False):
        h0 = CC.hf_fraction

        def hf_fraction(u, np, kcut=24):
            a = np.asarray(u)
            n = a.shape[-3:]
            if n[0] == n[1] == n[2]:
                return h0(u, np, kcut)
            import lk_patch as LP
            return LP.hf_fraction(a, np, dx=PH.dx_of(int(n[0])), kcut_frac=float(kcut) / 64.0)
        hf_fraction._lk = True
        CC.hf_fraction = hf_fraction
    STATE["installed"].add("cs_case")


def reg_cs(CSM):
    CSM.QRUNGS.setdefault(FLOW, CSM.QRUNGS["KH"])
    STATE["installed"].add("cs")


def _case_files_ok(d, N, chi):
    """the setup files under d == the slab case JSON (lk_phys) and the KH numerical setup (+ upwind-5 swap at build)"""
    import lk_ctx as LC
    want = PH.strip_lk(PH.case_json(N, chi))
    have = json.load(open(os.path.join(d, "case.json")))
    num = json.load(open(os.path.join(d, "numerical_setup.json")))
    if json.dumps(have, sort_keys=True) != json.dumps(want, sort_keys=True):
        raise RuntimeError("lk_chain: %s/case.json != lk_phys.case_json(%d, %r)" % (d, N, chi))
    if json.dumps(num, sort_keys=True) != json.dumps(json.load(open(LC.KH_NUM)), sort_keys=True):
        raise RuntimeError("lk_chain: %s/numerical_setup.json != the KH parent's" % d)
    return True


class S6Slab(object):
    """e6_scheme for the slab with ONE change, the scheme norm: e6_scheme.Norm's own zero-field rule (scale 0 -> 1) also
    for the z momentum, which is zero by symmetry (z-uniform state, w = 0, no z forcing) but carries round-off (~5e-16 at
    the spun-up start, measured) that Norm's per-field max scaling would weight by ~1e15.  Every scheme norm of the case
    (the Prob3D weights the HERM / ARK solves use, the reference self-convergence, the run errors) reads cx.S6.Norm /
    cx.norm_weights, so it holds for every method alike; the norm's z-momentum scale is recorded as SYMMETRY_ZERO."""
    SYMMETRY_ZERO = (3,)
    rule = ("scheme norm = e6_scheme.Norm with the z momentum (field 3) taken as a zero field (scale 1, Norm's own rule "
            "for s = 0): it is zero by symmetry on the z-uniform slab; its round-off is not a scale")

    def __init__(self, S6):
        self._S6 = S6
        base = S6.Norm
        sym = self.SYMMETRY_ZERO

        class Norm(base):
            def __init__(self, un):
                import jax.numpy as jnp
                u = jnp.asarray(un)
                for i in sym:
                    u = u.at[i].set(0.0)
                base.__init__(self, u)
                self.symmetry_zero_fields = list(sym)
        self.Norm = Norm

    def __getattr__(self, k):
        return getattr(self._S6, k)


def slab_norm(cx):
    """cx.S6 -> S6Slab(cx.S6) and cx.norm_weights from it (idempotent)"""
    if not isinstance(cx.S6, S6Slab):
        cx.S6 = S6Slab(cx.S6)
    cx.norm_weights = cx.S6.Norm(cx.S.u).w
    cx.info = dict(cx.info, scheme_norm=S6Slab.rule)
    return cx


def lk_make_ctx(name, d=None, flux="hllc"):
    """the slab context at u(0), t 0 (production f unless flux 'smooth'); records the identity of this process"""
    import lk_ctx as LC
    c = case_of_label(name)
    if d is not None:
        _case_files_ok(d, c["N"], c["chi"])
    cx = LC.make_ctx(c["N"], c["chi"], flux=flux)
    cx.case_name = name
    cx.info = dict(cx.info, chain_label=name, lk_phys_label=c["lk_phys_label"])
    slab_norm(cx)
    record_identity(cx)
    return cx


def reg_ljc(L):
    if "ljc" in STATE["installed"]:
        return
    mk0, ic0, case0, cs0, at0 = L._make_ctx, L.ic_rel_diff, L._case, L.check_start, L._ctx_at

    def _ctx_at(cx, u, t, h_pin=None):
        out = at0(cx, u, t, h_pin)
        if is_lk(getattr(cx, "case_name", None)):
            out.chi = cx.chi
            slab_norm(out)
        return out

    def _make_ctx(name, d, family, words, heater):
        if is_lk(name):
            if heater:
                raise L.Refused("%s: the slab has no heater" % name)
            return lk_make_ctx(name, d)
        return mk0(name, d, family, words, heater)

    def ic_rel_diff(u, case, N=L.N_GRID):
        import numpy as np
        a = np.asarray(u, dtype=np.float64)
        n = a.shape[1:]
        if n[0] == n[1] == n[2]:
            return ic0(u, case, N)
        dom = case["domain"]
        xs = []
        for ax, m in zip(("x", "y", "z"), n):
            lo, hi = (float(v) for v in dom[ax]["range"])
            assert int(dom[ax]["cells"]) == m, (ax, dom[ax], n)
            xs.append(lo + (np.arange(m) + 0.5) * (hi - lo) / m)
        x, y, z = np.meshgrid(*xs, indexing="ij")
        ic = case["initial_condition"]
        prim = {}
        for k in ("rho", "u", "v", "w", "p"):
            v = ic[k]
            prim[k] = np.broadcast_to(eval(v, {"jnp": np})(x, y, z) if isinstance(v, str) else float(v) + 0.0 * x,
                                      x.shape).astype(np.float64)
        ref = L.conserved(prim)
        out = {}
        for i, f in enumerate(("rho", "rho_u", "rho_v", "rho_w", "E")):
            nn = float(np.linalg.norm(ref[i]))
            dd = float(np.linalg.norm(a[i] - ref[i]))
            out[f] = dd / nn if nn > 0 else dd
        out["max"] = max(out.values())
        out["grid"] = "slab %s (lk_chain: Eq. 8 strings at the slab cell centres)" % (list(n),)
        return out

    def _case(label_, cx, u0, t0, sdir, rec_like, cend=None):
        cs = case0(label_, cx, u0, t0, sdir, rec_like, cend)
        if is_lk(label_):
            N = case_of_label(label_)["N"]
            cs.N = N
            cs.info.update(N=N, shape=list(PH.shape_of(N)), cells=cells_of(label_),
                           context="lk_chain: lk_ctx.make_ctx (slab N x 2N x 5, K = chi rho, x-y MG) via ljc")
        return cs

    def check_start(u, what):
        out = cs0(u, what)
        import numpy as np
        a = np.asarray(u, dtype=np.float64)
        if a.shape[1] != a.shape[3]:
            rho, _vel, p, _T = L.primitives(a)
            T = p / (rho * PH.PAPER["R"])
            out.update(T_min=float(T.min()), T_max=float(T.max()),
                       T_note="slab: T = p / (rho R), R = %r (ljc's RGAS %r not used)" % (PH.PAPER["R"], L.RGAS))
        return out
    pr0 = L.prices

    def prices(label_, price_root):
        """ljc.prices names / records its table by the module's N_GRID (64): for a slab label, N for this call"""
        if not is_lk(label_):
            return pr0(label_, price_root)
        g0 = L.N_GRID
        L.N_GRID = case_of_label(label_)["N"]
        try:
            return pr0(label_, price_root)
        finally:
            L.N_GRID = g0
    L._make_ctx, L.ic_rel_diff, L._case, L.check_start, L._ctx_at = _make_ctx, ic_rel_diff, _case, check_start, _ctx_at
    L.prices = prices
    STATE["installed"].add("ljc")


def reg_cmp20(CM):
    """cmp20's absolute instability guard (field max|u| > 10 x its start value) on the slab: the z momentum is zero by
    symmetry and starts at round-off (~5e-16), so ANY round-off growth (e.g. from the ARK GMRES iterates) trips it -- a
    false BREAK.  Its start value is taken by the scheme norm's rule for that field (S6Slab: a zero field has scale 1);
    every other field and the density / pressure checks unchanged.  Applies to every comparator alike (one guard)"""
    if "cmp20_cmp" in STATE["installed"]:
        return
    g0 = CM.install_abs_guard

    def install_abs_guard():
        g0()
        import ltj
        if getattr(ltj.Monitor, "_lk_slab_ref", False):
            return
        o = ltj.Monitor.observe

        def observe(self, t, u, extra=None):
            if not hasattr(self, "_cmp20_ref") and getattr(u, "ndim", 0) == 4 and u.shape[1] != u.shape[3]:
                import numpy as np
                m = np.asarray(np.max(np.abs(np.asarray(u).reshape(u.shape[0], -1)), axis=1))
                for i in S6Slab.SYMMETRY_ZERO:
                    m[i] = max(float(m[i]), 1.0)
                self._cmp20_ref = m
                CM.GUARD["lk_slab_ref"] = dict(ref=[float(x) for x in m], rule=reg_cmp20.__doc__.split(";")[0])
            return o(self, t, u, extra)
        ltj.Monitor.observe = observe
        ltj.Monitor._lk_slab_ref = True
    CM.install_abs_guard = install_abs_guard
    STATE["installed"].add("cmp20_cmp")


POST = {"cs_case": reg_cs_case, "ljc": reg_ljc, "cs": reg_cs, "cmp20_cmp": reg_cmp20}


class _PostHook(object):
    """meta-path finder: each module of POST is loaded by the normal finders and its registration runs right after its
    body (sys.path / import order as `python SCRIPT`); modules already imported are registered at once"""

    _busy = None

    def find_spec(self, name, path=None, target=None):
        if name not in POST or name in STATE["installed"] or self._busy == name:
            return None
        import importlib.util
        self._busy = name
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy = None
        if spec is None or spec.loader is None:
            return spec
        ex0, fn = spec.loader.exec_module, POST[name]

        def exec_module(mod):
            ex0(mod)
            fn(mod)
        spec.loader.exec_module = exec_module
        return spec


def install_hooks():
    for n, fn in POST.items():
        if n in sys.modules and n not in STATE["installed"]:
            fn(sys.modules[n])
    if not any(isinstance(h, _PostHook) for h in sys.meta_path):
        sys.meta_path.insert(0, _PostHook())


def slab_price_keys(N):
    """the V2 pricers' state-size keys on the slab: hl_v2price.AXPY_N / NORM_N and wp_report's ALIAS / BOOKKEEPING name
    the 64^3 state length (5 x 64^3 = 1310720) as constants; the slab's state has 5 x N x 2N x 5 entries.  The slab key is
    set (hl_v2price) / ADDED beside the cube's (wp_report), in this process only; returns the record"""
    n = 5 * int(N) * 2 * int(N) * PH.NZ
    out = dict(n=n, rule="state-length keys axpy[n=%d] / norm[n=%d] (5 x N x 2N x 5) in place of the 64^3 ones" % (n, n))
    import hl_v2price as V
    out["hl_v2price_before"] = (V.AXPY_N, V.NORM_N)
    V.AXPY_N, V.NORM_N = "axpy[n=%d]" % n, "norm[n=%d]" % n
    import wp_report as WR
    WR.ALIAS = dict(WR.ALIAS, **{"fdnorm[n=%d]" % n: "norm[n=%d]" % n})
    if "norm[n=%d]" % n not in WR.BOOKKEEPING:
        WR.BOOKKEEPING = tuple(WR.BOOKKEEPING) + ("norm[n=%d]" % n,)
    STATE["price_keys"] = out
    return out


# ------------------------------------------------------------------------------------------------ identity records
def record_identity(cx):
    import lk_patch as LP
    sm = LP.summary()
    dx = [float(x) for x in cx.ops.sc.dx]
    STATE["identity"] = dict(
        case=cx.case_name, N=int(cx.N), chi=float(cx.chi), shape=list(cx.S.u.shape[1:]),
        shape_rule="N x 2N x %d" % PH.NZ, shape_ok=list(cx.S.u.shape[1:]) == list(PH.shape_of(cx.N)),
        dx=dx, dz_over_dx=dx[2] / dx[0], dy_over_dx=dx[1] / dx[0],
        transport=(sm.get("transport") or {}).get("law"), nu=(sm.get("transport") or {}).get("nu"),
        chi_transport=(sm.get("transport") or {}).get("chi"), scalar=(sm.get("scalar") or {}).get("rule"),
        mg=dict(mode=(sm.get("mg") or {}).get("mode"), x3_sha_ok=(sm.get("mg") or {}).get("x3_sha_ok")),
        flux_kind=cx.info.get("flux"), norm=cx.info.get("scheme_norm"), R=PH.PAPER["R"], gamma=PH.PAPER["gamma"], pid=os.getpid(),
        task=os.environ.get("LK_TASK"), script=os.path.basename(sys.argv[0] if sys.argv else "?"))
    return STATE["identity"]


def _write_identity():
    out = os.environ.get("LK_IDENTITY_DIR")
    rec = STATE["identity"]
    if rec is not None:
        rec["tree_guard"] = STATE.get("tree")
    if not (out and rec):
        return
    try:
        nnj = sys.modules.get("nnj")
        cs = getattr(nnj, "_CASE", {}).get(rec["case"]) if nnj is not None else None
        s = getattr(cs, "sfc", None) if cs is not None else None
        if s:
            rec["smooth_flux_d"] = s.get("d_repr")
    except Exception:                                           # noqa: BLE001  record only
        pass
    os.makedirs(out, exist_ok=True)
    tag = (os.environ.get("LK_TASK") or "pid%d" % os.getpid()).replace(":", "_").replace("/", "_")
    p = os.path.join(out, "%s.json" % tag)
    with open(p + ".tmp", "w") as fh:
        json.dump(dict(rec, utc=time.strftime("%FT%TZ", time.gmtime())), fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def identity_check(idir):
    """the machine check: every identity record (one per child that built a slab case) has the slab shape N x 2N x 5,
    dz / dx = 4, dy / dx = 1, the transport law mu = nu rho / K = chi rho with nu = 2e-5 and chi = the label's, the
    LKScalar, the x-y MG on the locked x3 file, the production flux at build, R 1, gamma 5/3 -- and the
    method-independent fields are identical across all records; the smooth-flux d is one number per case"""
    recs = []
    for f in sorted(os.listdir(idir)) if os.path.isdir(idir) else []:
        if f.endswith(".json"):
            try:
                recs.append(json.load(open(os.path.join(idir, f))))
            except ValueError:
                recs.append(dict(file=f, unreadable=True))
    bad = []
    for r in recs:
        why = []
        if r.get("unreadable"):
            why.append("unreadable")
        else:
            c = cases().get(r.get("case")) or {}
            if not r.get("shape_ok") or list(r.get("shape") or []) != list(PH.shape_of(c.get("N", -1))):
                why.append("shape %s" % r.get("shape"))
            if abs(float(r.get("dz_over_dx") or 0) - PH.DZ_FAC) > 1e-12 or abs(float(r.get("dy_over_dx") or 0) - 1) > 1e-12:
                why.append("dz/dx %s dy/dx %s" % (r.get("dz_over_dx"), r.get("dy_over_dx")))
            if r.get("nu") != PH.NU or r.get("chi_transport") != c.get("chi") or r.get("chi") != c.get("chi"):
                why.append("nu / chi %s %s vs %s" % (r.get("nu"), r.get("chi_transport"), c.get("chi")))
            if (r.get("mg") or {}).get("mode") != "xy" or not (r.get("mg") or {}).get("x3_sha_ok"):
                why.append("mg %s" % r.get("mg"))
            if r.get("flux_kind") != "hllc":
                why.append("built on flux %s (the production f is required at build)" % r.get("flux_kind"))
        if why:
            bad.append(dict(task=r.get("task"), case=r.get("case"), why=why))
    ref = {k: recs[0].get(k) for k in IDENTITY_KEYS} if recs else {}
    diff = [dict(task=r.get("task"), key=k, have=r.get(k), want=ref[k]) for r in recs for k in IDENTITY_KEYS
            if r.get(k) != ref[k]]
    by_case = {}
    for r in recs:
        if r.get("smooth_flux_d") is not None:
            by_case.setdefault(r["case"], set()).add(r["smooth_flux_d"])
    d_multi = {c: sorted(v) for c, v in by_case.items() if len(v) > 1}
    return dict(n=len(recs), bad=bad, differ=diff, smooth_flux_d_differs=d_multi, common=ref,
                tasks=sorted(str(r.get("task")) for r in recs),
                ok=bool(recs) and not bad and not diff and not d_multi,
                rule="every child that built a slab case wrote one record (lk_chain.record_identity); slab shape, "
                     "dz / dx = %d, transport law, LKScalar, x-y MG (x3 sha), production flux at build, nu, R, gamma "
                     "identical across all methods; the smooth-flux d one number per case" % PH.DZ_FAC)


# ------------------------------------------------------------------------------------------------ the stamped tree
TREE_MODS = ("integrators", "integrators.scheme", "integrators.scheme.hermlocked", "integrators.scheme.rhem3")


def tree_root():
    """the stamped tree every child must import from: S5_CODE_ROOT (the job's deployed tree) else this file's tree"""
    return os.path.realpath(os.environ.get("S5_CODE_ROOT") or SI)


def tree_first():
    """this tree FIRST on sys.path, duplicates removed (cs_case's / ljc's rule): job 30414884 -- the ORCD venv's
    jax_fvm_parent.pth puts the HOME checkout on sys.path, and lk_herm_arm resolved `integrators` from it"""
    while SI in sys.path:
        sys.path.remove(SI)
    sys.path.insert(0, SI)


def tree_check(names=TREE_MODS, require=()):
    """[(module, file)] of every loaded module of `names` whose file is NOT under tree_root() (+ required ones not
    loaded); [] = clean"""
    root = tree_root()
    bad = []
    for n in names:
        m = sys.modules.get(n)
        if m is None:
            if n in require:
                bad.append((n, "not loaded"))
            continue
        f = os.path.realpath(getattr(m, "__file__", "") or "")
        if not f.startswith(root + os.sep):
            bad.append((n, f))
    return bad


def tree_guard(stage, require=()):
    """refuse (rc 7) when a tree module comes from outside the stamped tree; recorded in the identity record"""
    bad = tree_check(require=require)
    STATE.setdefault("tree", []).append(dict(stage=stage, root=tree_root(), bad=bad))
    if bad:
        print("[lk_chain] TREE GUARD (%s): modules outside the stamped tree %s: %s -- refused (rc 7)" % (
            stage, tree_root(), bad), flush=True)
    return not bad


# ------------------------------------------------------------------------------------------------ child entry
def force_x64():
    """float64 in EVERY chain child (job 30355373, V_2: the ORCD job has no JAX_ENABLE_X64; the laptop wrappers had it):
    before jax is imported, JAX_ENABLE_X64=1 (jax reads it at import -- no jax import here: nnj asserts that jax is not
    imported before it); if jax is already imported, switched on explicitly (lk_ctx.enable_x64's rule).  Recorded."""
    was = os.environ.get("JAX_ENABLE_X64")
    os.environ["JAX_ENABLE_X64"] = "1"
    if "jax" in sys.modules:
        sys.modules["jax"].config.update("jax_enable_x64", True)
    STATE["x64"] = dict(env_before=was, jax_imported_before="jax" in sys.modules)
    return STATE["x64"]


def entry(argv):
    import atexit
    import runpy
    force_x64()
    if BNV not in sys.path:
        sys.path.insert(1, BNV)
    import bn_khk as BK                                      # fresh_dir / final_mark (pure python, env driven)
    script = os.path.abspath(argv[0])
    sys.argv = [script] + list(argv[1:])
    sys.path[0] = os.path.dirname(script)
    if HERE not in sys.path:
        sys.path.append(HERE)
    install_hooks()
    atexit.register(_write_identity)
    tree_first()
    import integrators  # noqa: F401  (light: reads VERSION) -- resolved from the stamped tree, checked
    import integrators.scheme  # noqa: F401
    if not tree_guard("entry", require=("integrators", "integrators.scheme")):
        return 7
    BK.fresh_dir()
    rc = 0
    try:
        mod = os.path.basename(script)[:-3]
        if mod in POST:                              # a hooked module run as a script: imported under its own name
            import importlib                         # (so the registration applies to it), then its main(), as
            rc = importlib.import_module(mod).main()  # its `if __name__ == "__main__": sys.exit(main())` does
            raise SystemExit(rc)
        runpy.run_path(script, run_name="__main__")
    except SystemExit as ex:
        rc = ex.code if isinstance(ex.code, int) else (0 if ex.code is None else 1)
    if not tree_guard("exit"):                      # hermlocked / rhem3 as loaded by the script
        rc = 7
    BK.final_mark(rc, os.path.basename(script))
    return rc


# ------------------------------------------------------------------------------------------------ the case build
def dry_opts():
    """cs_case.dry_opts (CS_DRY_T0_H / CS_DRY_W): laptop tests only here (refused inside Slurm)"""
    import cs_case as CC
    d = CC.dry_opts()
    if d and os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("lk_chain: CS_DRY_T0_H / CS_DRY_W are laptop-test switches; refused inside Slurm")
    return d


def setup(lab, root):
    """the slab case build in cs_case.setup's record format (see the header)"""
    for d in (CS16, os.path.join(S5, "lean_two_jobs", "code")):
        if d not in sys.path:
            sys.path.insert(1, d)
    install_hooks()
    import cs_case as CC
    import cs_spinguard as G1
    import cs_spinguard2 as G2
    ljc = CC.ljc
    if not is_lk(lab):
        raise ljc.Refused("lk_chain setup: %s is not a slab label" % lab)
    CC.extend([lab])
    if ljc.record_complete(root, lab):
        say("setup %s: complete record exists, skip" % lab)
        return 0
    t1 = time.perf_counter()
    CC._stack()
    ljc._jax()
    c = case_of_label(lab)
    N, chi = c["N"], c["chi"]
    d = os.path.join(ljc.case_dir(root, lab), "setup")
    case = PH.strip_lk(PH.case_json(N, chi))
    import lk_ctx as LC
    num = json.load(open(LC.KH_NUM))
    files = ljc.write_setup_files(d, case, num)
    words = CC.FLOWS[FLOW]["words"] % float(chi)
    cx = ljc._make_ctx(lab, d, CC.FAMILY, words, heater=False)
    chk0 = ljc.check_start(cx.S.u, lab + " u(0)")
    icd = ljc.ic_rel_diff(cx.S.u, case)
    if not icd["max"] <= ljc.IC_TOL:
        raise ljc.Refused("%s: JAX-Fluids u(0) differs from the numpy IC by %.3g (> %g)" % (lab, icd["max"], ljc.IC_TOL))
    import lk_ctx as LCX
    h0 = float(cx.S.h_rk3) * ljc.H_FAC / LCX.H_FAC          # ljc's rule 0.9 x 2.51 / |lambda_max(J(u(0)))| (lk_ctx: sqrt 3)
    T0_ = T0
    dry = dry_opts()
    if dry:
        T0_ = dry["t0_h"] * h0
        w0 = ljc.window_rule
        ljc.window_rule = lambda T_phys, h, cap=None: dict(w0(T_phys, h, cap), W=dry["W"], T_window=dry["W"] * h,
                                                            ref_steps=4 * dry["W"], dry_shortened=True)
        rt0 = ljc.rung_table

        def rung_table_dry(W, h, acfl_per_dt, kappa_max_cv, dx):
            try:
                return rt0(W, h, acfl_per_dt, kappa_max_cv, dx)
            except ljc.Refused:
                Nr = max(3, int(W) // 20)
                dt = W * h / Nr
                rcv, rcp = ljc.heat_number(dt, kappa_max_cv, dx)
                return (Nr,), [dict(N=Nr, dt=dt, dt_over_h_rk3=W / float(Nr), acoustic_cfl=ljc.acfl(acfl_per_dt, dt),
                                    heat_r_cv=rcv, heat_r_cp=rcp, dry=True)]
        ljc.rung_table = rung_table_dry
        say("%s: DRY (t0 = %g h_RK3(u(0)), window %d h_RK3)" % (lab, dry["t0_h"], dry["W"]))
    say("%s: chi %r, h_RK3(u(0)) %.6g -> spin-up to t0 %r (adaptive v2, KH absolute high-k guard)" % (lab, chi, h0, T0_))
    G1.apply_override(root, lab)
    s0 = CC.spinup_adaptive                       # the unguarded original (G2.install wraps it with a KH-only switch)
    G2.install()
    G2.STATE.update(on=True, label=lab, dir=G1.spin_dir(root, lab), series=[])
    try:
        u, spin = s0(root, lab, cx, chi, T0_)
    finally:
        G2.STATE["on"] = False
    chk = ljc.check_start(u, lab + " spun-up start")
    cx2 = ljc._ctx_at(cx, u, T0_)
    k0 = ljc._kappa_max_cv
    ljc._kappa_max_cv = lambda uu, lam0: chi / CV           # kappa = K / (rho c_v) = chi / c_v (K = chi rho)
    try:
        nb = ljc._numbers(lab, cx2, u, None, W_rule=True)
    finally:
        ljc._kappa_max_cv = k0
    st = ljc._stiffness(cx2, u, nb["acfl_per_dt"])
    lam_final = ljc._power(cx2.ops._jC, u)
    ljc._print_numbers(lab, nb, extra=" [spun-up start t0 %r, chi %r; lambda_diff/lambda_ac %.4g]" % (
        T0_, chi, st["ratio_diff_over_ac"]))
    rec = dict(label=lab, flow=FLOW, words=words, kappa0=chi, kappa0_repr=repr(chi), chi=chi, N=N,
               shape=list(PH.shape_of(N)), cells=cells_of(lab), lk_phys_label=c["lk_phys_label"],
               kappa_parent=None, outside_net_training=True,
               h_rk3=nb["h"], h_rk3_repr=repr(nb["h"]), h_rk3_u0=h0, lambda_max=float(cx2.lambda_max),
               lambda_max_final_ops=lam_final, window=nb["window"]["W"], window_rule=nb["window"],
               rungs=list(nb["rungs"]), rung_table=nb["table"], t0=T0_, smax_start=nb["smax"],
               acfl_per_dt=nb["acfl_per_dt"], dx=nb["dx"], kappa_max_cv_start=nb["kappa_max_cv"],
               stiffness_start=st, spinup=spin,
               spin_guard=dict(rule="cs_spinguard2 absolute %g (the KH rule)" % G2.ABS_THR,
                               checks=len(G2.STATE["series"])),
               ic_checks=dict(start=chk, u0_ic=chk0, u0_vs_numpy_ic=icd, tol=ljc.IC_TOL),
               start=ljc._save_start(root, lab, u),
               setup=dict(files=files, parent=dict(paper=PH.PAPER, num=LC.KH_NUM), recon=cx.recon_info),
               start_rule=ljc.START_RULE, patches=cx.info.get("patches"), identity=STATE["identity"],
               interpretations=dict(start_rule="%s: the S5 cases' s5_run start rule" % ljc.START_RULE,
                                    window="T_phys = 1.0 (one turnover, t0 2 -> 3, lk_sweep); W = round(1 / h_RK3)",
                                    rung_cfls=ljc._interp("SHV_64")["rung_cfls"]),
               rules=dict(case="Lecoanet 2016 Eq. 8 (drho 0) on the slab N x 2N x 5, dz = 4 dx, nu = 2e-5, K = chi rho "
                               "(lk_phys / lk_patch)",
                          kappa0="chi FIXED per case (lk_phys.CHIS); kappa = chi / c_v",
                          start="ADAPTIVE spin-up t 0 -> %r (cs_case.spinup_adaptive, production f, under "
                                "cs_spinguard2's absolute guard); h_RK3 recomputed at the spun-up state" % T0_,
                          window="W = round(%r / h_RK3); 4 W > %g -> W = %d" % (T_PHYS, ljc.REF_CAP, ljc.REF_SHORT),
                          rungs=ljc.RUNG_WORDS,
                          heat="r_cv = dt kappa_max sum 1/dx^2, kappa = chi / c_v (K = chi rho); r_cp = r_cv / gamma"))
    rec.update(ljc._prov(t1))
    rec.update(complete=True, dry=bool(dry), dry_opts=dry or None)
    ljc.wjson(ljc.record_path(root, lab), rec)
    say("setup %s: complete, %s (W %d, h_RK3 %.6g)" % (lab, ljc.record_path(root, lab), rec["window"], rec["h_rk3"]))
    return 0


def spinsmoke(lab, root, steps):
    """the build's memory probe (lk_job.build_caps): the case built from u(0) exactly as setup builds it, then `steps`
    steps of cs_case.spinup_adaptive under cs_spinguard2's guard in its own root (no record written); the XLA peak is
    printed at exit by cs_case._peak_at_exit"""
    for d in (CS16, os.path.join(S5, "lean_two_jobs", "code")):
        if d not in sys.path:
            sys.path.insert(1, d)
    install_hooks()
    import cs_case as CC
    import cs_spinguard as G1
    import cs_spinguard2 as G2
    ljc = CC.ljc
    CC.extend([lab])
    CC._stack()
    ljc._jax()
    c = case_of_label(lab)
    d = os.path.join(ljc.case_dir(root, lab), "setup")
    import lk_ctx as LC
    ljc.write_setup_files(d, PH.strip_lk(PH.case_json(c["N"], c["chi"])), json.load(open(LC.KH_NUM)))
    cx = ljc._make_ctx(lab, d, CC.FAMILY, "spin-up smoke", heater=False)
    s0 = CC.spinup_adaptive
    G2.install()
    G2.STATE.update(on=True, label=lab, dir=G1.spin_dir(root, lab), series=[])
    try:
        s0(root, lab, cx, c["chi"], T0, max_steps=int(steps))
    except CC.StepCheckDone as ex:
        say("spinsmoke %s: OK %s" % (lab, ex))
        return 0
    finally:
        G2.STATE["on"] = False
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "entry":
        return entry(argv[1:])
    if argv and argv[0] == "spinsmoke":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--case", required=True)
        ap.add_argument("--root", required=True)
        ap.add_argument("--steps", type=int, default=20)
        q = ap.parse_args(argv[1:])
        force_x64()
        if CS16 not in sys.path:
            sys.path.insert(1, CS16)
        install_hooks()
        import atexit
        import cs_case as CC
        atexit.register(_write_identity)
        CC._peak_at_exit("buildsmoke:%s" % q.case, every=1.0)
        try:
            return spinsmoke(q.case, q.root, q.steps)
        except CC.ljc.Refused as ex:
            say("REFUSED: %s" % ex)
            return 2
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("setup", "labels", "identity"))
    ap.add_argument("--case")
    ap.add_argument("--root")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "labels":
        for lab, c in cases().items():
            print(lab, c["N"], repr(c["chi"]), c["lk_phys_label"], cells_of(lab))
        return 0
    if a.cmd == "identity":
        r = identity_check(os.path.join(a.out, "identity"))
        print(json.dumps({k: v for k, v in r.items() if k != "common"}, indent=1, default=str))
        return 0 if r["ok"] else 6
    force_x64()
    if CS16 not in sys.path:
        sys.path.insert(1, CS16)
    install_hooks()
    import atexit
    import cs_case as CC
    atexit.register(_write_identity)
    CC._peak_at_exit("setup:%s" % a.case)
    try:
        return setup(a.case, a.root)
    except CC.ljc.Refused as ex:
        say("REFUSED: %s" % ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())
