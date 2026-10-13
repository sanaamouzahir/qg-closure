"""X1 (autonomous improvements) laptop driver: the E31 Stage-0 runner (E31_lock_scheme/code/e31_run.py, imported
READ-ONLY, never modified) on the laptop CPU, with ONE change per cell against Table 1.

What this file does:
  * bootstrap (pattern of L1 code/l1_common.bootstrap): CPU JAX, float64, below-normal priority on 4 cores that L1 does not
    use; every output path of e31_run / e26_gpu redirected in memory into experiments/X1_autonomous_improvements; the
    state registry (e8_paths E4_ROOT) -> local copies of the ORCD state folders under data/exp; the references
    -> local copies of the E31 lane-DS RK3 h/4 states under data/ref (same f: linear upwind-5, limiters on); the two
    L40S-only timing assertions -> CPU record (timing only).
  * then runs e31_run.march() exactly as e31_run.run_entry does for an OURS|<case>|x<M>|base entry (forbid_rk3,
    stall2g, ramp predictor hook (default sbdf2), pe_pfloor set, temperature-form heat block, guard band OFF), with the
    variant's ONE change installed in this process only:
        base     Table 1 unchanged (the laptop comparison row; CPU, so not bitwise the GPU cells)
        i3       S family: chord item 3 ON (lagged second FD product: A1 v = E v - dt EW_{n+1}(J v - L v); 1 f per
                 Krylov vector instead of 2).  Everything else as Table 1 (item 1 kept, item 5 off).
        i5       S family: item 5 ON (pass-0 slope extrapolated from the two stored FD quotients; -1 f per step from
                 the second step at dt on).  Item 3 off.
        e1f<F>   E1 acceptance factor 0.1 -> F (accept when s_hat <= F e_est); implemented by scaling the returned
                 s_hat by 0.1/F inside E1Rule.shat (used by both the E1 test and the E1-forced true residual), so the
                 logged s_hat is the scaled one (recorded in the entry).
  * the f-count law is checked with the variant's own c_v and delta (i3: c_v = 1; i5: delta = 1 on item-5 steps).
Entry ids  X1|<case>|x<M>|<variant>   -> results/entries/X1__<case>__x<M>__<variant>.json ; steps in data/steps.
Usage: python x1_run.py X1__TGVL_64__x10__base [--nint k]     (laptop only; never on a login node)
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
X1 = os.path.dirname(HERE)
EXP = os.path.dirname(X1)
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
DATA = os.path.join(X1, "data")
RESULTS = os.path.join(X1, "results")
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("E31_LANE", "S")            # e31_run asserts a lane name; every path is redirected below
for k in ("E15_GUARD_S", "E12_GUARD_S"):
    os.environ.setdefault(k, "1e9")
for k in ("E15_JOB_T0", "E12_JOB_T0"):
    os.environ.setdefault(k, str(time.time()))

REFKEY = {"TGVL_64": "TGV64", "TGVm_64": "TGVm_64", "TGVL_128": "TGV128", "KHm_64": "KHm_64", "KHr_64": "KHr_64"}
LOGF = {"path": None}


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    if LOGF["path"]:
        with open(LOGF["path"], "a") as fh:
            fh.write(line + "\n")


def set_cpu_policy(ncores=4):
    """Below-normal priority; the LAST ncores logical cores (L1 pins itself to the first n - 4)."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        n = psutil.cpu_count()
        p.cpu_affinity(list(range(max(0, n - ncores), n)))
        return {"priority": "below_normal", "cores": list(range(max(0, n - ncores), n))}
    except Exception as ex:                       # noqa: BLE001
        return {"error": repr(ex)}


def parse_id(eid):
    k, case, mt, var = eid.replace("__", "|").split("|")
    assert k == "X1", eid
    M = float(mt[1:].replace("p", "."))
    M = int(M) if abs(M - round(M)) < 1e-12 else M
    return case, M, var


def bootstrap(tag):
    os.makedirs(os.path.join(RESULTS, "entries"), exist_ok=True)
    os.makedirs(os.path.join(X1, "logs"), exist_ok=True)
    LOGF["path"] = os.path.join(X1, "logs", tag + ".log")
    cpu = set_cpu_policy()
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    import e31_run as R31                        # sets the deterministic flag before jax; imports o1_gate (no jax yet)
    Z, F, GB, O, OG = R31.Z, R31.F, R31.GB, R31.O, R31.OG
    # ---- paths: nothing is written into E31
    red31 = {"RES": RESULTS, "LRES": RESULTS, "ENT": os.path.join(RESULTS, "entries"),
             "STEPS": os.path.join(DATA, "steps"), "LOGS": os.path.join(X1, "logs"),
             "POOL": os.path.join(DATA, "pool"), "STATES": os.path.join(DATA, "states")}
    for k, v in red31.items():
        setattr(R31, k, v)
    R31.log = log
    redz = {"RES": os.path.join(DATA, "z"), "ENT": os.path.join(DATA, "z", "entries"),
            "STEPS": os.path.join(DATA, "z", "steps"), "SLICES": os.path.join(DATA, "z", "slices"),
            "LOGS": os.path.join(X1, "logs"), "POOL": os.path.join(DATA, "pool"),
            "REFDIR": os.path.join(DATA, "unused_refdir"), "CKPT": os.path.join(DATA, "z", "ckpt")}
    for k, v in redz.items():
        setattr(Z, k, v)
    Z.bind()
    for m in (Z, OG, O):
        m.log = log
    Z._imports(False)
    for k, v in redz.items():
        setattr(Z, k, v)
    Z.bind()
    Z.log = log
    import jax
    assert jax.devices()[0].platform == "cpu"
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    assert jax.config.read("jax_enable_x64")
    import e8_paths as P
    P.E4_ROOT = os.path.join(DATA, "exp", "E4_followups")
    import e6_state as ST
    ST.STATES.setdefault("SLABprm", {"source": "e4", "limiters": "on", "heater": False})
    for modname in ("e2_common", "kb_common"):
        mod = sys.modules.get(modname)
        if mod is not None and hasattr(mod, "assert_l40s"):
            mod.assert_l40s = lambda: "cpu (X1 laptop)"

    def refs():
        return {c: {"dir": os.path.join(DATA, "ref"), "key": k, "recon": "UPWIND5",
                    "src": "E31 lane DS RK3 h/4 reference, local copy (data/ref/%s)" % k} for c, k in REFKEY.items()}
    R31.refs = refs
    R31.REFMODE["legacy"] = False
    return R31, cpu


# ------------------------------------------------------------------------------------------------ variants
def install_variant(R31, var):
    """The ONE change of the cell.  Returns a description dict (written into the entry)."""
    F = R31.F
    desc = {"variant": var}
    orig_setup = R31.step_setup
    if var == "base":
        desc["change"] = "none (Table 1)"
        return desc
    if var in ("i3", "i5"):
        item = int(var[1])

        def step_setup(cx, case):
            S = orig_setup(cx, case)                       # Table-1 check runs (and passes) on the unchanged config
            assert S["fam"] == "S", "X1 %s is an S-family arm" % var
            items = tuple(sorted(set(S["vcfg"]["items"]) | {item}))
            S["vcfg"] = dict(S["vcfg"], items=items)
            S["conf"] = dict(S["conf"], items=items)
            S["table1"] = dict(S["table1"], x1_items=list(items))
            return S
        R31.step_setup = step_setup
        if item == 3:
            R31.CV["S"] = 1
        orig_law = R31.f_law

        def f_law(rec, fam, ramp=False):
            out = orig_law(rec, fam, ramp)
            if item == 5 and rec.get("item5_applied") and fam == "S" and not ramp:
                out.pop("finding", None)
                out["ok"] = (rec.get("n_f") is not None and int(rec["n_f"]) == out["pred"])
            return out
        R31.f_law = f_law
        desc["change"] = ("item 3 on S (lagged second FD product; c_v 2 -> 1)" if item == 3 else
                          "item 5 on S (pass-0 slope extrapolated from two stored quotients; delta = 1)")
        return desc
    if var.startswith("e1f"):
        fac = float(var[3:].replace("p", "."))
        base = F.E1Rule
        mro_e1 = [c for c in base.__mro__ if c.__name__ == "E1Rule"]
        assert mro_e1, base.__mro__
        E1 = mro_e1[-1]
        orig_shat = E1.shat
        if not getattr(E1, "_x1_scaled", False):
            def shat(self):
                rho, sh = orig_shat(self)
                return rho, (sh * (0.1 / fac) if math.isfinite(sh) else sh)
            E1.shat = shat
            E1._x1_scaled = fac
        desc["change"] = "E1 factor 0.1 -> %g (s_hat scaled by 0.1/F in E1Rule.shat; logged s_hat is scaled)" % fac
        return desc
    if var == "bgcro":
        import e10_reuse as E10
        assert F.R is E10, "e15 holds another e10_reuse module"
        import x1_gcro_block as XB
        E10.GCRO = XB.BlockGCRO                          # StepR.run builds GCRO(...) from the module global
        desc["change"] = "GCRO orthogonalisation MGS (per-vector launches + host syncs) -> block CGS2 (implementation)"
        return desc
    if var == "fftpc":
        desc["change"] = install_fftpc(R31)
        return desc
    raise ValueError(var)


# ---- fftpc: VERBATIM copy of E27 code/c1_gate.py _lam_grid / _fft_kernel / heat_pc_install.mk (C1-17, weekend E.9);
#      copied (not imported) because importing c1_gate asserts GATE_RES = results/C1_*, which the E31 runner sets
#      to its own gatecfg.  Only the module handles (Z, O) are passed in.
FFTPC = {"kern": None, "lam": {}}


def _lam_grid(Z, shape, dx):
    import numpy as np
    key = (tuple(shape), tuple(float(d) for d in dx))
    if key not in FFTPC["lam"]:
        out = 0.0
        for a, (n, d) in enumerate(zip(shape, dx)):
            th = 2.0 * np.pi * np.fft.fftfreq(n)
            g = (np.exp(-1j * th) - 27.0 + 27.0 * np.exp(1j * th) - np.exp(2j * th)) / 24.0
            la = (g * (1.0 - np.exp(-1j * th))).real / d ** 2
            sh = [1, 1, 1]
            sh[a] = n
            out = out + la.reshape(sh)
        FFTPC["lam"][key] = Z.jnp.asarray(out)
    return FFTPC["lam"][key]


def _fft_kernel(Z, K):
    jax, jnp, lax = Z.jax, Z.jnp, Z.jax.lax
    import e6_core as C

    def cg(Pm, c, dt, b, y0, tol, maxit, wh, sig):
        D = Pm[1]
        cplx = jnp.iscomplexobj(b)
        n = b.shape[-1]

        def S(y):
            return C._poly_B(K, Pm, c, dt, D * y)

        def M(r):
            if cplx:
                return jnp.fft.ifftn(jnp.fft.fftn(r / wh) / sig) / wh
            sr = sig[..., : n // 2 + 1]
            return jnp.fft.irfftn(jnp.fft.rfftn(r / wh) / sr, s=r.shape) / wh

        def dot(a, bb):
            return jnp.sum(a * bb)
        bn = jnp.sqrt(jnp.real(jnp.vdot(b, b)))
        r = b - S(y0)
        z = M(r)
        p = z
        rz = dot(r, z)
        rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))

        def cond(st):
            y, r, z, p, rz, rn, k = st
            return (k < maxit) & (rn > tol * bn) & jnp.isfinite(rn)

        def body(st):
            y, r, z, p, rz, rn, k = st
            q = S(p)
            alpha = rz / dot(p, q)
            y = y + alpha * p
            r = r - alpha * q
            z = M(r)
            rz2 = dot(r, z)
            p = z + (rz2 / rz) * p
            rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))
            return (y, r, z, p, rz2, rn, k + 1)
        y, r, z, p, rz, rn, k = lax.while_loop(cond, body, (y0, r, z, p, rz, rn, jnp.asarray(0)))
        return y, k, rn / bn
    return jax.jit(cg)


def install_fftpc(R31):
    Z, O = R31.Z, R31.O
    orig = O.make_mheat_r2
    jnp = Z.jnp
    import e6_core as C

    def mk(Base, poles):
        cls = orig(Base, poles)

        class MHeatFFT(cls):
            def __init__(self, *a, **k):
                cls.__init__(self, *a, **k)
                er = self.er
                assert er.mode == "picard" and er.kf is not None, er.mode
                if FFTPC["kern"] is None:
                    FFTPC["kern"] = _fft_kernel(Z, er._K)
                self._lam = _lam_grid(Z, er.D.shape, er.ops.sc.dx)
                self._kb = float(sum(jnp.mean(k_) for k_ in er.kf) / 3.0)
                self._Db = float(jnp.mean(er.D))
                self._dx2 = float(sum(1.0 / d ** 2 for d in er.ops.sc.dx))
                self._pcs = {}
                self.fft_its = 0

            def _pc(self, c, dS):
                key = id(dS)
                if key not in self._pcs:
                    c0, c1 = c[0], c[1]
                    assert len(c) == 2, c
                    a0 = c0 * self._Db + c1 * self.dt * (-(27.0 / 12.0) * self._kb * self._dx2)
                    sig = c0 * self._Db + c1 * self.dt * self._kb * self._lam
                    wh = jnp.sqrt(dS / a0)
                    self._pcs[key] = (wh, sig)
                return self._pcs[key]

            def _solve(self, z, c, dS, rec):
                cplx = jnp.iscomplexobj(c)
                rhs = z[4].astype(jnp.complex128) if cplx else z[4]
                wh, sig = self._pc(c, dS)
                y, its, rel = FFTPC["kern"](self.er.params, c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(self.tau),
                                            jnp.asarray(C.INNER_MAXIT), wh, sig)
                its = int(its)
                rec.append([its, Z.S6.f_(rel)])
                self.fft_its += its + 1
                if cplx:
                    self.n_cplx += 1
                    self.cplx_its += its
                    z = z.astype(jnp.complex128)
                else:
                    self.n_real += 1
                    self.real_its += its
                return z.at[4].set(self.er.D * y)
        MHeatFFT.arm = getattr(cls, "arm", None)
        MHeatFFT.rich = getattr(cls, "rich", None)
        return MHeatFFT
    O.make_mheat_r2 = mk
    return ("heat-factor COCG preconditioner Jacobi -> diagonally scaled FFT (constant-coefficient inverse at mean face "
            "kappa and mean D; c1_gate C1-17 code, verbatim copy); same tolerance, factors, 6c Richardson")


def run(eid, nint=None):
    case, M, var = parse_id(eid)
    tag = eid.replace("|", "__")
    R31, cpu = bootstrap(tag)
    Z, F, GB, O, OG = R31.Z, R31.F, R31.GB, R31.O, R31.OG
    fam = R31.CASES31[case]["fam"]
    cs = Z.CASES[case]
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, cs["fam"], band=False)
    assert GB.BAND["on"] is False and GB.GUARD["c"] == R31.GUARD_C[fam], (GB.BAND, GB.GUARD)
    R31.RUN["recon"] = "UPWIND5"
    cx = R31.make_ctx31(case)
    O._capture()
    R31.forbid_rk3(cx)
    R31.stall2g_install()
    R31.install_ramp_predictor()
    vdesc = install_variant(R31, var)
    info = O.install_set(R31.SET)
    hf = OG.heat_form_install()
    assert hf == "T", hf
    if nint is None:
        nint = R31.n_intervals(case, M, "OURS", "base")
    log("X1 start %s nint=%d variant=%s cpu=%s" % (eid, nint, vdesc, cpu))
    t0 = time.perf_counter()
    eid31 = "X1|%s|x%s|%s" % (case, R31.mtok(M), var)
    row = R31.march(cx, case, M, nint, eid31, "base", "ramp", set())
    row.update({k: v for k, v in R31.common31(cx, case).items() if k not in row})
    row["entry_wall_s"] = time.perf_counter() - t0
    row["x1"] = {"variant": vdesc, "cpu": cpu, "machine": "laptop CPU (loaded: L1 replay running on other cores)",
                 "nint": nint, "full_window": nint == R31.n_intervals(case, M, "OURS", "base"),
                 "ref": R31.refs()[case]}
    row["set_info"] = info
    row["heat_form"] = hf
    row["stall2g_counts"] = dict(R31.STALL)
    row["consistency"] = check(row)
    row["x1"]["peak_rss_gb"] = peak_rss_gb()
    out = os.path.join(DATA, "probe", tag + ".json") if PROBE["on"] else os.path.join(RESULTS, "entries", tag + ".json")
    R31.atomic_json(out, {"entry_id": eid, "lane": "X1", "row": row})
    log("X1 peak RSS %.2f GB" % (row["x1"]["peak_rss_gb"] or -1))
    log("X1 done %s status=%s err_end=%s f_total=%s wall=%.1f s consistency=%s" % (
        eid, row.get("status"), row.get("err_end"), row["totals"]["f_total"], row["entry_wall_s"],
        row["consistency"]["ok"]))
    return 0


PROBE = {"on": False}


def peak_rss_gb():
    """Peak working set of THIS process (the real interpreter; the venv launcher is a separate small process)."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2 ** 30
    except Exception:                              # noqa: BLE001
        return None


def check(row):
    """Totals = start + steps; f-law per step; errors finite; returns {ok, notes}."""
    t = row.get("totals") or {}
    notes = []
    ok = True
    if t.get("f_total") != t.get("f_start", 0) + t.get("f_steps", 0):
        ok = False
        notes.append("f_total != f_start + f_steps")
    fs = sum(int(s.get("n_f") or 0) for s in row.get("steps") or [])
    if fs != t.get("f_steps"):
        ok = False
        notes.append("sum of step n_f != f_steps")
    fl = t.get("f_law") or {}
    if fl.get("held") != fl.get("checked"):
        notes.append("f-law exceptions: %s" % [(e.get("where"), e.get("j")) for e in fl.get("exceptions", [])])
        if any(not e.get("exception") for e in fl.get("exceptions", [])):
            ok = False
    if row.get("completed") and (row.get("err_end") is None or not math.isfinite(row["err_end"])):
        ok = False
        notes.append("completed but no finite end error")
    return {"ok": ok, "notes": notes}


if __name__ == "__main__":
    a = sys.argv[1:]
    nint = int(a[a.index("--nint") + 1]) if "--nint" in a else None
    PROBE["on"] = "--probe" in a
    if PROBE["on"]:
        os.makedirs(os.path.join(DATA, "probe"), exist_ok=True)
    sys.exit(run(a[0], nint))
