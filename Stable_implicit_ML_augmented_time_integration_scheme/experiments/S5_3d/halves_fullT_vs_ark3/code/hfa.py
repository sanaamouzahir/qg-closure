"""hfa.py -- NN2 + halves full runs vs ARK3 at exact equal error, KH and TGV 64^3 (spec
experiments/S5_3d/spec/HALVES_FULLT_VS_ARK3_spec.md v1.4; decisions in ../LOG.md).

Thin driver: nothing numerical is written here (L004 / L009 / L011).  Number paths reused:
  arms       nnj.run_arm (rhem3 RULES_G7, march3, start 'ramp1d') inside s5_run.cell, the ft3d wiring (warm start off),
             with rhem3's fallback_schedule 'halves' (cf983b31) and substep_net 'on' (NN2 in every piece) / 'off'
  ARK3       s5_run.run_ark3 (integrators/baseline/ark3.py) inside s5_run.cell
  reference  the E31 RK3 h_RK3/4 files (s5_run.Case / e31 ref_path), EXTENDED by the same RK3 step (integrators/baseline/
             rk3.make_rk3, the ft3d.ref8 path) from the last stored state, after a bit-exact reproduction check of it
  errors     scheme norm = the e31 err_at formula Norm(u_ref)(u - u_ref); relative l2 = ft3d.rel_l2
  units      a3c_hunits.dt_over_h_fullT (the shared full-T h_RK3)
What this file adds (records only): one window per case (T - t0 = WINDOW h_RK3), the ladders in whole step counts, the
per-step record of every attempt (rejected ones included, every pass) and every fallback piece (rhem3 piece_log), the
acoustic CFL of every observed state, break classification, and the exact integer ARK3 search (no interpolation).
Every run is executed ONCE (spec v1.4): s5_run.cell with repeats 0; its single wall (compile included) is a by-product.

    python -B hfa.py plan                                                                      (no jax)
    <jax python> -B hfa.py ref    --out OUT --work WORK --case C
    <jax python> -B hfa.py arms   --out OUT --work WORK --case C --arm nn2_halves|plain_halves [--net DIR --expect-sha S]
    <jax python> -B hfa.py ark3   --out OUT --work WORK --case C --allow-ark3
    python -B hfa_report.py --out OUT --price-root P                                           (no jax)
Exit 0 ok; 1 an item failed (an .error.json row, the next item runs); 2 refused."""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "ark3_comparator", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import a3c as A  # noqa: E402  (its path setup; imports c3d first: XLA flags, S5_SOLVE_TOL, s5_run before any jax)
import a3c_hunits as A_HU  # noqa: E402  (the shared h_RK3 unit)

C = A.C
CAMPAIGN = "halves_fullT_vs_ark3_3d"
WINDOW = 2000                                   # spec v1.4: T - t0 = 2000 h_RK3, every rung of a case
LADDER_N = {"KHr_64": [100, 80, 65, 50, 40, 33, 25, 20],        # dt/h = 20, 25, 30.8, 40, 50, 60.6, 80, 100
            "TGVL_64": [80, 65, 50, 40, 33, 25, 20]}            # dt/h = 25, 30.8, 40, 50, 60.6, 80, 100
GRID_EVERY = 100                               # the common error grid: every 100 h_RK3 (+ T)
NET_SHA = A.NET_SHA                            # arm (a)'s ruled weights (spec 2); a job input (follow-up: retrained)
ARMS = {"nn2_halves": dict(net=True, substep_net="on",
                           words="Picard + NN2, halves fallback, NN2 in the attempt and in every piece"),
        "plain_halves": dict(net=False, substep_net="off", words="plain Picard, halves fallback, no net")}
ARK3_NMAX = 4 * WINDOW                          # the search never goes past dt = h_RK3 / 4 (the reference's own step)
MAX_PROBES = 30                                 # per target
MAX_TRIES = 2                                   # an error row (code error, not a break) is retried once on requeue
BREAK_EXC = (ValueError, FloatingPointError, ArithmeticError)   # numerical failures (LinAlgError is a ValueError) --
#   a BREAK only when raised inside the numerics (integrators/), never in this driver / the wiring (is_numeric_tb)
H4_RE = __import__("re").compile(r"^h4_(\d{6})\.npy$")


class Refused(Exception):
    pass


def say(msg):
    print("[hfa %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def fin(x):
    return A._fin(x)


def wjson(p, obj):
    A.wjson(p, obj)


def plan(_a=None):
    out = []
    for c, Ns in LADDER_N.items():
        for N in Ns:
            out.append((c, N, WINDOW / float(N)))
    return out


def grid(window, every):
    g = list(range(int(every), int(window) + 1, int(every)))
    if int(window) not in g:
        g.append(int(window))
    return g


def arm_id(arm, sha):
    """the folder of an arm's rows: the net arm carries its weights' sha prefix (the retrained follow-up writes beside)"""
    return arm if not ARMS[arm]["net"] else "%s__w%s" % (arm, sha[:8])


# ------------------------------------------------------------------------------------------------ the reference
def ref_dir(work, case):
    return os.path.join(work, "reference", case)


def ref_json(out, case):
    return os.path.join(out, "json", CAMPAIGN, "reference", "%s.json" % case)


def base_of(case, a):
    """(base dir, last stored c) of the existing h_RK3/4 reference: the E31 files (s5_run.Case -> e31 ref_path) or, in the
    laptop tests only, a toy base written by `ref --toy-base`"""
    if getattr(a, "toy_base", None):
        d = os.path.join(a.work, "toybase", case.name)
    else:
        p0 = case.R31.ref_path(case.name, 0)
        if p0 is None:
            raise Refused("%s: no stored reference file at c = 0" % case.name)
        d = os.path.dirname(p0)
    cs = sorted(int(m.group(1)) for m in (H4_RE.match(f) for f in os.listdir(d)) if m)
    if not cs:
        raise Refused("%s: no h4_*.npy under %s" % (case.name, d))
    last = cs[-1]
    if cs != list(range(0, last + 1)):
        raise Refused("%s: the stored reference under %s is not contiguous 0..%d" % (case.name, d, last))
    return d, last


class Ref:
    """the reference at integer c: the stored base file (c <= c_base) or the extension file (c > c_base, grid only)"""

    def __init__(self, case, base, c_base, ext):
        self.case, self.base, self.c_base, self.ext = case, base, int(c_base), ext
        R31 = getattr(case, "R31", None)
        self.Norm = R31.Z.S6.Norm if R31 is not None else case.cx.S6.Norm

    def path(self, c):
        if abs(c - round(c)) > 1e-9:
            return None
        c = int(round(c))
        p = os.path.join(self.base if c <= self.c_base else self.ext, "h4_%06d.npy" % c)
        return p if os.path.exists(p) else None

    def state(self, c):
        import numpy as np
        import jax.numpy as jnp
        p = self.path(c)
        if p is None:
            return None
        a = np.load(p)
        assert a.dtype == np.float64 and a.shape == tuple(self.case.u0.shape), (p, a.dtype, a.shape)
        return jnp.asarray(a)

    def err(self, c, u):
        ur = self.state(c)
        return None if ur is None else float(self.Norm(ur)(u - ur))


def _save_npy(path, u):
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(u))
    os.replace(tmp, path)


def ref(a):
    """extend the existing h/4 reference to the window: (1) from the stored state at c_base - 1, four h/4 RK3 steps must
    reproduce the stored c_base file BIT-EXACTLY (else refused); (2) h/4 from the stored c_base state to WINDOW, saved on
    the grid; (3) h/8 from the same state, |h4 - h8| in both norms at every grid point past c_base (the extension's own
    error; the base's own error at c_base is job 27564772's ref8 record, quoted by the report)"""
    import nnj as NJ                                    # FIRST (s5_run asserts jax is not imported yet)
    import numpy as np
    import jax
    import ft3d as F
    from integrators.baseline import rk3 as RK
    final = ref_json(a.out, a.case)
    if os.path.exists(final) and C.load(final).get("complete"):
        say("ref %s: done" % a.case)
        return 0
    window = int(a.window or WINDOW)
    every = int(a.grid_every or GRID_EVERY)
    case = NJ.case_of(a.case)
    A.need64(case.u0, "%s u0" % a.case)
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    if getattr(a, "toy_base", None):                    # laptop tests only: a base written the same way (h/4 from u0)
        if os.environ.get("SLURM_JOB_ID"):
            raise Refused("--toy-base is a laptop-test switch")
        d = os.path.join(a.work, "toybase", case.name)
        u = case.u0
        _save_npy(os.path.join(d, "h4_%06d.npy" % 0), u)
        for c in range(1, int(a.toy_base) + 1):
            for _ in range(4):
                u = step(u, case.h / 4)
            _save_npy(os.path.join(d, "h4_%06d.npy" % c), u)
    base, cb = base_of(case, a)
    if cb >= window:
        raise Refused("%s: the stored reference already reaches c %d >= the window %d (nothing to extend)" % (
            a.case, cb, window))
    out = dict(case=a.case, base_dir=base, c_base=cb, window=window, grid=grid(window, every), h_rk3=case.h,
               t0=case.t0, T=case.t0 + window * case.h, rule="RK3 (integrators/baseline/rk3.make_rk3) at h_RK3/4 from "
               "the stored state at c_base; h/8 check from the same state", utc=C.utc(),
               code_commit=A.code_commit(), job=os.environ.get("SLURM_JOB_ID"), device=C.device())
    rf = Ref(case, base, cb, ref_dir(a.work, a.case))
    u_0 = rf.state(0)
    out["base_c0_equals_u0"] = bool(np.array_equal(np.asarray(u_0), np.asarray(case.u0)))
    if not out["base_c0_equals_u0"]:
        out["complete"] = False
        wjson(final.replace(".json", ".refused.json"), out)
        raise Refused("%s: the stored c 0 file is not the case's u0 (c <-> t0 + c h alignment fails)" % a.case)
    um1, ub = rf.state(cb - 1), rf.state(cb)
    u = um1
    for _ in range(4):
        u = step(u, case.h / 4)
    same = bool(np.array_equal(np.asarray(u), np.asarray(ub)))
    out["bitexact_last_stored"] = same
    out["last_stored_max_abs_diff"] = float(np.max(np.abs(np.asarray(u) - np.asarray(ub))))
    if not same:
        out["complete"] = False
        wjson(final.replace(".json", ".refused.json"), out)
        raise Refused("%s: four h/4 RK3 steps from the stored c %d do not reproduce the stored c %d bit-exactly "
                      "(max |diff| %.3g)" % (a.case, cb - 1, cb, out["last_stored_max_abs_diff"]))
    gx = [c for c in out["grid"] if c > cb]
    t1 = time.perf_counter()
    u = ub
    for c in range(cb + 1, window + 1):
        for _ in range(4):
            u = step(u, case.h / 4)
        if c in gx:
            if not bool(jax.numpy.all(jax.numpy.isfinite(u))):
                raise Refused("%s: the h/4 reference is non-finite at c %d" % (a.case, c))
            _save_npy(os.path.join(rf.ext, "h4_%06d.npy" % c), u)
    jax.block_until_ready(u)
    out["wall_h4_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    u = ub
    own = {}
    for c in range(cb + 1, window + 1):
        for _ in range(8):
            u = step(u, case.h / 8)
        if c in gx:
            u4 = rf.state(c)
            own[str(c)] = dict(rel_l2=F.rel_l2(u4, u), scheme_norm=float(rf.Norm(u)(u4 - u)))
    jax.block_until_ready(u)
    out["wall_h8_s"] = time.perf_counter() - t1
    out["own_error_h4_vs_h8"] = own
    out["own_error_at_T"] = own.get(str(window))
    out["stored_files"] = [rf.path(c) for c in gx]
    out["complete"] = all(rf.path(c) is not None for c in gx) and all(
        fin(v["rel_l2"]) and fin(v["scheme_norm"]) for v in own.values())
    wjson(final, out)
    say("ref %s: base %s (c <= %d, last state reproduced bit-exactly), extension to %d on %d grid points; own error at T "
        "%s" % (a.case, base, cb, window, len(gx), out["own_error_at_T"]))
    return 0 if out["complete"] else 1


def load_ref(a, case):
    rj = ref_json(a.out, case.name)
    if not os.path.exists(rj):
        raise Refused("%s: no reference record %s (run the ref stage first)" % (case.name, rj))
    r = C.load(rj)
    if not r.get("complete"):
        raise Refused("%s: the reference record is not complete" % case.name)
    return Ref(case, r["base_dir"], r["c_base"], ref_dir(a.work, case.name)), r


# ------------------------------------------------------------------------------------------------ shared wiring
_CUR = {"substep_net": "off", "steps": None, "wrapped": False}


def _clean(x):
    """JSON scalars / lists / dicts only (no arrays)"""
    if isinstance(x, (bool, int, str)) or x is None:
        return x
    if isinstance(x, float):
        return x
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items() if not hasattr(v, "shape")}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x if not hasattr(v, "shape")]
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


PIECE_ARRAYS = ("u_start", "u_end", "iterates", "parent_uP")


def _install_log(sch):
    """record only: every step's attempts (rhem3 _last_st['attempts']: every pass of every attempt, the rejected ones
    included) and its fallback pieces (rhem3 piece_log, arrays dropped at once), counter diff, ledger, wall"""
    sch.piece_log = []
    step0 = sch.step
    box = _CUR["steps"]

    def harvest(st_before, s0, S, dt, rec, fail):
        st = getattr(sch, "_last_st", None)
        atts = (st or {}).get("attempts") if st is not None and st is not st_before else None
        pcs = []
        for p in sch.piece_log:
            for k in PIECE_ARRAYS:
                p.pop(k, None)
            pcs.append(_clean(p))
        del sch.piece_log[:]
        rec = rec or {}
        box.append(dict(i=len(box), t_from=float(S["t"]), t=float(S["t"]) + float(dt), dt=float(dt),
                        kind=rec.get("kind"), fell_back=bool(rec.get("substep_fallback")),
                        fallback_reason=rec.get("fallback_reason"), attempt_reason=rec.get("attempt_reason"),
                        npass=rec.get("npass"), stop=rec.get("stop"), attempts=_clean(atts or []), pieces=pcs,
                        counters=_clean(sch.cnt.diff(s0)), ledger=_clean(rec.get("ledger") or {}),
                        substep_net=_clean(rec.get("substep_net")), wall_s=rec.get("wall_s"), failed=fail))

    def step(S, dt, tight=False):
        st_before = getattr(sch, "_last_st", None)
        s0 = sch.cnt.snap()
        try:
            S2, rec = step0(S, dt, tight=tight)
        except Exception as ex:                          # noqa: BLE001  recorded, re-raised unchanged
            harvest(st_before, s0, S, dt, None, "%s: %s" % (type(ex).__name__, str(ex)[:300]))
            raise
        harvest(st_before, s0, S, dt, rec, None)
        return S2, rec
    sch.step = step


def wire_scheme():
    """every rhem3 scheme of this process: warm start off (the ft3d rule), fallback_schedule 'halves', substep_net of the
    arm; the per-step record installed"""
    import nnj as NJ
    if _CUR["wrapped"]:
        return
    orig = NJ.scheme
    test = {}
    if os.environ.get("HFA_TEST_OPTS"):               # laptop tests only (forced rejections); refused inside Slurm
        if os.environ.get("SLURM_JOB_ID"):
            raise Refused("HFA_TEST_OPTS is a laptop-test switch; it must not be set in a Slurm job")
        test = json.loads(os.environ["HFA_TEST_OPTS"])

    def scheme_hfa(case, **kw):
        opts = dict(kw.pop("opts", None) or {})
        opts.update(test)
        opts.update(warm_start="off", fallback_schedule="halves", substep_net=_CUR["substep_net"])
        sch = orig(case, opts=opts, **kw)
        if _CUR["steps"] is not None:
            _install_log(sch)
        return sch
    NJ.scheme = scheme_hfa
    _CUR["wrapped"] = True


def wire_case(a, name):
    """the case with the window and the extended reference as its error source (scheme norm; rel l2 beside)"""
    import nnj as NJ
    import ft3d as F
    case = NJ.case_of(name, int(a.window or WINDOW))
    A.need64(case.u0, "%s u0" % name)
    rf, rrec = load_ref(a, case)
    if int(rrec["window"]) != int(case.spec["cend"]):
        raise Refused("%s: reference window %s != run window %s" % (name, rrec["window"], case.spec["cend"]))
    G = set(int(c) for c in rrec["grid"])
    rel = {}

    def err(c, u):                                     # the common grid only (+ T, which is on it)
        c = int(round(c))
        if c not in G:
            return None
        e = rf.err(c, u)
        if e is not None:
            rel[c] = F.rel_l2(u, rf.state(c))
        return e
    case.err = err
    case.ref_state = rf.state
    return case, rf, rrec, rel


def watched(case, base, mon):
    """the cold (= only) run: finiteness and acoustic CFL of every observed state, the last observed time (L018)"""
    import jax.numpy as jnp
    import nnj as NJ

    def run_(c_, M_, obs=None):
        if obs is None:
            return base(c_, M_)
        dt = float(case.spec["cend"]) * case.h / round(float(case.spec["cend"]) / float(M_))

        def obs2(t, u):
            ok = bool(jnp.all(jnp.isfinite(u)))
            mon["n_obs"] += 1
            mon["t_last"] = float(t)
            if not ok and mon["t_first_nonfinite"] is None:
                mon["t_first_nonfinite"] = float(t)
            mon["cfl"].append([float(t), NJ.acfl(case, u, dt) if ok else None])
            obs(t, u)
        return base(c_, M_, obs=obs2)
    return run_


def new_mon():
    return {"n_obs": 0, "t_last": None, "t_first_nonfinite": None, "cfl": []}


def is_numeric_tb(tb):
    """True iff the exception was raised inside the numerics: the innermost repository frame lies under integrators/
    (rhem3 / ark3 / rk3 / rhs / tools); a frame of this driver or the experiment wiring after it -> a code error"""
    fr = [os.path.normcase(f.filename).replace("\\", "/") for f in traceback.extract_tb(tb)]
    own = [i for i, f in enumerate(fr) if "/integrators/" in f or "/experiments/" in f or "/ml3d/" in f]
    return bool(own) and "/integrators/" in fr[own[-1]]


def one_run(case, sname, M, N, mon, rel, extra):
    """s5_run.cell with repeats 0 (the run executed ONCE, spec v1.4); returns (row, kind) kind 'completed' | 'broke' |
    'error'.  A numerical exception (BREAK_EXC) is a break of the run (its type, message, where it stopped); any other
    exception is a code error (an .error.json row, retried once on requeue)"""
    import ft3d as F
    import jax
    import nnj as NJ
    S5R = NJ.S5R
    rel.clear()
    mon.clear()
    mon.update(new_mon())
    t0 = time.time()
    try:
        row = S5R.cell(case, sname, M, 0)
        exc = None
    except BREAK_EXC as ex:
        if not is_numeric_tb(ex.__traceback__):
            row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
                   "traceback": traceback.format_exc()[-5000:], "note": "raised outside integrators/: a code error"}
            row.update(extra)
            return row, "error"
        Nt = int(N)
        row = {"dt": float(case.spec["cend"]) * case.h / Nt, "Nt_planned": Nt, "h_rk3": case.h,
               "T": case.t0 + float(case.spec["cend"]) * case.h, "status": "broke:exception", "exception": "%s: %s" % (type(ex).__name__, str(ex)[:1500]),
               "traceback": traceback.format_exc()[-4000:], "t_end": mon["t_last"]}
        exc = ex
    except Exception as ex:                              # noqa: BLE001
        row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
               "traceback": traceback.format_exc()[-5000:]}
        row.update(extra)
        return row, "error"
    cT = row.get("c_T")
    cT = int(round(cT)) if fin(cT) and abs(cT - round(cT)) < 1e-6 else None
    cfl = [x[1] for x in mon["cfl"] if fin(x[1])]
    row.update(errors_rel_l2={str(k): v for k, v in sorted(rel.items())},
               err_T_rel_l2=rel.get(cT) if cT is not None else None, err_T_scheme_norm=row.get("err_T"),
               t_first_nonfinite=mon["t_first_nonfinite"], t_last_observed=mon["t_last"], n_observed=mon["n_obs"],
               cfl_series=mon["cfl"], acoustic_cfl_max=max(cfl) if cfl else None, N=N, window=case.spec["cend"],
               wall_single_s=row.get("wall_cold_s"), wall_note="the run was executed once (spec v1.4): this wall "
               "includes the JIT compile of the process's first run of this shape; a by-product, never a cost",
               x64=bool(jax.config.read("jax_enable_x64")), wall_measure_s=time.time() - t0)
    done = (exc is None and str(row.get("status", "")).startswith("ok") and row.get("finite_end") is True and
            row.get("Nt") == N and row.get("lands_on_T") is True and mon["t_first_nonfinite"] is None and
            fin(row.get("err_T_rel_l2")))
    if exc is None and not done:
        row["broke_reason"] = F.blowup_of(row, mon["t_first_nonfinite"])
        if str(row.get("status", "")).startswith("ok") and row.get("finite_end") and not fin(row.get("err_T_rel_l2")):
            row["broke_reason"] = "completed, but no finite error at T (reference missing at T?)"
            row.update(extra)
            return row, "error"                          # not a break: a wiring fault (L026: never passes silently)
    elif exc is not None:
        row["broke_reason"] = "%s at t = %s after %d observed states" % (row["exception"][:300], mon["t_last"],
                                                                          mon["n_obs"])
    row["completed"] = bool(done)
    row.update(extra)
    return row, ("completed" if done else "broke")


def _tries(path):
    """(counter file, number of CODE-ERROR rows written for this run so far): a start is never counted, so a
    pre-emption or the self-requeue never uses up a try (review 1)"""
    att = path.replace(".json", ".attempts.json")
    n = int(C.load(att)["n"]) if os.path.exists(att) else 0
    return att, n


def _count_error(att, n):
    wjson(att, dict(n=n + 1, utc=C.utc(), job=os.environ.get("SLURM_JOB_ID")))


# ------------------------------------------------------------------------------------------------ the arms
def run_path(out, aid, case, N):
    return os.path.join(out, "json", CAMPAIGN, "runs", aid, "%s_N%04d.json" % (case, int(N)))


def ladder_path(out, aid, case):
    return os.path.join(out, "json", CAMPAIGN, "ladders", aid, "%s.json" % case)


def ladder_of(a):
    if a.Ns:
        return [int(x) for x in a.Ns.split(",")]
    if a.case not in LADDER_N:
        raise Refused("case %s is not in the scope %s" % (a.case, list(LADDER_N)))
    return list(LADDER_N[a.case])


def arms(a):
    import nnj as NJ
    S5R = NJ.S5R
    if a.arm not in ARMS:
        raise Refused("unknown arm %s (offered %s)" % (a.arm, list(ARMS)))
    spec = ARMS[a.arm]
    Ns = ladder_of(a)
    net, ninfo, sha = None, None, ""
    if spec["net"]:
        if not a.net or not a.expect_sha:
            raise Refused("arm %s needs --net and --expect-sha (job inputs; never defaulted, L026)" % a.arm)
        if len(a.expect_sha) != 64:
            raise Refused("--expect-sha must be the full sha256 (got %r)" % a.expect_sha)
        net, ninfo = C.load_net(a.net, a.expect_sha)
        if ninfo["sha256"] != a.expect_sha:
            raise Refused("net %s: sha256 %s, expected %s" % (a.net, ninfo["sha256"], a.expect_sha))
        if ninfo["variant"] != "picard":
            raise Refused("net %s is a %s net; the arm needs the Picard-target in-loop net" % (a.net, ninfo["variant"]))
        sha = ninfo["sha256"]
    aid = arm_id(a.arm, sha)
    case, rf, rrec, rel = wire_case(a, a.case)
    wire_scheme()
    _CUR["substep_net"] = spec["substep_net"]
    key = "hfa_" + aid
    name = ("g7_" + aid) if spec["net"] else None
    NJ.ARM_NETS[key] = (None, name)
    NJ.ARM_WORDS[key] = spec["words"]
    nets = {name: net} if name else {}
    mon = new_mon()
    S5R.RUNNERS["rhem3_" + key] = watched(case, lambda c_, M_, obs=None: NJ.run_arm(c_, M_, key, nets, obs=obs), mon)
    rc, stop, done = 0, "ladder exhausted (no break)", []
    for N in Ns:
        p = run_path(a.out, aid, a.case, N)
        if os.path.exists(p):
            row = C.load(p)
        else:
            att, n = _tries(p)
            if n >= MAX_TRIES:
                stop = "N %d: code error, given up after %d attempts (%s)" % (N, n, att)
                rc = 1
                break
            M = float(case.spec["cend"]) / N
            _CUR["steps"] = []
            extra = dict(case=a.case, arm=a.arm, arm_id=aid, arm_words=spec["words"], M=M, N=N, campaign=CAMPAIGN,
                         net=ninfo, substep_net=spec["substep_net"], fallback_schedule="halves", warm_start="off",
                         code_commit=A.code_commit(), job=os.environ.get("SLURM_JOB_ID"),
                         node=os.environ.get("SLURMD_NODENAME"), device=C.device(), solve_tol=os.environ.get(
                             "S5_SOLVE_TOL"), reference=dict(base_dir=rrec["base_dir"], c_base=rrec["c_base"],
                                                             own_error_at_T=rrec.get("own_error_at_T")),
                         path="nnj.run_arm (fallback_schedule halves) inside s5_run.cell, repeats 0")
            row, kind = one_run(case, "rhem3_" + key, M, N, mon, rel, extra)
            row["steps_detail"] = _CUR["steps"] or []
            _CUR["steps"] = None
            if kind != "error":
                opts = row.get("scheme_options") or {}
                bad = {k: opts.get(k) for k, v in (("warm_start", "off"), ("fallback_schedule", "halves"),
                                                   ("substep_net", spec["substep_net"])) if opts and opts.get(k) != v}
                if bad or (not opts and row.get("status") != "broke:exception"):
                    row.update(status="error:options", error="scheme options %s are not the arm's (or missing)" % bad)
                    kind = "error"
            row["dt_over_h_rk3"] = A_HU.dt_over_h_fullT(row.get("dt") or M * case.h, case.h, "fullT")
            sd = row["steps_detail"]
            row["formula_steps_completed"] = sum(1 for s_ in sd if not s_.get("failed"))
            row["break_step_index"] = (row["formula_steps_completed"] if not row.get("completed") else None)
            row["break_step_message"] = next((s_["failed"] for s_ in sd if s_.get("failed")), row.get("fail_reason"))
            if kind == "error":
                _count_error(att, n)
                wjson(p.replace(".json", ".error.json"), row)
                say("%s %s N %d: ERROR %s" % (a.case, aid, N, row.get("error") or row.get("broke_reason")))
                stop = "N %d: code error (see the .error.json row; retried on requeue)" % N
                rc = 1
                break
            wjson(p, row)
            say("%s %s N %d (dt %.4g, dt/h %.4g): %s, rel l2 at T %s, scheme norm %s, fallbacks %s, CFL max %s, wall %s s"
                % (a.case, aid, N, row.get("dt") or float("nan"), row["dt_over_h_rk3"],
                   "completed" if row.get("completed") else "BROKE (%s)" % row.get("broke_reason"),
                   row.get("err_T_rel_l2"), row.get("err_T_scheme_norm"), row.get("nsubfb"),
                   row.get("acoustic_cfl_max"), row.get("wall_single_s")))
        done.append(N)
        if not row.get("completed"):
            stop = "broke at N %d (dt/h %.4g): %s" % (N, row.get("dt_over_h_rk3") or float("nan"), row.get("broke_reason"))
            break
    comp = [N for N in done if C.load(run_path(a.out, aid, a.case, N)).get("completed")]
    wjson(ladder_path(a.out, aid, a.case), dict(case=a.case, arm=a.arm, arm_id=aid, ladder=Ns, run=done, stop=stop,
                                                 largest_dt_not_broken_N=min(comp) if comp else None,
                                                 complete=bool(rc == 0), net=ninfo, utc=C.utc()))
    say("%s %s ladder: run %s; stop: %s" % (a.case, aid, done, stop))
    return rc



# ------------------------------------------------------------------------------------------------ ARK3
def ark3_path(out, case, N):
    return os.path.join(out, "json", CAMPAIGN, "ark3", case, "N%05d.json" % int(N))


def match_path(out, aid, case, N):
    return os.path.join(out, "json", CAMPAIGN, "match", aid, "%s_N%04d.json" % (case, int(N)))


def ark3(a):
    import nnj as NJ
    S5R = NJ.S5R
    A.ark3_gate(a)
    case, rf, rrec, rel = wire_case(a, a.case)
    mon = new_mon()
    S5R.RUNNERS["ark3_hfa"] = watched(case, S5R.RUNNERS["ark3"], mon)
    rc = [0]
    cache = {}

    def E(N):
        """the ARK3 run with N steps over the window (cached, run once): (rel l2 at T or None, completed)"""
        N = int(N)
        if N in cache:
            return cache[N]
        p = ark3_path(a.out, a.case, N)
        if not os.path.exists(p):
            att, n = _tries(p)
            if n >= MAX_TRIES:
                raise Refused("ARK3 N %d: code error, given up after %d attempts" % (N, n))
            M = float(case.spec["cend"]) / N
            extra = dict(case=a.case, arm="ark3", M=M, N=N, campaign=CAMPAIGN, code_commit=A.code_commit(),
                         job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), device=C.device(),
                         solve_tol=os.environ.get("S5_SOLVE_TOL"), path="s5_run.run_ark3 inside s5_run.cell, repeats 0",
                         reference=dict(base_dir=rrec["base_dir"], c_base=rrec["c_base"],
                                        own_error_at_T=rrec.get("own_error_at_T")))
            row, kind = one_run(case, "ark3_hfa", M, N, mon, rel, extra)
            row["dt_over_h_rk3"] = A_HU.dt_over_h_fullT(row.get("dt") or M * case.h, case.h, "fullT")
            row["break_step_index"] = (int(row.get("steps") or 0) if not row.get("completed") else None)
            if kind == "error":
                _count_error(att, n)
                wjson(p.replace(".json", ".error.json"), row)
                rc[0] = 1
                raise Refused("ARK3 N %d: code error %s" % (N, row.get("error") or row.get("broke_reason")))
            wjson(p, row)
            say("%s ARK3 N %d (dt/h %.4g): %s, rel l2 at T %s, wall %s s" % (
                a.case, N, row["dt_over_h_rk3"], "completed" if row["completed"] else "BROKE (%s)" % row["broke_reason"],
                row.get("err_T_rel_l2"), row.get("wall_single_s")))
        r = C.load(p)
        cache[N] = (float(r["err_T_rel_l2"]) if r.get("completed") else None, bool(r.get("completed")))
        return cache[N]

    # the arm rows of this case (every arm folder: the retrained follow-up's beside the current one)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.out, "json", CAMPAIGN, "runs", "*", "%s_N*.json" % a.case))):
        if p.endswith((".error.json", ".attempts.json")):
            continue
        rows.append(C.load(p))
    if not rows:
        raise Refused("%s: no arm rows yet" % a.case)
    try:
        for N in sorted({int(r["N"]) for r in rows}, reverse=True):          # equal dt (also at a breaking arm dt)
            E(N)
        for r in sorted(rows, key=lambda r: (r["arm_id"], -int(r["N"]))):
            if not r.get("completed"):
                continue
            mp = match_path(a.out, r["arm_id"], a.case, r["N"])
            if os.path.exists(mp):
                continue
            m = search(E, float(r["err_T_rel_l2"]), int(r["N"]), nmax=int(a.nmax or ARK3_NMAX))
            m.update(case=a.case, arm_id=r["arm_id"], N_arm=int(r["N"]), e_arm_rel_l2=r["err_T_rel_l2"],
                     e_arm_scheme_norm=r.get("err_T_scheme_norm"), utc=C.utc())
            wjson(mp, m)
            say("%s %s N %d (e %.3g): ARK3 N* %s (err %s), N*-1 err %s; %s" % (
                a.case, r["arm_id"], r["N"], r["err_T_rel_l2"], m.get("N_star"), m.get("err_N_star"),
                m.get("err_N_star_minus_1"), m["verdict"]))
    except Refused as ex:
        say("ARK3 %s: STOPPED: %s" % (a.case, ex))
        return 1
    return rc[0]


def search(E, e, N0, nmax, max_probes=MAX_PROBES):
    """the exact integer search (spec v1.3/v1.4): N* with err(N*) <= e and err(N* - 1) > e (or N* - 1 broke), both
    MEASURED; probes are guided by the measured order-3 slope (never used as a result).  E(N) -> (err or None, completed).
    Returns the record: N_star, the two runs, every probe, non-monotone flag, verdict."""
    probes = []

    def ev(N):
        v = E(N)
        if N not in [x[0] for x in probes]:
            probes.append((int(N), v[0], v[1]))
        return v

    def meets(v):
        return v[1] and v[0] is not None and v[0] <= e

    lo, hi = None, None                                  # lo: misses (err > e) or broke; hi: meets
    N = int(N0)
    for _ in range(max_probes):
        v = ev(N)
        if meets(v):
            hi = N if hi is None or N < hi else hi
        elif lo is None or N > lo:
            lo = N
        if hi is not None and lo is not None and hi - lo == 1:
            break
        if hi is not None and lo is not None and lo > hi:   # a miss above a meet: err(N) not monotone -> stop, record
            break
        if hi is None:                                   # go up
            ref = [(n, x) for n, x, ok in probes if ok and x is not None and x > 0]
            if ref:
                n1, x1 = max(ref, key=lambda t: t[0])
                g = int(math.ceil(n1 * (x1 / e) ** (1.0 / 3.0)))
            else:
                g = 2 * N
            N = max(N + 1, g, (lo or 0) + 1)
            if N > nmax:
                if nmax in [x[0] for x in probes]:
                    break
                N = nmax
            continue
        if lo is None:                                   # go down
            x1 = E(hi)[0]
            g = int(math.floor(hi * (x1 / e) ** (1.0 / 3.0))) if x1 and x1 > 0 else hi // 2
            N = max(1, min(hi - 1, g))
            if N < 1 or hi == 1:
                break
            continue
        vl, vh = E(lo), E(hi)                            # refine inside (lo, hi)
        if vl[1] and vl[0] and vh[0] and vl[0] > 0 and vh[0] > 0 and vl[0] != vh[0]:
            s = math.log(vh[0] / vl[0]) / math.log(float(hi) / lo)
            g = int(round(lo * (e / vl[0]) ** (1.0 / s))) if s < 0 else (lo + hi) // 2
        else:
            g = (lo + hi) // 2
        N = min(hi - 1, max(lo + 1, g))
        if N in [x[0] for x in probes]:
            break
    out = dict(e_target=e, N_eq_dt=int(N0), probes=[dict(N=n, err=x, completed=ok) for n, x, ok in sorted(probes)],
               n_probes=len(probes))
    if hi is None:
        out.update(N_star=None, verdict="ARK3 does not reach this error up to N = %d (dt = window / %d)" % (nmax, nmax))
        return out
    if lo is not None and lo > hi:
        out.update(N_star=hi, err_N_star=E(hi)[0], non_monotone=True,
                   non_monotone_runs=[dict(N=n, err=x, completed=ok) for n, x, ok in sorted(probes)],
                   verdict="err(N) NOT monotone: N %d meets but N %d > N %d misses; measured runs: %s" % (
                       hi, lo, hi, sorted((n, x) for n, x, ok in probes)))
        return out
    if lo is None or hi - lo != 1:
        out.update(N_star=hi, verdict="search did not close (probe cap %d): N* - 1 not measured" % max_probes)
        out["err_N_star"] = E(hi)[0]
        return out
    vh, vl = E(hi), E(lo)
    if lo >= 2 and vl[1]:                                # the local monotonicity check: one more run at N* - 2
        ev(lo - 1)
        out["probes"] = [dict(N=n, err=x, completed=ok) for n, x, ok in sorted(probes)]
        out["n_probes"] = len(probes)
    out.update(N_star=hi, err_N_star=vh[0], N_star_minus_1=lo, err_N_star_minus_1=vl[0], broke_N_star_minus_1=not vl[1])
    # monotonicity: any measured run above N* that misses, or below N* - 1 that meets
    nm = [dict(N=n, err=x, completed=ok) for n, x, ok in probes if (n > hi and not (ok and x is not None and x <= e)) or
          (n < lo and ok and x is not None and x <= e)]
    out["non_monotone"] = bool(nm)
    out["non_monotone_runs"] = nm
    if not vl[1]:
        out["verdict"] = "ARK3 breaks before reaching this error (N* - 1 = %d breaks; N* = %d meets it)" % (lo, hi)
    else:
        out["verdict"] = "exact: N* = %d meets (err %.4g <= %.4g), N* - 1 = %d misses (err %.4g)" % (hi, vh[0], e, lo,
                                                                                                vl[0])
    if nm:
        out["verdict"] += "; err(N) NOT monotone among the measured runs (%s)" % nm
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "cases", "ref", "arms", "ark3"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--allow-ark3", action="store_true")
    ap.add_argument("--Ns", default=None, help=argparse.SUPPRESS)        # tests only: the ladder (step counts)
    ap.add_argument("--window", default=None, help=argparse.SUPPRESS)    # tests only
    ap.add_argument("--grid-every", default=None, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--toy-base", default=None, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--nmax", default=None, help=argparse.SUPPRESS)      # tests only
    a = ap.parse_args(argv)
    test_only = [k for k in ("Ns", "window", "grid_every", "toy_base", "nmax") if getattr(a, k)]
    try:
        if test_only and os.environ.get("SLURM_JOB_ID"):
            raise Refused("test-only switches %s inside Slurm" % test_only)
        if a.cmd == "plan":
            for c, N, M in plan():
                print("%s N %d dt/h_RK3 %.4g (window %d h_RK3)" % (c, N, M, WINDOW))
            return 0
        if a.cmd == "cases":
            print(" ".join(LADDER_N))
            return 0
        if not (a.out and a.work and a.case):
            raise Refused("--out, --work and --case are required")
        return {"ref": ref, "arms": arms, "ark3": ark3}[a.cmd](a)
    except Exception as e:                                # noqa: BLE001
        if type(e).__name__ != "Refused":
            raise
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
