"""ltj.py -- the driver of the two lean 3-D GPU jobs (spec experiments/S5_3d/spec/LEAN_TWO_JOBS_spec.md v1; decisions
../LOG.md).  Thin: every number path is the smooth-flux full job's (smooth_flux_cmp/code/sfc.py of this tree = the
SMOOTH LOCAL WAVE SPEED flux, 2ad0550d lineage) and through it foc / lowq / hfa / s5_run, wrapped in-process, never
edited.  On top, in EVERY process of the job (references and every method):

  smooth positivity   sfc.install_smooth_flux -> the flux patch, THEN spos.install(sigma = 0.5) (smooth_positivity/code/
                      spos.py, f3492d8b): the 0/1 JAX-Fluids interpolation limiter becomes the C-infinity blend; theta = 1
                      (the production face, bit for bit) wherever both margins are >= sigma.  The reference record's
                      f / J f fingerprint is taken with both patches, so a process without the treatment is refused by
                      sfc's own check; every row carries row['smooth_positivity'].  The flux limiter is production (counted).
  per-step monitor    every observed state of every run (s5_run's obs, every step): finite state, finite f, min rho,
                      min p, faces with theta < 1 (the counted f of the E31 runner: JAX-Fluids' positivity counters with
                      the smooth limiter installed = faces with theta < 1) and the flux-limiter sum.  Series -> an npz on
                      the pool (sha in the row), summary -> row['lean_monitor'].  The reference process: the same probe
                      after EVERY RK3 step (warm-up, h/4, h/8, h/2), record ltj_ref_monitor/<case>.json.
  finiteness guard    the first observed state with a non-finite state or f: the last clean and the first bad state are
                      dumped (npz, pool) and the run is aborted at once (GuardAbort); its row becomes a BREAK
                      ('broke:nonfinite_guard', a miss for every search), never a code error.
  scope               foc's case registries cut to the job's cases; the report's comparator columns cut to the cold
                      variants (RK3, RK4, ARK3, ARK4: one variant each).
  ref checkpoints     (7 Nov, mit_preemptable) sfc.build_reference -> build_reference_ckpt: the same loops, resumable
                      per leg (h/4, h/8, h/2) from <work>/ltj_ref_ckpt/<case> (state + monitor series, atomic, every
                      LTJ_REF_CKPT_S = 600 s or LTJ_REF_CKPT_STEPS steps, and at each leg end); bit-identical to an
                      uninterrupted run; resumes recorded in json/<camp>/ltj_ref_resume/<case>.json, the folder deleted
                      after the final reference record.  Arms / comparators: hfa / foc's own rung and run caches.
  warm search         (9 Nov, Sanaa option A) ARK3 / ARK4 ONLY: `ark3 ... --search-start warm` and `cmp --scheme ark4 ...
                      --search-start warm` swap hfa.search (in-process, hfa.py / foc.py unchanged) for ltj_warm's search:
                      the same exact measured pair (N* meets, N* - 1 misses, + the N* - 2 check run), started from the
                      nearest finished rung N*_prev (e_prev / e)^(1/p) and the runs already on disk; no finished rung, or
                      a non-monotone / unclosed warm search -> hfa.search's cold start, unchanged (record only).  RK3 /
                      RK4: cold, unchanged (the flag is refused for them).  LTJ_SEARCH_DRY=1 (CPU dry run only): the case
                      wiring is stubbed and the search stops (rc 78) at the first step count with no run on disk.
Commands
  python -B ltj.py config --job J --py PY --out OUT --work W --stock-work WH --sched-state S [--nets ...]  (no jax)
  <jax py> -B ltj.py ident --out OUT --case C       the one-step production identity (stock flux + stock limiter, RK3 h/4
                                                    to the first stored c > 0 of the stored production reference)
  <jax py> -B ltj.py ref|arms|ark3|cmp <sfc options> sfc's commands, wrapped as above
  <jax py> -B ltj.py selftest --case C --dump D     the guard + probe on the real f (CPU dry run)
  <jax py> -B ltj.py fluxcheck --case SHV_64|TGC_64 --root R   the smooth-flux install check on the real f (CPU dry run)
  <jax py> -B ltj.py refresume --case SHV_64 --root R --run-dir X [--kill-at K]   reference checkpoints on the real f
                                                    (CPU dry run; --compare A B --want-resumes n: bit identity, no jax)
  <jax py> -B ltj.py armsmoke --out O --work W      (CPU dry run, 7 Nov) hfa's real arms entry point on TGV16: 3 g10
                                                    step + one RK4 / RK3 comparator step; all integrators / ml3d from SI
  python -B ltj.py report --out OUT --price-root P --work W [--final]              (no jax)
Exit 0 ok; 1 failed; 2 refused; 3 identity FAIL."""
import atexit
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))                      # the stamped tree root (integrators/, ml3d/)
# 7 Nov (job 28233542, every arms task rc 1): the stamped root FIRST on sys.path, before any import.  foc.py:47-48
# APPENDS SI (after site-packages); the venv's jax_fvm_parent.pth puts the MAIN tree root on sys.path ahead of it; c3d /
# a3c / s5_run then skip their own insert ("if SI not in sys.path"), so `integrators` / `ml3d` resolved to the MAIN tree
# (its rhem3 has no preset_switches).  Code dirs inserted later go above SI; none of them holds integrators / ml3d.
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "smooth_positivity", "code"), os.path.join(S5, "smooth_flux_cmp", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import sfc as S  # noqa: E402  (foc -> lowq -> hfa ... before any jax; no jax here)
import spos as SP  # noqa: E402
import ltj_checks as LC  # noqa: E402  (pure python)
import ltj_warm as WS  # noqa: E402  (pure python; 9 Nov: ARK3 / ARK4 warm-started search)

F, H, Q = S.F, S.H, S.Q
SIGMA = SP.SIGMA
IDENT_TOL = 1e-12                  # one-step identity: rel l2 <= this = bit-level round-off (recorded: tight)
IDENT_GATE = 1e-9                  # gate: > this is more than round-off -> FAIL (the case's science is skipped)
MON_ENV, DUMP_ENV = "LTJ_MON", "LTJ_DUMP"
JOBS = {   # spec v2 (6 Nov): job 1 = the two NEW cases only (ljc.py); ident = the parent stored production case
    "1": dict(cases=("SHV_64", "TGC_64"), arms=("plain",), new=True, ident={"SHV_64": "H1_64", "TGC_64": "TGVL_64"},
              words="low q (v2): strong heater with variable density + conduction-dominated Taylor-Green, plain Picard"),
    "2": dict(cases=("KHr_64", "TGVL_64"), arms=("plain", "netA", "netB"), new=False,
              ident={"KHr_64": "KHr_64", "TGVL_64": "TGVL_64"}, words="high q: plain + NN2 netA + netB"),
}
SPEC_LADDERS = {"KHr_64": (2000, (100, 80, 65, 50, 40, 33, 25, 20)), "TGVL_64": (2000, (80, 65, 50, 40, 33, 25, 20))}
IDENT_WIN = {"H1_64": 3393, "TGVL_64": 2000, "KHr_64": 2000}      # the stored production cases the identity runs on
CASE_ROOT_ENV = "LTJ_CASE_ROOT"                                 # job 1: ljc's setup records + start states (pool)
COMPS = ("rk3", "rk4", "ark3", "ark4")       # cold, one variant each (spec)
DECLARED_MIB = {"ident": 8192, "ref": 8192, "arms_plain": 10240, "arms_net": 12288, "cmp_rk3": 8192,
                "cmp_rk4": 8192, "cmp_ark3": 10240, "cmp_ark4": 10240, "setup": 10240, "prices": 12288}
STATE = {"cmd": None, "job": None, "wired": False}
_ORIG = {}
_MON = {"ctx": None, "cur": None, "ref": None}


class GuardAbort(FloatingPointError):
    """the finiteness guard: a non-finite state or f was observed (the run is aborted at once)"""


class Refused(Exception):
    pass


def say(msg):
    print("[ltj %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ monitor (pure)
PROBE_COLS = ("t", "finite_u", "finite_f", "rho_min", "p_min", "faces_theta_lt_1", "flux_limiter_sum")


class Monitor:
    """per-step record + finiteness guard of ONE run (or one reference process).  probe(u) -> 6 numbers
    (finite_u, finite_f, rho_min, p_min, faces theta < 1, flux-limiter sum); np = numpy"""

    def __init__(self, probe, np, tag, dump_dir=None, keep_last=True):
        import array
        self.probe, self.np, self.tag, self.dump_dir = probe, np, tag, dump_dir
        self.buf, self.ncol, self.last, self.keep_last = array.array("d"), None, None, keep_last
        self.fired = None

    @property
    def rows(self):
        """the series as an (n, ncol) numpy array (compact flat storage: a reference process observes ~14 W steps)"""
        if not self.ncol:
            return self.np.zeros((0, len(PROBE_COLS)))
        return self.np.frombuffer(self.buf, dtype=self.np.float64).reshape(-1, self.ncol).copy()

    def observe(self, t, u, extra=None):
        v = [float(x) for x in self.np.asarray(self.probe(u)).ravel()[:6]]
        r = [float(t)] + v + ([float(e) for e in extra] if extra else [])
        if self.ncol is None:
            self.ncol = len(r)
        self.buf.extend(r)
        if not (v[0] == 1.0 and v[1] == 1.0):
            n = len(self.buf) // self.ncol
            self.fired = dict(step_index=n - 1, t=float(t), finite_u=bool(v[0] == 1.0),
                              finite_f=bool(v[1] == 1.0), dumps=self.dump(t, u))
            raise GuardAbort("finiteness guard (%s): non-finite %s at observed step %d, t = %r" % (
                self.tag, "state" if v[0] != 1.0 else "f", n - 1, float(t)))
        if self.keep_last:
            self.last = (float(t), u)

    def dump(self, t, u):
        if not self.dump_dir:
            return dict(saved=False, reason="%s not set (laptop / test)" % DUMP_ENV)
        os.makedirs(self.dump_dir, exist_ok=True)
        out = {}
        for k, (tt, uu) in (("last_clean", self.last), ("first_bad", (float(t), u))):
            if uu is None:
                out[k] = dict(saved=False, reason="no clean state observed before the bad one (the run's first state)")
                continue
            p = os.path.join(self.dump_dir, "%s__%s.npz" % (self.tag, k))
            self.np.savez_compressed(p, u=self.np.asarray(uu, dtype=self.np.float64), t=self.np.float64(tt))
            out[k] = dict(saved=True, path=p, sha256=sha_file(p), t=tt)
        return out

    def summary(self):
        np = self.np
        R = self.rows
        if not len(R):
            return dict(n_observed=0, guard=self.fired)
        rho, p, th, fl = R[:, 3], R[:, 4], R[:, 5], R[:, 6]
        fr, fp = np.isfinite(rho), np.isfinite(p)
        return dict(n_observed=int(len(R)), all_finite=bool(np.all((R[:, 1] == 1.0) & (R[:, 2] == 1.0))),
                    rho_min=float(rho[fr].min()) if fr.any() else None, p_min=float(p[fp].min()) if fp.any() else None,
                    rho_min_step=int(np.where(fr, rho, np.inf).argmin()) if fr.any() else None,
                    p_min_step=int(np.where(fp, p, np.inf).argmin()) if fp.any() else None,
                    nonpositive_rho_steps=int(np.sum(fr & (rho <= 0))), nonpositive_p_steps=int(np.sum(fp & (p <= 0))),
                    steps_with_theta_lt_1=int(np.sum(th > 0)), faces_theta_lt_1_max=float(np.nanmax(th)),
                    faces_theta_lt_1_median=float(np.nanmedian(th)),
                    flux_limiter_steps=int(np.sum(fl > 0)), flux_limiter_sum_max=float(np.nanmax(fl)),
                    guard=self.fired, columns=list(PROBE_COLS))

    def save(self, path):
        if not path:
            return dict(saved=False, reason="%s not set (laptop / test)" % MON_ENV)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        a = self.rows
        tmp = path + ".tmp.%d.npz" % os.getpid()
        self.np.savez_compressed(tmp, series=a, columns=self.np.asarray(list(PROBE_COLS) + ["dt"][:a.shape[1] - 7]))
        os.replace(tmp, path)
        return dict(saved=True, path=path, sha256=sha_file(path), rows=int(a.shape[0]))


def guard_row(row, kind, fired):
    """a run the guard aborted: a BREAK row (never a code error); returns (row, kind)"""
    if not fired:
        return row, kind
    row = dict(row)
    row["guard_original_status"] = row.get("status")
    row["guard_original_kind"] = kind
    for k in ("error", "traceback"):
        if k in row:
            row["guard_" + k] = row.pop(k)
    row["status"] = "broke:exception"                   # hfa.arms' own break status (an options-less row is accepted)
    row["exception"] = "GuardAbort: non-finite %s at observed step %s (t = %r)" % (
        "state" if not fired.get("finite_u") else "f", fired.get("step_index"), fired.get("t"))
    row["guard_break"] = True
    row["completed"] = False
    row["broke_reason"] = "finiteness guard: non-finite %s at observed step %d (t = %r); run aborted, states dumped" % (
        "state" if not fired.get("finite_u") else "f", fired.get("step_index"), fired.get("t"))
    return row, "broke"


# ------------------------------------------------------------------------------------------------ jax-side pieces
def make_probe(case, jax, jnp, np):
    """probe(u) -> [finite u, finite f, min rho, min p, faces theta < 1 (interpolation-limiter counter), flux-limiter
    sum] in ONE jitted call (the E31 runner's counted f, as smooth_positivity/code/spv.py); the cost ledger never sees it"""
    Lm = getattr(getattr(getattr(case, "R31", None), "Z", None), "L", None)
    if Lm is None or not hasattr(Lm, "make_counted"):  # a ctx16-built case (job 1): the same counted f, e17_gpu
        import e17_gpu as Lm
    if getattr(Lm, "jnp", None) is None:
        Lm.jnp = jnp
    fc = Lm.make_counted(case.cx.ops.RC)
    g = float(case.cx.gas[0])

    def pr(u):
        f, cnt = fc(u)
        rho = u[0]
        vel = u[1:4] / rho
        p = (g - 1.0) * (u[4] - 0.5 * rho * jnp.sum(vel * vel, axis=0))
        one = jnp.asarray(1.0, dtype=jnp.float64)
        return jnp.stack([jnp.where(jnp.all(jnp.isfinite(u)), one, 0.0), jnp.where(jnp.all(jnp.isfinite(f)), one, 0.0),
                          jnp.min(rho).astype(jnp.float64), jnp.min(p).astype(jnp.float64),
                          jnp.asarray(cnt[0], dtype=jnp.float64), jnp.asarray(cnt[1], dtype=jnp.float64)])
    jp = jax.jit(pr)

    def probe(u):
        return np.asarray(jp(u))
    probe.fc = fc
    return probe


def mon_path(root, rel):
    return os.path.join(root, rel.replace(".npz", "__monitor.npz")) if root else None


PATCH_MIN = 1e-10                  # sfc's own 'the patch changed it' threshold (rel change of f, J v, hvp)


def install_flux_verified(case, jax, jnp, d, u_at, install):
    """sfc's flux patch (install = sfc.install_smooth_flux, called with verify False: the patch + jit caches cleared,
    byte-identical to its verify path) and sfc's verification, with ONE correction (7 Nov, jobs 28112997 / 28121460):
    sfc probes the Hessian-vector product along v = 1e-3 u_at.  Every term the patch replaces (the convective Riemann
    flux of the reconstructed states) is homogeneous of degree 1 in u (F(lam U) = lam F(U), HLLC and the smooth-speed
    Rusanov alike), so f'(u) u = f(u) and, differentiated along w, f''(u)[u, w] = 0 for BOTH fluxes: the hvp along u
    cannot see the patch (measured 2e-15 .. 6e-14 relative = round-off) and sfc refused a patch that changed f by
    5-17 %.  Here the hvp is probed along v = w = f(u_at) (not collinear with u); the hvp along u is recorded only.
    Refused (sfc's thresholds, unchanged) unless f, J v and the hvp along f all change by > 1e-10 and f is finite."""
    pr = case.prob
    nrm = lambda x: float(jnp.linalg.norm(x))                                  # noqa: E731
    f_b = pr._f(u_at)
    j_b = pr.jvp(u_at, f_b)
    hv = getattr(pr, "_hv", None)
    h_b = hv(u_at, f_b, f_b) if hv is not None else None
    hu_b = hv(u_at, 1e-3 * u_at, f_b) if hv is not None else None
    info = dict(install(case, jax, jnp, d, u_at, False))
    f_a = pr._f(u_at)
    j_a = pr.jvp(u_at, f_b)
    df = nrm(f_a - f_b) / nrm(f_b)
    dj = nrm(j_a - j_b) / nrm(j_b)
    dh = (nrm(hv(u_at, f_b, f_b) - h_b) / max(nrm(h_b), 1e-300)) if hv is not None else None
    dhu = (nrm(hv(u_at, 1e-3 * u_at, f_b) - hu_b) / max(nrm(hu_b), 1e-300)) if hv is not None else None
    ok = bool(jnp.all(jnp.isfinite(f_a)))
    active = bool(ok and df > PATCH_MIN and dj > PATCH_MIN and (dh is None or dh > PATCH_MIN))
    info.update(label="PASS" if active else "FAIL", rel_change_of_f=df, rel_change_of_jv=dj, rel_change_of_hvp=dh, finite=ok,
                hvp_direction="v = w = f(u_at)", rel_change_of_hvp_along_u=dhu,
                verified="ltj.install_flux_verified: f, J f, hvp(f, f) changed by > %g, f finite" % PATCH_MIN,
                hvp_note="sfc's direction v = 1e-3 u_at is blind to the patch (degree-1 homogeneity of the convective "
                         "flux: f''(u)[u, .] = 0 for both fluxes); recorded as rel_change_of_hvp_along_u, not gated")
    if not active:                    # RECORD ONLY (Sanaa 7 Nov: pre-science checks never block)
        S.warn("smooth flux patch check FAIL (rel change of f %.3g, J v %.3g, hvp along f %s, finite %s; hvp along u "
               "%s)" % (df, dj, dh, ok, dhu))
    return info


def install_x(case, jax, jnp, d, u_at, verify=True):
    """sfc's flux patch, then the smooth positivity treatment, then the per-step probe of this process"""
    import numpy as np
    if verify:
        info = install_flux_verified(case, jax, jnp, d, u_at, _ORIG["install"])
    else:
        info = _ORIG["install"](case, jax, jnp, d, u_at, False)
    pinfo = SP.install(case, jax, jnp, SIGMA, u_at=u_at if verify else None)
    case.spos = dict(sigma=SIGMA, sigma_repr=repr(SIGMA), rule=SP.RULE, floor_ratio=pinfo["floor_ratio"])
    case.ltj_probe = make_probe(case, jax, jnp, np)
    if STATE["cmd"] == "ref":
        _patch_ref_step(case, np)
    return dict(info, smooth_positivity=pinfo)


def _patch_ref_step(case, np):
    """the reference process: every RK3 step of sfc.ref (warm-up, h/4, h/8, h/2) observed by the probe + guard"""
    from integrators.baseline import rk3 as RK
    if getattr(RK.make_rk3, "_ltj", False):
        return
    orig = RK.make_rk3
    mon = Monitor(case.ltj_probe, np, "ref__%s" % case.name, dump_dir=_dump_dir(case.name))
    mon.keep_last = True
    _MON["ref"] = dict(mon=mon, case=case.name, t=[0.0])

    def make_rk3_mon(f, jit=None):
        step0 = orig(f, jit=jit)

        def step(u, dt):
            u2 = step0(u, dt)
            _MON["ref"]["t"][0] += float(dt)
            mon.observe(_MON["ref"]["t"][0], u2, extra=(float(dt),))
            return u2
        return step
    make_rk3_mon._ltj = True
    RK.make_rk3 = make_rk3_mon


def _dump_dir(case_name):
    r = os.environ.get(DUMP_ENV)
    return os.path.join(r, case_name) if r else None


def watched_x(case, base, mon):
    run0 = _ORIG["watched"](case, base, mon)

    def run_(c_, M_, obs=None):
        if obs is None:
            return run0(c_, M_)
        import numpy as np
        probe = getattr(case, "ltj_probe", None)
        if probe is None:
            raise Refused("%s: no per-step probe in this process (smooth positivity not installed?)" % case.name)
        ctx = _MON.get("ctx") or {}
        M = Monitor(probe, np, ctx.get("tag") or "%s__M%s" % (case.name, M_), dump_dir=_dump_dir(case.name))
        _MON["cur"] = M

        def obs3(t, u):
            M.observe(t, u)
            obs(t, u)
        return run0(c_, M_, obs=obs3)
    return run_


def one_run_x(case, sname, M, N, mon, rel, extra):
    try:
        rel_name, _keys = F.lf_name({}, extra, case, N)
    except Exception:                                    # noqa: BLE001
        rel_name = "x/%s__N%05d.npz" % (case.name, int(N))
    _MON["ctx"] = dict(tag=os.path.basename(rel_name).replace(".npz", ""), rel=rel_name)
    _MON["cur"] = None
    row, kind = _ORIG["one_run"](case, sname, M, N, mon, rel, extra)
    Mo = _MON["cur"]
    row["smooth_positivity"] = dict(getattr(case, "spos", None) or {}, installed=SP.installed_sigma(case))
    if Mo is not None:
        lm = Mo.summary()
        try:
            lm["series"] = Mo.save(mon_path(os.environ.get(MON_ENV), rel_name))
        except Exception as ex:                          # noqa: BLE001  a record; a missing series is a report check
            lm["series"] = dict(saved=False, reason="%s: %s" % (type(ex).__name__, str(ex)[:200]))
        row["lean_monitor"] = lm
        row, kind = guard_row(row, kind, Mo.fired)
    else:
        row["lean_monitor"] = dict(n_observed=0, note="no observed run (the run raised before its first state?)")
    _MON["ctx"], _MON["cur"] = None, None
    return row, kind


def patch_x(out):
    _ORIG["patch"](out)
    if "one_run" not in _ORIG:
        _ORIG["one_run"], _ORIG["watched"] = H.one_run, H.watched
        H.one_run, H.watched = one_run_x, watched_x


def scope(job, extra=()):
    keep = set(JOBS[job]["cases"]) | set(extra)
    if JOBS[job]["new"]:
        keep = set(c for c in keep if c in F.ALL)        # the new cases whose setup record is complete (ljc.wire)
    for reg in (F.ALL, F.LOWQ, F.HIGHQ, F.PART_OF):
        for k in [k for k in reg if k not in keep]:
            reg.pop(k)
    miss = [c for c in JOBS[job]["cases"] if c not in F.ALL]
    if miss and not JOBS[job]["new"]:
        raise Refused("scope: cases %s are not in foc's registries" % miss)
    for c in [c for c in JOBS[job]["cases"] if c in SPEC_LADDERS]:
        w, r = SPEC_LADDERS[c]
        if F.win_of(c) != w or tuple(F.ALL[c]["rungs"]) != tuple(r):
            S.warn("%s: foc's window / rungs %s / %s are not the spec's %s / %s (the spec's are passed explicitly)" % (
                c, F.win_of(c), F.ALL[c]["rungs"], w, r))


def wire(job):
    if STATE["wired"]:
        return
    if job not in JOBS:
        raise Refused("LTJ_JOB must be 1 or 2 (got %r)" % job)
    if not hasattr(S, "soft_flux"):
        raise Refused("sfc.py of this tree is not the smooth local wave speed flux (no soft_flux)")
    if JOBS[job]["new"]:
        import ljc
        root = os.environ.get(CASE_ROOT_ENV)
        if not root:
            raise Refused("%s is not set (job 1: the new cases' setup root)" % CASE_ROOT_ENV)
        done = [c for c in JOBS[job]["cases"] if ljc.record_complete(root, c)]
        if done:
            ljc.wire(root, done)                         # BEFORE sfc.patch (it captures nnj.case_of then)
        STATE["new_done"] = done
    scope(job)
    _ORIG.update(install=S.install_smooth_flux, patch=S.patch)
    S.install_smooth_flux = install_x
    S.patch = patch_x
    STATE.update(wired=True, job=job)


# ------------------------------------------------------------------------------------------------ ident
def ident(a):
    import nnj as NJ                                    # FIRST (s5_run asserts jax is not imported yet)
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    name = a.case
    if name not in IDENT_WIN:
        raise Refused("ident: %s is not a stored production case %s" % (name, sorted(IDENT_WIN)))
    p_out = os.path.join(F.jroot(a.out), "identity", "%s.json" % name)
    if os.path.exists(p_out):
        r = json.load(open(p_out))
        if r.get("code_commit") == H.code_commit() and r.get("verdict") in ("PASS", "FAIL"):
            say("ident %s: done (%s)" % (name, r["verdict"]))
            return 0 if r["verdict"] == "PASS" else 3
    case = NJ.case_of(name, IDENT_WIN[name])           # the STOCK case: production flux + production limiter
    p0 = case.R31.ref_path(name, 0)
    d0 = os.path.dirname(p0)
    cs = sorted(int(m.group(1)) for m in (H.H4_RE.match(f) for f in os.listdir(d0)) if m)
    c1 = min(c for c in cs if c > 0)
    p1 = os.path.join(d0, "h4_%06d.npy" % c1)
    u0f = np.load(p0)
    if not np.array_equal(u0f, np.asarray(case.u0)):
        raise Refused("%s: the stored c 0 file is not the case's u0" % name)
    h = float(case.h)
    nst = 4 * c1
    probe = make_probe(case, jax, jnp, np)
    pr0 = [float(x) for x in probe(case.u0)]
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    t1 = time.perf_counter()
    u = case.u0
    for _ in range(nst):
        u = step(u, h / 4)
    jax.block_until_ready(u)
    wall = time.perf_counter() - t1
    ua, ur = np.asarray(u, dtype=np.float64), np.load(p1)
    nr = float(np.linalg.norm(ur))
    rel = float(np.linalg.norm(ua - ur)) / nr
    mx = float(np.max(np.abs(ua - ur)))
    verdict = "PASS" if (np.all(np.isfinite(ua)) and rel <= IDENT_GATE) else "FAIL"     # RECORD ONLY (7 Nov)
    pr1 = [float(x) for x in probe(u)]
    say("ident %s: production identity %s (rel l2 %.3g, max abs %.3g, %d steps to c %d); now the record-only smooth "
        "comparison" % (name, verdict, rel, mx, nst, c1))
    # the size of the physics change over the same steps (record only): smooth flux (d by sfc's rule) + smooth positivity
    g = float(case.cx.gas[0])
    dsoft = S.SOFT_D * S.mean_sound_speed(np.asarray(case.u0), g, np)
    try:                         # a record-only step never decides the identity gate (7 Nov: it killed both jobs)
        inst = install_x(case, jax, jnp, dsoft, case.u0, verify=True)
        step2 = RK.make_rk3(case.prob._f, jit=jax.jit)
        u2 = case.u0
        for _ in range(nst):
            u2 = step2(u2, h / 4)
        u2a = np.asarray(u2, dtype=np.float64)
        svp = dict(rel_l2=float(np.linalg.norm(u2a - ua)) / float(np.linalg.norm(ua)),
                   max_abs=float(np.max(np.abs(u2a - ua))))
    except (Refused, S.Refused, SP.Refused) as ex:
        inst, svp = dict(error="REFUSED: %s" % ex), dict(rel_l2=None, max_abs=None)
        say("ident %s: record-only smooth comparison REFUSED (%s); the verdict is the production identity's" % (name, ex))
    rec = dict(case=name, N=None, verdict=verdict, tol_rel_l2=IDENT_TOL, gate_rel_l2=IDENT_GATE,
               tight=bool(rel <= IDENT_TOL),
               rule="RK3 (integrators/baseline/rk3.make_rk3) at h_RK3/4, %d steps from the stored u0 (c 0) under the "
                    "PRODUCTION flux and limiter, vs the stored production reference state at c %d (%s); PASS iff finite "
                    "and rel l2 <= %g (more than round-off fails); tight iff <= %g.  RECORD ONLY: never gates science "
                    "(Sanaa, 7 Nov)." % (
                        nst, c1, p1, IDENT_GATE, IDENT_TOL),
               c1=c1, steps=nst, h_rk3=h, stored_state=dict(path=p1, sha256=sha_file(p1)),
               stored_u0=dict(path=p0, sha256=sha_file(p0)), rel_l2=rel, max_abs=mx,
               bit_equal=bool(np.array_equal(ua, ur)), wall_s=wall,
               probe_stock=dict(columns=list(PROBE_COLS[1:]), at_u0=pr0, at_c1=pr1),
               smooth_vs_production_at_c1=dict(svp, d=dsoft, d_repr=repr(dsoft),
                                               install=inst, note="record only: the size of the physics change "
                                                                  "(smooth flux + smooth positivity) over the same steps"),
               device=H.C.device(), node=os.environ.get("SLURMD_NODENAME"), job=os.environ.get("SLURM_JOB_ID"),
               code_commit=H.code_commit(), utc=H.C.utc())
    H.wjson(p_out, rec)
    say("ident %s: %s (rel l2 %.3g, max abs %.3g, bit equal %s, %d steps to c %d; smooth vs production %s)" % (
        name, verdict, rel, mx, rec["bit_equal"], nst, c1, rec["smooth_vs_production_at_c1"]["rel_l2"]))
    return 0                                            # record only: the verdict is in the record / LEAN_CHECKS


# ------------------------------------------------------------------------------------------------ fluxcheck (CPU dry run)
def fluxcheck(a):
    """CPU dry run (job 1's ctx16-built cases at u(0): an E31 context needs a GPU): build the REAL JAX-Fluids f of the
    case, then install_flux_verified exactly as install_x(verify=True) calls it (the ident / ref / selftest path).
    Prints and writes the changes of f, J f, hvp along f (gated) and hvp along u (sfc's old direction, record only)."""
    import ljc
    jax = ljc._jax()
    import jax.numpy as jnp
    import numpy as np
    label, root = a.case, a.root
    if label not in ljc.LABELS:
        raise Refused("fluxcheck: %s is not one of %s" % (label, ljc.LABELS))
    parent, num, _src = ljc.load_src(label)
    if label == "SHV_64":
        d = ljc.setup_dir(root, label)
        ljc.write_setup_files(d, ljc.shv_case(parent), num)
        cx = ljc._make_ctx(label, d, ljc.SRC[label]["family"], "fluxcheck (CPU dry run)", heater=True)
    else:
        cx, _fl, _w = ljc._tgc_ctx(root, ljc.K_TRIAL, parent, num, "fluxcheck")
    cs = ljc._case(label, cx, np.asarray(cx.S.u), float(cx.S.t), ljc.stock_dir(root, label),
                   dict(window=1, rungs=[1, 1], words="fluxcheck (CPU dry run)"))
    dsoft = S.SOFT_D * S.mean_sound_speed(np.asarray(cs.u0), float(cx.gas[0]), np)
    info = install_flux_verified(cs, jax, jnp, dsoft, cs.u0, _ORIG["install"])
    say("fluxcheck %s: ACCEPTED: rel change of f %.3g, J f %.3g, hvp along f %.3g (gated); hvp along u %.3g (record)" % (
        label, info["rel_change_of_f"], info["rel_change_of_jv"], info["rel_change_of_hvp"],
        info["rel_change_of_hvp_along_u"]))
    H.wjson(os.path.join(root, "fluxcheck_%s.json" % label), dict(case=label, at="u(0)", info=info))
    return 0


# ------------------------------------------------------------------------------------------------ refresume (CPU dry run)
def refresume(a):
    """CPU dry run of the reference checkpoints on the REAL JAX-Fluids f (job 1's ctx16-built case at u(0), stock flux:
    the resume mechanics, not the science): build_reference_ckpt with the real RK3 step (jax.jit) over a tiny window
    (grid 1..W, h = the case's h_RK3 x 1e-3), a numpy probe monitor through _MON / _mon_get / _mon_set, checkpoints
    every --ckpt-steps steps.  --kill-at K: SIGKILL of this process at its K-th step (a preemption: GraceTime 0).
    Writes <run-dir>/result.json (record minus walls, sha of each leg's last state, of the h/4 grid files and of the
    monitor series) once complete.  Compare two run dirs with --compare A B (no jax)."""
    import signal
    import ljc
    jax = ljc._jax()
    import jax.numpy as jnp
    import numpy as np
    from integrators.baseline import rk3 as RK
    label, root, rd = a.case, a.root, a.run_dir
    parent, num, _src = ljc.load_src(label)
    if label == "SHV_64":
        d = ljc.setup_dir(root, label)
        ljc.write_setup_files(d, ljc.shv_case(parent), num)
        cx = ljc._make_ctx(label, d, ljc.SRC[label]["family"], "refresume (CPU dry run)", heater=True)
    else:
        cx, _fl, _w = ljc._tgc_ctx(root, ljc.K_TRIAL, parent, num, "refresume")
    cs = ljc._case(label, cx, np.asarray(cx.S.u), float(cx.S.t), ljc.stock_dir(root, label),
                   dict(window=1, rungs=[1, 1], words="refresume (CPU dry run)"))
    h = float(cs.h) * 1e-3
    W = int(a.window)
    g = float(cx.gas[0])

    def probe(u):
        x = np.asarray(u)
        rho = x[0]
        vel = x[1:4] / rho
        p = (g - 1.0) * (x[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
        return np.array([float(np.all(np.isfinite(x))), 1.0, float(rho.min()), float(p.min()), 0.0, 0.0])
    mon = Monitor(probe, np, "refresume__%s" % label)
    _MON["ref"] = dict(mon=mon, case=label, t=[0.0])
    step0 = RK.make_rk3(cs.prob._f, jit=jax.jit)
    last, n = {}, [0]

    def step(u, dt):
        n[0] += 1
        if a.kill_at and n[0] == int(a.kill_at):
            say("refresume: SIGKILL at step %d of this process (a preemption)" % n[0])
            os.kill(os.getpid(), signal.SIGKILL)
        u2 = step0(u, dt)
        _MON["ref"]["t"][0] += float(dt)
        mon.observe(_MON["ref"]["t"][0], u2, extra=(float(dt),))
        last[repr(float(dt))] = u2
        return u2
    u = cs.u0
    for _ in range(4):                                   # the 'warm-up' (redone by every process, as sfc.ref)
        u = step(u, h / 4)
    u0 = jnp.asarray(np.asarray(u))
    ext = os.path.join(rd, "h4")

    def save(c, uu):
        H._save_npy(os.path.join(ext, "h4_%06d.npy" % c), uu)

    def load(c):
        return jnp.asarray(np.load(os.path.join(ext, "h4_%06d.npy" % c)))

    def norms(x, y):
        x, y = np.asarray(x), np.asarray(y)
        return dict(rel_l2=float(np.linalg.norm(x - y) / np.linalg.norm(x)), scheme_norm=float(np.max(np.abs(x - y))))
    ck = RefCkpt(os.path.join(rd, "ckpt"), np, every_s=1e9, every_steps=int(a.ckpt_steps), mon_get=_mon_get,
                 mon_set=_mon_set)
    grid = list(range(1, W + 1))
    br = build_reference_ckpt(step, u0, h, W, grid, save, load, norms, lambda x: bool(jnp.all(jnp.isfinite(x))),
                              wave=lambda x: float(np.max(np.abs(np.asarray(x)))), block=jax.block_until_ready, ckpt=ck)
    res = dict(record={k: v for k, v in br.items() if not k.startswith("wall_") and k != "ltj_ckpt"},
               last_state_sha={"final state (end of the h/2 leg, always run to its end by the last process)":
                               arr_sha(np, last[repr(h / 2)])},
               h4_sha={str(c): arr_sha(np, np.load(os.path.join(ext, "h4_%06d.npy" % c))) for c in grid},
               monitor_sha=arr_sha(np, mon.rows), monitor_rows=int(len(mon.rows)), resumes=br["ltj_ckpt"]["resumes"],
               legs_resumed=[s_.get("resumed_leg") for s_ in br["ltj_ckpt"]["segments"] or []], h=h, window=W)
    H.wjson(os.path.join(rd, "result.json"), res)
    say("refresume %s: complete, %d resume(s) %s, monitor rows %d" % (label, res["resumes"], res["legs_resumed"],
                                                                   res["monitor_rows"]))
    return 0


def refresume_compare(pa, pb, want_resumes):
    """two refresume results: bit-identical record / leg end states / grid files / monitor series, and B's resumes"""
    A, B = json.load(open(os.path.join(pa, "result.json"))), json.load(open(os.path.join(pb, "result.json")))
    ok = []
    for k in ("record", "last_state_sha", "h4_sha", "monitor_sha", "monitor_rows"):
        ok.append((k, json.dumps(A[k], sort_keys=True) == json.dumps(B[k], sort_keys=True)))
    ok.append(("resumes of B = %s (got %s, legs %s)" % (want_resumes, B["resumes"], B["legs_resumed"]),
               int(B["resumes"]) == int(want_resumes)))
    ok.append(("A uninterrupted", int(A["resumes"]) == 0))
    for k, v in ok:
        say("refresume compare: %s %s" % ("OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 1


# ------------------------------------------------------------------------------------------------ selftest (CPU dry run)
def selftest(a):
    """the probe + the guard on the real f of a case (stock, no reference needed): a clean state passes, a state with
    one NaN cell aborts at once with both dumps written; the guard row rewrite of a synthetic code-error row"""
    import nnj as NJ
    import numpy as np
    import jax
    import jax.numpy as jnp
    os.environ[DUMP_ENV] = a.dump
    if a.case not in IDENT_WIN:
        raise Refused("selftest: %s is not a stored production case %s" % (a.case, sorted(IDENT_WIN)))
    case = NJ.case_of(a.case, IDENT_WIN[a.case])
    g = float(case.cx.gas[0])
    dsoft = S.SOFT_D * S.mean_sound_speed(np.asarray(case.u0), g, np)
    inst = install_x(case, jax, jnp, dsoft, case.u0, verify=True)
    M = Monitor(case.ltj_probe, np, "selftest__%s" % a.case, dump_dir=_dump_dir(a.case))
    ok = []
    M.observe(0.0, case.u0)
    ok.append(("clean state passes", M.fired is None and len(M.rows) == 1))
    bad = np.array(case.u0)
    bad[0, 1, 2, 3] = np.nan
    try:
        M.observe(1.0, jnp.asarray(bad))
        ok.append(("NaN state aborts", False))
    except GuardAbort as ex:
        ok.append(("NaN state aborts", "non-finite state" in str(ex)))
    dm = (M.fired or {}).get("dumps") or {}
    ok.append(("both dumps written", all((dm.get(k) or {}).get("saved") for k in ("last_clean", "first_bad"))))
    if (dm.get("last_clean") or {}).get("saved"):
        z = np.load(dm["last_clean"]["path"])
        ok.append(("last clean dump = u0", bool(np.array_equal(z["u"], np.asarray(case.u0)))))
    row, kind = guard_row({"status": "error:GuardAbort", "error": "x", "traceback": "tb"}, "error", M.fired)
    ok.append(("guard row = break with hfa's break status", kind == "broke" and row["status"] == "broke:exception"
               and row.get("guard_break") and "error" not in row))
    s = M.summary()
    ok.append(("summary", s["n_observed"] == 2 and s["guard"] is not None))
    for k, v in ok:
        say("selftest %s: %s %s" % (a.case, "OK  " if v else "FAIL", k))
    say("selftest %s: probe at u0 %s; smooth flux + positivity install %s" % (a.case, list(M.rows[0][1:]), {
        k: inst.get(k) for k in ("d", "rel_change_of_f")}))
    return 0 if all(v for _k, v in ok) else 1


# ------------------------------------------------------------------------------------------------ reference checkpoints
# 7 Nov (mit_preemptable: GraceTime 0, preemptions every 15-60 min; the SHV reference is ~5.5 h): sfc.ref's reference
# triple (h/4, then h/8 and h/2 over the window) resumes from a checkpoint.  sfc.py is NOT edited: ltj swaps
# sfc.build_reference (a module global, looked up at call time) for build_reference_ckpt, the same loops statement for
# statement, plus a checkpoint at c boundaries every LTJ_REF_CKPT_S s of wall (default 600) or LTJ_REF_CKPT_STEPS
# steps (default 0 = off) and at every leg end.  The warm-up (4 x 48 = 192 steps, seconds) is simply redone (it is
# deterministic; the checkpoint is keyed on the sha of the warmed start, so a start that differs is never resumed).
REF_CKPT_VERSION = 1
REF_CKPT_S_ENV, REF_CKPT_STEPS_ENV = "LTJ_REF_CKPT_S", "LTJ_REF_CKPT_STEPS"
REF_LEGS = ("ref", "fine", "coarse")                     # h/sub_ref (saved grid), h/sub_fine, h/sub_coarse
_CK = {"dir": None, "info": None}


def ref_ckpt_dir(work, case):
    return os.path.join(work, "ltj_ref_ckpt", case)


def ref_resume_json(out, case):
    return os.path.join(F.jroot(out), "ltj_ref_resume", "%s.json" % case)


def arr_sha(np, a):
    """sha256 of an array's dtype, shape and bytes (C order)"""
    a = np.ascontiguousarray(np.asarray(a))
    h = hashlib.sha256()
    h.update(("%s|%s|" % (a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _fsync_write(path, writer, mode="wb"):
    """writer(fh) into path.tmp.<pid>, flush + fsync, then rename onto path (atomic on POSIX)"""
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, mode) as fh:
        writer(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class RefCkpt:
    """the reference process's checkpoint folder: meta.json (the only file a resume trusts: written LAST, atomically)
    names state_<seq>.npy (the leg's current state) and mon_<seq>.npy (the monitor series so far), both with their
    sha256.  mon_get() -> (rows, t) / mon_set(rows, t): the per-step monitor of the process (None: no monitor)."""

    def __init__(self, d, np, every_s=600.0, every_steps=0, mon_get=None, mon_set=None, now=time.perf_counter):
        self.d, self.np, self.every_s, self.every_steps = d, np, float(every_s), int(every_steps)
        self.mon_get, self.mon_set, self.now = mon_get, mon_set, now
        self.meta = None
        self.t_last, self.steps = now(), 0
        self.writes = 0

    def _p(self, name):
        return os.path.join(self.d, name)

    def resume(self, key):
        """the stored checkpoint of this key (meta, state or None) after its integrity checks, or None (fresh start).
        Increments the resume count (the caller saves it with the next checkpoint)"""
        np = self.np
        mp = self._p("meta.json")
        if not os.path.exists(mp):
            self.meta = dict(key=key, version=REF_CKPT_VERSION, resumes=0, segments=[], done={}, cur=None, seq=0)
            return None
        try:
            m = json.load(open(mp))
        except (OSError, ValueError) as ex:
            S.warn("ref checkpoint %s unreadable (%s): fresh start" % (mp, ex))
            m = None
        why = None
        if m is not None and (m.get("version") != REF_CKPT_VERSION or m.get("key") != key):
            why = "key %s != %s" % (m.get("key"), key)
        u = None
        if m is not None and why is None and m.get("cur"):
            try:
                sp = self._p(m["cur"]["state_file"])
                u = np.load(sp)
                if arr_sha(np, u) != m["cur"]["state_sha"]:
                    why = "state file sha mismatch"
            except (OSError, ValueError, KeyError) as ex:
                why = "state unreadable (%s)" % ex
        mon = None
        if m is not None and why is None and m.get("mon_file") and self.mon_set is not None:
            try:
                mon = np.load(self._p(m["mon_file"]))
                if arr_sha(np, mon) != m["mon_sha"]:
                    why = "monitor file sha mismatch"
            except (OSError, ValueError, KeyError) as ex:
                why = "monitor unreadable (%s)" % ex
        if m is None or why:
            if why:
                S.warn("ref checkpoint %s not resumed (%s): fresh start" % (self.d, why))
            self.meta = dict(key=key, version=REF_CKPT_VERSION, resumes=0, segments=[], done={}, cur=None,
                             seq=int((m or {}).get("seq", 0)), discarded=why)
            return None
        if mon is not None:
            self.mon_set(mon, m["mon_t"])
        m["resumes"] = int(m.get("resumes", 0)) + 1
        cur = m.get("cur") or {}
        m.setdefault("segments", []).append(dict(
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"),
            restart=os.environ.get("SLURM_RESTART_COUNT"), resumed_leg=cur.get("leg"), resumed_c=cur.get("c"),
            legs_done=sorted(m.get("done") or {})))
        self.meta = m
        return u

    def due(self, nsteps):
        self.steps += int(nsteps)
        return (self.every_steps > 0 and self.steps >= self.every_steps) or (self.now() - self.t_last >= self.every_s)

    def write_meta(self):
        """meta.json alone (atomic).  NOT key-sorted: the per-c records keep their grid order through a resume"""
        s = json.dumps(self.meta, indent=1)
        _fsync_write(self._p("meta.json"), lambda fh: fh.write(s), mode="w")

    def save(self, cur=None, u=None):
        """cur = dict(leg, c, wall, data) with the leg's state u (None at a leg end); every file atomic, meta last"""
        np = self.np
        os.makedirs(self.d, exist_ok=True)
        m = self.meta
        seq = int(m.get("seq", 0)) + 1
        keep = {"meta.json"}
        if cur is not None:
            a = np.asarray(u)
            sf = "state_%06d.npy" % seq
            _fsync_write(self._p(sf), lambda fh: np.save(fh, a))
            cur = dict(cur, state_file=sf, state_sha=arr_sha(np, a))
            keep.add(sf)
        if self.mon_get is not None:
            rows, t = self.mon_get()
            mf = "mon_%06d.npy" % seq
            _fsync_write(self._p(mf), lambda fh: np.save(fh, rows))
            m.update(mon_file=mf, mon_sha=arr_sha(np, rows), mon_t=float(t), mon_rows=int(len(rows)))
            keep.add(mf)
        m.update(seq=seq, cur=cur, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.write_meta()
        for fn in os.listdir(self.d):                    # superseded state / monitor files (and stale tmp files)
            if fn not in keep:
                try:
                    os.remove(self._p(fn))
                except OSError:
                    pass
        self.t_last, self.steps = self.now(), 0
        self.writes += 1


def build_reference_ckpt(step, u0, h, window, grid, save, load, norms, finite, wave=None, sub_ref=None,
                         sub_fine=None, sub_coarse=None, block=None, ckpt=None):
    """sfc.build_reference (same signature, same loops and arithmetic: the same step sequence from the same states),
    resumable: ckpt (RefCkpt or None) holds the finished legs (their records + walls) and the current leg's state at a
    c boundary.  A resumed leg restarts at that c from the stored state (bit for bit: np.save / np.load of float64);
    the h/4 grid files written before the checkpoint are on disk (they are rewritten only for c after it).  Walls are
    summed over the segments.  out['ltj_ckpt'] = the resume record."""
    import numpy as np
    sub_ref = S.SUB_REF if sub_ref is None else sub_ref
    sub_fine = S.SUB_FINE if sub_fine is None else sub_fine
    sub_coarse = S.SUB_COARSE if sub_coarse is None else sub_coarse
    if not (sub_ref * sub_ref == sub_fine * sub_coarse and sub_fine == 2 * sub_ref):
        raise S.Refused("the reference triple must be h/k, h/2k, h/4k... (got %s, %s, %s)" % (sub_coarse, sub_ref,
                                                                                               sub_fine))
    G_ = set(int(c) for c in grid)
    out = dict(sub_ref=sub_ref, sub_fine=sub_fine, sub_coarse=sub_coarse, live_wave_over_alpha0={})
    u_ck = None
    if ckpt is not None:
        key = dict(h_repr=repr(float(h)), window=int(window), grid=sorted(G_), subs=[sub_ref, sub_fine, sub_coarse],
                   u0_sha=arr_sha(np, u0))
        u_ck = ckpt.resume(key)
        done, cur = ckpt.meta["done"], ckpt.meta.get("cur")
        if ckpt.meta.get("resumes"):
            ckpt.write_meta()                            # the resume count + segment survive a kill before the next save
    else:
        done, cur = {}, None
    for leg, sub in zip(REF_LEGS, (sub_ref, sub_fine, sub_coarse)):
        if leg in done:
            data, wall = done[leg]["data"], done[leg]["wall"]
        else:
            if cur and cur.get("leg") == leg and u_ck is not None:
                c0, wall0, data = int(cur["c"]), float(cur["wall"]), dict(cur["data"])
                u = np.array(u_ck) if isinstance(u0, np.ndarray) else _like(u0, u_ck)
                say("ref checkpoint: leg %s resumed at c %d of %d (resume %d)" % (leg, c0, window,
                                                                                   ckpt.meta["resumes"]))
            else:
                c0, wall0, data, u = 0, 0.0, {}, u0
            t1 = time.perf_counter()
            for c in range(c0 + 1, int(window) + 1):
                for _ in range(sub):
                    u = step(u, h / sub)
                if c in G_:
                    if leg == "ref":
                        if not finite(u):
                            raise S.Refused("the h/%d reference is non-finite at c %d" % (sub_ref, c))
                        save(c, u)
                        if wave is not None:
                            data[str(c)] = wave(u)
                    else:
                        data[str(c)] = norms(load(c), u)
                if ckpt is not None and c < int(window) and ckpt.due(sub):
                    ckpt.save(dict(leg=leg, c=c, wall=wall0 + time.perf_counter() - t1, data=data), u)
            if block:
                block(u)
            wall = wall0 + time.perf_counter() - t1
            if ckpt is not None:
                done[leg] = dict(data=data, wall=wall)
                ckpt.save()                              # leg finished: kept, never rerun
        if leg == "ref":
            out["live_wave_over_alpha0"] = dict(data)
            out["wall_ref_s"] = wall
        else:
            out["diff_%s" % leg] = dict(data)
            out["wall_%s_s" % leg] = wall
    _ckpt_postprocess(out, G_, window, sub_ref, sub_fine, sub_coarse)
    if ckpt is not None:
        out["ltj_ckpt"] = dict(dir=ckpt.d, resumes=int(ckpt.meta.get("resumes", 0)), segments=ckpt.meta.get("segments"),
                               writes_this_process=ckpt.writes, discarded=ckpt.meta.get("discarded"),
                               every_s=ckpt.every_s, every_steps=ckpt.every_steps,
                               wall_note="walls summed over the process segments (a resumed leg's wall = its segments)")
        _CK["info"] = out["ltj_ckpt"]
    return out


def _like(u0, a):
    """a numpy array as the backend array type of u0 (jax: jnp.asarray, the same bytes)"""
    import jax.numpy as jnp
    return jnp.asarray(a)


def _ckpt_postprocess(out, G_, window, sub_ref, sub_fine, sub_coarse):
    """sfc.build_reference's tail, statement for statement (order at every grid point, self-convergence verdict)"""
    ratio = float(sub_fine) / sub_ref
    out["order"] = {}
    for c in sorted(G_):
        e_f, e_c = out["diff_fine"][str(c)], out["diff_coarse"][str(c)]
        out["order"][str(c)] = {k: (math.log(e_c[k] / e_f[k]) / math.log(ratio)
                                    if (e_f[k] and e_c[k] and e_f[k] > 0 and e_c[k] > 0) else None)
                                for k in ("rel_l2", "scheme_norm")}
    T = str(int(window))
    eT, pT = out["diff_fine"][T], out["order"][T]
    floor = eT["rel_l2"] is not None and eT["rel_l2"] < S.FLOOR_REL
    good = all(p is not None and S.P_LO <= p <= S.P_HI for p in pT.values())
    out["self_convergence"] = dict(
        verdict="PASS" if good else ("PASS (round-off floor)" if floor else "FLAG"),
        order_at_T=pT, h4_vs_h8_at_T=eT, h2_vs_h4_at_T=out["diff_coarse"][T],
        richardson_err_h4_at_T={k: (8.0 / 7.0) * eT[k] for k in eT if eT[k] is not None},
        ol_rule_err_h8_at_T={k: eT[k] / 7.0 for k in eT if eT[k] is not None},
        rule="RK3 at h/%d, h/%d, h/%d from the same u0; p = log2(|h2 - h4| / |h4 - h8|) at T must lie in [%g, %g] "
             "(both norms) or |h4 - h8| < %g rel l2 (round-off: not measurable); otherwise FLAG (recorded, the case "
             "goes on, the report lists it).  Error of the h/4 reference ~ (8/7)|h4 - h8| (Richardson, order 3); the "
             "order job's self error |fine - finer| / 7 beside it" % (sub_coarse, sub_ref, sub_fine, S.P_LO, S.P_HI,
                                                                          S.FLOOR_REL))
    lw = [v for v in out["live_wave_over_alpha0"].values() if v is not None]
    out["live_wave_over_alpha0_max"] = max(lw) if lw else None


def _mon_get():
    R = _MON.get("ref")
    if not R:
        return None
    return R["mon"].rows, R["t"][0]


def _mon_set(rows, t):
    """the monitor series of the interrupted process up to the checkpoint (its warm-up included): replaces this
    process's rows (= its redone warm-up), so the saved series is the uninterrupted one"""
    import array
    R = _MON.get("ref")
    mon = R["mon"]
    mon.buf = array.array("d")
    mon.ncol = int(rows.shape[1]) if rows.ndim == 2 and rows.shape[0] else mon.ncol
    mon.buf.frombytes(rows.astype("float64").tobytes())
    R["t"][0] = float(t)
    mon.last = None                                      # never dump the redone warm-up as the 'last clean' state


def build_reference_x(step, u0, h, window, grid, save, load, norms, finite, wave=None, sub_ref=None, sub_fine=None,
                      sub_coarse=None, block=None):
    """sfc.build_reference as sfc.ref calls it, with the checkpoint folder of this process (main sets _CK['dir'])"""
    import numpy as np
    ck = None
    if _CK.get("dir"):
        has_mon = bool(_MON.get("ref"))
        ck = RefCkpt(_CK["dir"], np, every_s=float(os.environ.get(REF_CKPT_S_ENV) or 600),
                     every_steps=int(os.environ.get(REF_CKPT_STEPS_ENV) or 0),
                     mon_get=_mon_get if has_mon else None, mon_set=_mon_set if has_mon else None)
    return build_reference_ckpt(step, u0, h, window, grid, save, load, norms, finite, wave=wave, sub_ref=sub_ref,
                                sub_fine=sub_fine, sub_coarse=sub_coarse, block=block, ckpt=ck)


def _rebuild_ref_monitor(out, case, d, mp):
    """the monitor record from the checkpoint's series (sha-checked) when the process that wrote the final reference
    record was killed before save_ref_monitor"""
    import array
    import numpy as np
    try:
        m = json.load(open(mp))
        rows = np.load(os.path.join(d, m["mon_file"]))
        if arr_sha(np, rows) != m["mon_sha"]:
            raise ValueError("monitor file sha mismatch")
    except (OSError, ValueError, KeyError) as ex:
        S.warn("ref %s: monitor record not rebuilt from the checkpoint (%s)" % (case, ex))
        return
    mon = Monitor(None, np, "ref__%s" % case)
    mon.ncol = int(rows.shape[1]) if rows.ndim == 2 and rows.shape[0] else None
    mon.buf = array.array("d")
    mon.buf.frombytes(rows.astype("float64").tobytes())
    _MON["ref"] = dict(mon=mon, case=case, t=[float(m.get("mon_t", 0.0))])
    save_ref_monitor(out, 0)
    say("ref %s: monitor record rebuilt from the checkpoint series (%d rows)" % (case, len(rows)))


def finish_ref_ckpt(out, work, case):
    """after the final reference record is written (complete): the resume record (ltj_ref_resume/<case>.json), THEN
    the checkpoint folder is deleted.  Also on a rerun that finds the record complete (a kill between the two)."""
    import shutil
    final = H.ref_json(out, case)
    d = ref_ckpt_dir(work, case)
    if not (os.path.exists(final) and json.load(open(final)).get("complete")):
        return None
    rec = None
    mp = os.path.join(d, "meta.json")
    mj = os.path.join(F.jroot(out), "ltj_ref_monitor", "%s.json" % case)
    if not os.path.exists(mj) and os.path.exists(mp) and not _MON.get("ref"):
        _rebuild_ref_monitor(out, case, d, mp)          # killed between the final record and the monitor record
    if os.path.exists(mp) or _CK.get("info"):
        try:
            m = json.load(open(mp)) if os.path.exists(mp) else {}
        except (OSError, ValueError):
            m = {}
        rec = dict(case=case, resumes=int(m.get("resumes", (_CK.get("info") or {}).get("resumes", 0))),
                   segments=m.get("segments") or (_CK.get("info") or {}).get("segments"),
                   legs_done=sorted(m.get("done") or {}), discarded=m.get("discarded"),
                   reference_record=final, reference_record_sha256=sha_file(final), checkpoint_dir=d,
                   note="reference checkpoints (ltj.build_reference_ckpt): resumes = restarts of the reference process "
                        "that continued from a checkpoint; the checkpoint folder was deleted after this record",
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"))
        H.wjson(ref_resume_json(out, case), rec)
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)
    return rec


# ------------------------------------------------------------------------------------------------ reference monitor out
def save_ref_monitor(out, rc):
    R = _MON.get("ref")
    if not R:
        return
    mon, c = R["mon"], R["case"]
    s = mon.summary()
    nwarm = 4 * S.WARM_H
    by = {}
    import numpy as np
    R = mon.rows
    if len(R):
        ph = np.where(np.arange(len(R)) < nwarm, -1.0, R[:, 7] if R.shape[1] > 7 else 0.0)
        for v in sorted(set(ph.tolist())):
            m = ph == v
            k = "warm_up" if v == -1.0 else "dt=%r" % v
            by[k] = dict(n=int(m.sum()), rho_min=float(np.nanmin(R[m, 3])), p_min=float(np.nanmin(R[m, 4])),
                         steps_theta_lt_1=int(np.sum(R[m, 5] > 0)), faces_max=float(np.nanmax(R[m, 5])),
                         flux_steps=int(np.sum(R[m, 6] > 0)))
    rt = os.environ.get(MON_ENV)
    s["series"] = mon.save(os.path.join(rt, "reference", "%s__ref_monitor.npz" % c) if rt else None)
    s["by_phase"] = by
    s["rc"] = rc
    s["ltj_ckpt"] = _CK.get("info")
    s["note"] = ("every RK3 step of the reference process: warm-up (%d steps at h/4), then h/4, h/8, h/2 over the "
                 "window (sfc.ref); t = accumulated time of the process (each sub-run restarts from the warmed start)"
                 % nwarm)
    H.wjson(os.path.join(F.jroot(out), "ltj_ref_monitor", "%s.json" % c), s)


# ------------------------------------------------------------------------------------------------ config (no jax)
def task_config(a):
    """the scheduler config of job a.job: tasks, dependencies, commands, declared peaks"""
    job = JOBS[a.job]
    py, me = a.py, os.path.abspath(__file__)
    L = lambda *x: [py, "-B", me] + [str(y) for y in x]                     # noqa: E731
    base = ["--out", a.out, "--work", a.work]
    nets = {"netA": (a.net_a, a.net_sha_a), "netB": (a.net_b, a.net_sha_b)}
    cases = list(job["cases"])
    lq = [x for x in (os.environ.get("LTJ_LQ_CASES") or "").split(",") if x]
    if lq:
        if a.job != "1" or os.environ.get("LTJ_LQ_APPROVED") != "1":
            raise Refused("LQ1-3 hook is OFF until Sanaa says so (set LTJ_LQ_APPROVED=1 with LTJ_LQ_CASES, job 1 only)")
        raise Refused("LQ hook: approved, but the screening records (C3D_LQ_SCREEN) the window rule needs are not "
                      "produced by this job; build the screening first (combined_3d/code/lqc.py + lowq_new_cases)")
    T, wc = [], "shared GPU (lean job %s: up to %d processes on one L40S, admitted by measured memory)" % (
        a.job, a.max_procs)
    env = {"FOC_WALL_CONDITION": wc, "LTJ_JOB": a.job}
    cw = a.code_root

    def add(tid, typ, deps, cmds, exclusive=False):
        T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=env, cwd=cw, exclusive=bool(exclusive),
                      log=os.path.join(a.out, "log", "task_%s.log" % tid.replace(":", "_"))))
    order = list(cases)
    for par in sorted(set(job["ident"].values())):
        add("ident:%s" % par, "ident", [], [L("ident", "--out", a.out, "--case", par)])   # record only: no dependent
    if job["new"]:                                      # job 1: setup (kappa0 / spin-up / h_RK3 / window / rungs), prices
        for c in order:
            add("setup:%s" % c, "setup", [], [L("setup", "--case", c)])
        for c in order:
            add("prices:%s" % c, "prices", ["setup:%s" % c], [L("prices", "--case", c, "--price-root", a.price_root)],
                exclusive=True)
    pre = lambda c: ["setup:%s" % c] if job["new"] else []     # noqa: E731  (NOT the identity: record only, 7 Nov)
    for c in order:
        add("ref:%s" % c, "ref", pre(c), [L("ref", *base, "--case", c, "--stock-work", a.stock_work)])
        T[-1]["gate"] = True                            # every reference failed -> the scheduler exits 11
    for c in order:
        if job["new"]:
            rs, w = "auto", "auto"                      # resolved from the setup record at run time
        else:
            w, r = SPEC_LADDERS[c]
            rs = ",".join(str(x) for x in r)
        for m in job["arms"]:
            if m == "plain":
                cm = L("arms", *base, "--case", c, "--arm", "g10_plain", "--rungs", rs, "--window-h", w)
            else:
                pth, sh = nets[m]
                if not (pth and sh):
                    raise Refused("arm %s needs --net-%s and its sha" % (m, m[-1].lower()))
                cm = L("arms", *base, "--case", c, "--arm", "g10_net", "--net", pth, "--expect-sha", sh, "--rungs", rs,
                       "--window-h", w)
            add("arms:%s:%s" % (c, m), "arms_plain" if m == "plain" else "arms_net", ["ref:%s" % c], [cm])
            T[-1]["arms"] = True                        # every arms task failed -> the scheduler exits 13 (7 Nov)
    # 9 Nov (Sanaa option A, the low-q job only): warm-started equal-error search for ARK3 / ARK4; RK3 / RK4 cold
    ws = ("--search-start", "warm") if a.job == "1" else ()
    for s in COMPS:
        for c in order:
            w = "auto" if job["new"] else SPEC_LADDERS[c][0]
            deps = ["ref:%s" % c] + ["~arms:%s:%s" % (c, m) for m in job["arms"]]   # arms FINISHED (any rc)
            if s == "ark3":
                cmds = [L("ark3", *base, "--case", c, "--allow-ark3", "--window-h", w, "--norm", n, "--ark3-variant", "cold",
                          "--arm-prefix", "g10_", *ws) for n in ("rel_l2", "scheme")]
            else:
                cmds = [L("cmp", *base, "--case", c, "--scheme", s, "--variant", "cold", "--norm", n,
                          *(ws if s in WS.ORDER else ())) for n in ("rel_l2", "scheme")]
            add("cmp:%s:%s" % (c, s), "cmp_%s" % s, deps, cmds)
    return dict(budget=a.budget, margin_mib=a.margin_mib, max_procs=a.max_procs, poll_s=5, settle_s=20, max_tries=2,
                declared_mib=dict(DECLARED_MIB), tasks=T, job=a.job, words=job["words"])


def config(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    for k in ("job", "py", "out", "work", "stock-work", "code-root", "price-root", "write"):
        ap.add_argument("--" + k, required=k not in ("write",))
    for k in ("net-a", "net-sha-a", "net-b", "net-sha-b"):
        ap.add_argument("--" + k, default=None)
    ap.add_argument("--budget", type=float, default=0.92)
    ap.add_argument("--margin-mib", type=int, default=2048)
    ap.add_argument("--max-procs", type=int, default=8)
    a = ap.parse_args(argv)
    wire(a.job)
    cfg = task_config(a)
    s = json.dumps(cfg, indent=1)
    if a.write:
        os.makedirs(os.path.dirname(a.write), exist_ok=True)
        with open(a.write, "w") as fh:
            fh.write(s)
        say("config: %d tasks (job %s: %s) -> %s" % (len(cfg["tasks"]), a.job, cfg["words"], a.write))
    else:
        print(s)
    return 0


# ------------------------------------------------------------------------------------------------ report (no jax)
def report(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--sched-state", default=None)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    import foc_report as FR
    import sfc_report as SR
    FR.COMPS[:] = [(s, "cold") for s in COMPS]          # one variant each (spec): the warm columns are not run
    rc = SR.main(["--out", a.out, "--price-root", a.price_root] + (["--final"] if a.final else []))
    rc2 = LC.write(a.out, a.work, list(F.ALL), JOBS[STATE["job"]], sched_state=a.sched_state, ident_tol=IDENT_TOL,
                   camp_root=F.jroot(a.out), ref_dir=lambda c: H.ref_dir(a.work, c), ref_json=lambda c: H.ref_json(a.out, c),
                   runs=SR.run_files(a.out))
    say("report: sfc_report rc %s, lean checks rc %s" % (rc, rc2))
    return 1 if (rc or rc2) else 0


# ------------------------------------------------------------------------------------------------ CLI
def search_start(argv):
    """(9 Nov) pop --search-start cold|warm from an ark3 / cmp argv (hfa / foc do not know it); warm: swap hfa.search
    for ltj_warm's (ARK3 / ARK4 only).  Returns the argv for sfc / foc / hfa."""
    out, val = [], None
    i = 0
    while i < len(argv):
        x = argv[i]
        if x == "--search-start" and i + 1 < len(argv):
            val = argv[i + 1]
            i += 2
            continue
        if x.startswith("--search-start="):
            val = x.split("=", 1)[1]
            i += 1
            continue
        out.append(x)
        i += 1
    if val in (None, "cold"):
        return out
    if val != "warm":
        raise Refused("--search-start %s is not cold | warm" % val)
    cmd, case, norm = out[0], _opt(out, "--case"), _opt(out, "--norm") or "rel_l2"
    o = _opt(out, "--out")
    if not (case and o):
        raise Refused("--search-start warm needs --case and --out")
    scheme = "ark3" if cmd == "ark3" else _opt(out, "--scheme")
    if scheme not in WS.ORDER:
        raise Refused("--search-start warm is for ARK3 / ARK4 only (Sanaa 9 Nov), not %s" % scheme)
    if cmd == "ark3":
        variant = _opt(out, "--ark3-variant") or "cold"
        win = int(_opt(out, "--window-h") or H.WINDOW)
        run_dir = os.path.dirname(H.ark3_path(o, case, 0, win, variant))
        mg = os.path.join(os.path.dirname(os.path.dirname(H.match_path(o, "x", case, 0, norm, variant))), "*",
                          "%s_N*.json" % case)
    else:
        variant = _opt(out, "--variant") or "cold"
        if case not in F.ALL:
            raise Refused("--search-start warm: case %s has no registry entry" % case)
        win = F.win_of(case)
        run_dir = os.path.dirname(F.cmp_run_path(o, scheme, variant, case, 0))
        mg = os.path.join(os.path.dirname(os.path.dirname(F.cmp_match_path(o, scheme, variant, norm, "x", case, 0))),
                          "*", "%s_N*.json" % case)
    dry = os.environ.get("LTJ_SEARCH_DRY") == "1"
    ctx = WS.Ctx(scheme, case, norm, run_dir, mg, win, say, dry=dry)
    if "search" not in _ORIG:
        _ORIG["search"] = H.search
    H.search = WS.make_search_x(_ORIG["search"], ctx, H.C.load, H.MAX_PROBES)
    STATE["search_start"] = dict(scheme=scheme, case=case, norm=norm, variant=variant, window=win, dry=dry)
    say("search start: WARM for %s %s %s (variant %s, window %d; runs %s; finished rungs %s)%s" % (
        case, scheme.upper(), norm, variant, win, run_dir, mg, "  ** LTJ_SEARCH_DRY=1: DRY RUN **" if dry else ""))
    if dry:
        _ORIG.setdefault("patch_dry", S.patch)

        def patch_dry(out_):
            _ORIG["patch_dry"](out_)
            import types
            say("DRY: hfa.wire_case / provenance stubbed (no E31 context); no run is started")
            H.wire_case = lambda a_, name: (types.SimpleNamespace(name=name, spec={"cend": win}, h=None), None,
                                            {"base_dir": None, "c_base": None, "_record_sha256": None}, {})
            H.provenance = lambda *a_, **k_: None

            def one_run_dry(case_, sname, M, N, *a_, **k_):
                raise WS.DryStop("DRY (LTJ_SEARCH_DRY=1): %s %s would now RUN N %d (one_run; not on disk)" % (
                    case_.name, sname, int(N)))
            H.one_run = one_run_dry
        S.patch = patch_dry
    return out


def _opt(argv, k):
    for i, x in enumerate(argv):
        if x == k and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith(k + "="):
            return x.split("=", 1)[1]
    return None


def resolve_auto(argv):
    """--rungs auto / --window-h auto -> the case's registry values (job 1: from the setup record via ljc.wire)"""
    c = None
    for i, x in enumerate(argv):
        if x == "--case" and i + 1 < len(argv):
            c = argv[i + 1]
    out = list(argv)
    for i, x in enumerate(out[:-1]):
        if out[i + 1] == "auto" and x in ("--rungs", "--window-h"):
            if c not in F.ALL:
                raise Refused("%s auto: case %s has no registry entry (setup record missing?)" % (x, c))
            out[i + 1] = (",".join(str(n) for n in F.ALL[c]["rungs"]) if x == "--rungs" else str(F.win_of(c)))
    return out


TREE_PKGS = ("integrators", "ml3d")


def tree_check():
    """(n, outside): every loaded module of the packages integrators / ml3d and those NOT loaded from the stamped tree"""
    root = os.path.normcase(os.path.realpath(SI))
    n, bad = 0, []
    for nm, m in sorted(list(sys.modules.items())):
        f = getattr(m, "__file__", None)
        if nm.split(".")[0] not in TREE_PKGS or not f:
            continue
        n += 1
        if not os.path.normcase(os.path.realpath(f)).startswith(root + os.sep):
            bad.append("%s=%s" % (nm, f))
    return n, bad


def _tree_check_at_exit():
    """record only (Sanaa 7 Nov): one line per process; the CPU smoke (ltj_dry G) greps it and REQUIRES 'OK'"""
    n, bad = tree_check()
    if not n:
        print("[ltj] tree check: NONE LOADED (no integrators/ml3d module in this process)", flush=True)
    elif bad:
        print("[ltj] TREE CHECK FAIL (record only): %d of %d integrators/ml3d modules NOT from the stamped tree %s: %s"
              % (len(bad), n, SI, bad[:4]), flush=True)
    else:
        print("[ltj] tree check: OK (%d integrators/ml3d modules, all from the stamped tree %s)" % (n, SI), flush=True)


# ------------------------------------------------------------------------------------------------ armsmoke (CPU dry run)
SMOKE_CASE, SMOKE_W = "TGV16", 4          # window 4 h_RK3: 3 g10 steps (rhem minimum), 1 RK4 / RK3 step


def armsmoke(a):
    """CPU dry run (7 Nov, job 28233542: every arms task died at its first rung on an import, and no dry run had run
    the arms entry point).  In THIS process (ltj's import chain = every task's): hfa's real ref stage on the 16^3 wiring
    case (test switches: toy base, window 4 h_RK3), hfa's real arms entry point for g10_plain with N = 3 g10 steps
    (dt = 4/3 h_RK3; s5_run.rung gives rhem at least 3 steps; row completed, Nt 3; expected_options -> rhem3.preset_switches, nnj.run_arm, the options check, the error on the grid), then
    ONE comparator step each with foc's RK4 runner and s5_run's RK3 runner; every integrators / ml3d module must come
    from the stamped tree.  The smooth-flux / registry wrappers of the jobs are not on this path (TGV16 has no sfc
    reference); the job's own arms command line is exercised to its context by ltj_dry G2."""
    import numpy as np
    W = SMOKE_W
    toy = ["--window", str(W), "--grid-every", "2"]
    import nnj as NJ
    case = NJ.case_of(SMOKE_CASE, W)                     # FIRST: one case per process (nnj caches it), window W for
    #                                                      the ref stage (case_of(name) there) and the arms stage alike
    sj = os.environ.pop("SLURM_JOB_ID", None)            # hfa's test switches are refused inside Slurm (dry run only)
    ok = []
    try:
        rc = H.main(["ref", "--out", a.out, "--work", a.work, "--case", SMOKE_CASE, "--toy-base", "2"] + toy)
        ok.append(("hfa ref (toy) rc 0", rc == 0))
        rc = H.main(["arms", "--out", a.out, "--work", a.work, "--case", SMOKE_CASE, "--arm", "g10_plain", "--Ns", "3"]
                    + toy)
        ok.append(("hfa arms g10_plain, N 3 g10 steps (s5_run.rung: rhem minimum 3): rc 0", rc == 0))
    finally:
        if sj is not None:
            os.environ["SLURM_JOB_ID"] = sj
    import glob
    ps = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(H.run_path(a.out, "x", SMOKE_CASE, 3))),
                                       "g10_plain*", os.path.basename(H.run_path(a.out, "x", SMOKE_CASE, 3)))))
    row = json.load(open(ps[0])) if ps else {}
    so = row.get("scheme_options") or {}
    want = H.expected_options(H.ARMS["g10_plain"])          # the line job 28233542 died on (rhem3.preset_switches)
    ok.append(("one arm row written (%s)" % ps, len(ps) == 1 and bool(row)))
    ok.append(("row status %r, err_T_rel_l2 %r" % (row.get("status"), row.get("err_T_rel_l2")),
               str(row.get("status", "")).startswith("ok") and H.fin(row.get("err_T_rel_l2"))))
    ok.append(("row completed %r, Nt %r (= N 3: not a broken run)" % (row.get("completed"), row.get("Nt")),
               row.get("completed") is True and row.get("Nt") == 3))
    ok.append(("preset g10 effective in the scheme (preset %r)" % so.get("preset"), so.get("preset") == "g10" and all(
        so.get(k) == v for k, v in want.items() if k != "theta")))
    u4, t4, _w4, i4 = F.run_rk4(case, float(W))
    ok.append(("foc RK4 comparator: one step, finite", i4.get("steps") == 1 and i4.get("status") == "ok"
               and bool(np.all(np.isfinite(np.asarray(u4))))))
    u3, t3, _w3, i3 = NJ.S5R.RUNNERS["rk3"](case, float(W))
    ok.append(("s5_run RK3 comparator: one step, finite", i3.get("steps") == 1 and i3.get("status") == "ok"
               and bool(np.all(np.isfinite(np.asarray(u3))))))
    import integrators.scheme.rhem3 as R3
    n, bad = tree_check()
    ok.append(("rhem3 = the stamped tree's (%s), has preset_switches" % R3.__file__, hasattr(R3, "preset_switches")
               and os.path.normcase(os.path.realpath(R3.__file__)).startswith(
                   os.path.normcase(os.path.realpath(SI)) + os.sep)))
    ok.append(("all %d integrators/ml3d modules from the stamped tree (outside: %s)" % (n, bad[:3]), n > 0 and not bad))
    for k, v in ok:
        say("armsmoke: %s %s" % ("OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 1


def _peak_at_exit():
    p = os.environ.get("LTJ_PEAK_FILE")
    if not p or "jax" not in sys.modules:
        return
    try:
        import jax
        ms = jax.local_devices()[0].memory_stats() or {}
        rec = dict(cmd=STATE["cmd"], pid=os.getpid(), jax_peak_mib=int(ms.get("peak_bytes_in_use", 0)) // (1 << 20),
                   bytes_limit_mib=int(ms.get("bytes_limit", 0)) // (1 << 20), task=os.environ.get("LTJ_TASK"))
        old = json.load(open(p)) if os.path.exists(p) else []
        old = old if isinstance(old, list) else [old]
        with open(p, "w") as fh:
            json.dump(old + [rec], fh)
        print("[ltj] process peak (JAX allocator): %d MiB" % rec["jax_peak_mib"], flush=True)
    except Exception as ex:                              # noqa: BLE001  a record only
        print("[ltj] peak record failed: %s" % ex, flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else None
    STATE["cmd"] = cmd
    atexit.register(_peak_at_exit)
    try:
        if cmd == "config":
            return config(argv)
        if cmd != "report":
            atexit.register(_tree_check_at_exit)        # runs before _peak_at_exit (LIFO); record only
        wire(os.environ.get("LTJ_JOB", ""))
        if cmd == "report":
            return report(argv)
        if cmd == "armsmoke":
            import argparse
            ap = argparse.ArgumentParser()
            ap.add_argument("cmd")
            ap.add_argument("--out", required=True)
            ap.add_argument("--work", required=True)
            return armsmoke(ap.parse_args(argv))
        if cmd in ("ident", "selftest"):
            import argparse
            ap = argparse.ArgumentParser()
            ap.add_argument("cmd")
            ap.add_argument("--out", default=None)
            ap.add_argument("--case", required=True)
            ap.add_argument("--dump", default=None)
            a = ap.parse_args(argv)
            if cmd == "ident":
                if not a.out:
                    raise Refused("ident needs --out")
                try:                                    # RECORD ONLY: an identity that cannot run is recorded, rc 0
                    return ident(a)
                except Exception as ex:                 # noqa: BLE001
                    p_err = os.path.join(F.jroot(a.out), "identity", "%s.json" % a.case)
                    H.wjson(p_err, dict(case=a.case, verdict="FAIL", error="%s: %s" % (type(ex).__name__, ex),
                                        note="record only (Sanaa 7 Nov): the identity could not run; science goes on",
                                        code_commit=H.code_commit()))
                    say("ident %s: could not run (%s: %s): recorded as FAIL, rc 0 (record only)" % (
                        a.case, type(ex).__name__, ex))
                    return 0
            if not a.dump:
                raise Refused("selftest needs --dump")
            return selftest(a)
        if cmd == "refresume":
            import argparse
            ap = argparse.ArgumentParser()
            ap.add_argument("cmd")
            ap.add_argument("--case", default="SHV_64")
            ap.add_argument("--root", default=None)
            ap.add_argument("--run-dir", default=None)
            ap.add_argument("--window", type=int, default=3)
            ap.add_argument("--ckpt-steps", type=int, default=3)
            ap.add_argument("--kill-at", type=int, default=0)
            ap.add_argument("--compare", nargs=2, default=None)
            ap.add_argument("--want-resumes", type=int, default=1)
            a = ap.parse_args(argv)
            if a.compare:
                return refresume_compare(a.compare[0], a.compare[1], a.want_resumes)
            if not (a.root and a.run_dir):
                raise Refused("refresume needs --root and --run-dir")
            return refresume(a)
        if cmd == "fluxcheck":
            import argparse
            ap = argparse.ArgumentParser()
            ap.add_argument("cmd")
            ap.add_argument("--case", required=True)
            ap.add_argument("--root", required=True)
            return fluxcheck(ap.parse_args(argv))
        if cmd in ("setup", "prices"):
            import argparse
            import ljc
            ap = argparse.ArgumentParser()
            ap.add_argument("cmd")
            ap.add_argument("--case", required=True)
            ap.add_argument("--price-root", default=None)
            a = ap.parse_args(argv)
            if not JOBS[STATE["job"]]["new"] or a.case not in JOBS[STATE["job"]]["cases"]:
                raise Refused("%s: %s is not a new case of this job" % (cmd, a.case))
            root = os.environ.get(CASE_ROOT_ENV)
            if cmd == "setup":
                return ljc.setup(a.case, root)
            if a.case not in F.ALL:
                raise Refused("prices %s: no complete setup record" % a.case)
            return ljc.prices(a.case, a.price_root)
        if cmd in ("arms", "ark3", "cmp", "ref"):
            argv = resolve_auto(argv)
        if cmd in ("ark3", "cmp"):
            argv = search_start(argv)
        if cmd in ("ref", "arms", "ark3", "cmp", "plan"):
            if cmd == "ref":
                wk, cs = _opt(argv, "--work"), _opt(argv, "--case")
                if wk and cs:                           # reference checkpoints (7 Nov): resumable triple
                    _CK["dir"] = ref_ckpt_dir(wk, cs)
                    _ORIG.setdefault("build_reference", S.build_reference)
                    S.build_reference = build_reference_x
                try:
                    rc = S.main(argv)
                except GuardAbort as ex:
                    say("ref: %s" % ex)
                    rc = 1
                save_ref_monitor(S._out_of(argv), rc)
                if rc == 0 and wk and cs and S._out_of(argv):
                    fin = finish_ref_ckpt(S._out_of(argv), wk, cs)
                    if fin:
                        say("ref %s: %d resume(s) from checkpoints; checkpoint folder deleted" % (cs, fin["resumes"]))
                return rc
            try:
                return S.main(argv)
            except WS.DryStop as ex:                    # LTJ_SEARCH_DRY=1 only (CPU dry run)
                say(str(ex))
                return 78
        raise Refused("unknown command %r" % cmd)
    except (Refused, S.Refused, SP.Refused, F.Refused, H.Refused, Q.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
