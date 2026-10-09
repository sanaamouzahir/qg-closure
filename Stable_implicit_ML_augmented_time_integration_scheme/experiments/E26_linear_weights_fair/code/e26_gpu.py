"""E26 (spec/SPEC.md): fair comparison on the SAME right-hand side f built with LINEAR reconstruction weights
(UPWIND5 = WENO5Base with d = 1/10, 6/10, 3/10; E17's code path imported read-only) -- our scheme (E15 arm c + the amended
E25 guard) vs RK3 vs the corrected split (E19 arm ii / E23: kappa re-evaluated at every SDIRK2 stage, CG 1e-10) vs the
RK3 h/4 reference, all on that f.  HLLC, positivity limiters (ON, lane setting), viscous / heat terms, heater: unchanged.
Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python e26_gpu.py --groups              group names (no jax)
    python e26_gpu.py --entries GROUP       ordered entry list (no jax)
    python e26_gpu.py --next GROUP          first unrecorded entry ('' when none, or no SMOKE_PASS for a non-smoke group)
    python e26_gpu.py --remaining GROUP     unrecorded entries of the group (no jax)
    python e26_gpu.py --check-order         machine check: every prerequisite appears earlier in its group (no jax)
    python e26_gpu.py --entry ID            run ONE entry in this process (the job starts a fresh process per entry)
Env: E15_JOB_T0 / E15_GUARD_S (march / checkpoint guard, shared with E15's march code); E26_RES (results override, tests).
E8/E10/E12/E14/E15/E16/E17/E19 code is imported READ-ONLY; every module-level output path is redirected to E26.
"""
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E26 = os.path.dirname(HERE)
EXP = os.path.dirname(E26)
E15_DIR = os.path.join(EXP, "E15_final_config_validation")
E16_DIR = os.path.join(EXP, "E16_positivity_and_heat_limit")
E17_DIR = os.path.join(EXP, "E17_tgv_linear_weights")
E19_DIR = os.path.join(EXP, "E19_split_order")
for _d in (os.path.join(E17_DIR, "code"), os.path.join(E19_DIR, "code"), os.path.join(E16_DIR, "code"),
           os.path.join(E15_DIR, "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
for _v in ("E15_SUB", "E16_SUB", "E17_SUB"):
    assert os.environ.get(_v, "") == "", "E26 uses the main plans of E15/E16/E17 (%s set)" % _v
import e16_gpu as G  # noqa: E402  (pure python at import; imports e15_gpu as F, e12_gpu as X)
import e19_gpu as Y19  # noqa: E402  (pure python at import; make_cond_nl = the corrected split's conduction)
import e17_gpu as L  # noqa: E402  (pure python at import; UPWIND5 + LinState = E17's linear-weight f)
import e26_guard as GD  # noqa: E402
F = G.F
X = F.X
assert Y19.F is F and L.Y is F and F.__name__ == "e15_gpu" and not F.IS_SMOKE and F.LOCK_N == 10

RES = os.environ.get("E26_RES") or os.path.join(E26, "results")
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
SLICES = os.path.join(RES, "slices")
LOGS = os.path.join(E26, "logs")
POOL = "/orcd/pool/005/sanaamz/E26"
REFDIR = os.path.join(POOL, "ref")
CKPT = os.path.join(POOL, "ckpt")
E17_REFDIR = "/orcd/pool/005/sanaamz/E17/ref"            # TGVL_128 linear-weight h/4 reference (E17, certified by h/2)
E17_RES = os.path.join(E17_DIR, "results")
E16_REFDIR = "/orcd/pool/005/sanaamz/E16/ref"            # WENO-Z hot-bump reference: smoke wiring only, never an error
TAU_SPLIT = 1e-10
MAX_ATTEMPTS = 3
RECON = {"class": "UPWIND5", "dr": [0.1, 0.6, 0.3], "limiters": "on", "source": "E17 make_upwind5 / make_linstate"}

CASES = {
    "TGVL_128": {"state": "TGVr", "grid": 128, "kind": "flow", "arm": "gt", "fam": "TGVr", "name": "Taylor-Green 128^3",
                 "K": 400, "ladder": [2, 5, 10, 20, 40, 80, 120, 150], "lock": [10, 40], "cbase": [10],
                 "t0": 1.2000250241207746, "h": 1.019992646953953e-04, "ref": "E17", "group": "T",
                 "diag": {"Ms": [2, 5, 10, 20], "variants": ["base", "tight", "eps10", "eps01", "start4"]}},
    "TGVL_64": {"state": "TGVr", "grid": 64, "kind": "flow", "arm": "gt", "fam": "TGVr", "name": "Taylor-Green 64^3",
                "K": 200, "ladder": [1, 2, 4, 10, 20, 40], "lock": [4, 20], "cbase": [10], "t0": 1.200002502511097,
                "h": 4.0801502738578e-04, "ref": "own", "group": "T"},
    "Q1a_128": {"state": "Q1a", "grid": 128, "kind": "heater", "arm": "g", "fam": "Q1a", "name": "weak heater 128^3",
                "K": 2700, "ladder": [10, 20, 50, 90, 100, 300, 400], "lock": [20, 90], "cbase": [100, 90],
                "t0": 0.6000003901903609, "h": 2.3096753100284842e-05, "ref": "own", "group": "W"},
    "H1_128": {"state": "H1", "grid": 128, "kind": "heater", "arm": "g", "fam": "H1", "name": "strong heater 128^3",
               "K": 9000, "ladder": [10, 20, 50, 90, 450, 1000], "lock": [90, 450], "cbase": [450, 1000],
               "t0": 1.1000020124797114, "h": 2.802058165838502e-06, "ref": "own", "group": "H"},
    "HOT_64": {"state": "HOTCOND", "grid": 64, "kind": "heater", "arm": "i5g", "fam": "HOTCOND",
               "name": "hot conduction bump 64^3", "nsteps": 30, "ladder": [50, 100, 200, 500, 1000, 3000],
               "lock": [50, 200], "t0": 0.0, "h": 3.2304790146553213e-08, "ref": "own", "group": "B", "hot": True},
}
# Sanaa ruling 2026-10-09 (afternoon): order-4 recovery of our scheme comes first.  Every PRODUCTION cell of our scheme
# (NEW ladder cells and the LOCK answer checks, all cases) is PAUSED: not in the entry lists; any entry already written is
# kept and labelled "paused, pre-order-fix" by the tables.  KEPT: RK3 at h_RK3, the corrected split (ladder + own max),
# the RK3 h/4 references, the hot-bump dt_cond setup, and the Taylor-Green 128^3 order diagnostic arm (base + 4 variants
# at 2/5/10/20 h; results/order_diag/ is written as soon as the arm is complete, for experiments/E27_order4_recovery).
SCHEME_PAUSED = True
GROUPS = {"T": ["TGVL_128", "TGVL_64"], "W": ["Q1a_128"], "H": ["H1_128"], "B": ["HOT_64"]}
SMOKE_IDS = ["SMOKE|LINID|TGVL_128", "SMOKE|STEP|TGVL_128|x10", "SMOKE|STEP|TGVL_64|x4", "SMOKE|STEP|Q1a_128|x100",
             "SMOKE|STEP|H1_128|x90", "SMOKE|STEP|HOT_64|x200"]
ARM_DESC = {
    "g": "E26 scheme, heaters: new scheme (implicit slope, option-B weights, x = dt L, L = exact heat Jacobian incl. "
         "kappa' at u_n), FD slope eps = 1e-7(1+|u|)/|f|, exact-L SBDF2 predictor tau_P 1e-3, 6c preconditioner, "
         "GCRO(10) reuse items 1+3+5 (item 2 OFF), tau_in 3e-2, chord frozen at u_n, E1 stop + guard |G_k| <= 1e-3 |G0| "
         "(amended, alone) + ruled fail-safe, caps 10 passes / 100 inner; LINEAR reconstruction weights in f",
    "gt": "E26 scheme, Taylor-Green: as 'g' but GCRO(10) item 1 only, tau_in 3e-3; LINEAR reconstruction weights",
    "i5g": "E26 scheme, hot bump: as 'g' (items 1+3+5, tau_in 3e-2), predictor start (E16 arm i); LINEAR weights",
    "gt_base": "DIAGNOSTIC baseline: exactly 'gt' (the scheme as frozen) at the diagnostic M, run inside the arm",
    "gt_tight": "DIAGNOSTIC (not a scheme change): as 'gt' with accept ONLY at |G| <= 1e-10 |G0| (no E1, no floor "
                "clause), tau_in 1e-8, pass cap 30",
    "gt_eps10": "DIAGNOSTIC: as 'gt' with every FD epsilon (slope and Krylov products) x10",
    "gt_eps01": "DIAGNOSTIC: as 'gt' with every FD epsilon (slope and Krylov products) x0.1",
    "gt_start4": "DIAGNOSTIC: as 'gt' with the RK3 start interval run at h_RK3/4 (4M RK3 substeps) instead of h_RK3",
}


def mt(M):
    return ("%g" % M).replace(".", "p")


# ------------------------------------------------------------------------------------------------ binding (no jax)
def bind():
    """Every E15 / E16 / E12 / E19 module-level output path -> E26 (in memory; their imports pointed them elsewhere)."""
    for m in (F, G, X):
        for k, v in (("RES", RES), ("ENT", ENT), ("STEPS", STEPS), ("SLICES", SLICES), ("LOGS", LOGS), ("POOL", POOL),
                     ("REFDIR", REFDIR), ("CKPT", CKPT)):
            setattr(m, k, v)
    F.SUB = G.SUB = "e26"
    F.E15 = E26
    for k, v in (("RES", RES), ("ENT", ENT), ("LOGS", LOGS), ("POOL", POOL), ("REFOFF_DIR", os.path.join(POOL, "unused"))):
        setattr(Y19, k, v)
    plan = {c: {"state": cs["state"], "grid": cs["grid"], "kind": cs["kind"], "arm": cs["arm"], "ladder": cs["ladder"],
                "lock": cs["lock"], "probe": False, "rk3c": False, "split": {}, "splitfree": []}
            for c, cs in CASES.items()}
    F.PLAN = plan
    X.PLAN = plan
    F.IS_SMOKE = False
    F.refs_own = lambda case: True
    F.load_ref = load_ref
    G.load_ref = load_ref_hot
    F.ARM_DESC.update(ARM_DESC)
    G.ARM_DESC.update(ARM_DESC)


# ------------------------------------------------------------------------------------------------ plans (no jax)
def T_M(case, M):
    cs = CASES[case]
    if cs.get("hot"):
        return (cs["nsteps"] + 1) * M
    return (cs["K"] // M) * M


def nint_of(case, M):
    cs = CASES[case]
    return cs["nsteps"] + 1 if cs.get("hot") else cs["K"] // M


def checkpoints(case):
    """Reference checkpoints (multiples of h_RK3 / dt_cond from t0) at which every method's error is measured."""
    cs = CASES[case]
    if cs.get("hot"):
        return sorted({j * M for M in cs["ladder"] for j in range(1, cs["nsteps"] + 2)})
    K = cs["K"]
    C = set()
    for b in cs["cbase"]:
        C |= set(range(b, K + 1, b))
    if cs["ref"] != "E17":
        C |= set(cs["ladder"])                               # start-interval ends (error of the RK3 start)
        C |= {T_M(case, M) for M in cs["ladder"]}
    C.add(K)
    return sorted(C)


def err_js(case, M):
    C = set(checkpoints(case))
    return sorted(j for j in range(1, nint_of(case, M) + 1) if j * M in C)


def case_entries(case):
    cs = CASES[case]
    E = []
    if cs.get("hot"):
        E.append("SETUP|%s" % case)
    E.append("REFCHK|%s" % case if cs["ref"] == "E17" else "REF|%s" % case)
    if cs.get("diag"):                                       # decision input for E27: first after the reference
        E += ["DIAG|%s|x%s|%s" % (case, mt(M), v) for v in cs["diag"]["variants"] for M in cs["diag"]["Ms"]]
    E.append("RK3|%s" % case)
    if not SCHEME_PAUSED:
        E += ["NEW|%s|x%s|%s" % (case, mt(M), cs["arm"]) for M in cs["ladder"]]
    E += ["SPL|%s|x%s" % (case, mt(M)) for M in cs["ladder"]]
    E.append("SPLF|%s" % case)
    if not SCHEME_PAUSED:
        E += ["LOCK|%s|x%s" % (case, mt(M)) for M in cs["lock"]]
    return E


def diag_entries():
    cs = CASES["TGVL_128"]
    return ["DIAG|TGVL_128|x%s|%s" % (mt(M), v) for v in cs["diag"]["variants"] for M in cs["diag"]["Ms"]]


def group_entries(grp):
    if grp == "S":
        return list(SMOKE_IDS)
    return [e for c in GROUPS[grp] for e in case_entries(c)]


def all_entries():
    return SMOKE_IDS + [e for g in GROUPS for e in group_entries(g)]


def prereqs(eid):
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind in ("SMOKE", "SETUP"):
        return []
    cs = CASES[case]
    ref = "REFCHK|%s" % case if cs["ref"] == "E17" else "REF|%s" % case
    pre = ["SETUP|%s" % case] if cs.get("hot") else []
    if kind in ("REF", "REFCHK"):
        return pre
    return pre + [ref]


def check_order():
    bad = []
    for g in GROUPS:
        E = group_entries(g)
        for i, e in enumerate(E):
            for q in prereqs(e):
                if q not in E[:i]:
                    bad.append("%s needs %s earlier in group %s" % (e, q, g))
    return bad


# ------------------------------------------------------------------------------------------------ bookkeeping (no jax)
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def load_row(eid):
    try:
        return json.load(open(epath(eid)))["row"]
    except Exception:
        return None


def smoke_ok():
    return os.path.exists(os.path.join(RES, "SMOKE_PASS"))


def next_entry(grp):
    if grp != "S" and not smoke_ok():
        return ""
    if grp == "S" and os.path.exists(os.path.join(RES, "SMOKE_FAIL")):
        return ""
    return next((e for e in group_entries(grp) if not done(e)), "")


def remaining(grp):
    return sum(0 if done(e) else 1 for e in group_entries(grp))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def provenance():
    out = F.provenance()                                   # E15 code dir + E12/E14/E10/E8
    for d in (HERE, os.path.join(E16_DIR, "code"), os.path.join(E17_DIR, "code"), os.path.join(E19_DIR, "code")):
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".slurm", ".sh")) and not f.startswith("."):
                out[os.path.relpath(os.path.join(d, f), EXP)] = sha_file(os.path.join(d, f))
    wt = os.path.join(EXP, "cost_step_count_run_stats", "code", "e2_weno_tangent.py")
    if os.path.exists(wt):
        out[os.path.relpath(wt, EXP)] = sha_file(wt)
    return out


def _py(o):
    try:
        return F.WK._py(o)
    except Exception:
        return o


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(_py(obj), fh, indent=1, default=str)
    os.replace(tmp, path)


def write(eid, row):
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": _now(), "code_sha256": provenance()}
    atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


def ref_file(case, c):
    if CASES[case]["ref"] == "E17":
        return os.path.join(E17_REFDIR, case, "h4_%06d.npy" % c)
    return os.path.join(REFDIR, case, "h4_%06d.npy" % c)


def load_ref(case, tag, c, shape):
    """Replacement of e15_gpu.load_ref (E26 reference: RK3 at h/4 with the linear-weight f)."""
    assert tag == "h4", tag
    a = np.load(ref_file(case, c))
    assert a.dtype == np.float64 and a.shape == tuple(shape), (a.dtype, a.shape)
    return jnp.asarray(a)


SMOKE_HOT = {"on": False}


def load_ref_hot(case, c, shape):
    """Replacement of e16_gpu.load_ref (hot bump).  Smoke only: E16's WENO-Z file (wiring; the error is not used)."""
    p = os.path.join(E16_REFDIR, case, "h_%06d.npy" % c) if SMOKE_HOT["on"] else ref_file(case, c)
    a = np.load(p)
    assert a.dtype == np.float64 and a.shape == tuple(shape), (p, a.dtype, a.shape)
    return jnp.asarray(a)


bind()


# ------------------------------------------------------------------------------------------------ tight diagnostic rule
def make_tight_rule(base):
    """DIAGNOSTIC stop (coordinator 2026-10-09 item 2a): accept ONLY at |G| <= 1e-10 |G0|; E1, the 1e-6 clause and the
    floor clauses never decide (they are still logged by the base class); the pass cap ends the step as a failure."""
    class TightRule(base):
        REL = 1e-10

        def __init__(self, g0, st):
            super().__init__(g0, st)
            self.rel0 = self.REL
            self.fac = 0.0

        @property
        def rel(self):
            return self.REL

        def update(self, g):
            super().update(g)
            rec = self.log[-1]
            kind = "S0_rel1e-10_diag" if (math.isfinite(g) and g <= self.REL * self.g0) else None
            rec["clause"] = kind
            rec["tight_diag"] = True
            return kind is not None, kind, self.REL * self.g0
    TightRule.__name__ = "TightRule"
    return TightRule


# ------------------------------------------------------------------------------------------------ E15 wrappers (arms)
_orig_arm_conf, _orig_class_arm, _orig_run_step = F.arm_conf, F.class_arm, F.run_step


def _arm_conf(case, arm):
    if arm in ("g", "i5g"):
        conf = dict(X.CONF["heater"])
        conf.update(items=GD.e1_items("heater"), e10_variant="V135")       # E15 arm c (item 2 off)
        assert conf["tau_in"] == 3e-2, conf
        return conf
    if arm.startswith("gt"):
        conf = dict(X.CONF["flow"])
        conf["items"] = GD.e1_items("flow", conf["items"])
        assert tuple(conf["items"]) == (1,) and conf["tau_in"] == 3e-3, conf
        if arm == "gt_tight":
            conf["tau_in"] = 1e-8
        return conf
    return _orig_arm_conf(case, arm)


def _class_arm(arm):
    if arm in ("g", "i5g") or arm.startswith("gt"):
        return "a"                                                      # chord frozen at u_n
    return _orig_class_arm(arm)


def _run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm):
    GD.e1_items("heater" if 3 in tuple(vcfg["items"]) else "flow", vcfg["items"])     # ruling 1 asserted every step
    out = _orig_run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm)
    u, fu, q, info, mo, rec, st = out
    rule = st._e1_rule
    rec["items"] = list(vcfg["items"])
    if arm == "gt_tight":
        rec["tight_diag"] = True
        return out
    assert rule is not None and getattr(type(rule), "_e25_guarded", False), "E26: the guarded E1 rule is not wired"
    gs = rule.guard_summary()
    rec["e1_guard"] = gs
    rec["guard_refusals"] = gs["refusals"]
    rec["guard_c"] = gs["c"]
    rec["theta_at_accept"] = gs["theta_at_accept"]
    rec["G_over_G0_at_accept"] = gs["G_over_G0_at_accept"]
    return out


F.arm_conf, F.class_arm, F.run_step = _arm_conf, _class_arm, _run_step


# ================================================================================================ jax part
ORIG = {}


def _imports(hot):
    global np, jax, jnp, S6, WK, R, P
    Y19._imports()                            # the corrected split's module globals (calls F._imports: E12 + E15)
    if hot:
        G._imports()                          # E12 + E15 + E16's predictor slot (arm i = E8's predictor, unchanged);
    else:                                     # AFTER Y19: X._imports rebuilds StepR's S8 shim, which would drop pred16
        F._imports()                          # E12 + E15 (x64 asserted, E1 rule wired into StepR)
    bind()
    F.redirect()
    np, jax, jnp, S6, WK, R, P = F.np, F.jax, F.jnp, F.S6, F.WK, F.R, F.P
    assert jax.config.read("jax_enable_x64"), "float64 mandatory"
    assert jnp.zeros(1).dtype == jnp.float64, "float32 default dtype"
    import e6_state as ST
    if "State" not in ORIG:
        ORIG["State"] = ST.State
    L.register_upwind5()
    ST.State = make_linstate26(ORIG["State"])           # every context of this process: linear weights


def make_linstate26(orig):
    """E17's LinState (reconstruction stencil = UPWIND5, residual without the stable WENO tangent) UNCHANGED; only the
    continuity check is extended: for the hot bump (quiescent start) f_lin may equal the stored WENO-Z f to 1e-8, so
    the difference is recorded there instead of asserted.  Every other case keeps E17's assertion."""
    Lin = L.make_linstate(orig)

    class LinState(Lin):
        def check_f_ref(self, fu):
            d = orig.check_f_ref(self, fu)
            self.f_lin_vs_stored_WZ_f = d
            if self.state != "HOTCOND":
                assert d > 1e-8, ("linear-weight f equals the stored WENO-Z lane f", d)
            return 0.0
    LinState.__qualname__ = "LinState"
    return LinState


def recon_info(cx):
    """E17 make_ctx's reconstruction checks (without E17's counters): the live stencil IS the registered UPWIND5 with
    d = (0.1, 0.6, 0.3), the parsed setup was WENO5-Z, positivity limiters ON."""
    RC = cx.ops.RC
    import jaxfluids.stencils as JS
    from e2_wrapper import positivity_readback
    parsed = RC.im.numerical_setup.conservatives.convective_fluxes.godunov.reconstruction_stencil
    live = RC.ss.convective_flux_solver.reconstruction_stencil
    pr = positivity_readback(RC)
    info = {"state_class": type(cx.S).__qualname__, "setup_original": getattr(cx.S, "recon_original", None),
            "registry_key": L.UPW, "parsed_is_registered_class": parsed is JS.DICT_SPATIAL_RECONSTRUCTION[L.UPW],
            "live_class": type(live).__qualname__,
            "live_is_registered_class": type(live) is JS.DICT_SPATIAL_RECONSTRUCTION[L.UPW],
            "live_dr": [float(x) for x in live._dr], "jvp_rule": cx.ops.jvp_rule, "lane_limiters": cx.S.lane_limiters,
            "positivity_readback": pr, "f_lin_vs_stored_WZ_f_rel_l2": getattr(cx.S, "f_lin_vs_stored_WZ_f", None)}
    assert info["state_class"] == "LinState", info
    assert info["parsed_is_registered_class"] and info["live_is_registered_class"], info
    assert info["live_dr"] == RECON["dr"], info
    assert info["setup_original"] == "WENO5-Z", info
    assert info["lane_limiters"] == "on" and pr, ("positivity limiters must be ON", info)
    info["flag"] = {"class": info["live_class"], "dr": info["live_dr"], "limiters": info["lane_limiters"]}
    assert info["flag"]["class"] == RECON["class"], info
    return info


def make_ctx(case):
    cs = CASES[case]
    if cs.get("hot"):
        cx = G.make_ctx("HOT_64")
    else:
        cx = WK.Ctx(cs["state"], cs["grid"])
    assert abs(cx.S.h_rk3 / cs["h"] - 1.0) <= 1e-12, ("h_RK3", case, cx.S.h_rk3, cs["h"])
    assert abs(cx.S.t - cs["t0"]) <= 1e-12 * max(1.0, abs(cs["t0"])), ("t0", case, cx.S.t, cs["t0"])
    assert cx.S.u.dtype == jnp.float64
    cx.recon_info = recon_info(cx)
    X.CX = cx
    return cx


def common(cx, case):
    return {"case": case, "name": CASES[case]["name"], "h_rk3": cx.S.h_rk3, "t0": cx.S.t,
            "dx": [float(x) for x in cx.ops.sc.dx], "t_f_ms": cx.t_f, "unit": cx.unit, "recon": cx.recon_info["flag"],
            "recon_info": cx.recon_info, "x64": bool(jax.config.read("jax_enable_x64")), "clipping": "none",
            "weights_measured": {"exact_L_over_f": cx.unit["t_L_exact_ms"] / cx.t_f,
                                 "frozen_L_over_f": cx.unit["t_L_frozen_ms"] / cx.t_f,
                                 "f_heat_over_f": cx.unit["t_fG_ms"] / cx.t_f}}


def nrm_err(u, uref):
    return S6.Norm(uref)(u - uref)


# ------------------------------------------------------------------------------------------------ references
def rk3_counted(cx):
    fC, fG = X.counted_rhs(cx)
    return X.build_rk3(fC, fG)


def run_ref(cx, case):
    """RK3 at h_RK3/4 (counted linear-weight f) from u0; states saved at every checkpoint; checkpointed at the guard."""
    eid = "REF|%s" % case
    h, u0 = cx.S.h_rk3, cx.S.u
    pts = checkpoints(case)
    rk3 = rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, u0, h / 4.0)
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, h / 4.0))
    arrs, meta = F.ck_load(eid)
    if arrs is not None:
        u, prev, rows, cum = jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], float(meta["cum"])
        log("%s resumed at c = %d" % (eid, prev))
    else:
        u, prev, rows, cum = u0, 0, [], 0.0
    d = os.path.join(REFDIR, case)
    os.makedirs(d, exist_ok=True)
    for c in pts:
        if c <= prev:
            continue
        if F.guard_hit():
            F.ck_save(eid, {"u": u}, {"prev": prev, "rows": _py(rows), "cum": cum})
            return None
        t1 = time.perf_counter()
        for _ in range(4 * (c - prev)):
            u = rk3(u, h / 4.0)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        cum += w
        fin = F.finite(u)
        r = {"c": c, "wall_s": w, "finite": fin}
        if fin:
            a = np.asarray(u)
            assert a.dtype == np.float64
            p = os.path.join(d, "h4_%06d.npy" % c)
            tmp = p + ".tmp.%d.npy" % os.getpid()
            np.save(tmp, a)
            os.replace(tmp, p)
            r["phys"] = X.phys3(u)
        rows.append(r)
        prev = c
        if not fin:
            return dict(common(cx, case), status="nonfinite", rows=rows, tag="h4")
    return dict(common(cx, case), status="ok", tag="h4", dt=h / 4.0, n_steps=4 * pts[-1], points=pts, rows=rows,
                wall_total_s=cum, f_calls_per_rk3_step_traced=per["fC"], f_calls_per_rk3_step_runtime=ver["fC"],
                method="SSP-RK3 at h_RK3/4 with the counted linear-weight f (positivity limiters on)")


def run_refchk(cx, case):
    """TGVL_128: E17's linear-weight h/4 reference reused.  Identity check of E26's f path against E17's: 40 RK3 steps
    at h/4 from u0 with E26's f must reproduce E17's stored h4_000010 (bitwise, or max rel. diff <= 1e-12 per field);
    E17's REF4 row must be ok with the same h_RK3, t0, K; every checkpoint file present (sha256 manifest recorded)."""
    r4 = json.load(open(os.path.join(E17_RES, "entries", "REF4__%s.json" % case)))["row"]
    pl = json.load(open(os.path.join(E17_RES, "plan_%s.json" % case)))
    h, u0 = cx.S.h_rk3, cx.S.u
    pts = checkpoints(case)
    out = dict(common(cx, case), e17_ref_status=r4.get("status"), e17_h_rk3=r4.get("h_rk3"), e17_t0=r4.get("t0"),
               e17_K=r4.get("K"), e17_recon=(r4.get("recon") or {}).get("live_dr"), ref_dir=os.path.join(E17_REFDIR, case))
    ok = (r4.get("status") == "ok" and r4.get("h_rk3") == h and r4.get("t0") == cx.S.t and r4.get("K") == CASES[case]["K"]
          and sorted(int(c) for c in pl["C"]) == pts)
    out["e17_plan_C_equals_E26_checkpoints"] = sorted(int(c) for c in pl["C"]) == pts
    rk3 = rk3_counted(cx)
    S6.sync(rk3(u0, h / 4.0))
    u = u0
    for _ in range(40):
        u = rk3(u, h / 4.0)
    a = np.asarray(S6.sync(u))
    b = np.load(ref_file(case, 10))
    bit = bool(a.shape == b.shape and a.tobytes() == b.tobytes())
    rel = [float(np.max(np.abs(a[i] - b[i])) / max(float(np.max(np.abs(b[i]))), 1e-300)) for i in range(a.shape[0])]
    out["identity_check"] = {"what": "E26 RK3 h/4 x 40 from u0 vs E17 h4_000010.npy", "bitwise_equal": bit,
                             "max_rel_diff_per_field": rel, "criterion": "bitwise or <= 1e-12 per field"}
    if not (bit or max(rel) <= 1e-12):
        ok = False
    man, missing = {}, []
    for c in pts:
        p = ref_file(case, c)
        if os.path.exists(p):
            man["h4_%06d" % c] = sha_file(p)
        else:
            missing.append(c)
    out.update(manifest_sha256=man, missing=missing, status="ok" if (ok and not missing) else "mismatch",
               ref_err_est_e17="E17 report: certified by an h/2 march, est. 6.5e-14")
    return out


# ------------------------------------------------------------------------------------------------ hot-bump setup
def run_setup_hot(cx, case):
    """dt_cond = 0.9 x 2.51 / |lambda_max| recomputed for the linear-weight f: 40-vector Arnoldi (seed 7001, as E11 D3) on
    the FD Jacobian of f_lin, of the stock WENO5-Z f (same state, same seed) and on the exact heat Jacobian J_G."""
    ops, u = cx.ops, cx.S.u
    unl2 = F.f_(F._n2(u))
    f0 = S6.sync(ops._f(u))
    t1 = time.perf_counter()
    rF = WK._arnoldi_ritz(lambda v: WK.fd_prod(ops._f, u, f0, v, unl2), u, 40, 7001)
    rL = WK._arnoldi_ritz(lambda v: ops._jG(u, v), u, 40, 7001)
    Sw = ORIG["State"](CASES[case]["state"], CASES[case]["grid"])
    Rw = Sw.residual("C", False)
    fw = jax.jit(Rw.f)
    fw0 = S6.sync(fw(u))
    rW = WK._arnoldi_ritz(lambda v: WK.fd_prod(fw, u, fw0, v, unl2), u, 40, 7001)
    keep = ("steps", "extreme", "extreme_abs", "extreme_residual", "extreme_rel_residual")
    lam_lin, lam_wz = rF["extreme_abs"], rW["extreme_abs"]
    dt_lin, dt_wz = 0.9 * 2.51 / lam_lin, 0.9 * 2.51 / lam_wz
    ratio = lam_lin / lam_wz
    return dict(common(cx, case), status="ok", lambda_f_lin={k: rF[k] for k in keep},
                lambda_f_WENO5Z={k: rW[k] for k in keep}, lambda_J_heat={k: rL[k] for k in keep},
                dt_cond_lin=dt_lin, dt_cond_WENO5Z_same_arnoldi=dt_wz, lambda_ratio_lin_over_WZ=ratio,
                dt_cond_used=cx.S.h_rk3, dt_cond_used_rule="the stored state's dt_cond (3.2304790146553e-8) is kept when "
                "|lambda_lin / lambda_WZ - 1| <= 1e-3 (the step formula's lambda does not depend on the weights)",
                dt_cond_unchanged=bool(abs(ratio - 1.0) <= 1e-3),
                f_lin_vs_f_WZ_rel_l2=float(np.linalg.norm(np.asarray(f0) - np.asarray(fw0)) /
                                           max(float(np.linalg.norm(np.asarray(fw0))), 1e-300)),
                wall_s=time.perf_counter() - t1)


# ------------------------------------------------------------------------------------------------ RK3 at h_RK3 (M = 1)
def run_rk3(cx, case):
    eid = "RK3|%s" % case
    h, u0 = cx.S.h_rk3, cx.S.u
    C = checkpoints(case)
    Cset = set(C)
    W = sorted(Cset | {T_M(case, M) for M in CASES[case]["ladder"]})
    rk3 = rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, u0, h)
    S6.sync(rk3(u0, h))
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, h))
    arrs, meta = F.ck_load(eid)
    if arrs is not None:
        u, prev, rows, ncall, cum = (jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], int(meta["ncall"]),
                                     float(meta["cum"]))
    else:
        u, prev, rows, ncall, cum = u0, 0, [], 0, 0.0
    status = "ok"
    for c in W:
        if c <= prev:
            continue
        if F.guard_hit():
            F.ck_save(eid, {"u": u}, {"prev": prev, "rows": _py(rows), "ncall": ncall, "cum": cum})
            return None
        n = c - prev
        t1 = time.perf_counter()
        for _ in range(n):
            u = rk3(u, h)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        ncall += n
        cum += w
        fin = F.finite(u)
        r = {"c": c, "n_steps": n, "wall_s": w, "wall_cum_s": cum, "rk3_steps_cum": ncall, "f_calls_cum": ncall * per["fC"],
             "finite": fin}
        if fin and c in Cset:
            r["err"] = nrm_err(u, load_ref(case, "h4", c, u.shape))
            r["ref_err_est"] = r["err"] / 63.0
            r["phys"] = X.phys3(u)
        rows.append(r)
        prev = c
        if not fin:
            status = "nonfinite"
            break
    return dict(common(cx, case), status=status, M=1, rows=rows, errs={r["c"]: r["err"] for r in rows if "err" in r},
                f_calls_per_rk3_step_traced=per["fC"], f_calls_per_rk3_step_runtime=ver["fC"],
                wall_per_rk3_step_s=cum / max(ncall, 1), ref_err_rule="e_ref(c) ~ e_RK3(h)(c) / (4^3 - 1) (RK3 order 3)",
                method="SSP-RK3 at h_RK3 with the counted linear-weight f")


# ------------------------------------------------------------------------------------------------ our scheme
def summarize_steps(row, case, M):
    ss = row.get("steps") or []
    st = row.get("start") or {}
    acc = [s for s in ss if not s.get("failed")]
    tot = {"steps_done": len(ss), "steps_planned": nint_of(case, M) - 1,
           "f_raw_steps": sum(int(s.get("n_f") or 0) for s in ss),
           "f_raw_start": int(st.get("f_calls_rk3_actual", st.get("f_calls_rk3") or 0)) + int(st.get("f_calls_hist") or 0),
           "n_L_exact": sum(int(s.get("n_L") or 0) for s in ss), "n_L_pred": sum(int(s.get("n_pred_B") or 0) for s in ss),
           "n_L_frozen": sum(int(s.get("n_Lk") or 0) for s in ss),
           "n_f_diag_excluded": sum(int(s.get("n_f_diag") or 0) for s in ss),
           "wall_steps_s": sum(float(s.get("wall_s") or 0.0) for s in ss),
           "wall_start_s": float(st.get("wall_rk3_s") or 0.0) + float(st.get("wall_hist_s") or 0.0),
           "passes": sum(int(s.get("passes") or 0) for s in ss),
           "inner_its": sum(sum(x or 0 for x in (s.get("inner_its_per_pass") or [])) for s in ss),
           "inner_cap_hits": sum(int(s.get("inner_cap_hits") or 0) for s in ss),
           "guard_refusals": sum(int(s.get("guard_refusals") or 0) for s in ss),
           "max_G_over_G0_accepted": max([s["G_final_over_G0"] for s in acc if s.get("G_final_over_G0") is not None],
                                         default=None)}
    cl = {}
    for s in ss:
        cl[s.get("stop_fired")] = cl.get(s.get("stop_fired"), 0) + 1
    tot["clauses"] = cl
    tot["f_raw_total"] = tot["f_raw_steps"] + tot["f_raw_start"]
    tot["wall_total_s"] = tot["wall_steps_s"] + tot["wall_start_s"]
    errs = {}
    if st.get("err") is not None:
        errs[M] = st["err"]
    for s in ss:
        if s.get("err") is not None:
            errs[int(s["j"]) * M] = s["err"]
    row["errs"] = errs
    row["totals"] = tot
    row["T_M_over_h"] = T_M(case, M)
    row["n_scheme_steps_planned"] = nint_of(case, M) - 1
    row["one_step_cell"] = nint_of(case, M) - 1 <= 1
    row["completed"] = row.get("status") == "ok" and len(ss) == nint_of(case, M) - 1 and not any(s.get("failed") for s in ss)
    return row


def run_new(cx, case, M, arm, eid=None):
    eid = eid or "NEW|%s|x%s|%s" % (case, mt(M), arm)
    if CASES[case].get("hot"):
        row = G.march16(cx, "HOT_64", M, "i", eid)
    else:
        row = F.march15(cx, case, M, eid, nint_of(case, M), err=set(err_js(case, M)), arm=arm)
    if row is None:
        return None
    row["arm"], row["arm_desc"] = arm, ARM_DESC.get(arm.split("|")[0], arm)
    row.update({k: v for k, v in common(cx, case).items() if k not in row})
    row["recon"] = cx.recon_info["flag"]
    return summarize_steps(row, case, M)


def run_diag(cx, case, M, v):
    """Coordinator item 2 (2026-10-09): ONE change per variant against the 'gt' cell at the same M (labelled diagnostic)."""
    arm = "gt_" + v
    eid = "DIAG|%s|x%s|%s" % (case, mt(M), v)
    if v == "base":
        pass
    elif v == "tight":
        F.E1Rule = make_tight_rule(ORIG["E1Rule"])
        F.CONVERGED = tuple(F.CONVERGED) + ("S0_rel1e-10_diag",)
        F.P.NEW = dict(F.P.NEW, outer_cap=30)
    elif v in ("eps10", "eps01"):
        import e8_step
        e = {"eps10": 1e-6, "eps01": 1e-8}[v]
        e8_step.EPS_C = e
        R.S8.EPS_C = e                                    # StepR's shim namespace (copied at E12 import)
        assert F.S8.EPS_C == e and R.S8.EPS_C == e, (F.S8.EPS_C, R.S8.EPS_C)
    elif v == "start4":
        base = X.build_rk3

        def build4(fC, fG):
            b = base(fC, fG)

            def w(u, dt):
                for _ in range(4):
                    u = b(u, dt / 4.0)
                return u
            return w
        X.build_rk3 = build4
    else:
        raise ValueError(v)
    row = run_new(cx, case, M, arm, eid)
    if row is None:
        return None
    if v == "start4":
        row["start"]["f_calls_rk3_actual"] = 12 * M
        row["start_note"] = "start interval = 4M RK3 steps at h/4 (12M f calls; the traced count records 3 per jit call)"
        summarize_steps(row, case, M)
    row["diagnostic"] = True
    row["variant"] = v
    row["eps_c"] = float(F.S8.EPS_C)
    row["outer_cap"] = F.P.NEW.get("outer_cap")
    return row


# ------------------------------------------------------------------------------------------------ corrected split
SP = {}


def split_setup(cx):
    """E23 setup: production split pieces (E15 split_tools: flow step RK3 on f - f_heat, acoustic CFL 0.9) with the
    conduction half step of E19 arm ii (kappa and the Jacobi diagonal re-evaluated at every SDIRK2 stage, <= 3
    fixed-point updates to 1e-10, Jacobi-CG to tau_CG 1e-10)."""
    u0 = cx.S.u
    sc = cx.ops.sc
    T0 = sc.temperature(u0)
    rk, _ = F.E.time_callable(lambda: sc.diagK(sc.kappa_faces(T0)), ntimed=10)
    rk3f, _cond_prod, dt_ac, cg_its = F.split_tools(cx, TAU_SPLIT)
    pic, kev = [], [0]
    cond = Y19.make_cond_nl(cx, cg_its, pic, kev)
    F.SPLIT_PER.clear()
    F.split_warm(cx, rk3f, cond, dt_ac, u0, cx.S.h_rk3)
    SP.update(rk3f=rk3f, cond=cond, dt_ac=dt_ac, cg_its=cg_its, pic=pic, kev=kev, t_kappa_ms=float(rk["mean_ms"]),
              t_k=float(rk["mean_ms"]) / cx.t_f)
    assert Y19.TAU == TAU_SPLIT and Y19.PIC_MAX == 3 and Y19.PIC_TOL == 1e-10


def split_common(cx, case):
    per, ver = F.SPLIT_PER.get("per"), F.SPLIT_PER.get("ver")
    return dict(common(cx, case), tau_cg=TAU_SPLIT, pic_max=Y19.PIC_MAX, pic_tol=Y19.PIC_TOL, method=SPLIT_METHOD,
                per_flow_step_traced=per, per_flow_step_runtime=ver,
                counts_traced_equal_runtime=per is not None and ver is not None and all(float(per[k]) == float(ver[k])
                                                                                     for k in per),
                t_fheat_over_t_f_measured=F.SPLIT_PER.get("tfG_over_tf"), t_kappa_ms=SP["t_kappa_ms"],
                t_kappa_over_t_f=SP["t_k"])


SPLIT_METHOD = ("Strang: conduction dt/2 (SDIRK2 L-stable, gamma = 1 - 1/sqrt2, energy row, rho, m, ke fixed; kappa and "
                "the Jacobi diagonal re-evaluated at every stage, <= 3 fixed-point updates to |dy|/|y| <= 1e-10, Jacobi-CG "
                "tau_CG 1e-10 per solve) - RK3 on f - f_heat (acoustic CFL 0.9 substeps) - conduction dt/2  [E19 arm ii / "
                "E23], LINEAR reconstruction weights in f")


def split_raw(nsub, cgl, nk):
    per = F.SPLIT_PER["per"]
    return {"f_calls": nsub * per["fC"], "fheat_calls": nsub * per["fG"], "cg_solves": len(cgl), "cg_its": sum(cgl),
            "Lk_apps": sum(i + 1 for i in cgl), "kappa_evals": nk}


def run_split(cx, case, M):
    """E23 run_ladder (E15 subdivision loop verbatim) on E26's window and checkpoints."""
    eid = "SPL|%s|x%s" % (case, mt(M))
    split_setup(cx)
    rk3f, cond, dt_ac, cg_its, pic, kev, t_k = (SP[k] for k in ("rk3f", "cond", "dt_ac", "cg_its", "pic", "kev", "t_k"))
    h, u0 = cx.S.h_rk3, cx.S.u
    T_int = M * h
    nint = nint_of(case, M)
    Cset = set(checkpoints(case))
    d0 = dt_ac(u0)
    if T_int > d0:
        return dict(split_common(cx, case), status="not_run:ladder_step_exceeds_split_max", M=M,
                    dt_max_at_t0_over_h=d0 / h)
    F.split_substep(rk3f, cond, u0, 0.1 * h)
    cg_its.clear()
    pic.clear()
    kev[0] = 0
    for k in F.SPC:
        F.SPC[k] = 0
    arrs, meta = F.ck_load(eid)
    if arrs is not None:
        u, j0, rows = jnp.asarray(arrs["u"]), int(meta["next_j"]), meta["rows"]
    else:
        u, j0, rows = u0, 1, []
    status = "ok"
    for j in range(j0, nint + 1):
        if F.guard_hit():
            F.ck_save(eid, {"u": u}, {"next_j": j, "rows": _py(rows)})
            return None
        i0, p0, k0 = len(cg_its), len(pic), kev[0]
        t1 = time.perf_counter()
        dmax0 = dt_ac(u)
        x = T_int / dmax0
        n = max(1, int(math.ceil(x - 1e-12)))
        n0, nsub, t_done, regrid = n, 0, 0.0, 0
        while nsub < n:
            dmax = dmax0 if nsub == 0 else dt_ac(u)
            sub = (T_int - t_done) / (n - nsub)
            if sub > dmax * (1.0 + 1e-12):
                n = nsub + int(math.ceil((T_int - t_done) / dmax - 1e-12))
                sub = (T_int - t_done) / (n - nsub)
                regrid += 1
            u = F.split_substep(rk3f, cond, u, sub)
            t_done += sub
            nsub += 1
            if not F.finite(u):
                break
        wall = time.perf_counter() - t1
        cgl = cg_its[i0:]
        nk = kev[0] - k0
        c = j * M
        fin = F.finite(u)
        r = {"j": j, "c": c, "x": x, "n_substeps": nsub, "n_substeps_planned": n0, "regrid": regrid, "wall_s": wall,
             "raw": split_raw(nsub, cgl, nk), "fcount_equiv": F.split_fcount(nsub, cgl) + nk * t_k, "finite": fin,
             "picard": pic[p0:]}
        if fin and c in Cset:
            r["err"] = nrm_err(u, load_ref(case, "h4", c, u.shape))
            r["phys"] = X.phys3(u)
        rows.append(_py(r))
        if not fin:
            status = "nonfinite"
            break
    tot = {k: sum(r["raw"][k] for r in rows) for k in ("f_calls", "fheat_calls", "cg_solves", "cg_its", "Lk_apps",
                                                        "kappa_evals")}
    return dict(split_common(cx, case), status=status, M=M, dt=T_int, n_intervals=nint, T_M_over_h=nint * M,
                dt_max_at_t0_over_h=d0 / h, rows=rows, errs={r["c"]: r["err"] for r in rows if "err" in r},
                totals=dict(tot, wall_total_s=sum(r["wall_s"] for r in rows),
                            fcount_equiv=sum(r["fcount_equiv"] for r in rows),
                            substeps=sum(r["n_substeps"] for r in rows)),
                any_subdivided=any(r["n_substeps"] > 1 for r in rows), resumed=arrs is not None,
                completed=status == "ok" and len(rows) == nint)


def run_splitfree(cx, case):
    """E23 run_free: own largest stable step (acoustic CFL 0.9 recomputed every step), last step lands on the window end."""
    split_setup(cx)
    rk3f, cond, dt_ac, cg_its, pic, kev, t_k = (SP[k] for k in ("rk3f", "cond", "dt_ac", "cg_its", "pic", "kev", "t_k"))
    h, u0 = cx.S.h_rk3, cx.S.u
    F.split_substep(rk3f, cond, u0, 0.1 * h)
    cg_its.clear()
    pic.clear()
    kev[0] = 0
    Kend = max(checkpoints(case))
    T = Kend * h
    cset = {c: c * h for c in checkpoints(case)}
    u, t, n, rows, status, wall = u0, 0.0, 0, [], "ok", 0.0
    while t < T * (1 - 1e-14):
        if F.guard_hit():
            return None
        i0, k0 = len(cg_its), kev[0]
        t1 = time.perf_counter()
        dmax = dt_ac(u)
        dt = min(dmax, T - t)
        u = F.split_substep(rk3f, cond, u, dt)
        w = time.perf_counter() - t1
        wall += w
        t += dt
        n += 1
        nk = kev[0] - k0
        r = {"n": n, "t_over_h": t / h, "dt_over_h": dt / h, "dt_max_over_h": dmax / h, "wall_s": w,
             "raw": split_raw(1, cg_its[i0:], nk), "fcount_equiv": F.split_fcount(1, cg_its[i0:]) + nk * t_k,
             "finite": F.finite(u)}
        hit = next((c for c, tc in cset.items() if abs(t - tc) <= 1e-12 * T), None)
        if hit is not None and r["finite"]:
            r["hit_checkpoint"] = hit
            r["err"] = nrm_err(u, load_ref(case, "h4", hit, u.shape))
            r["wall_cum_s"] = wall
        rows.append(_py(r))
        if not r["finite"]:
            status = "nonfinite"
            break
    tot = {k: sum(r["raw"][k] for r in rows) for k in ("f_calls", "fheat_calls", "cg_solves", "cg_its", "Lk_apps",
                                                        "kappa_evals")}
    errT = next((r.get("err") for r in rows[::-1] if r.get("hit_checkpoint") == Kend), None)
    return dict(split_common(cx, case), status=status, T_over_h=Kend, n_steps=n, mean_dt_over_h=Kend / max(n, 1),
                rows=rows, err_T_end=errT, errs={Kend: errT} if errT is not None else {},
                totals=dict(tot, wall_total_s=wall, fcount_equiv=sum(r["fcount_equiv"] for r in rows), substeps=n))


# ------------------------------------------------------------------------------------------------ answer check
def run_lock(cx, case, M):
    row = F.run_lock(cx, case, M, CASES[case]["arm"])
    if row is None:
        return None
    row.update({k: v for k, v in common(cx, case).items() if k not in row})
    row["criterion"] = ("lockstep (E15 Run D / E14 design): every step starts from the tight answer's history; the "
                        "scheme step passes when |u - u_tight| <= 0.1 x the one-step error (vs RK3 at h/2 over the step); "
                        "judgeable when two tight solves agree to <= 0.1 x the one-step error")
    return row


# ------------------------------------------------------------------------------------------------ smoke
def run_smoke_linid(cx, case):
    row = run_refchk(cx, case)
    row["smoke"] = True
    row["verdict"] = "pass" if row["status"] == "ok" else "fail"
    return row


def run_smoke_step(cx, case, M, eid):
    """ONE scheme step + one RK3 step + one corrected-split substep: wiring only (finite, clause names, guard fields,
    linear-weight flags).  Hot bump: E16's WENO-Z reference supplies the start-error field (not used)."""
    cs = CASES[case]
    h, u0 = cx.S.h_rk3, cx.S.u
    out = dict(common(cx, case), M=M, smoke=True)
    if cs.get("hot"):
        SMOKE_HOT["on"] = True
        G.PLAN["HOT_64"] = dict(G.CASES["HOT_64"], nsteps=1)
        row = G.march16(cx, "HOT_64", M, "i", eid)
    else:
        row = F.march15(cx, case, M, eid, 2, probe=True, arm=cs["arm"])
    s = (row.get("steps") or [{}])[0]
    out["step"] = {k: s.get(k) for k in ("stop_fired", "passes", "inner_its_per_pass", "G0", "G_final_over_G0",
                                         "failed", "fail_reason", "n_f", "n_L", "n_Lk", "wall_s", "guard_refusals",
                                         "guard_c", "items", "finite")}
    u1 = S6.sync(rk3_counted(cx)(u0, h))
    out["rk3_one_step_finite"] = F.finite(u1)
    split_setup(cx)
    sub = min(M * h, 0.9 * SP["dt_ac"](u0))
    u2 = F.split_substep(SP["rk3f"], SP["cond"], u0, sub)
    out["split_one_substep_finite"] = F.finite(u2)
    out["split_substep_over_h"] = sub / h
    scheme_ok = (s.get("finite") is True and s.get("stop_fired") in ("E1", "S0_rel1e-6", "S0_floor_passes") + F.FAIL_KINDS
                 and s.get("e1_guard") is not None and s.get("guard_c") == 1e-3
                 and s.get("items") == ([1, 3, 5] if cs["kind"] == "heater" else [1]))
    out["scheme_step_wiring_ok"] = bool(scheme_ok)
    # scheme production cells are paused (ruling 2026-10-09): the scheme step gates the smoke only on Taylor-Green 128^3
    # (the order diagnostic arm runs the scheme there); elsewhere it is recorded
    ok = out["rk3_one_step_finite"] and out["split_one_substep_finite"] and (scheme_ok or case != "TGVL_128")
    out["status"] = "ok"
    out["verdict"] = "pass" if ok else "fail"
    return out


# ------------------------------------------------------------------------------------------------ dispatch
def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            st = "OOM" if F.E.classify(ex) == "OOM" else "error:%s" % type(ex).__name__
        except Exception:
            st = "error:%s" % type(ex).__name__
        row = {"status": st, "error": str(ex)[:800], "traceback": tb[-3000:]}
    if row is not None:
        row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return
    p = eid.split("|")
    kind = p[0]
    case = p[2] if kind == "SMOKE" else p[1]
    if kind != "SMOKE" and not smoke_ok():
        print("== %s refused: no SMOKE_PASS" % eid, flush=True)
        return
    for q in prereqs(eid):
        st = (load_row(q) or {}).get("status")
        if st != "ok":
            write(eid, {"status": "not_run:prerequisite_%s_%s" % (q, st)})
            return
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return
    cs = CASES[case]
    _imports(bool(cs.get("hot")))
    ORIG.setdefault("E1Rule", F.E1Rule)
    if not (kind == "DIAG" and p[3] == "tight"):
        GD.install(F, cs["fam"])
        assert GD.GUARD["c"] == 1e-3 and GD.GUARD["theta_clause"] is False, GD.GUARD
    if cs.get("hot"):
        X.CONF["heater"] = dict(X.CONF["heater"], items=GD.e1_items("heater"), e10_variant="V135")   # E21 patch
    log("start %s (job %s, %s) guard %s" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"),
                                           dict(GD.GUARD)))
    try:
        cx = make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return
    if kind == "SMOKE":
        row = guarded(run_smoke_linid, cx, case) if p[1] == "LINID" else guarded(run_smoke_step, cx, case,
                                                                                  int(p[3][1:]), eid)
    elif kind == "SETUP":
        row = guarded(run_setup_hot, cx, case)
    elif kind == "REF":
        row = guarded(run_ref, cx, case)
    elif kind == "REFCHK":
        row = guarded(run_refchk, cx, case)
    elif kind == "RK3":
        row = guarded(run_rk3, cx, case)
    elif kind == "NEW":
        row = guarded(run_new, cx, case, int(p[2][1:]), p[3])
    elif kind == "DIAG":
        row = guarded(run_diag, cx, case, int(p[2][1:]), p[3])
    elif kind == "SPL":
        row = guarded(run_split, cx, case, int(p[2][1:]))
    elif kind == "SPLF":
        row = guarded(run_splitfree, cx, case)
    elif kind == "LOCK":
        row = guarded(run_lock, cx, case, int(p[2][1:]))
    else:
        raise ValueError(eid)
    if row is None:                                   # checkpointed at the guard: not a crash
        attempts_bump(eid, -1)
        return
    row.setdefault("recon", cx.recon_info["flag"])
    row["guard"] = dict(GD.GUARD)
    write(eid, row)
    if kind == "SMOKE" and all(done(e) for e in SMOKE_IDS):
        ok = all((load_row(e) or {}).get("verdict") == "pass" for e in SMOKE_IDS)
        open(os.path.join(RES, "SMOKE_PASS" if ok else "SMOKE_FAIL"), "w").write("%s %s\n" % (
            _now(), {e: (load_row(e) or {}).get("verdict") for e in SMOKE_IDS}))


def main():
    a = sys.argv[1:]
    if "--groups" in a:
        print(" ".join(GROUPS))
    elif "--next" in a:
        print(next_entry(a[a.index("--next") + 1]).replace("|", "__"))
    elif "--remaining" in a:
        print(remaining(a[a.index("--remaining") + 1]))
    elif "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in group_entries(a[a.index("--entries") + 1])))
    elif "--check-order" in a:
        bad = check_order()
        print("ORDER OK" if not bad else "ORDER FAIL: %s" % bad)
        sys.exit(1 if bad else 0)
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in all_entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
