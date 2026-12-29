"""s8_stage4.py -- Section 8 spec (28 Dec 2026), STAGE 4 (d = 3 production, 64^3), with Sanaa's decisions of 28 Dec.
ADDITIVE (new file): the Stage 3 driver (s8_stage3.py) with its module settings switched to d = 3, plus
  * Enright k = 3 (s8_methods.Enright3, full right-hand side implicit, no L in the formula; FGMRES preconditioned by
    (I - a h L)(I - conj a h L) with L = L_lambda0 + L_mu, ONE complex shifted solve) on every kept rung, in the
    plan of the part 'lambda0+mu' (its c_k table holds jv and the complex solve; matched.csv: ratio to HERM(3,1) with
    L_lambda0 + L_mu, spec 7.4).  Started from the HERM(1,2) ramp of that part (levels 1..3 of the shared ramp).
  * a SECOND record for every rejected full-step attempt of HERM (coordinator 28 Dec, spec 7.5), beside the unchanged
    Stage 3 update share: (i) the per-component share of the update at pass 0 (before warm starts take over), (ii) the
    per-component share of the EXACT fixed-point residual at the last pass, R = u_k - E^-1 v_k, with v_k the right-hand
    side of HERM's own G(u_k) (captured from its einv call) and E^-1 applied by COLD solves at S5_SOLVE_TOL through the
    linear part directly (L.solve, the pole combination of rhem3.einv).  Record only: no scheme state, counter or ledger
    entry changes (the extra solve records are moved out of prob.solves into the row).
Cases: d = 3 viscous family, D = 0.01, 2, 10, 50, mu from the Stage 2 calibration (2.771e-3, 0.5543, 2.771, 13.86;
rho(L_mu)/mu and dt_max do not depend on lambda0), lambda0 = 4.72 (decision), t_f = min(8, 1/(3 nu)).
Methods: HERM(3,1) NEW, Adams-Pade 5 (i), SBDF4, SBDF5, ARK4 with each linear part; Enright (L_lambda0 + L_mu plan);
ARK5 dropped (not_run_failed_verification).  Reference: SSP-RK3 h, h/2 per case (Stage 3 rule).
Job-level switches (allowed inside Slurm):
  S8_TASKSET = all | long | short | price   which tasks this pool runs (long = the D = 0.01 HERM / Enright tasks whose
                                            estimate exceeds S8_LONG_S, default 4 h of packed wall)
  S8_PACE_STEPS = n                         PACE mode only (OUT basename starts with 'pace'): every run stops after n
                                            steps; the walls size the production (STAGE4_REPORT.md)
  S8_PACE_RUNGS = 'D:i;D:i'                 PACE mode: the (D, rung) pairs timed
Phases as s8_stage3 (stage | pool | child | post | dry)."""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import s8_stage3 as S3  # noqa: E402

S3.DIM = 3
S3.D_LEVELS = (0.01, 2.0, 10.0, 50.0)
METHODS_ALL = ("HERM31", "AdamsPade5_i", "SBDF4", "SBDF5", "ARK4", "ARK5", "Enright3")
METHODS_PART = {"lambda0": ("HERM31", "AdamsPade5_i", "SBDF4", "SBDF5", "ARK4", "ARK5"),
                "lambda0+mu": METHODS_ALL}
S3.METHODS = METHODS_ALL
S3.NPROC = int(os.environ.get("S8_NPROC", "6"))
S3.MEM_FRAC = float(os.environ.get("S8_MEM_FRAC", "0.13"))
# WALL seconds per step of one child with S8_NPROC = 6 children on the L40S.  Before the pace job: from the Stage 2 unit
# costs at 64^3 (c_f 6.2 ms, one shifted solve 8-12 ms) x 6 children; replaced by the pace job's numbers via
# S8_EST_JSON (a file {"HERM31|lambda0": s, ...}).
EST3 = {("HERM31", "lambda0"): 1.5, ("HERM31", "lambda0+mu"): 1.5, ("ARK4", "lambda0"): 0.6, ("ARK4", "lambda0+mu"): 0.6,
        ("ms", "lambda0"): 0.9, ("ms", "lambda0+mu"): 0.9, ("Enright3", "lambda0+mu"): 8.0}
REF_S_PER_STEP = 0.03                                      # RK3: 3 f at 6.2 ms, x 6 children (shared)
LONG_S = float(os.environ.get("S8_LONG_S", str(4 * 3600)))


def _est_table():
    """keys "method|part" (one per-step wall) and, after the pace job, "method|part|D|rung" (per rung, wins when present)
    and "ref" (RK3 seconds per step)"""
    global REF_S_PER_STEP
    e = dict(EST3)
    p = os.environ.get("S8_EST_JSON")
    if p:
        with open(p) as fh:
            for k, v in json.load(fh).items():
                if k.startswith("_"):
                    continue
                if k == "ref":
                    REF_S_PER_STEP = float(v)
                    continue
                x = k.split("|")
                e[(x[0], x[1]) if len(x) == 2 else (x[0], x[1], float(x[2]), int(x[3]))] = float(v)
    return e


def _est(est, m, part, D, i):
    """per-step wall of method m (or "ms") in part at level D, rung i: the per-rung key when present, else method|part"""
    if m == "ms":
        v = [est[k] for k in ((x, part, float(D), int(i)) for x in S3.MS_METHODS) if k in est]
        return sum(v) if v else est[("ms", part)]
    return est.get((m, part, float(D), int(i)), est[(m, part)])


_orig_build_plan = S3.build_plan


def build_plan(coef, calib, part, n_scale=1.0):
    est = _est_table()
    S3.EST_S = est
    S3.METHODS = METHODS_PART[part]
    try:
        p = _orig_build_plan(coef, calib, part, n_scale)
    finally:
        S3.METHODS = METHODS_ALL
    for t in p["tasks"]:                                   # the reference legs: steps = t_f / h, h <= dt_finest / 4
        if t["kind"] == "ref":
            c = p["cases"]["%g" % t["D"]]
            h = c["rungs"][-1]["dt"] / 4.0 / (2.0 if t["task"].endswith("h2") else 1.0)
            t["est_s"] = S3.EST_START_S + (c["t_f"] / h) * REF_S_PER_STEP
    if part == "lambda0+mu":
        for D in S3.D_LEVELS:
            c = p["cases"]["%g" % D]
            for r in c["rungs"]:
                if r["status"] == "run":
                    p["tasks"].append(dict(task="enr:%g:%d" % (D, r["i"]), kind="enr", D=D, rung=r["i"],
                                           rows=[S3.row_id(D, part, "Enright3", r["i"])],
                                           est_s=S3.EST_START_S + 30.0 + r["N"] * _est(est, "Enright3", part, D, r["i"])))
    if not _pace_env():
        p["tasks"] = _ladder_tasks(p, part, est)
    long_d = os.environ.get("S8_LONG_D")                   # 29 Dec: "0.01" = the D = 0.01 ladders are the long set
    for t in p["tasks"]:
        if long_d:
            t["long"] = bool(t["kind"] != "ref" and ("%g" % t["D"]) in long_d.split())
        else:
            t["long"] = bool(t["kind"] != "ref" and t.get("fit_s", t["est_s"]) > LONG_S)
    p["n_tasks"] = len(p["tasks"])
    p["counts"] = {m: sum(1 for r in p["rows"] if r["method"] == m and r["plan_status"] == "run") for m in METHODS_ALL}
    p["estimate"] = dict(price_alone_s=sum(t["est_s"] for t in p["price_tasks"]),
                         pool_card_s=sum(t["est_s"] for t in p["tasks"]),
                         long_card_s=sum(t["est_s"] for t in p["tasks"] if t["long"]),
                         est_table={"|".join("%g" % x if isinstance(x, float) else str(x) for x in k): v for k, v in est.items()},
                         ref_s_per_step=REF_S_PER_STEP, nproc=S3.NPROC)
    p["stage"] = 4
    return p


S3.build_plan = build_plan

LADDER_KINDS = {"herm": ("HERM31",), "ark4": ("ARK4",), "ms": S3.MS_METHODS, "enr": ("Enright3",)}
EPS_TARGET = 1e-11                                         # Sanaa 28 Dec: stop after eps_T < max(1e-11, ref floor)


def _pace_env():
    return bool(int(os.environ.get("S8_PACE_STEPS", "0") or 0))


def ladder_id(D, part, kind):
    return "D%g_%s_%s" % (D, S3.PKEY[part], kind)


def _ladder_tasks(p, part, est):
    """production: ONE task per ladder (method group x part x D): its kept rungs in order, coarsest first; est_s = all
    rungs (upper bound, longest first), fit_s = its largest rung (a rung never starts unless it fits the segment)"""
    tasks = [t for t in p["tasks"] if t["kind"] == "ref"]
    for D in S3.D_LEVELS:
        c = p["cases"]["%g" % D]
        kept = [r for r in c["rungs"] if r["status"] == "run"]
        for kind, ms in LADDER_KINDS.items():
            if kind == "enr" and part != "lambda0+mu":
                continue
            ek = {"herm": "HERM31", "ark4": "ARK4", "ms": "ms", "enr": "Enright3"}[kind]
            rs = [S3.EST_START_S + (30.0 if kind in ("ms", "enr") else 0.0) + r["N"] * _est(est, ek, part, D, r["i"])
                  for r in kept]
            tasks.append(dict(task="lad:%s:%g" % (kind, D), kind="lad", lkind=kind, D=D, rungs=[r["i"] for r in kept],
                              rows=[S3.row_id(D, part, m, r["i"]) for m in ms for r in kept],
                              ladder_ids=[ladder_id(D, part, m) for m in ms], est_s=sum(rs), fit_s=max(rs),
                              rung_est_s=rs))
    return tasks


# ------------------------------------------------------------------------------------------------ pace / task sets
def _is_pace_out(out):
    """a pace OUT lies under a folder pace_<n>_pace (the job's OUTB) or is named pace*: s8_stage4_job.slurm passes
    OUTB/run_L0 and OUTB/run_L0mu (incident 28 Dec: the guard read only the basename run_L0 and refused job 35060085)"""
    parts = os.path.normpath(os.path.abspath(out)).replace("\\", "/").split("/")
    return any(x.startswith("pace") for x in parts[-2:])


def _pace(out=None):
    n = int(os.environ.get("S8_PACE_STEPS", "0") or 0)
    if n and not _is_pace_out(out if out is not None else _out_arg()):
        raise SystemExit("s8_stage4: S8_PACE_STEPS only into an OUT under a pace_* folder")
    return n


def _out_arg():
    a = sys.argv
    return a[a.index("--out") + 1] if "--out" in a else ""


def _taskset_only(out):
    """S3.ONLY (the pool's task filter) from S8_TASKSET / S8_PACE_RUNGS"""
    ts = os.environ.get("S8_TASKSET", "all")
    if ts not in ("all", "long", "short", "price"):
        raise SystemExit("s8_stage4: S8_TASKSET %r" % ts)
    plan = S3.plan_of(out)
    tasks = plan["tasks"]
    pr = os.environ.get("S8_PACE_RUNGS")
    if pr:
        keep = set(pr.split(";"))
        tasks = [t for t in tasks if t["kind"] != "ref" and "%g:%d" % (t["D"], t["rung"]) in keep]
    if ts in ("long", "short"):                            # a reference leg runs where the ladders of its D run (29 Dec:
        want = ts == "long"                                # the long job has its own OUT; its ladders wait on ITS refs)
        Ds = set(t["D"] for t in tasks if t["kind"] != "ref" and bool(t.get("long")) == want)
        tasks = [t for t in tasks if (t["D"] in Ds if t["kind"] == "ref" else bool(t.get("long")) == want)]
    elif ts == "price":
        tasks = []
    ids = [t["task"] for t in tasks] + [t["task"] for t in plan["price_tasks"]]
    if pr:                                                  # pace: only the prices of the timed levels
        lv = set(x.split(":")[0] for x in pr.split(";"))
        ids = [x for x in ids if not x.startswith("price:") or x.split(":")[1] in lv]
    return ";".join(ids) if ids else "none"


# ------------------------------------------------------------------------------------------------ launch (children run THIS file)
def _launch(a, task, frac):
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
    log = os.path.join(a.out, "log", "task_%s.log" % task.replace(":", "_").replace(".", "p"))
    os.makedirs(os.path.dirname(log), exist_ok=True)
    fh = open(log, "a")
    p = subprocess.Popen([S3.PY, "-B", os.path.abspath(__file__), "child", "--task", task, "--out", a.out], env=env,
                         stdout=fh, stderr=subprocess.STDOUT, cwd=S3.SI)
    return p, fh


S3._launch = _launch


# ------------------------------------------------------------------------------------------------ the residual record
_CAP = {}
_SCH = {}
_orig_herm_build = S3.herm_build


def herm_build(a, cx, part):
    sch, prob, chk = _orig_herm_build(a, cx, part)
    orig = sch.einv

    def einv_cap(v, dt, tan=False):                        # record only: keep the last right-hand side of an action
        out = orig(v, dt, tan)
        _CAP.update(v=v, dt=dt, tan=tan)
        return out

    sch.einv = einv_cap
    _SCH["sch"] = sch
    return sch, prob, chk


S3.herm_build = herm_build


class ResHook(S3.ShareHook):
    """Stage 3's update-share hook (unchanged rows) + pass-0 update share + the exact residual share at the last pass"""

    def __init__(self, jnp, w, t_of):
        super().__init__(jnp, w, t_of)
        self.d0 = self.uk = self.vk = None

    def _shares(self, d):
        jnp = self.jnp
        w2 = jnp.broadcast_to(self.w2, d.shape) if self.w2 is not None else 1.0
        ax = tuple(range(1, d.ndim))
        s = [float(x) for x in jnp.sum(w2 * jnp.real(d) * jnp.real(d), axis=ax)]
        tot = sum(s)
        return dict(share_rho=(s[0] / tot if tot > 0 else None),
                    share_mom=((s[1] + s[2] + s[3]) / tot if tot > 0 else None),
                    share_mom_xyz=[(x / tot if tot > 0 else None) for x in s[1:4]],
                    share_E=(s[4] / tot if tot > 0 else None), share_sum=(sum(s) / tot if tot > 0 else None),
                    maxabs=[float(x) for x in jnp.max(jnp.abs(d), axis=ax)])

    def _exact_residual(self):
        from integrators.scheme import rhem3 as R3
        sch = _SCH.get("sch")
        if sch is None or self.uk is None or self.vk is None:
            return None
        v, dt = self.vk
        ss = getattr(sch.prob_raw, "solves", None)
        n0 = len(ss) if isinstance(ss, list) else None
        t0 = time.time()
        w1, _ = sch.L.solve(R3.G1, v, dt)
        w2, _ = sch.L.solve(R3.G2, v, dt)
        y = sch._kern["polecomb"](w1, w2, R3.C1, R3.C2)
        recs = []
        if n0 is not None:
            recs = [dict(vcycles=x.get("vcycles"), rel_true=x.get("rel_true")) for x in ss[n0:]]
            del ss[n0:]                                    # the record's own solves never enter the run's statistics
        R = self.uk - y
        out = self._shares(R)
        out.update(solves=recs, wall_s=time.time() - t0)
        return out

    def __call__(self, ev):
        if ev.get("kind") == "full":
            e = ev.get("ev")
            if e == "begin":
                self.d0 = self.uk = self.vk = None
            elif e == "pass":
                if ev.get("k") == 0 and ev.get("d") is not None:
                    self.d0 = ev.get("d")
                self.uk = ev.get("u")
                self.vk = (_CAP.get("v"), _CAP.get("dt")) if "v" in _CAP else None
            elif e == "end" and not ev.get("ok"):
                extra = dict(pass0_update=(self._shares(self.d0) if self.d0 is not None else None))
                try:
                    extra["exact_residual_last_pass"] = self._exact_residual()
                except Exception as ex:                    # noqa: BLE001  (record only: never stops the run)
                    extra["exact_residual_last_pass"] = dict(error="%s: %s" % (type(ex).__name__, ex))
                super().__call__(ev)
                self.rows[-1].update(extra)
                self.d0 = self.uk = self.vk = None
                return
        super().__call__(ev)


S3.ShareHook = ResHook


# ------------------------------------------------------------------------------------------------ Enright child
def child_enr(a, plan, D, i):
    import s8_methods as SM
    part = plan["part"]
    if part != "lambda0+mu":
        raise SystemExit("s8_stage4: Enright runs in the lambda0+mu plan")
    if S3.finished(a.out, S3.row_id(D, part, "Enright3", i)):
        return 0
    cx, c, rg = S3.make_ctx(plan, D)
    c = dict(c, D=D)
    r = rg[i]
    try:
        levels, rrec = S3.ramp(a, plan, cx, c, r, part)
    except S3.WallLimit:
        return 4
    rr = dict(t_levels=rrec.get("t_levels"), sha256=rrec.get("sha256"), ledger_start=rrec.get("ledger_start"),
              wall_s=rrec.get("wall_s"), loaded=rrec.get("loaded"))
    return S3._run_comparator(a, plan, cx, c, r, "Enright3", part, lambda p: SM.Enright3(p, precond="L"),
                              start_levels=levels, ramp_rec=rr)


def _gpu_model():
    try:
        import jax
        return str(jax.devices()[0].device_kind)
    except Exception as ex:                                # noqa: BLE001
        return "unknown (%s)" % type(ex).__name__


_orig_finish = S3.finish


def finish(out, rid, k, end):
    _orig_finish(out, rid, k, dict(end, gpu_model=_gpu_model()))


S3.finish = finish


def _ladder_path(out, lid):
    return os.path.join(out, "ladders", lid + ".json")


def _eps_of(out, rid, ref):
    """eps_T (relative l2 to the h/2 reference, s8_st3_post's rule) of a finished row; None when not ok / no state"""
    import numpy as np
    e = S3.rjson(os.path.join(out, "runs", rid, "end.json"))
    if not e or e.get("status") not in ("ok", "ok_halved"):
        return None, (e or {}).get("status")
    pth = os.path.join(out, "runs", rid, e["attempt_dir"], "state_tf.npy")
    if not os.path.isfile(pth):
        return None, "no_state"
    U = np.load(pth)[:5]
    v = float(np.linalg.norm(U - ref["R"])) / ref["nr"]
    return (v if np.isfinite(v) else None), e.get("status")


def _wait_ref(out, D):
    import s8_st3_post as P
    while True:
        ref = P._ref(out, D)
        if ref is not None:
            return ref
        S3._deadline()
        time.sleep(30)


def _ladder_step(L, i, eps, status, last):
    """one rung's verdict (Sanaa 28 Dec): stop after the first rung with eps < target, after a rung that does not lower
    eps by a factor 2 (a failed rung AFTER a measured eps counts as not lowering it), or at the finest rung.  Failed or
    inadmissible rungs before the first measured eps do not stop the ladder (no eps to lower yet; 29 Dec reading,
    flagged to Sanaa)"""
    L["done"].append(dict(rung=i, eps=eps, status=status))
    prev = [x["eps"] for x in L["done"][:-1] if x["eps"] is not None]
    if eps is None and not prev and not last:               # 29 Dec: a failed / inadmissible rung BEFORE the first
        return L                                            # measured eps lowers nothing: the ladder goes on
    if eps is None:
        L["stop"] = dict(reason="rung_failed", rung=i, status=status)
    elif eps < L["target"]:
        L["stop"] = dict(reason="target_reached", rung=i, eps=eps)
    elif prev and eps > prev[-1] / 2.0:
        L["stop"] = dict(reason="no_factor2_gain", rung=i, eps=eps, eps_prev=prev[-1])
    elif last:
        L["stop"] = dict(reason="finest_rung_reached", rung=i, eps=eps)
    return L


def child_ladder(a, plan, kind, D):
    """the ladder chain(s) of one task: rungs in order; a finished rung is never rerun (its eps is re-read), a stopped
    ladder stays stopped (ladders/<id>.json); a rung starts only if it fits before the deadline (else rc 4: resumed)"""
    import s8_methods as SM
    part = plan["part"]
    t = [x for x in plan["tasks"] if x["task"] == a.task][0]
    ms = LADDER_KINDS[kind]
    ref = _wait_ref(a.out, D)
    target = max(EPS_TARGET, float(ref["floor_l2"]))
    lads = {}
    for m in ms:
        lid = ladder_id(D, part, m)
        lads[m] = S3.rjson(_ladder_path(a.out, lid)) or dict(ladder=lid, method=m, part=part, D=D, target=target,
                                                             floor_l2=float(ref["floor_l2"]), rungs=t["rungs"], done=[],
                                                             stop=None, skipped=[])
    cx = c = rg = None
    for j, i in enumerate(t["rungs"]):
        active = [m for m in ms if lads[m]["stop"] is None and i not in [x["rung"] for x in lads[m]["done"]]]
        if not active:
            continue
        if S3.DEADLINE and time.time() + 1.5 * t["rung_est_s"][j] > S3.DEADLINE - 120:
            S3.say("ladder %s: rung %d does not fit before the deadline: resumed next segment" % (a.task, i))
            return 4
        if cx is None:
            cx, c, rg = S3.make_ctx(plan, D)
            c = dict(c, D=D)
        r = rg[i]
        if kind == "herm":
            rc = S3.child_herm(a, plan, D, i)
        elif kind == "ark4":
            rc = S3.child_ark4(a, plan, D, i)
        else:
            try:
                levels, rrec = S3.ramp(a, plan, cx, c, r, part)
            except S3.WallLimit:
                return 4
            rr = dict(t_levels=rrec.get("t_levels"), sha256=rrec.get("sha256"), ledger_start=rrec.get("ledger_start"),
                      wall_s=rrec.get("wall_s"), loaded=rrec.get("loaded"))
            rc = 0
            for m in active:
                mk = (lambda p_: SM.Enright3(p_, precond="L")) if m == "Enright3" else (lambda p_, _m=m: SM.make(_m, p_))
                rc = max(rc, S3._run_comparator(a, plan, cx, c, r, m, part, mk, start_levels=levels, ramp_rec=rr))
        for m in active:
            rid = S3.row_id(D, part, m, i)
            if not S3.finished(a.out, rid):
                return 4                                     # wall limit / crash: the rung is redone next time
            eps, st = _eps_of(a.out, rid, ref)
            L = _ladder_step(lads[m], i, eps, st, j == len(t["rungs"]) - 1)
            if L["stop"] is not None:
                L["skipped"] = [S3.row_id(D, part, m, x) for x in t["rungs"][j + 1:]]
            S3.wjson(_ladder_path(a.out, L["ladder"]), L)
            S3.say("ladder %s rung %d: eps %s (%s)%s" % (L["ladder"], i, eps, st,
                                                       (" -> STOP %s" % L["stop"]["reason"]) if L["stop"] else ""))
        del rc
    return 0


def _ladder_skipped(out):
    sk = set()
    d = os.path.join(out, "ladders")
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.endswith(".json"):
                sk.update((S3.rjson(os.path.join(d, f)) or {}).get("skipped") or [])
    return sk


_orig_task_done = S3.task_done


def task_done(out, t):
    if t.get("kind") == "lad":
        sk = _ladder_skipped(out)
        return all(S3.finished(out, x) or x in sk for x in t["rows"])
    return _orig_task_done(out, t)


S3.task_done = task_done


def post(a):
    import s8_st3_post as P
    sk = _ladder_skipped(a.out)
    orig = P.row_of

    def row_of(out, plan, pr, refs, base):
        if base["id"] in sk and not S3.finished(out, base["id"]):
            return dict(base, plan_status="not_run_ladder_stop", status="not_run_ladder_stop")
        return orig(out, plan, pr, refs, base)

    P.row_of = row_of
    try:
        return P.main(["part", "--out", a.out])
    finally:
        P.row_of = orig


S3.post = post

_orig_march_fixed = S3._march_fixed


def _march_fixed(m, prob, step_fn, u, t0, h, k0, nsteps, d, jnp, g, gs, guard=1e6):
    """Stage 3's constant-step march; a numpy LinAlgError raised inside a stage solve (GMRES least squares on a
    non-finite Hessenberg matrix: the Stage 3 ARK4 / L_lambda0 blow-ups of job 35052321) becomes a terminal
    step_failed with the finiteness of the step's input recorded, instead of a crash redone forever"""
    import numpy as np
    import s8_methods as SM

    def step(u_, t_, h_):
        try:
            return step_fn(u_, t_, h_)
        except np.linalg.LinAlgError as ex:
            fin_in = bool(np.all(np.isfinite(np.asarray(u_))))
            raise SM.StepFailed("LinAlgError in a stage solve (%s); step input finite: %s" % (ex, fin_in))

    return _orig_march_fixed(m, prob, step, u, t0, h, k0, nsteps, d, jnp, g, gs, guard)


S3._march_fixed = _march_fixed

_orig_child = S3.child


def child(a):
    f = a.task.split(":")
    if f[0] == "lad":
        import lk_ctx as LC
        LC.enable_x64()
        plan = S3.plan_of(a.out)
        try:
            return child_ladder(a, plan, f[1], float(f[2]))
        except S3.WallLimit as ex:
            S3.say("task %s: %s" % (a.task, ex))
            return 4
    if f[0] == "enr":
        import lk_ctx as LC
        LC.enable_x64()
        plan = S3.plan_of(a.out)
        try:
            return child_enr(a, plan, float(f[1]), int(f[2]))
        except S3.WallLimit as ex:
            S3.say("task %s: %s" % (a.task, ex))
            return 4
    return _orig_child(a)


S3.child = child


def pool(a):
    S3.ONLY = _taskset_only(a.out)
    S3.say("stage 4 pool: taskset %s, pace steps %s, nproc %d, mem frac %.3f" % (
        os.environ.get("S8_TASKSET", "all"), S3.MAXSTEPS or 0, S3.NPROC, S3.MEM_FRAC))
    return _orig_pool(a)


_orig_pool = S3.pool


def main(argv=None):
    _a = sys.argv if argv is None else argv
    n = _pace(_a[_a.index("--out") + 1] if "--out" in _a else "")
    if n:
        S3.MAXSTEPS = n
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "pool", "child", "post", "dry"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default=None)
    ap.add_argument("--coef", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.phase == "dry" and os.environ.get("S8_TASKSET"):
        print(json.dumps(dict(only=_taskset_only(a.out).split(";")), indent=1))
    return dict(stage=S3.stage, pool=pool, child=child, post=post, dry=S3.dry)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
