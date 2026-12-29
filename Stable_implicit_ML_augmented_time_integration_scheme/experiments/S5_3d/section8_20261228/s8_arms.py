"""s8_arms.py -- Section 8, d = 2 HERM(3,1) ARMS beside Stage 3 (Sanaa 28 Dec: "set-up reuse + tolerance", budget B).
ADDITIVE (new file) over the Stage 3 driver s8_stage3.py: nothing of Stage 3 changes; every switch below is OFF unless
an arm names it, and the arm 'off' (all switches off) is the identity check against Stage 3 (test_s8_arms_smoke.py).

SWITCHES (each one change; the arms list below):
 (a) cache  -- the momentum-block set-up of L_lambda0 + L_mu (s8_linear.LS8: the 3 x 3 Fourier symbol S(k) of V_mm at the
    uniform state, s8_linear.py:111-127, and its shifted inverse (I - g h S)^-1 per (shift g, step h), s8_linear.py:129-137)
    is computed ONCE per full step and reused by every pass, piece and the start ramp's sub-steps until the next full
    step begins (rhem3._step_body entry clears it).  WHY IT IS EXACT: S depends on the point uP only through mean(rho of
    uP) (the uniform state: m = 0, mean rho, mean p; the momentum rows of the viscous tangent do not read p -- measured:
    S unchanged bitwise when p is scaled by 1.7), and mean rho is conserved by the iteration (measured drift <= 8e-15
    relative inside a step, probe of 28 Dec).  The reuse is GUARDED: S is recomputed when |mean rho / mean rho_S - 1| >
    RHO_TOL = 1e-12 (counted, sym_drift).  NOT CHANGED: L itself (the operator: jvp of f_V and of f_G at the iterate,
    the locked 'L every pass' rule, rhem3 stop_v3), the energy-row (L_lambda0) set-up of each L (L3D._setup: the Jacobi
    diagonal of the conduction row at the iterate -- it depends on u^(k), measured 5e-4 relative change across passes;
    it stays per pass, as locked), the GMRES operators, tolerances and caps.  Only the preconditioner of the momentum
    block changes, by round-off (S of a pass vs S of the step's first L: <= 8e-15 relative), so the solution moves inside
    the solver tolerance; bit identity is NOT expected (test_s8_arms_smoke.py reports the exact difference).
    LEDGER: an L of the cache arm has no set-up dict (L.dS = None), so rhem3 charges no solve_setup_* (ledger3d.
    setup_is_fresh: 'an adapter without that cache never charges a set-up'); the arm charges what it really computes:
    s8_setup_sym (S), s8_setup_minv_r / _c (one inverse per new (g, h)), s8_setup_E_r / _c (the energy-row set-up of
    each new L and shift).  The price child times each of the five ALONE (price_extras); Stage 3's solve_setup_<k> was
    one fresh full set-up INCLUDING S per shift, while the run computes S once per L (see SETUP_REUSE_CHECK.md: Stage 3
    over-charges one S per formed L).
 (b) tol    -- the full-step tolerance newton_tol (g10p preset switch, set through the preset's own override, beside
    piece_floor = tol_p = 1e-7): 3e-9, 3e-8, 3e-7 beside the locked 3e-10.  tol_p stays 1e-7, start_tol 3e-10.  The full
    step's exit rule reads the same floor (rhem3._passes_v3 floor = newton_tol), so its target follows the tolerance.
 (c) budget -- B of the exit rule (hermlocked.BUDGET, the full step's) and of the Section 7.4 piece rule (which is the
    full step's B by definition, s8_herm31new.BUDGET): 40, 80 beside 19.  Only on the 4 Stage 3 runs with budget
    rejections (runs.csv full_rejected_exit_rule > 0): L_lambda0 D = 2 rung 4, L_lambda0 D = 10 rung 8, L_lambda0 + L_mu
    D = 2 rung 0, L_lambda0 + L_mu D = 10 rung 0.
ARMS: a_cache (L_lambda0 + L_mu, every d = 2 HERM row), b_tol<t> (both parts, every row), c_B<B> (both parts, the 4
rows), ab_cache_tol<t> (DECLARED BUNDLE: cache + tolerance, L_lambda0 + L_mu, every row).  'off' = identity check only.
Same rungs, D levels (2, 10, 50) and references as Stage 3: the references are COPIED from the Stage 3 OUTs
(S8_REF_FROM_L0 / S8_REF_FROM_L0mu; plan cases must equal Stage 3's), never recomputed.

LAYOUT  OUTB/units.json; OUTB/price_<L0|L0mu>/ (one price task per D, ALONE on the card, shared by every arm of that part;
the L0mu tables carry the five s8_setup_* keys); OUTB/<arm>_<L0|L0mu>/ = a Stage 3 OUT (plan.json filtered: rows outside
the arm 'not_run_arm', tasks = the arm's HERM tasks; price/ copied from the part's price OUT; ref/ copied from Stage 3),
post-processed by s8_st3_post as Stage 3; OUTB/report/arms_runs.csv = every arm row with its arm.
Phases:  <py> -B s8_arms.py stage --outb OUTB [--arms a,b,...] [--coef PATH]
         <py> -B s8_arms.py pool --outb OUTB
         <py> -B s8_arms.py child --out OUT --task T
         <py> -B s8_arms.py post --outb OUTB
         <py> -B s8_arms.py dry --outb OUTB"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import s8_stage3 as S3  # noqa: E402  (pure python at import)
import s8_decisions_20261228 as D8  # noqa: E402

PY = sys.executable
TOLS = (3.0e-9, 3.0e-8, 3.0e-7)
BUDGETS = (40, 80)
BUDGET_LOCKED = 19
RHO_TOL = 1.0e-12
# the Stage 3 runs with full-step budget rejections (runs.csv full_rejected_exit_rule > 0, checked 28 Dec): (D, rung)
BUDGET_ROWS = {"lambda0": ((2.0, 4), (10.0, 8)), "lambda0+mu": ((2.0, 0), (10.0, 0))}
SETUP_KEYS = ("s8_setup_sym", "s8_setup_minv_r", "s8_setup_minv_c", "s8_setup_E_r", "s8_setup_E_c")
NPROC = int(os.environ.get("S8_NPROC", "12"))
MEM_FRAC = float(os.environ.get("S8_MEM_FRAC", "0.06"))


def _tname(t):
    return ("%.0e" % t).replace("e-0", "e-")


def arm_specs():
    """name -> spec (cache, tol (None = locked 3e-10), budget (None = 19), parts, rows ('all' | {part: ((D, i), ...)}),
    bundle).  Production order: a, b, c, then the declared bundle a + b"""
    both = ("lambda0", "lambda0+mu")
    s = {"off": dict(cache=False, tol=None, budget=None, parts=both, rows="all", bundle=False, production=False)}
    s["a_cache"] = dict(cache=True, tol=None, budget=None, parts=("lambda0+mu",), rows="all", bundle=False)
    for t in TOLS:
        s["b_tol%s" % _tname(t)] = dict(cache=False, tol=t, budget=None, parts=both, rows="all", bundle=False)
    for b in BUDGETS:
        s["c_B%d" % b] = dict(cache=False, tol=None, budget=b, parts=both, rows=BUDGET_ROWS, bundle=False)
    for t in TOLS:
        s["ab_cache_tol%s" % _tname(t)] = dict(cache=True, tol=t, budget=None, parts=("lambda0+mu",), rows="all",
                                               bundle=True)
    for v in s.values():
        v.setdefault("production", True)
    return s


ARMS = arm_specs()
PRODUCTION = tuple(k for k, v in ARMS.items() if v["production"])


def units(arms=None):
    """[(arm, part)] of the arms (default: production)"""
    out = []
    for a in (arms or PRODUCTION):
        if a not in ARMS:
            raise SystemExit("s8_arms: unknown arm %r (have %s)" % (a, sorted(ARMS)))
        for p in ARMS[a]["parts"]:
            out.append((a, p))
    return out


def unit_dir(outb, arm, part):
    return os.path.join(outb, "%s_%s" % (arm, S3.PKEY[part]))


def price_dir(outb, part):
    return os.path.join(outb, "price_%s" % S3.PKEY[part])


def in_arm(spec, part, D, i):
    if spec["rows"] == "all":
        return True
    return (float(D), int(i)) in tuple((float(a), int(b)) for a, b in spec["rows"].get(part, ()))


# ------------------------------------------------------------------------------------------------ plan (pure)
def filter_plan(plan, arm):
    """the Stage 3 plan of one part reduced to the arm: rows planned 'run' outside the arm (every non-HERM row, and the
    HERM rows the arm leaves out) -> plan_status 'not_run_arm'; tasks = the arm's HERM tasks only (no reference task:
    the references are Stage 3's); the arm recorded"""
    spec = ARMS[arm]
    part = plan["part"]
    rows = []
    for r in plan["rows"]:
        r = dict(r)
        if r["plan_status"] == "run" and not (r["method"] == "HERM31" and in_arm(spec, part, r["D"], r["rung"])):
            r["plan_status"] = "not_run_arm"
        rows.append(r)
    keep = set(r["id"] for r in rows if r["plan_status"] == "run")
    tasks = [dict(t) for t in plan["tasks"] if t["kind"] == "herm" and all(x in keep for x in t["rows"])]
    p = dict(plan, rows=rows, tasks=tasks, n_rows=len(rows), n_run=len(keep), n_tasks=len(tasks),
             counts={"HERM31": len(keep)}, arm=dict(name=arm, **{k: (v if not isinstance(v, dict) else
                                                                    {kk: [list(x) for x in vv] for kk, vv in v.items()})
                                                                for k, v in spec.items()}))
    p["estimate"] = dict(p.get("estimate") or {}, pool_card_s=sum(t["est_s"] for t in tasks))
    return p


# ------------------------------------------------------------------------------------------------ (a) set-up cache
def _info(led, key, k=1):
    """ledger3d.Ledger.info's body for the arm's own keys (info() accepts only its fixed key list; the locked ledger3d is
    not edited): the count goes to the current component, inside an atomic call too"""
    ck = (led._comp[-1], key)
    led.counts[ck] = led.counts.get(ck, 0) + int(k)


def _kind(g):
    return "c" if (isinstance(g, complex) and g.imag != 0.0) else "r"


def inverse(jnp, S, g, dt):
    """(I - g dt S(k))^-1 per wavenumber: s8_linear.LS8._minv's two lines, verbatim (bitwise equal: test_s8_arms_smoke)"""
    A = jnp.moveaxis(jnp.eye(3).reshape(3, 3, *([1] * (S.ndim - 2))) - complex(g) * float(dt) * S,
                     (0, 1), (-2, -1))
    return jnp.linalg.inv(A)


class StepSetupCache:
    """the momentum-block set-up of one full step (S and its shifted inverses), shared by every L formed in that step"""

    def __init__(self, led, rho_tol=RHO_TOL):
        self.led, self.rho_tol = led, float(rho_tol)
        self.S, self.rho, self.minv = None, None, {}
        self.n = dict(steps=0, L=0, sym=0, sym_drift=0, sym_reuse=0, minv_r=0, minv_c=0, minv_reuse=0, E_r=0, E_c=0)
        self.max_rho_drift = 0.0

    def reset(self):
        self.S, self.rho = None, None
        self.minv.clear()
        self.n["steps"] += 1

    def symbol(self, L):
        import s8_linear as SL
        jnp = L.jnp
        rho = float(jnp.mean(L.uP[0]))
        if self.S is not None:
            drift = abs(rho / self.rho - 1.0)
            if drift <= self.rho_tol:
                self.max_rho_drift = max(self.max_rho_drift, drift)
                self.n["sym_reuse"] += 1
                L._sym = self.S
                return self.S
            self.n["sym_drift"] += 1
        L._sym = None
        S = SL.LS8.symbol(L)                               # the Stage 3 code (verbatim), at this L's point
        self.S, self.rho = S, rho
        self.minv.clear()
        self.n["sym"] += 1
        _info(self.led, "s8_setup_sym")
        return S

    def inv(self, L, g, dt):
        S = self.symbol(L)
        key = (complex(g), float(dt))
        if key in self.minv:
            self.n["minv_reuse"] += 1
            return self.minv[key]
        y = inverse(L.jnp, S, g, dt)
        self.minv[key] = y
        k = _kind(g)
        self.n["minv_" + k] += 1
        _info(self.led, "s8_setup_minv_" + k)
        return y

    def record(self):
        return dict(self.n, max_rho_drift=self.max_rho_drift, rho_tol=self.rho_tol, scope="full step (cleared at every "
                    "rhem3._step_body entry; passes, pieces and ramp sub-steps in between share it by (g, h))")


def install_setup_cache(sch, prob):
    """switch (a) on one HERM scheme whose problem is s8_linear.make_prob(cx, 'lambda0+mu'): every LS8 it forms uses the
    step cache for its momentum set-up and charges the arm's keys; the L_lambda0 part (L3D) of each L is formed and set
    up as locked (per pass), only counted"""
    import s8_linear as SL
    if getattr(sch, "s8_setup_cache", None) is not None:
        return sch
    cache = StepSetupCache(sch.led)
    orig = prob.Lmake

    def Lmake(u):
        L = orig(u)
        if isinstance(L, SL.LS8):
            cache.n["L"] += 1
            L.dS = None                                    # no solve_setup_* from rhem3 (ledger3d.setup_is_fresh)
            L.symbol = lambda _L=L: cache.symbol(_L)
            L._minv = lambda g, dt, _L=L: cache.inv(_L, g, dt)
            if L.LG is not None:
                o = L.LG._setup

                def _setup(g, dt, _LG=L.LG, _o=o):
                    fresh = (complex(g), float(dt)) not in _LG.dS
                    y = _o(g, dt)
                    if fresh:
                        k = _kind(g)
                        cache.n["E_" + k] += 1
                        _info(cache.led, "s8_setup_E_" + k)
                    return y
                L.LG._setup = _setup
        return L
    prob.Lmake = Lmake
    body = sch._step_body

    def _step_body(S, h, tight):
        cache.reset()
        return body(S, h, tight)
    sch._step_body = _step_body
    sch.s8_setup_cache = cache
    return sch


def price_extras(prob, u0, dt, g1, g2):
    """{key: callable} timing the five set-up pieces of the cache arm ALONE (each call does the work afresh): S on a
    fixed L (its cache emptied each call), the shifted inverse at (g, dt), the energy-row set-up (its dict emptied)"""
    L = prob.Lmake(u0)
    import s8_linear as SL
    jnp = L.jnp

    def sym():
        L._sym = None
        return SL.LS8.symbol(L)
    S = sym()

    def E(g):
        L.LG.dS = {}
        return L.LG._setup(g, float(dt))[1]
    return {"s8_setup_sym": sym, "s8_setup_minv_r": lambda: inverse(jnp, S, g1, dt),
            "s8_setup_minv_c": lambda: inverse(jnp, S, g2, dt), "s8_setup_E_r": lambda: E(g1),
            "s8_setup_E_c": lambda: E(g2)}


# ------------------------------------------------------------------------------------------------ scheme (children)
_LIVE = {"sch": None, "arm": None}


def herm_scheme_arm(cx, part, spec):
    """s8_stage3.herm_scheme_st3 with the arm's switches: (b) newton_tol through the g10p preset's own override (beside
    piece_floor = tol_p), (c) B for the exit rule (hermlocked.install reads hermlocked.BUDGET: set for that call only,
    restored) and the piece rule (install_piece_exit budget), (a) the set-up cache.  All off -> the Stage 3 scheme"""
    from integrators.scheme import rhem3 as R3
    from integrators.scheme import hermlocked as HL
    from ml3d.fields3d import Fields
    import s8_linear as SL
    import s8_herm31new as HN
    prob = SL.make_prob(cx, part)
    o = dict(R3.RULES_G7)
    o["warm_start"] = "on"
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    ov = dict(D8.herm_tol_opts()["preset_override"])
    if spec["tol"] is not None:
        ov["newton_tol"] = float(spec["tol"])
    o.update(preset="g10p", preset_override=ov)
    sch = R3.RHEM3(prob, fields=Fields.from_context(cx, prob.w), **o)
    B = int(spec["budget"]) if spec["budget"] is not None else int(HL.BUDGET)
    keep = HL.BUDGET
    HL.BUDGET = B
    try:
        HL.install(sch, HL.FLAGS_LOCK6)
    finally:
        HL.BUDGET = keep
    HN.install_piece_exit(sch, budget=B, on=True)
    sch.s8_linear_part = part
    if spec["cache"]:
        if part != "lambda0+mu":
            raise ValueError("s8_arms: the set-up cache is defined for L_lambda0 + L_mu only")
        install_setup_cache(sch, prob)
    return sch, prob


def herm_build_arm(arm):
    """-> herm_build(a, cx, part) of s8_stage3 for the arm: the same production-options check, live lock settings and
    recorder; the allowed option differences are the tol_p override and (arm b) newton_tol; the arm's values checked"""
    spec = ARMS[arm]

    def herm_build(a, cx, part):
        import lk_valid as LV
        import pa_run as PR
        LV.herm_scheme = lambda c_: herm_scheme_arm(c_, part, spec)
        sch, prob, diff, live = PR.scheme_checked(a, cx)
        why = []
        allowed = set(S3.ALLOWED_OPT_DIFF) | ({"newton_tol"} if spec["tol"] is not None else set())
        if diff:
            extra = sorted(set(diff) - allowed)
            if extra:
                why.append("options differ from the production record beyond the arm: %s" % extra)
        tol = D8.TOL_FULL if spec["tol"] is None else float(spec["tol"])
        B = BUDGET_LOCKED if spec["budget"] is None else int(spec["budget"])
        if float(sch.floor_knobs["piece_floor"]) != D8.TOL_P:
            why.append("piece floor %r != tol_p %r" % (sch.floor_knobs["piece_floor"], D8.TOL_P))
        if float(sch.o["newton_tol"]) != tol or float(sch.floor_knobs["start_tol"]) != 3.0e-10:
            why.append("full-step / start tolerance: %r %r (arm wants %r, 3e-10)" % (
                sch.o["newton_tol"], sch.floor_knobs["start_tol"], tol))
        if int(getattr(sch, "r4_exit_budget", -1)) != B or int(sch.s8_piece.get("budget", -1)) != B:
            why.append("budget: exit %r piece %r (arm wants %d)" % (getattr(sch, "r4_exit_budget", None),
                                                                    sch.s8_piece.get("budget"), B))
        if bool(spec["cache"]) != (getattr(sch, "s8_setup_cache", None) is not None):
            why.append("set-up cache switch not as the arm")
        if not live.get("ok"):
            why.append("live lock settings wrong: %s" % live)
        pc = getattr(sch, "s8_piece", {}) or {}
        if not (pc.get("on") and pc.get("rule") == "sec74" and pc.get("target") == "min1q"):
            why.append("piece rule not Section 7.4 / switch off: %s" % pc)
        chk = dict(options_diff=diff, live=live, piece=dict(pc), floor_knobs=dict(sch.floor_knobs),
                   preset_record=getattr(sch, "preset_record", None), ok=not why, why=why,
                   arm=dict(name=arm, tol_full=tol, budget=B, cache=bool(spec["cache"]), bundle=bool(spec["bundle"])))
        _LIVE.update(sch=sch, arm=arm)
        return sch, prob, chk
    return herm_build


def install_child(arm):
    """the arm's patches on s8_stage3 inside ONE child process (herm_build, finish: the arm record in end.json)"""
    S3.herm_build = herm_build_arm(arm)
    fin0 = S3.finish
    spec = ARMS[arm]

    def finish(out, rid, k, end):
        sch = _LIVE["sch"]
        try:
            from integrators.tools import prices3d as PZ
            gpu = PZ.gpu_model()
        except Exception as ex:                                   # noqa: BLE001
            gpu = "unknown: %s" % ex
        rec = dict(arm=arm, tol_full=(D8.TOL_FULL if spec["tol"] is None else float(spec["tol"])),
                   tol_p=D8.TOL_P, budget=(BUDGET_LOCKED if spec["budget"] is None else int(spec["budget"])),
                   setup_cache=bool(spec["cache"]), bundle=bool(spec["bundle"]), gpu=gpu,
                   newton_tol_live=(None if sch is None else float(sch.o["newton_tol"])),
                   exit_budget_live=(None if sch is None else getattr(sch, "r4_exit_budget", None)))
        c = getattr(sch, "s8_setup_cache", None) if sch is not None else None
        if c is not None:
            rec["setup_cache_record"] = c.record()
        return fin0(out, rid, k, dict(end, arm_record=rec))
    S3.finish = finish


# ------------------------------------------------------------------------------------------------ stage
def sha256(p):
    return S3.sha256(p)


def _stage3_wall(src, rid):
    e = S3.rjson(os.path.join(src, "runs", rid, "end.json")) if src else None
    try:
        w = float((e or {}).get("wall_s"))
    except (TypeError, ValueError):
        return None
    return w if math.isfinite(w) and w > 0 else None


def stage_refs(out, plan, src):
    """copy Stage 3's references (end.json, meta.json, state_tf.npy of every D, both legs) into OUT/ref; the Stage 3
    plan cases must equal this plan's (same rungs => same reference steps); -> record"""
    rec = dict(src=src, ok=True, why=[], files={})
    if not src:
        rec.update(ok=False, why=["no Stage 3 OUT given (S8_REF_FROM_<part>): references missing"])
        return rec
    p3 = S3.rjson(os.path.join(src, "plan.json"))
    if not p3 or json.dumps(p3.get("cases"), sort_keys=True) != json.dumps(plan.get("cases"), sort_keys=True):
        rec.update(ok=False, why=["Stage 3 plan cases differ from this plan's (or no plan.json at %s)" % src])
        return rec
    for D in plan["cases"]:
        for leg in ("h", "h2"):
            sd, dd = (os.path.join(x, "ref", "D%g_%s" % (float(D), leg)) for x in (src, out))
            os.makedirs(dd, exist_ok=True)
            for f in ("meta.json", "end.json", "state_tf.npy"):
                s, d = os.path.join(sd, f), os.path.join(dd, f)
                if not os.path.isfile(s):
                    rec["ok"] = False
                    rec["why"].append("missing %s" % s)
                    continue
                if not os.path.isfile(d):
                    shutil.copyfile(s, d)
                h1, h2 = sha256(s), sha256(d)
                rec["files"][os.path.relpath(d, out)] = h2
                if h1 != h2:
                    rec["ok"] = False
                    rec["why"].append("copy differs: %s" % d)
    return rec


def _stage_one(out, part, coef, arm=None):
    """s8_stage3.stage on OUT for the part, the plan filtered to the arm (arm None: the full plan, the price OUT)"""
    os.environ["S8_PART"] = part
    b0 = S3.build_plan
    if arm is not None:
        def bp(coef_, calib, part_, n_scale=1.0):
            return filter_plan(b0(coef_, calib, part_, n_scale), arm)
        S3.build_plan = bp
    try:
        rc = S3.stage(argparse.Namespace(out=out, coef=coef))
    finally:
        S3.build_plan = b0
    return rc


def stage(a):
    arms = [x for x in (a.arms or "").split(",") if x] or list(PRODUCTION)
    us = units(arms)
    os.makedirs(a.outb, exist_ok=True)
    rec = dict(units=[dict(arm=x, part=p, out=os.path.basename(unit_dir(a.outb, x, p))) for x, p in us], ok=True,
               why=[], utc=time.strftime("%FT%TZ", time.gmtime()))
    old = S3.rjson(os.path.join(a.outb, "units.json"))
    if old is not None and [u["out"] for u in old["units"]] != [u["out"] for u in rec["units"]]:
        print("[s8_arms] REFUSED: units.json exists with other units", flush=True)
        return 2
    for part in sorted(set(p for _x, p in us)):
        d = price_dir(a.outb, part)
        if _stage_one(d, part, a.coef) != 0:
            rec["ok"] = False
            rec["why"].append("price OUT stage refused: %s" % d)
    for arm, part in us:
        d = unit_dir(a.outb, arm, part)
        if _stage_one(d, part, a.coef, arm) != 0:
            rec["ok"] = False
            rec["why"].append("stage refused: %s" % d)
            continue
        S3.wjson(os.path.join(d, "arm.json"), dict(arm=arm, part=part, spec=S3.rjson(os.path.join(d, "plan.json"))["arm"]))
        plan = S3.rjson(os.path.join(d, "plan.json"))
        src = os.environ.get("S8_REF_FROM_%s" % S3.PKEY[part])
        rr = stage_refs(d, plan, src)
        S3.wjson(os.path.join(d, "checks", "refs_staged.json"), rr)
        if not rr["ok"] and not os.environ.get("S8_TEST_NO_REFS"):
            rec["ok"] = False
            rec["why"].append("references of %s: %s" % (d, rr["why"][:3]))
        if src:                                            # est_s = the Stage 3 wall of the same row (shared card, 12)
            ch = False
            for t in plan["tasks"]:
                w = _stage3_wall(src, t["rows"][0])
                if w:
                    t["est_s"], t["est_from"] = float(w), "stage3_wall"
                    ch = True
            if ch:
                S3.wjson(os.path.join(d, "plan.json"), plan)
    S3.wjson(os.path.join(a.outb, "units.json"), rec)
    print("[s8_arms] stage %s %s" % ("OK" if rec["ok"] else "REFUSED", rec["why"]), flush=True)
    return 0 if rec["ok"] else 2


# ------------------------------------------------------------------------------------------------ children
def child(a):
    import lk_ctx as LC
    LC.enable_x64()
    aj = S3.rjson(os.path.join(a.out, "arm.json"))
    if aj is None:                                         # a price OUT: Stage 3's price child (+ the cache keys, L0mu)
        plan = S3.rjson(os.path.join(a.out, "plan.json"))
        os.environ["S8_PART"] = plan["part"]
        if plan["part"] == "lambda0+mu":
            from integrators.tools import prices3d as PZ
            b0 = PZ.build_price_table

            def bpt(prob, u0, dt, *ar, **kw):
                from integrators.scheme import rhem3 as R3
                ex = dict(kw.get("extra") or {})
                ex.update(price_extras(prob, u0, dt, R3.G1, R3.G2))
                kw["extra"] = ex
                return b0(prob, u0, dt, *ar, **kw)
            PZ.build_price_table = bpt
        return S3.child(a)
    os.environ["S8_PART"] = aj["part"]
    install_child(aj["arm"])
    return S3.child(a)


# ------------------------------------------------------------------------------------------------ pool
def _launch(out, task, frac, logdir):
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
    log = os.path.join(logdir, "task_%s_%s.log" % (os.path.basename(out), task.replace(":", "_").replace(".", "p")))
    os.makedirs(logdir, exist_ok=True)
    fh = open(log, "a")
    p = subprocess.Popen([PY, "-B", os.path.abspath(__file__), "child", "--task", task, "--out", out], env=env,
                         stdout=fh, stderr=subprocess.STDOUT, cwd=S3.SI)
    return p, fh


def _rclog(outb, out, task, rc, t0):
    with open(os.path.join(outb, "log", "children_rc.jsonl"), "a") as fh:
        fh.write(json.dumps(dict(out=os.path.basename(out), task=task, rc=rc, wall_s=time.time() - t0,
                                 utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")


def copy_prices(src, dst):
    """the part's price records into an arm OUT (price/D<D>.json + tables): the same c_k for every arm of the part"""
    for root, _ds, fs in os.walk(os.path.join(src, "price")):
        for f in fs:
            s = os.path.join(root, f)
            d = os.path.join(dst, os.path.relpath(s, src))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if not os.path.isfile(d) or sha256(d) != sha256(s):
                shutil.copyfile(s, d)


def pool(a):
    U = S3.rjson(os.path.join(a.outb, "units.json"))
    if not (U or {}).get("ok"):
        print("[s8_arms] no staged units (stage phase first)", flush=True)
        return 2
    logdir = os.path.join(a.outb, "log")
    os.makedirs(logdir, exist_ok=True)
    nproc = 1 if os.environ.get("S8_SERIAL") == "1" else NPROC
    us = [(u["arm"], u["part"]) for u in U["units"]]
    only = set(x for x in S3.ONLY.split(";") if x)
    # 1. prices ALONE on the card, one at a time, once per part
    for part in sorted(set(p for _x, p in us)):
        d = price_dir(a.outb, part)
        os.environ["S8_PART"] = part
        plan = S3.plan_of(d)
        for t in plan["price_tasks"]:
            if S3.task_done(d, t) or (only and t["task"] not in only):
                continue
            t0 = time.time()
            p, fh = _launch(d, t["task"], 0.5, logdir)
            rc = p.wait()
            fh.close()
            _rclog(a.outb, d, t["task"], rc, t0)
            if rc != 0:
                print("[s8_arms] price %s %s rc %d: STOP (no run without its c_k)" % (part, t["task"], rc), flush=True)
                return 3
        for arm, p_ in us:
            if p_ == part:
                copy_prices(d, unit_dir(a.outb, arm, part))
    # 2. the pool over every unit's HERM tasks, longest first
    todo = []
    for arm, part in us:
        d = unit_dir(a.outb, arm, part)
        plan = S3.rjson(os.path.join(d, "plan.json"))
        for t in plan["tasks"]:
            if not S3.task_done(d, t) and (not only or t["task"] in only):
                todo.append(dict(t, out=d, part=part))
    todo.sort(key=lambda t: -t["est_s"])
    print("[s8_arms] pool: %d tasks over %d units, %d workers" % (len(todo), len(us), nproc), flush=True)
    run, seg0 = {}, time.time()
    while todo or run:
        while todo and len(run) < nproc:
            if S3.DEADLINE and time.time() > S3.DEADLINE - 120:
                todo = []
                break
            if S3.DEADLINE:
                fit = [x for x in todo if time.time() < seg0 + 600 or time.time() + 1.5 * x["est_s"] < S3.DEADLINE - 120]
                if not fit:
                    if not run:
                        todo = []
                    break
                t = fit[0]
                todo.remove(t)
            else:
                t = todo.pop(0)
            os.environ["S8_PART"] = t["part"]
            run[(t["out"], t["task"])] = (_launch(t["out"], t["task"], MEM_FRAC, logdir), time.time())
        time.sleep(5)
        for k in list(run):
            (p, fh), t0 = run[k]
            rc = p.poll()
            if rc is not None:
                fh.close()
                _rclog(a.outb, k[0], k[1], rc, t0)
                del run[k]
    left = []
    for arm, part in us:
        d = unit_dir(a.outb, arm, part)
        plan = S3.rjson(os.path.join(d, "plan.json"))
        left += ["%s:%s" % (os.path.basename(d), t["task"]) for t in plan["tasks"] if not S3.task_done(d, t)]
    prc = post(a)
    S3.wjson(os.path.join(a.outb, "done", "phase_pool_%s.json" % os.environ.get("SLURM_JOB_ID", "local")),
             dict(ok=not left and prc == 0, not_done=left, post_rc=prc, utc=time.strftime("%FT%TZ", time.gmtime())))
    print("[s8_arms] pool end: %d tasks not done %s; post rc %d" % (len(left), left[:10], prc), flush=True)
    return 0 if (not left and prc == 0) else 4


# ------------------------------------------------------------------------------------------------ post
def post(a):
    import s8_st3_post as P
    U = S3.rjson(os.path.join(a.outb, "units.json")) or {"units": []}
    allrows, rcs = [], {}
    for u in U["units"]:
        d = os.path.join(a.outb, u["out"])
        os.environ["S8_PART"] = u["part"]
        rcs[u["out"]] = P.main(["part", "--out", d])
        p = os.path.join(d, "report", "runs.csv")
        if os.path.isfile(p):
            with open(p, newline="") as fh:
                for r in csv.DictReader(fh):
                    if r.get("plan_status") == "run":
                        allrows.append(dict(arm=u["arm"], **r))
    rep = os.path.join(a.outb, "report")
    os.makedirs(rep, exist_ok=True)
    if allrows:
        cols = ["arm"] + [c for c in allrows[0] if c != "arm"]
        with open(os.path.join(rep, "arms_runs.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in allrows:
                w.writerow(r)
    S3.wjson(os.path.join(rep, "post_rc.json"), rcs)
    return 0 if all(v == 0 for v in rcs.values()) else 5


def dry(a):
    U = S3.rjson(os.path.join(a.outb, "units.json")) or {"units": []}
    out = {}
    for u in U["units"]:
        plan = S3.rjson(os.path.join(a.outb, u["out"], "plan.json"))
        out[u["out"]] = dict(n_run=plan["n_run"], n_tasks=plan["n_tasks"], est_s=sum(t["est_s"] for t in plan["tasks"]))
    tot = sum(v["n_run"] for v in out.values())
    est = sum(v["est_s"] for v in out.values())
    print(json.dumps(dict(units=out, n_runs=tot, sum_est_s=est, packed_wall_h=est / 3600.0 / NPROC), indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "pool", "child", "post", "dry"))
    ap.add_argument("--outb", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--coef", default=None)
    a = ap.parse_args(argv)
    if a.phase == "child":
        if not (a.out and a.task):
            raise SystemExit("child needs --out and --task")
        return child(a)
    if not a.outb:
        raise SystemExit("%s needs --outb" % a.phase)
    a.coef = a.coef or os.environ.get("S8_COEF_SRC")
    return dict(stage=stage, pool=pool, post=post, dry=dry)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
