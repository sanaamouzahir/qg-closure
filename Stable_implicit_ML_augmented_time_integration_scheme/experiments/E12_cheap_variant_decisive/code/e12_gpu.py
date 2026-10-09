"""E12 (v2, user rulings of 2026-10-07 16:15 EDT, spec/SPEC.md Part C): decisive runs of the cheap variant of the new
scheme with kappa' in the preconditioner, with the ruled stop rule, a 20-step probe M_obs per case/arm, the heaters,
RK3 and RK3 + split implicit heat on the same Delta-t ladder.  Imports jax only inside run_entry -> Slurm GPU jobs only,
NEVER the ORCD login node.
    python e12_gpu.py --next CASE        first unrecorded entry of the case (no jax; writes plan_<case>.json once the
                                         probes are recorded)
    python e12_gpu.py --remaining CASE   unfinished entries (no jax; +1 while the probes are unfinished)
    python e12_gpu.py --entry ID         run one entry (fresh process per entry; skipped if recorded)
    python e12_gpu.py --smoke-verdict    pass | fail: ... (E12_SUB=smoke)
Env: E12_SUB=smoke (smoke plan, results/smoke); E12_JOB_T0, E12_GUARD_S (default 18000 s): no entry starts after the
guard and every long march checkpoints its state at the guard (resumed by the successor job).

Scheme under test (E10 step C, imported READ-ONLY): e10_reuse.StepR with the case's reuse items (heaters {1,2,3,5},
tau_in 3e-2; flow cases {1}, tau_in 3e-3), e10_prec.install('l6c') (kappa' in the preconditioner), cfg =
e8_paths.cfg(NEW, tau_in=...) (caps 10/100, restart 10, tau_P 1e-3, tau_CG 1e-3), FD slope/chord (e = 1e-7 (1+|u|)/|v|),
option-B weights.  Stop rule = the user's ruling (class S0Ruling below) swapped into StepR's module global S8.
Blast arm 'b' = arm 'a' + chord matrix rebuilt at the iterate at every pass (kept GCRO space cleared at each rebuild).
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
import types
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E12 = os.path.dirname(HERE)
EXP = os.path.dirname(E12)
E10_CODE = os.path.join(EXP, "E10_step_reuse", "code")
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
SUB = os.environ.get("E12_SUB", "")
RES = os.path.join(E12, "results", SUB) if SUB else os.path.join(E12, "results")
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
SLICES = os.path.join(RES, "slices")
LOGS = os.path.join(E12, "logs")
POOL = "/orcd/pool/005/sanaamz/E12" + ("/" + SUB if SUB else "")
REFDIR = os.path.join(POOL, "ref")
CKPT = os.path.join(POOL, "ckpt")

COST_L, COST_LK = 0.055, 0.012
PREC = "l6c"
CONF = {"heater": {"items": (1, 2, 3, 5), "tau_in": 3e-2, "e10_variant": "V1235"},
        "flow": {"items": (1,), "tau_in": 3e-3, "e10_variant": "V1"}}
TF_EST_MS = {64: 6.2, 128: 43.0}       # t_f estimates (E10/E11 jobs) for the reference budget only
REF_BUDGET_S = 4 * 3600.0
NERR = 50                                    # error checkpoints per M (sampling, SPEC C4)

CASES = {   # priority order: heaters, Taylor-Green, blast
    "Q1a_128": {"state": "Q1a", "grid": 128, "ladder": [10, 20, 50, 100], "kind": "heater", "arms": ["a"]},
    "H1_128": {"state": "H1", "grid": 128, "ladder": [10, 20, 50, 90], "kind": "heater", "arms": ["a"]},
    "TGVr_128": {"state": "TGVr", "grid": 128, "ladder": [2, 5, 10, 20], "kind": "flow", "arms": ["a"]},
    "TGVr_64": {"state": "TGVr", "grid": 64, "ladder": [1, 2, 5], "kind": "flow", "arms": ["a"]},
    "B2_64": {"state": "B2", "grid": 64, "ladder": [1, 2, 3, 5], "kind": "flow", "arms": ["a", "b"]},
    "B2_128": {"state": "B2", "grid": 128, "ladder": [1, 2, 5, 10], "kind": "flow", "arms": ["a", "b"]},
}
SMOKE = {   # 64^3, 2 new-scheme steps per march; tiny probe (2 steps, grid capped at 2 x ladder max)
    "Q1a_64": {"state": "Q1a", "grid": 64, "ladder": [10], "kind": "heater", "arms": ["a"]},
    "B2_64": {"state": "B2", "grid": 64, "ladder": [2], "kind": "flow", "arms": ["b"]},
}
PLAN = SMOKE if SUB.startswith("smoke") else CASES
PROBE_N = 2 if SUB.startswith("smoke") else 20
END_FACTOR = 3 if SUB.startswith("smoke") else 20
TEST6_CASE = "Q1a_128"
ARM_DESC = {"a": "cheap variant + kappa' (E10 step C for the case kind, 6c)",
            "b": "arm a + chord matrix rebuilt at the iterate every pass (kept space cleared at each rebuild)"}
FAIL_KINDS = ("FAIL_floor_gt_1e-3", "cap_hit", "nonfinite", "nonfinite_before_solve")


def mt(M):
    return ("%g" % M).replace(".", "p")


def grid_values():
    g = list(range(1, 11)) + list(range(15, 51, 5)) + list(range(60, 201, 10)) + list(range(250, 1001, 50))
    return g


def lcm(a, b):
    return a * b // math.gcd(a, b)


# ------------------------------------------------------------------------------------------------ bookkeeping (no jax)
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress%s.log" % ("_" + SUB if SUB else "")), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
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


def probe_ids(case):
    return ["PROBE|%s|%s" % (case, a) for a in PLAN[case]["arms"]]


def plan_path(case):
    return os.path.join(RES, "plan_%s.json" % case)


def make_plan(case):
    """After every probe of the case is recorded: M_obs per arm, the M sets, K (SPEC C4) and the error checkpoints."""
    cs = PLAN[case]
    mobs = {}
    for a in cs["arms"]:
        r = load_row("PROBE|%s|%s" % (case, a))
        if r is None:
            return None
        mobs[a] = r.get("M_obs")
    Ms_arm = {a: sorted(set(cs["ladder"]) | ({mobs[a]} if mobs[a] else set())) for a in cs["arms"]}
    Ms_all = sorted(set().union(*Ms_arm.values()))
    L = 1
    for M in Ms_all:
        L = lcm(L, M)
    mx = max(Ms_all)
    tf = TF_EST_MS[cs["grid"]] / 1e3
    fac = END_FACTOR
    K = L * int(math.ceil(fac * mx / L))
    reduced = False
    if 21 * K * tf > REF_BUDGET_S and not SUB.startswith("smoke"):
        K = L * int(math.ceil(10 * mx / L))
        reduced = True
    errj = {}
    for M in Ms_all:
        n = K // M
        s = int(math.ceil(n / NERR))
        js = set(range(s, n + 1, s)) | {1, n}
        errj[str(M)] = sorted(js)
    C = sorted(set(j * M for M in Ms_all for j in errj[str(M)]))
    W = sorted(set(j * M for M in Ms_all for j in range(1, K // M + 1)))
    p = {"case": case, "M_obs": mobs, "Ms_arm": Ms_arm, "Ms_all": Ms_all, "lcm": L, "K": K, "end_factor": fac,
         "reduced_to_10x": reduced, "ref_cost_estimate_s": 21 * K * tf, "err_intervals": errj, "C": C, "W_count": len(W),
         "written_utc": _now()}
    os.makedirs(RES, exist_ok=True)
    tmp = plan_path(case) + ".tmp.%d" % os.getpid()
    json.dump(p, open(tmp, "w"), indent=1)
    os.replace(tmp, plan_path(case))
    return p


def get_plan(case):
    try:
        return json.load(open(plan_path(case)))
    except Exception:
        return None


def entries(case):
    cs = PLAN[case]
    E = probe_ids(case)
    if case == TEST6_CASE and not SUB.startswith("smoke"):
        E.append("TEST6|%s" % case)
    p = get_plan(case)
    if p is None and all(done(e) for e in probe_ids(case)):
        p = make_plan(case)
    if p is None:
        return E, False
    E += ["REF4|%s" % case, "REF2|%s" % case]
    meas_ok = SUB.startswith("smoke") or os.path.exists(os.path.join(E12, "results", "SMOKE3_PASS"))
    if meas_ok:                                 # measured-cost baselines: listed once smoke3 has tested them
        E += ["RK3c|%s" % case]                 # 'c' = instrumented call counters
        E += ["SPLc|%s|x%s" % (case, mt(M)) for M in p["Ms_all"]]
        E += ["SPLFc|%s" % case]
    for a in cs["arms"]:
        E += ["NEW|%s|x%s|%s" % (case, mt(M), a) for M in p["Ms_arm"][a]]
    s2_ok = SUB.startswith("smoke") or os.path.exists(os.path.join(E12, "results", "SMOKE3_PASS"))
    if cs["kind"] == "heater" and s2_ok:        # user decision 2026-10-07 evening: repaired-S2 arm, heaters only
        E += ["NEWS2|%s|x%s|a" % (case, mt(M)) for M in p["Ms_arm"]["a"]]
    return E, True


def next_entry(case):
    E, _ = entries(case)
    for e in E:
        if not done(e):
            return e
    return ""


def remaining(case):
    E, full = entries(case)
    return sum(0 if done(e) else 1 for e in E) + (0 if full else 1)


def provenance():
    out = {}
    for d in (HERE, E10_CODE, E8_CODE):
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".json", ".slurm", ".sh")) and not f.startswith("."):
                out[os.path.relpath(os.path.join(d, f), EXP)] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------ stop rule (ruling)
class S0Ruling:
    """User ruling 2026-10-07: floor = min |G_k| over the passes only (never |G0|), registered at the first stall
    (|G_k| >= 0.9 |G_{k-1}|).  Accept at |G| <= 1e-6 |G0|, or at |G| <= 10 floor when floor <= 1e-3 |G0|.  A floor
    > 1e-3 |G0| FAILS the step at that pass (kind 'FAIL_floor_gt_1e-3'); the pass cap without acceptance also fails
    (StepR reports 'cap_hit').  Same interface as e8_step.S0Rule (StepR reads g0, rel, fac, floor, stall_pass)."""
    FLOOR_MAX = 1e-3

    def __init__(self, g0, rel=1e-6, fac=10.0):
        self.g0, self.rel, self.fac = float(g0), rel, fac
        self.hist = [float(g0)]
        self.floor = None
        self.stall_pass = None

    def update(self, g):
        prev = self.hist[-1]
        self.hist.append(float(g))
        if self.floor is None and math.isfinite(g) and math.isfinite(prev) and g >= 0.9 * prev:
            fin = [x for x in self.hist[1:] if math.isfinite(x)]
            self.floor = float(min(fin))
            self.stall_pass = len(self.hist) - 1
        ok_floor = self.floor is not None and self.floor <= self.FLOOR_MAX * self.g0
        thr = max(self.rel * self.g0, self.fac * self.floor if ok_floor else 0.0)
        if not math.isfinite(g):
            return False, None, thr
        if g <= self.rel * self.g0:
            return True, "S0_rel1e-6", thr
        if self.floor is not None:
            if ok_floor:
                if g <= self.fac * self.floor:
                    return True, "S0_floor_passes", thr
            else:
                return True, "FAIL_floor_gt_1e-3", thr
        return False, None, thr


class S2Repaired:
    """Repaired S2 stop (user decision 2026-10-07, heaters only).  Accept at |G| <= max(0.1 e_g, floor_S2) with
    e_g = max(e_raw, running max of e_raw over the last 3 accepted steps, 1e-7 |G0|), e_raw = |(7/1440) dt^5 N^(4)| from
    the divided differences of stored N and Ndot (e8_formulas.eest2_vec, scheme norm), and floor_S2 = 10 x the ruled pass
    floor (min |G_k| over the passes only, registered at the first stall).  Fail-safe: accepting on the floor term with
    floor > 1e-3 |G0| FAILS the step.  The pass cap fails the step.  StepR reads g0, rel, fac, floor (its linear-residual
    threshold becomes max(0.1 e_g, 10 floor), consistent with this rule)."""

    def __init__(self, g0, st):
        self.g0, self.st, self.fac = float(g0), st, 10.0
        self.hist = [float(g0)]
        self.floor = None
        self.stall_pass = None
        self.log = []
        st._rule_log = self.log
        self._set(st.s2_eest(), None)

    def _set(self, e_raw, g):
        prev = list(self.st.s2_ehist[-3:])
        self.e_raw = e_raw
        self.e_g = max([e_raw if (e_raw is not None and math.isfinite(e_raw)) else 0.0] + prev + [1e-7 * self.g0])
        self.rel = 0.1 * self.e_g / self.g0
        self.log.append({"G": g, "e_raw": e_raw, "e_guarded": self.e_g, "floor": self.floor})

    def update(self, g):
        prev = self.hist[-1]
        self.hist.append(float(g))
        if self.floor is None and math.isfinite(g) and math.isfinite(prev) and g >= 0.9 * prev:
            self.floor = float(min(x for x in self.hist[1:] if math.isfinite(x)))
            self.stall_pass = len(self.hist) - 1
        self._set(self.st.s2_eest() if math.isfinite(g) else None, float(g))
        thr = max(0.1 * self.e_g, self.fac * self.floor if self.floor is not None else 0.0)
        if not math.isfinite(g):
            return False, None, thr
        if g <= 0.1 * self.e_g:
            return True, "S2_0.1e_est", thr
        if self.floor is not None and g <= self.fac * self.floor:
            if self.floor <= S0Ruling.FLOOR_MAX * self.g0:
                return True, "S2_floor", thr
            return True, "FAIL_floor_gt_1e-3", thr
        return False, None, thr


S2_CUR = {"st": None}


def stop_rule_factory(g0):
    """StepR calls S8.S0Rule(g0).  Main arms (S2_CUR unset) get exactly S0Ruling; the S2 arm gets S2Repaired."""
    if S2_CUR["st"] is None:
        return S0Ruling(g0)
    return S2Repaired(g0, S2_CUR["st"])


# ================================================================================================ jax part
def _imports():
    global np, G, P, C, S6, S8, WK, R, jax, jnp, f_, _n2, E, FM
    if E10_CODE not in sys.path:
        sys.path.insert(0, E10_CODE)
    import e10_gpu as G
    G._jax_imports()
    P, C, S6, S8, WK, R, jax, jnp, f_, _n2, E = G.P, G.C, G.S6, G.S8, G.WK, G.R, G.jax, G.jnp, G.f_, G._n2, G.E
    FM = G.FM
    import numpy as np
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES, "e8_redirect_histories")),
                 ("STEPS_DIR", os.path.join(RES, "e8_redirect_steps")), ("ATTEMPTS_DIR", os.path.join(RES, "attempts")),
                 ("CLAIMS_DIR", os.path.join(RES, "claims")), ("LOGS_DIR", LOGS),
                 ("PROGRESS_LOG", os.path.join(LOGS, "e8_redirect.log")), ("REPORT_DIR", os.path.join(E12, "report")),
                 ("STOP_FILE", os.path.join(RES, "STOP"))):
        setattr(P, k, v)                                   # in-memory redirect: no E8/E10 file is written
    assert jax.config.read("jax_enable_x64")
    shim = types.SimpleNamespace(**{k: getattr(S8, k) for k in dir(S8) if not k.startswith("__")})
    shim.S0Rule = stop_rule_factory
    R.S8 = shim                                            # StepR resolves S8.S0Rule through this module global


def jtime():
    return time.time() - float(os.environ.get("E12_JOB_T0", time.time()))


def guard_hit():
    return jtime() > float(os.environ.get("E12_GUARD_S", "18000"))


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(WK._py(obj), fh, indent=1, default=str)
    os.replace(tmp, path)


def write(eid, row, extra=None):
    rec = {"entry_id": eid, "row": row, "extra": extra or {}, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": _now(), "code_sha256": provenance()}
    atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def write_step(eid, k, rec):
    atomic_json(os.path.join(STEPS, eid.replace("|", "__"), "step_%05d.json" % k), rec)


def ref_path(case, tag, c):
    return os.path.join(REFDIR, case, "%s_%06d.npy" % (tag, c))


def save_ref(case, tag, c, u):
    d = os.path.join(REFDIR, case)
    os.makedirs(d, exist_ok=True)
    a = np.asarray(u)
    assert a.dtype == np.float64, a.dtype
    p = ref_path(case, tag, c)
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, a)
    os.replace(tmp, p)


def load_ref(case, tag, c, shape):
    a = np.load(ref_path(case, tag, c))
    assert a.dtype == np.float64 and a.shape == tuple(shape), (a.dtype, a.shape)
    return jnp.asarray(a)


def save_slice(name, u, gas, t_over_h, extra=None):
    rho, _, p, T = WK._prims(np.asarray(u), *gas)
    k = rho.shape[2] // 2
    os.makedirs(SLICES, exist_ok=True)
    p_ = os.path.join(SLICES, name.replace("|", "__") + ".npz")
    tmp = p_ + ".tmp.%d.npz" % os.getpid()
    np.savez(tmp, rho=rho[:, :, k], p=p[:, :, k], T=T[:, :, k], t_over_h=float(t_over_h),
             **({kk: np.asarray(v) for kk, v in (extra or {}).items()}))
    os.replace(tmp, p_)


def finite(u):
    return bool(S6._isfin(u))


def ckdir(eid):
    return os.path.join(CKPT, eid.replace("|", "__"))


def ck_save(eid, arrays, meta):
    d = ckdir(eid)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "arr.tmp.npz"), **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(os.path.join(d, "arr.tmp.npz"), os.path.join(d, "arr.npz"))
    atomic_json(os.path.join(d, "meta.json"), dict(meta, job=os.environ.get("SLURM_JOB_ID"), saved_utc=_now()))
    log("%s checkpointed (%s)" % (eid, {k: v for k, v in meta.items() if k in ("next_j", "prev", "note")}))


def ck_load(eid):
    d = ckdir(eid)
    if not os.path.exists(os.path.join(d, "meta.json")):
        return None, None
    z = np.load(os.path.join(d, "arr.npz"))
    return {k: z[k] for k in z.files}, json.load(open(os.path.join(d, "meta.json")))


def phys3(u):
    ph = S6.phys(u, *CX.gas)
    return {k: ph[k] for k in ("min_rho", "argmin_rho", "min_p", "argmin_p", "min_T", "argmin_T")}


CX = None


# ------------------------------------------------------------------------------------------------ step classes
def make_step_classes(case):
    """Arm a = e10_reuse.StepR with the 6c preconditioner (installed through e10_prec; StepR resolves MHeat through its
    module global).  Arm b = arm a + chord rebuild at every pass.  Returns (classes, capture box, MHeat class)."""
    import e10_prec
    arm = e10_prec.install(PREC)
    assert tuple(arm) == ("6c", "richardson", None), arm
    MH = R.MHeat
    cap = {"mh": None}
    orig_init = MH.__init__

    def init_capture(self, *a, **k):
        orig_init(self, *a, **k)
        cap["mh"] = self
    MH.__init__ = init_capture

    class StepRB(R.StepR):
        n_clear = 0
        _last = None

        def jfd(self, v, cat, diag=False):
            """As e10_reuse.StepR.jfd (= e8_step.Step8.jfd_n) with the chord point u_A and its reused f(u_A)."""
            nv = f_(_n2(v))
            if nv == 0.0:
                return jnp.zeros_like(v)
            e = S8.EPS_C * (1.0 + self.Aul2) / nv
            fp = self.fdiag(self.Au + e * v) if diag else self.fcat(self.Au + e * v, cat)
            return (fp - self.Af) / e

        def geval_cat(self, u, F):
            G_, Gd = super().geval_cat(u, F)
            self._last = (u, Gd["fu"])
            return G_, Gd

        def run(self, mem=None):
            me = self
            base = R.GCRO

            class GCRORefresh(base):
                def solve(self, b, kept):
                    me.refresh_A(*me._last)                    # f(u^k) reused from this pass's residual: no extra f
                    for nm in ("U", "C", "H1", "H2"):
                        getattr(kept, nm).clear()
                    me.n_clear += 1
                    return base.solve(self, b, kept)
            R.GCRO = GCRORefresh
            try:
                return super().run(mem)
            finally:
                R.GCRO = base
    return {"a": R.StepR, "b": StepRB}, cap, MH


def init_mem(items, hist0):
    return {"q": [np.asarray(hist0["Jfn"])]} if 5 in items else {}


def step_record(j, M, info, st, cap, wall, armname):
    mh = cap["mh"]
    assert mh is not None and tuple(type(mh).arm) == ("6c", "richardson", None), "6c not wired"
    n_lx = int(getattr(mh, "n_Lx", 0))
    nL = int(info["n_L"]) + n_lx
    nLk = int(info["n_Lk"])
    fired = info["stop_fired"]
    failed = fired in FAIL_KINDS or info["status"] == "nonfinite"
    Gn = info.get("G_norms_true") or []
    return {"j": j, "c": j * M, "status": info["status"], "stop_fired": fired, "failed": failed,
            "fail_reason": ({"FAIL_floor_gt_1e-3": "floor over passes > 1e-3 |G0|", "cap_hit": "pass cap (10) "
                             "without acceptance"}.get(fired, fired) if failed else None),
            "passes": info["m_outer"], "inner_its_per_pass": [o.get("new_vectors") for o in info["outer"]],
            "inner_cap_hits": sum(1 for x in (info.get("inner_cap_hit_per_pass") or []) if x),
            "G0": info["G0"], "G_norms_true": Gn, "G_final_over_G0": info.get("G_final_over_G0"),
            "floor_passes": info.get("S0_floor"), "floor_over_G0": info.get("S0_floor_over_G0"),
            "stall_pass": info.get("S0_stall_pass"), "capped": info.get("capped"),
            "n_true_G": info.get("n_true_G"), "accept_fail_after_linear_stop": info.get("accept_fail_after_linear_stop"),
            "n_f": info["n_f"], "f_by_purpose": info.get("f_by_purpose"), "n_f_diag": info.get("n_f_diag"),
            "n_L_step": info["n_L"], "n_L_exact_prec": n_lx, "n_L": nL, "n_Lk": nLk, "n_A": info["n_A"],
            "n_Minv": info["n_Minv"], "cg_its_heat": info.get("cg_its_heat"), "cg_its_total": info.get("cg_its_total"),
            "new_vectors_total": info.get("new_vectors_total"), "kept_final": info.get("kept_final"),
            "kept_cap_hit": info.get("kept_cap_hit"), "item5_applied": info.get("item5_applied"),
            "n_pred_B": int((info.get("pred") or {}).get("n_A") or 0),
            "n_pred_cg_its": int((info.get("pred") or {}).get("pc_cg_its_total") or 0),
            "fcount": info["n_f"] + COST_L * (nL + int((info.get("pred") or {}).get("n_A") or 0)) + COST_LK * nLk,
            "wall_s": wall, "t_step_s": info["t_step_s"],
            "phases_s": info.get("phases_s"), "A_s": info.get("A_s"), "Minv_s": info.get("Minv_s"),
            "dist_uP": info.get("dist_uP"), "arm": armname, "n_refresh": getattr(st, "n_refresh", 0),
            "n_clear": getattr(st, "n_clear", None),
            "contraction_per_pass": [o.get("contraction_true") for o in info["outer"]]}


# ------------------------------------------------------------------------------------------------ new-scheme march
def march_new(cx, case, M, armname, eid, nint, err_js=None, probe=False, s2=False):
    """March of the scheme under test from the stored start: interval 1 = RK3 at h_RK3 (M substeps), then new-scheme
    steps for intervals 2..nint.  Ends at the first failed step.  probe=True: also ends at the third step not accepted
    by the 1e-6 clause (the probe criterion cannot be met any more).  Errors at the intervals in err_js (vs the stored
    h/4 reference).  Resumable at the guard (non-probe only).  Returns the row, or None if checkpointed."""
    cs = PLAN[case]
    conf = CONF[cs["kind"]]
    h, u0 = cx.S.h_rk3, cx.S.u
    assert u0.dtype == jnp.float64
    classes, cap, _ = make_step_classes(case)
    cls = classes[armname]
    s2_ehist = []
    if s2:
        cls = make_s2_class(classes["a"])
    cfg = P.cfg(P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    dt = M * h
    arrs, meta = (None, None) if probe else ck_load(eid)
    if arrs is not None:
        hist = {k: jnp.asarray(v) for k, v in arrs.items() if k in ("un2", "fn2", "un1", "fn1", "un", "fn")}
        mem = {"q": [arrs["q0"], arrs["q1"]]} if "q0" in arrs else ({"q": [arrs["q1"]]} if "q1" in arrs else {})
        j0, start = int(meta["next_j"]), meta["start"]
        s2_ehist = list(meta.get("s2_ehist") or [])
        log("%s resumed at interval %d" % (eid, j0))
    else:
        fC_, fG_ = counted_rhs(cx)                                # start interval = RK3 at h_RK3 with counted f
        rk3s = build_rk3(fC_, fG_)
        per, _ = per_call_counts(rk3s, u0, h)                     # warm-up of the start interval's kernels (compile),
        S6.sync(cx.start_hist(u0, u0)["Jfn"])                    # discarded (smoke v1 timed 36 s + 21 s of compilation)
        t1 = time.perf_counter()
        un = u0
        for _ in range(M):
            un = rk3s(un, h)
        un = S6.sync(un)
        w_rk3 = time.perf_counter() - t1
        t1 = time.perf_counter()
        hist = cx.start_hist(u0, un)                              # f(u_{n-1}), f(u_n), f(u_n + e f_n): 3 f calls
        S6.sync(hist["Jfn"])
        w_hist = time.perf_counter() - t1
        mem = init_mem(conf["items"], hist)
        start = {"wall_rk3_s": w_rk3, "wall_hist_s": w_hist, "f_calls_rk3": M * per["fC"], "f_calls_hist": 3,
                 "fcount_start": M * per["fC"] + 3}
        if err_js is not None and 1 in err_js:
            uref = load_ref(case, "h4", M, un.shape)
            start["err"] = S6.Norm(uref)(un - uref)
            del uref
        j0 = 2
    t1 = time.perf_counter()
    if s2:
        w_ = cls(cx, hist, dt, cfg, vcfg)
        w_.s2_ehist = list(s2_ehist)
        S2_CUR["st"] = w_
        try:
            w_.run(dict(mem))                                       # untimed warm-up step (compilation), discarded
        finally:
            S2_CUR["st"] = None
        del w_
    else:
        cls(cx, hist, dt, cfg, vcfg).run(dict(mem))                # untimed warm-up step (compilation), discarded
    warm = time.perf_counter() - t1
    gc.collect()
    steps = []
    if arrs is not None:
        sd = os.path.join(STEPS, eid.replace("|", "__"))
        steps = [json.load(open(os.path.join(sd, "step_%05d.json" % j))) for j in range(2, j0)]
    status, n_not1e6 = "ok", sum(1 for s in steps if s["stop_fired"] != "S0_rel1e-6")
    for j in range(j0, nint + 1):
        if not probe and guard_hit():
            a = {k: v for k, v in hist.items() if k in ("un2", "fn2", "un1", "fn1", "un", "fn")}
            q = mem.get("q") or []
            if len(q) == 2:
                a["q0"], a["q1"] = q
            elif len(q) == 1:
                a["q1"] = q[0]
            ck_save(eid, a, {"next_j": j, "start": start, "s2_ehist": s2_ehist})
            return None
        cap["mh"] = None
        t1 = time.perf_counter()
        st = cls(cx, hist, dt, cfg, vcfg)
        if s2:
            st.s2_ehist = list(s2_ehist)
            S2_CUR["st"] = st
        try:
            u, fu, q, info, mo = st.run(mem)
        finally:
            S2_CUR["st"] = None
        S6.sync(u)
        wall = time.perf_counter() - t1
        rec = step_record(j, M, info, st, cap, wall, armname)
        if s2:
            rl = st.s2_rule_log
            rec["s2_log"] = rl
            rec["e_raw_final"] = rl[-1]["e_raw"] if rl else None
            rec["e_guarded_final"] = rl[-1]["e_guarded"] if rl else None
            rec["s2_history_L_extra"] = st.s2_extra_L
        fin = finite(u) and info["status"] != "nonfinite"
        rec["finite"] = fin
        if not fin:
            rec["failed"], rec["fail_reason"] = True, rec["fail_reason"] or "non-finite iterate"
        if fin:
            rec["phys"] = phys3(u)
            rec["E4"] = WK.e4_pr(u, *cx.gas)
            if err_js is not None and j in err_js:
                uref = load_ref(case, "h4", j * M, u.shape)
                rec["err"] = S6.Norm(uref)(u - uref)
                del uref
        if not probe:
            write_step(eid, j, rec)
        steps.append(rec)
        log("%s j=%d %s passes=%d G/G0=%.3g err=%s wall=%.2fs fail=%s" % (
            eid, j, info["stop_fired"], info["m_outer"], info.get("G_final_over_G0") or float("nan"), rec.get("err"),
            wall, rec["failed"]))
        if rec["stop_fired"] != "S0_rel1e-6":
            n_not1e6 += 1
        if rec["failed"]:
            status = "failed_step"
            if not probe:
                save_slice(eid + "|lastgood", hist["un"], cx.gas, (j - 1) * M, {"interval": j - 1})
            break
        mem = mo
        if s2 and rec.get("e_raw_final") is not None and math.isfinite(rec["e_raw_final"]):
            s2_ehist.append(float(rec["e_raw_final"]))
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u, "fn": fu}
        if j == nint and not probe:
            save_slice(eid, u, cx.gas, j * M)
        del st, q, info
        gc.collect()
        if probe and n_not1e6 > int(0.1 * (nint - 1)):
            status = "probe_stopped_criterion_unreachable"
            break
    stops = {}
    for s in steps:
        stops[s["stop_fired"]] = stops.get(s["stop_fired"], 0) + 1
    return {"status": status, "case": case, "M": M, "dt": dt, "h_rk3": h, "arm": armname, "arm_desc": ARM_DESC[armname],
            "conf": {k: (list(v) if isinstance(v, tuple) else v) for k, v in conf.items()}, "cfg": cfg,
            "n_intervals": nint, "n_steps_planned": nint - 1, "n_steps_done": len(steps), "start": start,
            "resumed": arrs is not None, "warmup_s": warm, "steps": steps, "stops": stops,
            "failed_at_interval": next((s["j"] for s in steps if s["failed"]), None),
            "fail_reason": next((s["fail_reason"] for s in steps if s["failed"]), None),
            "n_1e6": sum(1 for s in steps if s["stop_fired"] == "S0_rel1e-6"),
            "n_floor_accept": sum(1 for s in steps if s["stop_fired"] == "S0_floor_passes"),
            "n_capped": sum(1 for s in steps if s["capped"]), "t_f_ms": cx.t_f, "unit": cx.unit,
            "rk3_fcount_per_step": 3.0 * M, "peak_mem_GB": (E.peak_bytes() or 0) / 1e9}


def make_s2_class(base):
    """S2 arm: the heater arm-a step (StepR, items 1+2+3+5, 6c) with the repaired-S2 stop.  The step's exact L is wrapped
    so the history products L u_n, L u_{n-1} that StepR already computes are reused by the estimate (no duplicate L);
    the estimate's extra history product (L u_{n-2}, or L f_n at the first step) is counted in n_L."""
    class CacheL:
        def __init__(self, inner, keep):
            self.inner, self.keep, self.cache = inner, keep, {}

        @property
        def n(self):
            return self.inner.n

        def __call__(self, v):
            k = id(v)
            if k in self.keep:
                if k not in self.cache:
                    self.cache[k] = self.inner(v)
                return self.cache[k]
            return self.inner(v)

    class StepS2(base):
        s2_ehist = ()

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            h = self.h
            self._keys = [h[x] for x in ("un", "un1", "un2", "fn") if h.get(x) is not None]
            self.L = CacheL(self.L, {id(x) for x in self._keys})
            self._lastGd = None
            self._Nh = None
            self._rule_log = []
            self.s2_extra_L = 0

        def geval_cat(self, u, F):
            G_, Gd = super().geval_cat(u, F)
            self._lastGd = Gd
            return G_, Gd

        def geval_extrap(self, u, F, q, f_hist):
            G_, Gd = super().geval_extrap(u, F, q, f_hist)
            self._lastGd = Gd
            return G_, Gd

        def s2_hist(self):
            if self._Nh is None:
                h, L = self.h, self.L
                n0 = L.n
                Nn, Nn1 = h["fn"] - L(h["un"]), h["fn1"] - L(h["un1"])
                if h.get("un2") is not None:
                    self._Nh = (Nn, Nn1, h["fn2"] - L(h["un2"]), None)
                else:
                    self._Nh = (Nn, Nn1, None, h["Jfn"] - L(h["fn"]))
                self.s2_extra_L = L.n - n0
            return self._Nh

        def s2_eest(self):
            Gd = self._lastGd
            if Gd is None or Gd.get("N") is None or Gd.get("Nd") is None:
                return None
            Nn, Nn1, Nn2, Ndn = self.s2_hist()
            vec, _ = FM.eest2_vec(self.dt, Gd["N"], Gd["Nd"], Nn, Nn1, Nn2=Nn2, Ndn=Ndn)
            return float(self.norm(vec))

        @property
        def s2_rule_log(self):
            return self._rule_log
    return StepS2


def run_new(cx, case, M, arm, s2=False):
    p = get_plan(case)
    K = p["K"]
    eid = ("NEWS2|%s|x%s|%s" if s2 else "NEW|%s|x%s|%s") % (case, mt(M), arm)
    return march_new(cx, case, M, arm, eid, K // M, err_js=set(p["err_intervals"][str(M)]), s2=s2)


# ------------------------------------------------------------------------------------------------ probe (SPEC C2)
def run_probe(cx, case, arm):
    eid = "PROBE|%s|%s" % (case, arm)
    sp = os.path.join(RES, "probe_state", eid.replace("|", "__") + ".json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"tried": {}}
    tried = st["tried"]                         # str(M) -> summary
    gv = grid_values()
    cs = PLAN[case]
    gmax = 2 * max(cs["ladder"]) if SUB.startswith("smoke") else 1000
    gv = [g for g in gv if g <= gmax]

    def snap_up(x):
        return next((g for g in gv if g >= x), gv[-1])

    def snap_down(x):
        return max([g for g in gv if g <= x] or [gv[0]])

    def passed(M):
        return tried[str(M)]["pass"]
    while True:
        P_ = sorted(int(m) for m in tried if passed(int(m)))
        F_ = sorted(int(m) for m in tried if not passed(int(m)))
        lo = max(P_) if P_ else None
        hi = min([m for m in F_ if lo is None or m > lo]) if F_ else None
        if lo is None and hi is None:
            M = snap_down(max(cs["ladder"]))
        elif lo is None:
            if hi == gv[0]:
                break
            M = snap_down(hi // 2) if hi // 2 >= 1 else gv[0]
            if M >= hi:
                M = gv[max(0, gv.index(hi) - 1)]
        elif hi is None:
            if lo == gv[-1]:
                break
            M = snap_up(2 * lo)
        else:
            i, k = gv.index(lo), gv.index(hi)
            if k - i <= 1:
                break
            M = gv[(i + k) // 2]
        if str(M) in tried:
            break
        if guard_hit():
            return None
        t1 = time.perf_counter()
        row = march_new(cx, case, M, arm, eid + "|x%s" % mt(M), PROBE_N + 1, probe=True)
        ss = row["steps"]
        n1 = sum(1 for s in ss if s["stop_fired"] == "S0_rel1e-6")
        ok = (len(ss) == PROBE_N and not any(s["failed"] for s in ss) and n1 >= math.ceil(0.9 * PROBE_N))
        tried[str(M)] = {"pass": bool(ok), "n_steps": len(ss), "n_1e6": n1, "stops": row["stops"],
                         "failed_at_interval": row["failed_at_interval"], "fail_reason": row["fail_reason"],
                         "status": row["status"], "wall_s": time.perf_counter() - t1,
                         "any_capped": any(s["capped"] for s in ss),
                         "any_pass_cap": any(s["stop_fired"] == "cap_hit" for s in ss),
                         "inner_cap_hits": sum(s["inner_cap_hits"] for s in ss),
                         "fcount_mean": float(np.mean([s["fcount"] for s in ss])) if ss else None,
                         "wall_mean_s": float(np.mean([s["wall_s"] for s in ss])) if ss else None,
                         "steps": [{k: s.get(k) for k in ("j", "stop_fired", "passes", "inner_its_per_pass",
                                                          "G_final_over_G0", "floor_over_G0", "failed", "fcount",
                                                          "wall_s")} for s in ss]}
        atomic_json(sp, st)
        log("%s M=%d pass=%s (%d steps, %d by 1e-6, %s)" % (eid, M, ok, len(ss), n1, row["status"]))
        gc.collect()
    P_ = sorted(int(m) for m in tried if passed(int(m)))
    return {"status": "ok", "case": case, "arm": arm, "M_obs": max(P_) if P_ else None, "tried": tried,
            "criterion": ">= 90%% of %d steps by the 1e-6 clause and no failed step (ruled stop rule)" % PROBE_N,
            "grid": gv, "t_f_ms": cx.t_f, "unit": cx.unit}


# ------------------------------------------------------------------------------------------------ heater test arms (C7)
def run_test6(cx, case):
    pr = load_row("PROBE|%s|a" % case) or {}
    capM = sorted(int(m) for m, v in (pr.get("tried") or {}).items() if v.get("any_capped"))
    M = capM[0] if capM else 200
    conf = CONF[PLAN[case]["kind"]]
    h, u0 = cx.S.h_rk3, cx.S.u
    dt = M * h
    classes, cap, MH = make_step_classes(case)
    MHmod = R.MHeat

    class MH2(MH):                                   # (a) a second exact-L Richardson correction per factor
        def apply(self, v, tau=None):
            z, rec = v, []
            for _ in range(5):
                w = self.fac_k(z, rec)
                w = w + self.fac_k(z - self.F(w), rec)
                w = w + self.fac_k(z - self.F(w), rec)
                z = w
            self.log.append(rec)
            return z

    class MHC(MH):                                   # (b) d rho, d m -> d T coupling inside the CG factor
        n_coup = 0

        def fac_k(self, z, rec):
            er, kern = self.er, self.kern
            c0 = er.coupling(z)
            self.n_coup += 1
            rhs = z[4] - kern.q(er.params, self.c, self.dt, c0)
            y, its, rel = kern.cg(er.params, self.c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(self.tau),
                                  jnp.asarray(C.INNER_MAXIT), self.dS, jnp.asarray(True))
            rec.append([int(its), S6.f_(rel)])
            return z.at[4].set(er.D * y)
    MH2.arm = MH.arm
    MHC.arm = MH.arm
    ARMS = [("6c", MHmod), ("6c+2nd_correction", MH2), ("6c+coupling_in_CG", MHC)]
    cfg = P.cfg(P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    hist = cx.start_hist(u0, cx.march_rk3(u0, M, h))
    mems = {a: init_mem(conf["items"], hist) for a, _ in ARMS}
    for a, cl in ARMS:                                              # warm-up, discarded
        R.MHeat = cl
        R.StepR(cx, hist, dt, cfg, vcfg).run(dict(mems[a]))
    steps, status = [], "ok"
    for k in range(1, 11):
        uref = cx.march_rk3(hist["un"], M, h)
        rec = {"step": k, "arms": {}}
        ub = fb = None
        err1 = None
        for a, cl in ARMS:
            R.MHeat = cl
            cap["mh"] = None
            t1 = time.perf_counter()
            st = R.StepR(cx, hist, dt, cfg, vcfg)
            u, fu, q, info, mo = st.run(mems[a])
            S6.sync(u)
            wall = time.perf_counter() - t1
            r = step_record(k, M, info, st, cap, wall, a)
            r["n_coupling"] = int(getattr(cap["mh"], "n_coup", 0))
            r["fcount"] += COST_LK * r["n_coupling"]
            fin = finite(u)
            nrm = st.norm
            r["one_step_err"] = nrm(u - uref) if fin else None
            mems[a] = mo
            if a == "6c":
                ub, fb, err1 = u, fu, r["one_step_err"]
            elif fin and ub is not None and err1:
                r["answer_ratio"] = nrm(u - ub) / err1
                r["answer_pass"] = bool(r["answer_ratio"] <= 0.1)
            rec["arms"][a] = r
            del st, q, info
            gc.collect()
        steps.append(rec)
        write_step("TEST6|%s" % case, k, rec)
        log("TEST6 step %d: %s" % (k, {a: (rr["stop_fired"], rr["passes"], rr["inner_its_per_pass"], rr.get("answer_ratio"))
                                       for a, rr in rec["arms"].items()}))
        if rec["arms"]["6c"]["failed"] or not finite(ub):
            status = "base_failed"
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": ub, "fn": fb}
        for a in mems:                                   # every arm re-starts from the 6c history and its memory
            mems[a] = mems["6c"]
    R.MHeat = MHmod
    return {"status": status, "case": case, "M": M, "M_choice": "first probed M with a capped 6c step" if capM else
            "200 (no capped probe step; Track D-6c)", "dt": dt, "arms": [a for a, _ in ARMS], "steps": steps,
            "conf": {k: (list(v) if isinstance(v, tuple) else v) for k, v in conf.items()}, "t_f_ms": cx.t_f,
            "unit": cx.unit,
            "note": "lockstep: every arm starts each step from the 6c arm's history and item-5 memory"}


# ------------------------------------------------------------------------------------------------ RK3 ladder (C6)
def rk3_march_points(cx, eid, hstep, nsub, points, cb):
    """RK3 from the stored start, nsub steps of hstep per h_RK3; at each point c (in h_RK3) calls cb(c, u, wall).
    Resumable at the guard.  Returns (rows, status) or None if checkpointed."""
    u0 = cx.S.u
    arrs, meta = ck_load(eid)
    if arrs is not None:
        u, prev, rows = jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"]
        log("%s resumed at c=%d" % (eid, prev))
    else:
        u, prev, rows = u0, 0, []
    S6.sync(cx.rk3(u0, hstep))                                   # warm-up (compilation), discarded
    for c in points:
        if c <= prev:
            continue
        if guard_hit():
            ck_save(eid, {"u": u}, {"prev": prev, "rows": WK._py(rows)})
            return None
        t1 = time.perf_counter()
        u = cx.march_rk3(u, (c - prev) * nsub, hstep)
        w = time.perf_counter() - t1
        r = cb(c, u, w)
        rows.append(r)
        prev = c
        if not r.get("finite", True):
            return rows, "nonfinite"
    return rows, "ok"


def run_ref(cx, case, tag):
    p = get_plan(case)
    h, K = cx.S.h_rk3, p["K"]
    Cset = set(p["C"])
    nsub = {"h4": 4, "h2": 2}[tag]
    eid = "REF%s|%s" % (tag[1], case)

    def cb(c, u, w):
        fin = finite(u)
        r = {"c": c, "wall_s": w, "finite": fin}
        if fin:
            save_ref(case, tag, c, u)
            if tag == "h4":
                r["phys"] = phys3(u)
                r["E4"] = WK.e4_pr(u, *cx.gas)
                if c == K:
                    save_slice("REF|%s" % case, u, cx.gas, c)
            else:
                u4 = load_ref(case, "h4", c, u.shape)
                r["d1"] = S6.Norm(u4)(u - u4)
                del u4
        return r
    out = rk3_march_points(cx, eid, h / nsub, nsub, sorted(Cset), cb)
    if out is None:
        return None
    rows, status = out
    return {"status": status, "case": case, "tag": tag, "h_rk3": h, "t0": cx.S.t, "K": K, "T_end": cx.S.t + K * h,
            "rows": rows, "t_f_ms": cx.t_f, "unit": cx.unit}


def run_rk3(cx, case):
    p = get_plan(case)
    h, K = cx.S.h_rk3, p["K"]
    Cset = set(p["C"])
    W = sorted(set(j * M for M in p["Ms_all"] for j in range(1, K // M + 1)))
    r2 = {r["c"]: r for r in (load_row("REF2|%s" % case) or {}).get("rows", [])}
    eid = "RK3|%s" % case
    cum = [0.0]

    def cb(c, u, w):
        cum[0] += w
        fin = finite(u)
        r = {"c": c, "wall_s": w, "wall_cum_s": cum[0], "finite": fin}
        if fin and c in Cset:
            u4 = load_ref(case, "h4", c, u.shape)
            u2 = load_ref(case, "h2", c, u.shape)
            nrm = S6.Norm(u4)
            r["err"] = nrm(u - u4)
            d2 = nrm(u - u2)
            d1 = r2.get(c, {}).get("d1")
            r["d2"], r["d1"] = d2, d1
            pp = math.log2(d2 / d1) if (d1 and d2 and d1 > 0 and d2 > 0) else None
            r["p_obs"] = pp
            if pp is not None and pp > 0.3:
                r["ref_err_est"], r["ref_err_rule"] = d1 / (2.0 ** pp - 1.0), "d1/(2^p - 1)"
            else:
                r["ref_err_est"], r["ref_err_rule"] = d1, "d1 (p <= 0.3 or undefined: conservative)"
            r["phys"] = phys3(u)
            r["E4"] = WK.e4_pr(u, *cx.gas)
            del u4, u2
            if c == K:
                save_slice("RK3|%s" % case, u, cx.gas, c)
        return r
    out = rk3_march_points(cx, eid, h, 1, W, cb)
    if out is None:
        return None
    rows, status = out
    return {"status": status, "case": case, "h_rk3": h, "K": K, "rows": rows, "t_f_ms": cx.t_f, "unit": cx.unit,
            "note": "rows at every interval end of every M (wall), errors/order at the error checkpoints; the "
                    "cumulative wall excludes any checkpoint/resume gap"}


# ------------------------------------------------------------------------------------------------ measured call counts
CNT = {"fC": 0, "fG": 0}


def counted_rhs(cx):
    """f (full RHS, JAX-Fluids residual 'C': WENO5-Z, HLLC, limiters, viscous, heat, heater; boundary handling and
    limiter passes are inside it) and f_heat, each wrapped by a counter that increments on every invocation while the
    function is traced (the count per jitted call is read from the first call) -- the executed count is then
    (calls of the jitted step) x (invocations per call); verified at run time by verify_runtime_counts."""
    ops = cx.ops

    def fC(x):
        CNT["fC"] += 1
        return ops.RC.f(x)

    def fG(x):
        CNT["fG"] += 1
        return ops.RG.f(x)
    return fC, fG


def per_call_counts(fn, *args):
    """Invocations of fC and fG inside one call of the jitted fn (counted while tracing the first call)."""
    a = dict(CNT)
    out = fn(*args)
    S6.sync(out)
    return {k: CNT[k] - a[k] for k in CNT}, out


def verify_runtime_counts(cx, builder, args, ncalls=2):
    """Run-time check of the per-call counts: the same step built with jax.debug.callback in every f / f_heat call,
    executed ncalls times outside every timer; returns executed invocations per call."""
    ops = cx.ops
    hits = {"fC": 0, "fG": 0}

    def cb(name):
        def f(_):
            hits[name] += 1
        return f

    def fC(x):
        jax.debug.callback(cb("fC"), x[0, 0, 0, 0])
        return ops.RC.f(x)

    def fG(x):
        jax.debug.callback(cb("fG"), x[0, 0, 0, 0])
        return ops.RG.f(x)
    fn = builder(fC, fG)
    u = args[0]
    for _ in range(ncalls):
        u = fn(u, *args[1:])
    S6.sync(u)
    jax.effects_barrier()
    return {k: v / ncalls for k, v in hits.items()}


def build_rk3(fC, fG):
    """RK3 step, the same formula as e6_core.make_rk3 (f = the full RHS)."""
    def rk3(u, dt):
        u1 = u + dt * fC(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * fC(u1))
        return u / 3.0 + (2.0 / 3.0) * (u2 + dt * fC(u2))
    return jax.jit(rk3)


def build_rk3f(fC, fG):
    """The split method's flow step (e8_worker.run_SPLIT rk3f): RK3 on f - f_heat."""
    return jax.jit(lambda u, dt: (lambda f: (lambda u1: (lambda u2: u / 3.0 + (2.0 / 3.0) * (u2 + dt * f(u2)))(
        0.75 * u + 0.25 * (u1 + dt * f(u1))))(u + dt * f(u)))(lambda x: fC(x) - fG(x)))


def run_rk3c(cx, case):
    """RK3 at h_RK3 with measured costs: executed f calls counted (instrumented f, per-call count x calls, verified at
    run time), wall per interval end of every M with a device sync (block_until_ready) before every timer stop, after a
    warm-up.  Errors / observed order at the error checkpoints, as run_rk3."""
    p = get_plan(case)
    h, K, u0 = cx.S.h_rk3, p["K"], cx.S.u
    Cset = set(p["C"])
    W = sorted(set(j * M for M in p["Ms_all"] for j in range(1, K // M + 1)))
    r2 = {r["c"]: r for r in (load_row("REF2|%s" % case) or {}).get("rows", [])}
    eid = "RK3c|%s" % case
    fC, fG = counted_rhs(cx)
    rk3 = build_rk3(fC, fG)
    per, _ = per_call_counts(rk3, u0, h)                       # first call = trace + warm-up, discarded
    S6.sync(rk3(u0, h))                                        # second warm-up call (compiled), discarded
    ver = verify_runtime_counts(cx, build_rk3, (u0, h))
    arrs, meta = ck_load(eid)
    if arrs is not None:
        u, prev, rows, ncall, cum = jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], int(meta["ncall"]), float(meta["cum"])
    else:
        u, prev, rows, ncall, cum = u0, 0, [], 0, 0.0
    status = "ok"
    for c in W:
        if c <= prev:
            continue
        if guard_hit():
            ck_save(eid, {"u": u}, {"prev": prev, "rows": WK._py(rows), "ncall": ncall, "cum": cum})
            return None
        n = c - prev
        t1 = time.perf_counter()
        for _ in range(n):
            u = rk3(u, h)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        ncall += n
        cum += w
        fin = finite(u)
        r = {"c": c, "n_steps": n, "wall_s": w, "wall_cum_s": cum, "rk3_calls_cum": ncall,
             "f_calls_cum": ncall * per["fC"], "fheat_calls_cum": ncall * per["fG"], "finite": fin}
        if fin and c in Cset:
            u4 = load_ref(case, "h4", c, u.shape)
            u2 = load_ref(case, "h2", c, u.shape)
            nrm = S6.Norm(u4)
            r["err"] = nrm(u - u4)
            d2 = nrm(u - u2)
            d1 = r2.get(c, {}).get("d1")
            r["d2"], r["d1"] = d2, d1
            pp = math.log2(d2 / d1) if (d1 and d2 and d1 > 0 and d2 > 0) else None
            r["p_obs"] = pp
            if pp is not None and pp > 0.3:
                r["ref_err_est"], r["ref_err_rule"] = d1 / (2.0 ** pp - 1.0), "d1/(2^p - 1)"
            else:
                r["ref_err_est"], r["ref_err_rule"] = d1, "d1 (p <= 0.3 or undefined: conservative)"
            r["phys"] = phys3(u)
            r["E4"] = WK.e4_pr(u, *cx.gas)
            del u4, u2
            if c == K:
                save_slice("RK3|%s" % case, u, cx.gas, c)
        rows.append(r)
        prev = c
        if not fin:
            status = "nonfinite"
            break
    wps = cum / max(ncall, 1)
    return {"status": status, "case": case, "h_rk3": h, "K": K, "rows": rows, "t_f_ms": cx.t_f, "unit": cx.unit,
            "f_calls_per_rk3_step_traced": per["fC"], "fheat_calls_per_rk3_step_traced": per["fG"],
            "f_calls_per_rk3_step_runtime": ver["fC"], "fheat_calls_per_rk3_step_runtime": ver["fG"],
            "other_calls_per_step": "none (fixed step: no dt computation; boundaries, limiters, forcing/heater are "
                                    "inside f)",
            "wall_per_rk3_step_s": wps, "wall_per_rk3_step_over_t_f": wps * 1e3 / cx.t_f,
            "note": "every cost measured: f calls by an instrumented counter, wall by block_until_ready-synced timers "
                    "after a warm-up"}


# ------------------------------------------------------------------------------------------------ split baseline (C5)
def split_tools(cx):
    """E8 e8_worker.run_SPLIT building blocks, copied verbatim (rk3f, cond, dt_ac), CFL 0.9 and tau_CG 1e-6."""
    ops = cx.ops
    g, R_ = cx.gas
    fC, fG = counted_rhs(cx)                                   # instrumented (counts per traced call)
    rk3f = build_rk3f(fC, fG)
    gs = 1.0 - 1.0 / math.sqrt(2.0)
    sc = ops.sc
    dxm = min(sc.dx)
    tau = 1e-6
    cg_its = []

    def cond(u, hc):
        erp = C.EnergyRow(ops, u, "picard")
        if "kern_picard" not in S6._KERN:
            S6._KERN["kern_picard"] = C.Kernels(erp)
        kp = S6._KERN["kern_picard"]
        cc = jnp.asarray([1.0, -gs])
        dS = jnp.asarray(C.jacobi_diag(erp, np.asarray([1.0, -gs]), hc))
        ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]
        en = u[4] - ke
        y1, i1, _ = kp.cg(erp.params, cc, hc, en, jnp.zeros_like(en), jnp.asarray(tau), jnp.asarray(C.INNER_MAXIT),
                          dS, jnp.asarray(True))
        e1 = erp.D * y1
        y2, i2, _ = kp.cg(erp.params, cc, hc, en + ((1.0 - gs) / gs) * (e1 - en), jnp.zeros_like(en), jnp.asarray(tau),
                          jnp.asarray(C.INNER_MAXIT), dS, jnp.asarray(True))
        cg_its.extend([int(i1), int(i2)])
        SPC["cond"] += 1
        return u.at[4].set(erp.D * y2 + ke)

    def dt_ac(u):
        SPC["dt_ac"] += 1
        rho, vel, p, _ = WK._prims(u, g, R_)
        cmax = float(jnp.max(jnp.sqrt(g * p / rho) + jnp.max(jnp.abs(vel), axis=0)))
        return 0.9 * dxm / cmax
    return rk3f, cond, dt_ac, cg_its


SPC = {"cond": 0, "dt_ac": 0, "rk3f": 0}


def split_substep(rk3f, cond, u, dt):
    u = cond(u, 0.5 * dt)
    SPC["rk3f"] += 1
    u = rk3f(u, dt)
    return S6.sync(cond(u, 0.5 * dt))


SPLIT_PER = {}


def split_fcount(nsub, cg_list):
    """MEASURED counts: (flow-step calls x f calls per flow step) + (x f_heat calls) x t_fheat/t_f (measured) + 0.012 per
    frozen-kappa L application of the CG solves (its + 1 initial residual per solve, its returned by the CG itself)."""
    per = SPLIT_PER.get("per", {"fC": 3, "fG": 3})
    r = SPLIT_PER.get("tfG_over_tf", 0.0)
    return nsub * per["fC"] + nsub * per["fG"] * r + COST_LK * sum(i + 1 for i in cg_list)


def split_counts(nsub, cg_list):
    per = SPLIT_PER.get("per", {"fC": 3, "fG": 3})
    return {"f_calls": nsub * per["fC"], "fheat_calls": nsub * per["fG"], "cg_solves": len(cg_list),
            "cg_its": sum(cg_list), "Lk_apps": sum(i + 1 for i in cg_list)}


def split_warm(cx, rk3f, cond, dt_ac, u0, h):
    """Warm-up (compile, discarded) + measured per-call f / f_heat counts of the flow step + run-time verification."""
    per, _ = per_call_counts(rk3f, u0, 0.1 * h)
    split_substep(rk3f, cond, u0, 0.1 * h)
    dt_ac(u0)
    ver = verify_runtime_counts(cx, build_rk3f, (u0, 0.1 * h))
    SPLIT_PER.update(per=per, ver=ver, tfG_over_tf=cx.unit["t_fG_ms"] / cx.t_f)
    for k in SPC:
        SPC[k] = 0


def run_split(cx, case, M):
    p = get_plan(case)
    h, u0, K = cx.S.h_rk3, cx.S.u, p["K"]
    errj = set(p["err_intervals"][str(M)])
    rk3f, cond, dt_ac, cg_its = split_tools(cx)
    T_int = M * h
    d0 = dt_ac(u0)
    if T_int > d0:
        return {"status": "not_run:ladder_step_exceeds_split_max", "case": case, "M": M, "dt": T_int,
                "dt_max_at_t0": d0, "dt_max_at_t0_over_h": d0 / h, "t_f_ms": cx.t_f}
    split_warm(cx, rk3f, cond, dt_ac, u0, h)                     # warm-up (compilation) + counts, discarded
    cg_its.clear()
    eid = "SPLc|%s|x%s" % (case, mt(M))
    arrs, meta = ck_load(eid)
    if arrs is not None:
        u, j0, rows = jnp.asarray(arrs["u"]), int(meta["next_j"]), meta["rows"]
    else:
        u, j0, rows = u0, 1, []
    status = "ok"
    for j in range(j0, K // M + 1):
        if guard_hit():
            ck_save(eid, {"u": u}, {"next_j": j, "rows": WK._py(rows)})
            return None
        i0 = len(cg_its)
        spc0 = dict(SPC)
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
            u = split_substep(rk3f, cond, u, sub)
            t_done += sub
            nsub += 1
            if not finite(u):
                break
        wall = time.perf_counter() - t1
        c = j * M
        r = {"j": j, "c": c, "x": x, "n_substeps": nsub, "n_substeps_planned": n0, "regrid": regrid,
             "wall_s": wall, "cg_its": cg_its[i0:], "fcount": split_fcount(nsub, cg_its[i0:]), "finite": finite(u),
             "counts": dict(split_counts(nsub, cg_its[i0:]), dt_computations=SPC["dt_ac"] - spc0["dt_ac"],
                            conduction_half_steps=SPC["cond"] - spc0["cond"], flow_steps=SPC["rk3f"] - spc0["rk3f"])}
        if r["finite"] and j in errj:
            uref = load_ref(case, "h4", c, u.shape)
            r["err"] = S6.Norm(uref)(u - uref)
            r["phys"] = phys3(u)
            r["E4"] = WK.e4_pr(u, *cx.gas)
            del uref
        rows.append(r)
        if not r["finite"]:
            status = "nonfinite"
            break
        if c == K:
            save_slice(eid, u, cx.gas, c)
    return {"status": status, "case": case, "M": M, "dt": T_int, "h_rk3": h, "dt_max_at_t0_over_h": d0 / h,
            "per_flow_step_traced": SPLIT_PER.get("per"), "per_flow_step_runtime": SPLIT_PER.get("ver"),
            "t_fheat_over_t_f_measured": SPLIT_PER.get("tfG_over_tf"),
            "other_calls": "per substep: 1 dt computation (primitives + max reduction), 2 conduction half steps (each: "
                           "energy-row build = temperature + face kappa, Jacobi diagonal, 2 CG solves), 1 flow step",
            "rows": rows, "any_x_above_1": any(r["x"] > 1 + 1e-12 for r in rows), "t_f_ms": cx.t_f, "unit": cx.unit,
            "method": "Strang: conduction dt/2 (SDIRK2 L-stable, gamma = 1 - 1/sqrt2, energy row, rho and m frozen, "
                      "kappa frozen at substep start, Jacobi-CG tau 1e-6 per stage) - RK3 on f - f_heat - conduction "
                      "dt/2; one substep per interval while M h <= 0.9 min dx / max(|u_i| + c), subdivided otherwise"}


def run_splitfree(cx, case):
    p = get_plan(case)
    h, u0, K = cx.S.h_rk3, cx.S.u, p["K"]
    rk3f, cond, dt_ac, cg_its = split_tools(cx)
    split_warm(cx, rk3f, cond, dt_ac, u0, h)
    cg_its.clear()
    T = K * h
    cset = {c: c * h for c in p["C"]}
    u, t, n, rows, status, wall, hits = u0, 0.0, 0, [], "ok", 0.0, []
    while t < T * (1 - 1e-14):
        if guard_hit():
            return None                                         # cheap: rerun from scratch in the successor
        i0 = len(cg_its)
        t1 = time.perf_counter()
        dmax = dt_ac(u)
        dt = min(dmax, T - t)
        u = split_substep(rk3f, cond, u, dt)
        w = time.perf_counter() - t1
        wall += w
        t += dt
        n += 1
        r = {"n": n, "t_over_h": t / h, "dt_over_h": dt / h, "dt_max_over_h": dmax / h, "wall_s": w,
             "fcount": split_fcount(1, cg_its[i0:]), "counts": split_counts(1, cg_its[i0:]), "finite": finite(u)}
        hit = next((c for c, tc in cset.items() if abs(t - tc) <= 1e-12 * T), None)
        if hit is not None and r["finite"]:
            uref = load_ref(case, "h4", hit, u.shape)
            r["hit_checkpoint"] = hit
            r["err"] = S6.Norm(uref)(u - uref)
            r["wall_cum_s"] = wall
            hits.append(hit)
            del uref
        rows.append(r)
        if not r["finite"]:
            status = "nonfinite"
            break
    if status == "ok":
        save_slice("SPLF|%s" % case, u, cx.gas, K)
    return {"status": status, "case": case, "T_over_h": K, "n_steps": n, "rows": rows, "hits": hits,
            "per_flow_step_traced": SPLIT_PER.get("per"), "per_flow_step_runtime": SPLIT_PER.get("ver"),
            "t_fheat_over_t_f_measured": SPLIT_PER.get("tfG_over_tf"),
            "wall_total_s": wall, "fcount_total": sum(r["fcount"] for r in rows), "t_f_ms": cx.t_f, "unit": cx.unit,
            "err_T_end": next((r.get("err") for r in rows[::-1] if r.get("hit_checkpoint") == K), None)}


# ------------------------------------------------------------------------------------------------ dispatch
def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        row = {"status": "OOM" if E.classify(ex) == "OOM" else "error:%s" % type(ex).__name__,
               "error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    if row is not None:
        row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def run_entry(eid):
    global CX
    if done(eid):
        return
    p = eid.split("|")
    kind, case = p[0], p[1]
    cs = PLAN[case]
    if kind in ("REF2", "RK3", "SPL", "SPLF", "RK3c", "SPLc", "SPLFc", "NEW", "NEWS2"):
        need = {"REF2": ["REF4"], "RK3": ["REF4", "REF2"], "RK3c": ["REF4", "REF2"]}.get(kind, ["REF4"])
        bad = [n for n in need if (load_row("%s|%s" % (n, case)) or {}).get("status") != "ok"]
        if bad:
            os.makedirs(ENT, exist_ok=True)
            json.dump({"entry_id": eid, "row": {"status": "not_run:reference_missing_or_failed:%s" % bad},
                       "finished_utc": _now()}, open(epath(eid), "w"))
            return
    _imports()
    log("start %s (job %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")))
    try:
        cx = WK.Ctx(cs["state"], cs["grid"])
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:500],
                    "traceback": traceback.format_exc()[-3000:]})
        return
    CX = cx
    if kind == "PROBE":
        row = guarded(run_probe, cx, case, p[2])
    elif kind == "TEST6":
        row = guarded(run_test6, cx, case)
    elif kind in ("REF4", "REF2"):
        row = guarded(run_ref, cx, case, "h" + kind[3])
    elif kind == "RK3":
        row = guarded(run_rk3, cx, case)
    elif kind == "RK3c":
        row = guarded(run_rk3c, cx, case)
    elif kind == "SPLc":
        row = guarded(run_split, cx, case, int(p[2][1:]))
    elif kind == "SPLFc":
        row = guarded(run_splitfree, cx, case)
    elif kind == "SPL":
        row = guarded(run_split, cx, case, int(p[2][1:]))
    elif kind == "SPLF":
        row = guarded(run_splitfree, cx, case)
    elif kind == "NEW":
        row = guarded(run_new, cx, case, int(p[2][1:]), p[3])
    elif kind == "NEWS2":
        row = guarded(run_new, cx, case, int(p[2][1:]), p[3], True)
    else:
        raise ValueError(eid)
    if row is None:
        return                                                  # checkpointed at the guard: the successor resumes
    row["sub"] = SUB
    write(eid, row, {"ctx": cx.ctx.get("env_short")})


def smoke_verdict():
    if not SUB.startswith("smoke"):
        return "not-smoke"
    why = []
    for case in SMOKE:
        E, full = entries(case)
        if not full:
            return "missing (probes)"
        for eid in E:
            row = load_row(eid)
            if row is None:
                return "missing %s" % eid
            st = row.get("status", "")
            if not (st == "ok" or st == "failed_step" or st.startswith("not_run:ladder")):
                why.append("%s status %s" % (eid, st))
                continue
            if eid.startswith("NEW"):
                ss = row["steps"]
                if not ss or not all(s.get("n_L_exact_prec", 0) > 0 for s in ss):
                    why.append("%s 6c" % eid)
                if st == "ok" and not any(s.get("err") is not None for s in ss):
                    why.append("%s no error recorded" % eid)
                if eid.endswith("|b") and not all(s["n_refresh"] == s["passes"] == s["n_clear"] for s in ss):
                    why.append("%s rebuild count" % eid)
                if eid.endswith("|a") and not all(s["n_refresh"] == 0 for s in ss):
                    why.append("%s rebuild in arm a" % eid)
                if PLAN[case]["kind"] == "heater" and len(ss) > 1 and not ss[-1].get("item5_applied"):
                    why.append("%s item 5 memory not carried" % eid)
            if eid.startswith("RK3") and not any(r.get("p_obs") is not None for r in row["rows"]):
                why.append("%s order" % eid)
            if eid.startswith("PROBE") and "tried" not in row:
                why.append("%s probe record" % eid)
    return "pass" if not why else "fail: " + "; ".join(why)


def smoke3_verdict():
    """Smoke of the repaired-S2 arm (weak heater 64^3, smoke2 plan): every NEWS2 entry recorded, status ok or a ruled
    failed step, the S2 log present with finite estimates, errors recorded when the march completed."""
    why = []
    for case, cs in SMOKE.items():
        if cs["kind"] != "heater":
            continue
        E, full = entries(case)
        s2 = [e for e in E if e.startswith("NEWS2")]
        if not full or not s2:
            return "missing"
        for eid in s2:
            row = load_row(eid)
            if row is None:
                return "missing %s" % eid
            st = row.get("status", "")
            if st not in ("ok", "failed_step"):
                why.append("%s status %s" % (eid, st))
                continue
            ss = row["steps"]
            if not ss or not all(s.get("s2_log") and s.get("e_raw_final") is not None and
                                 math.isfinite(s["e_raw_final"]) for s in ss):
                why.append("%s S2 log/estimate" % eid)
            if st == "ok" and not any(s.get("err") is not None for s in ss):
                why.append("%s no error" % eid)
            if not all(s["stop_fired"] in ("S2_0.1e_est", "S2_floor") + FAIL_KINDS for s in ss):
                why.append("%s clause names" % eid)
        rk = load_row("RK3c|%s" % case) or {}
        if rk.get("status") != "ok" or rk.get("f_calls_per_rk3_step_traced") != rk.get("f_calls_per_rk3_step_runtime"):
            why.append("RK3c counts (%s: traced %s, run time %s)" % (rk.get("status"), rk.get("f_calls_per_rk3_step_traced"),
                                                                 rk.get("f_calls_per_rk3_step_runtime")))
        for e in E:
            if e.startswith("SPLc") or e.startswith("SPLFc"):
                r = load_row(e) or {}
                st = r.get("status", "")
                if not (st == "ok" or st.startswith("not_run:ladder")):
                    why.append("%s status %s" % (e, st))
                elif st == "ok" and r.get("per_flow_step_traced") != {k: int(v) for k, v in (r.get("per_flow_step_runtime") or {}).items()}:
                    why.append("%s split counts traced %s vs run time %s" % (e, r.get("per_flow_step_traced"), r.get("per_flow_step_runtime")))
    return "pass" if not why else "fail: " + "; ".join(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--next")
    ap.add_argument("--remaining")
    ap.add_argument("--smoke-verdict", action="store_true")
    ap.add_argument("--smoke3-verdict", action="store_true")
    a = ap.parse_args()
    if a.next:
        print(next_entry(a.next).replace("|", "__"))
        return
    if a.remaining:
        print(remaining(a.remaining))
        return
    if a.smoke_verdict:
        print(smoke_verdict())
        return
    if a.smoke3_verdict:
        print(smoke3_verdict())
        return
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
