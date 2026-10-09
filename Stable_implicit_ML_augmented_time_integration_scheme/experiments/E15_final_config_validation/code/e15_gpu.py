"""E15 (spec/SPEC.md): validation run of the adopted final scheme configuration.  Imports jax only inside run_entry ->
Slurm GPU jobs only, NEVER the ORCD login node.
    python e15_gpu.py --next CASE        first unrecorded entry of the case (no jax)
    python e15_gpu.py --remaining CASE   unfinished entries (no jax; +1 while the plan is not written, +1 per unresolved gate)
    python e15_gpu.py --entry ID         run one entry (fresh process per entry; skipped if recorded)
    python e15_gpu.py --cases            case ids in priority order (no jax)
    python e15_gpu.py --smoke-verdict    pass | fail: ...  (E15_SUB=smoke)
Env: E15_SUB=smoke; E15_JOB_T0, E15_GUARD_S (default 18000 s); E15_RES (override of the results dir, laptop tests only).

Scheme under test = E12's configuration + the E1 stop (SPEC B1, B2):
  heaters: e10_reuse.StepR items {1,2,3,5}, tau_in 3e-2, 6c, chord at u_n   (E12 arm a)
  blast:   StepR items {1}, tau_in 3e-3, 6c, chord rebuilt every pass, kept space cleared   (E12 arm b)
  E1 stop (E14 replay rule, applied online): s_hat_k = rho_k/(1 - rho_k) d_k (rho_k = d_k/d_{k-1} < 0.9) <= 0.1 e_est,k,
  e_est = |(7/1440) dt^5 N^(4)| at u_k (raw); fail-safe = the ruled rule (1e-6; floor over passes <= 1e-3 |G0| accepts at
  10 floor, > 1e-3 fails; pass cap fails).
E8/E10/E12/E14 code is imported READ-ONLY; their in-memory output paths are redirected; nothing is written there.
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
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E15 = os.path.dirname(HERE)
EXP = os.path.dirname(E15)
E12_DIR = os.path.join(EXP, "E12_cheap_variant_decisive")
E12_CODE = os.path.join(E12_DIR, "code")
E14_CODE = os.path.join(EXP, "E14_solve_limit", "code")
E10_CODE = os.path.join(EXP, "E10_step_reuse", "code")
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
if E12_CODE not in sys.path:
    sys.path.insert(0, E12_CODE)
import e12_gpu as X  # noqa: E402  (pure python at import; jax only after X._imports())

SUB = os.environ.get("E15_SUB", "")
IS_SMOKE = SUB.startswith("smoke")
RES = os.environ.get("E15_RES") or (os.path.join(E15, "results", SUB) if SUB else os.path.join(E15, "results"))
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
SLICES = os.path.join(RES, "slices")
LOGS = os.path.join(E15, "logs")
POOL = "/orcd/pool/005/sanaamz/E15" + ("/" + SUB if SUB else "")
REFDIR = os.path.join(POOL, "ref")
CKPT = os.path.join(POOL, "ckpt")
E12_SUBDIR = "smoke2" if IS_SMOKE else ""
E12_RES = os.path.join(E12_DIR, "results", E12_SUBDIR) if E12_SUBDIR else os.path.join(E12_DIR, "results")
E12_REFDIR = "/orcd/pool/005/sanaamz/E12" + ("/" + E12_SUBDIR if E12_SUBDIR else "") + "/ref"

COST_L, COST_LK = 0.055, 0.012
NERR = 50
BIG = 1e300
TAUS = {"t6": 1e-6, "t10": 1e-10}
CONVERGED = ("E1", "S0_rel1e-6")
FAIL_KINDS = ("FAIL_floor_gt_1e-3", "cap_hit", "nonfinite", "nonfinite_before_solve")

CASES = {   # priority order (Run A first)
    "Q1a_128": {"state": "Q1a", "grid": 128, "kind": "heater", "arm": "a", "ladder": [10, 20, 50, 90, 100],
                "probe": True, "lock": [20, 90], "rk3c": False,
                "split": {"t10": [1, 2, 5, 10, 20, 50, 90, 100], "t6": [1, 2, 5]}, "splitfree": ["t10"]},
    "H1_128": {"state": "H1", "grid": 128, "kind": "heater", "arm": "a", "ladder": [10, 20, 50, 90, 450],
               "probe": True, "lock": [450], "rk3c": True,
               "split": {"t6": [1, 2, 5, 10, 20, 50, 90, 450], "t10": [1, 2, 5, 10, 20, 50, 90, 450]},
               "splitfree": ["t6", "t10"]},
    "B2_128": {"state": "B2", "grid": 128, "kind": "flow", "arm": "b", "ladder": [1, 2], "probe": False, "lock": [2],
               "rk3c": False, "split": {"t10": [1, 2, 5, 10]}, "splitfree": ["t10"]},      # split: user order 17:25
    "B2_64": {"state": "B2", "grid": 64, "kind": "flow", "arm": "b", "ladder": [1, 2], "probe": False, "lock": [],
              "rk3c": False, "split": {"t10": [1, 2, 3, 5]}, "splitfree": ["t10"]},       # split: user order 17:25
    "TGVr_128": {"state": "TGVr", "grid": 128, "kind": "flow", "arm": "a", "ladder": [2, 5, 10], "probe": True,
                 "lock": [], "rk3c": False, "split": {"t10": [1, 2, 5, 10, 20], "t6": [1]}, "splitfree": ["t10"]},
    # TGVr_128 new-scheme arm: user order ~17:35 (flow settings, chord frozen at u_n = E12 arm a, item 1, tau_in 3e-3)
}
SMOKE = {
    "Q1a_64": {"state": "Q1a", "grid": 64, "kind": "heater", "arm": "a", "ladder": [10], "probe": True, "lock": [10],
               "rk3c": True, "split": {"t10": [10], "t6": [10]}, "splitfree": ["t10"]},
    "B2_64": {"state": "B2", "grid": 64, "kind": "flow", "arm": "b", "ladder": [2], "probe": False, "lock": [2],
              "rk3c": False, "split": {"t10": [2]}, "splitfree": []},
}
PLAN = SMOKE if IS_SMOKE else CASES
PROBE_N = 2 if IS_SMOKE else 20
LOCK_N = 2 if IS_SMOKE else 10
ARM_DESC = {"a": "final config, chord at u_n (E12 arm a); heaters items 1+2+3+5, tau_in 3e-2; Taylor-Green item 1, "
                 "tau_in 3e-3; 6c, E1 stop",
            "c": "DIAGNOSTIC (heaters): final config with reuse item 2 OFF (items 1+3+5): true G every pass, E1 "
                 "contraction between consecutive true-residual iterates (as E14)",
            "b": "final config, blast: E12 arm b (chord rebuilt every pass, kept space cleared), item 1, tau_in 3e-3, "
                 "6c, E1 stop"}


def mt(M):
    return ("%g" % M).replace(".", "p")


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


def e12_row(eid):
    try:
        return json.load(open(os.path.join(E12_RES, "entries", eid.replace("|", "__") + ".json")))["row"]
    except Exception:
        return None


def e12_plan(case):
    try:
        return json.load(open(os.path.join(E12_RES, "plan_%s.json" % case)))
    except Exception:
        return None


def plan_path(case):
    return os.path.join(RES, "plan_%s.json" % case)


def get_plan(case):
    try:
        return json.load(open(plan_path(case)))
    except Exception:
        return None


def grid_values(case):
    g = X.grid_values()
    gmax = 2 * max(PLAN[case]["ladder"]) if IS_SMOKE else 1000
    return [x for x in g if x <= gmax]


def err_js(M, K, Cset):
    """Error intervals of a march at M: the j whose end j M lies on an E12 reference checkpoint, thinned to <= NERR
    plus the first and the last (SPEC B3)."""
    js = [j for j in range(1, K // M + 1) if (j * M) in Cset]
    if len(js) > NERR:
        s = int(math.ceil(len(js) / NERR))
        js = sorted(set(js[s - 1::s]) | {js[0], js[-1]})
    return js


def make_plan(case):
    cs = PLAN[case]
    e12p = e12_plan(case)
    if e12p is None:
        return None
    K, C = int(e12p["K"]), sorted(int(c) for c in e12p["C"])
    Cset = set(C)
    mobs = mrun = None
    if cs["probe"]:
        r = load_row("PROBE|%s|%s" % (case, cs["arm"]))
        if r is None:
            return None
        mobs = r.get("M_obs")
        if mobs:
            cand = [g for g in grid_values(case) if g <= mobs and K % g == 0]
            mrun = max(cand) if cand else None
    Ms_new = sorted(set(cs["ladder"]) | ({mrun} if mrun else set()))
    split = {t: sorted(set(v)) for t, v in cs["split"].items()}
    Ms_all = sorted(set(Ms_new) | set().union(*[set(v) for v in split.values()]) if split else set(Ms_new))
    for M in Ms_all:
        assert K % M == 0, (case, M, K)
    errj = {str(M): err_js(M, K, Cset) for M in Ms_all}
    W = sorted(set(j * M for M in Ms_new for j in range(1, K // M + 1)) | set(c for c in C if c <= K))   # RK3 rows
    p = {"case": case, "K": K, "C": C, "e12_plan_K": K, "M_obs": mobs, "M_run": mrun, "Ms_new": Ms_new,
         "split": split, "Ms_all": Ms_all, "err_intervals": errj, "W": W, "h_rk3_e12": None, "written_utc": _now()}
    os.makedirs(RES, exist_ok=True)
    tmp = plan_path(case) + ".tmp.%d" % os.getpid()
    json.dump(p, open(tmp, "w"), indent=1)
    os.replace(tmp, plan_path(case))
    return p


def refs_own(case):
    """True when REFCHK did not match: E15 computes and uses its own references."""
    r = load_row("REFCHK|%s" % case)
    return r is not None and r.get("status") != "matched"


def entries(case):
    """Ordered entry list.  Returns (list, n_unresolved): n_unresolved counts gates that can still add entries (the plan,
    REFCHK), so --remaining never reports 0 while gated work may still appear (E12 strong-heater incident rule)."""
    cs = PLAN[case]
    E, unresolved = [], 0
    if cs["probe"]:
        E.append("PROBE|%s|%s" % (case, cs["arm"]))
    E.append("REFCHK|%s" % case)
    p = get_plan(case)
    if p is not None and (p.get("split") != {t: sorted(set(v)) for t, v in cs["split"].items()}
                          or set(cs["ladder"]) - set(p.get("Ms_new") or [])):
        p = make_plan(case)                         # split list extended after the plan was written (user order 17:25)
    if p is None and all(done(e) for e in E if e.startswith("PROBE")):
        p = make_plan(case)
    if p is None:
        return E, 1
    if not done("REFCHK|%s" % case):
        unresolved += 1
    elif refs_own(case):
        E += ["REF4|%s" % case, "REF2|%s" % case]
    if cs["arm"]:
        E += ["NEW|%s|x%s|%s" % (case, mt(M), cs["arm"]) for M in p["Ms_new"]]
        E += ["LOCK|%s|x%s" % (case, mt(M)) for M in cs["lock"]]
        if cs["kind"] == "heater":                  # diagnostic arm c (item 2 off), coordinator decision 18:25 (SPEC E)
            E += ["LOCK|%s|x%s|c" % (case, mt(M)) for M in cs["lock"]]
            E += ["NEW|%s|x%s|c" % (case, mt(M)) for M in p["Ms_new"]]
    if cs["rk3c"]:
        E.append("RK3c|%s" % case)
    for t in ("t6", "t10"):
        E += ["SPLc|%s|x%s|%s" % (case, mt(M), t) for M in p["split"].get(t, [])]
        if t in cs["splitfree"]:
            E.append("SPLFc|%s|%s" % (case, t))
    return E, unresolved


def next_entry(case):
    E, _ = entries(case)
    for e in E:
        if not done(e):
            return e
    return ""


def remaining(case):
    E, unresolved = entries(case)
    return sum(0 if done(e) else 1 for e in E) + unresolved


def provenance():
    out = {}
    for d in (HERE, E12_CODE, E14_CODE, E10_CODE, E8_CODE):
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".json", ".slurm", ".sh")) and not f.startswith("."):
                out[os.path.relpath(os.path.join(d, f), EXP)] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------ E1 stop rule
CUR = {"st": None}


class E1Rule:
    """E1 stop with the ruled rule as fail-safe (SPEC B1).  Same interface as e8_step.S0Rule / e12 S0Ruling (StepR reads
    g0, rel, fac, floor, stall_pass and calls update(g) at every true-residual evaluation)."""
    FLOOR_MAX = 1e-3

    def __init__(self, g0, st):
        self.g0, self.st, self.fac, self.rel0 = float(g0), st, 10.0, 1e-6
        self.hist = [float(g0)]
        self.floor = None
        self.stall_pass = None
        self.log = []
        st._e1_rule = self
        e0 = st.s2_eest()
        self.e_last = e0 if (e0 is not None and math.isfinite(e0)) else None
        self.log.append({"pass": 0, "G": self.g0, "e_raw": e0, "e_guarded": self.guard(e0), "pass0_slope":
                         "item-5 extrapolated" if getattr(st, "_e1_extrap", False) else "true"})

    def guard(self, e):
        prev = list(self.st.e_hist[-3:])
        return max([e if (e is not None and math.isfinite(e)) else 0.0] + prev + [1e-7 * self.g0])

    def shat(self):
        ds = self.st._e1_d
        if len(ds) < 2 or not (ds[-2] > 0) or not math.isfinite(ds[-1]):
            return None, math.inf
        rho = ds[-1] / ds[-2]
        return rho, (rho / (1.0 - rho) * ds[-1] if rho < 0.9 else math.inf)

    @property
    def rel(self):
        """Read by StepR right after each inner solve (its item-2 linear threshold = rel g0).  Returns BIG when the E1
        test on the update norms passes with the latest estimate, so that the true residual is evaluated; else 1e-6."""
        rho, sh = self.shat()
        if self.e_last is not None and sh <= 0.1 * self.e_last:
            self.st._e1_forced.add(len(self.st._e1_d))
            return BIG
        return self.rel0

    def update(self, g):
        prev = self.hist[-1]
        self.hist.append(float(g))
        k = len(self.st._e1_d)
        if self.floor is None and math.isfinite(g) and math.isfinite(prev) and g >= 0.9 * prev:
            self.floor = float(min(x for x in self.hist[1:] if math.isfinite(x)))
            self.stall_pass = len(self.hist) - 1
        ok_floor = self.floor is not None and self.floor <= self.FLOOR_MAX * self.g0
        thr = max(self.rel0 * self.g0, self.fac * self.floor if ok_floor else 0.0)
        e = self.st.s2_eest() if math.isfinite(g) else None
        if e is not None and math.isfinite(e):
            self.e_last = e
        rho, sh = self.shat()
        rec = {"pass": k, "G": float(g), "G_over_G0": float(g) / self.g0 if self.g0 > 0 else None,
               "d": self.st._e1_d[-1] if self.st._e1_d else None, "rho": rho, "s_hat": sh, "e_raw": e,
               "e_guarded": self.guard(e), "floor": self.floor, "forced_by_E1": k in self.st._e1_forced}
        kind = None
        if math.isfinite(g):
            if e is not None and math.isfinite(e) and sh <= 0.1 * e:
                kind = "E1"
            elif g <= self.rel0 * self.g0:
                kind = "S0_rel1e-6"
            elif self.floor is not None:
                if ok_floor:
                    if g <= self.fac * self.floor:
                        kind = "S0_floor_passes"
                else:
                    kind = "FAIL_floor_gt_1e-3"
        rec["clause"] = kind
        self.log.append(rec)
        return (kind is not None), kind, thr


def rule_factory(g0):
    st = CUR["st"]
    if st is None:
        raise RuntimeError("E15: StepR asked for a stop rule outside a StepE15 run")
    return E1Rule(g0, st)


# ================================================================================================ jax part
def _imports():
    global np, P, C, S6, S8, WK, R, jax, jnp, f_, _n2, E, FM
    X._imports()                                           # E12 helpers (E10/E8 modules, x64 asserted, R.S8 shim)
    P, C, S6, S8, WK, R, jax, jnp, f_, _n2, E, FM = X.P, X.C, X.S6, X.S8, X.WK, X.R, X.jax, X.jnp, X.f_, X._n2, X.E, X.FM
    import numpy as np
    redirect()
    assert jax.config.read("jax_enable_x64"), "float64 mandatory"
    assert float(S8.EPS_C) == 1e-7, S8.EPS_C
    R.S8.S0Rule = rule_factory                             # StepR resolves S8.S0Rule through the shim installed by E12


def redirect():
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES, "e8_redirect_histories")),
                 ("STEPS_DIR", os.path.join(RES, "e8_redirect_steps")), ("ATTEMPTS_DIR", os.path.join(RES, "attempts")),
                 ("CLAIMS_DIR", os.path.join(RES, "claims")), ("LOGS_DIR", LOGS),
                 ("PROGRESS_LOG", os.path.join(LOGS, "e8_redirect.log")), ("REPORT_DIR", os.path.join(E15, "report")),
                 ("STOP_FILE", os.path.join(RES, "STOP"))):
        setattr(X.P, k, v)                                 # in-memory redirect: no E8 file is written
    for k, v in (("RES", RES), ("ENT", ENT), ("STEPS", STEPS), ("SLICES", SLICES), ("LOGS", LOGS), ("POOL", POOL),
                 ("REFDIR", REFDIR), ("CKPT", CKPT)):
        setattr(X, k, v)                                   # E12 module globals -> E15 (nothing is written into E12)


def jtime():
    return time.time() - float(os.environ.get("E15_JOB_T0", time.time()))


def guard_hit():
    return jtime() > float(os.environ.get("E15_GUARD_S", "18000"))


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


def ref_path(case, tag, c, own=None):
    own = refs_own(case) if own is None else own
    d = REFDIR if own else E12_REFDIR
    return os.path.join(d, case, "%s_%06d.npy" % (tag, c))


def save_ref(case, tag, c, u):
    d = os.path.join(REFDIR, case)
    os.makedirs(d, exist_ok=True)
    a = np.asarray(u)
    assert a.dtype == np.float64, a.dtype
    p = os.path.join(d, "%s_%06d.npy" % (tag, c))
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, a)
    os.replace(tmp, p)


def load_ref(case, tag, c, shape):
    a = np.load(ref_path(case, tag, c))
    assert a.dtype == np.float64 and a.shape == tuple(shape), (a.dtype, a.shape)
    return jnp.asarray(a)


def d1_rows(case):
    src = load_row("REF2|%s" % case) if refs_own(case) else e12_row("REF2|%s" % case)
    return {r["c"]: r for r in (src or {}).get("rows", [])}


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
    arr = {k: np.asarray(v) for k, v in arrays.items()}
    for k, a in arr.items():
        assert a.dtype == np.float64, (k, a.dtype)
    np.savez(os.path.join(d, "arr.tmp.npz"), **arr)
    os.replace(os.path.join(d, "arr.tmp.npz"), os.path.join(d, "arr.npz"))
    atomic_json(os.path.join(d, "meta.json"), dict(meta, job=os.environ.get("SLURM_JOB_ID"), saved_utc=_now()))
    log("%s checkpointed (%s)" % (eid, {k: v for k, v in meta.items() if k in ("next_j", "prev", "k_next")}))


def ck_load(eid):
    d = ckdir(eid)
    if not os.path.exists(os.path.join(d, "meta.json")):
        return None, None
    z = np.load(os.path.join(d, "arr.npz"))
    return {k: z[k] for k in z.files}, json.load(open(os.path.join(d, "meta.json")))


def phys3(u):
    ph = S6.phys(u, *X.CX.gas)
    return {k: ph[k] for k in ("min_rho", "argmin_rho", "min_p", "argmin_p", "min_T", "argmin_T")}


# ------------------------------------------------------------------------------------------------ step class
def make_e15_class(case, arm):
    """E12 arm class (a: StepR with 6c; b: + chord rebuild every pass) -> E12 make_s2_class (e_est machinery with cached
    history L products) -> StepE15: records the update norm d_k of every pass (GCRO wrapper), routes S8.S0Rule to the E1
    rule, and times the uncounted diagnostics (subtracted from the wall)."""
    classes, cap, _MH = X.make_step_classes(case)
    S2c = X.make_s2_class(classes[arm])

    class StepE15(S2c):
        e_hist = ()

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._e1_d = []
            self._e1_forced = set()
            self._e1_rule = None
            self.t_diag = 0.0

        def geval_diag(self, *a, **k):
            t1 = time.perf_counter()
            out = super().geval_diag(*a, **k)
            S8._sync_tree(out[0])
            self.t_diag += time.perf_counter() - t1
            return out

        def geval_extrap(self, *a, **k):
            self._e1_extrap = True
            return super().geval_extrap(*a, **k)

        def run(self, mem=None):
            me = self
            base = R.GCRO

            class GCROD(base):
                def solve(self, b, kept):
                    out = base.solve(self, b, kept)
                    d = out[0] / me.norm.w
                    me._e1_d.append(float(me.norm(d)))
                    return out
            R.GCRO = GCROD
            CUR["st"] = self
            try:
                return super().run(mem)
            finally:
                R.GCRO = base
                CUR["st"] = None

        @property
        def e1_log(self):
            return self._e1_rule.log if self._e1_rule is not None else []
    return StepE15, cap


def e1_fields(st, rec):
    lg = st.e1_log
    last = lg[-1] if lg else {}
    rec["e1_log"] = lg
    rec["d_per_pass"] = list(st._e1_d)
    rec["e_raw_final"] = last.get("e_raw")
    rec["e_guarded_final"] = last.get("e_guarded")
    rec["s_hat_final"] = last.get("s_hat")
    rec["n_true_forced_by_E1"] = len(st._e1_forced)
    rec["e1_history_L_extra"] = st.s2_extra_L
    rec["t_diag_s"] = st.t_diag
    return rec


def run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm):
    cap["mh"] = None
    t1 = time.perf_counter()
    st = cls(cx, hist, dt, cfg, vcfg)
    st.e_hist = list(e_hist)
    u, fu, q, info, mo = st.run(mem)
    S6.sync(u)
    wall_raw = time.perf_counter() - t1
    rec = X.step_record(j, M, info, st, cap, wall_raw - st.t_diag, arm)
    rec["wall_raw_s"] = wall_raw
    rec["converged_clause"] = rec["stop_fired"] in CONVERGED
    e1_fields(st, rec)
    return u, fu, q, info, mo, rec, st


# ------------------------------------------------------------------------------------------------ new-scheme march
def arm_conf(case, arm):
    """Arm a/b = the adopted configuration (E12 CONF per kind).  Arm c (heaters, diagnostic, SPEC Part E) = arm a with
    reuse item 2 OFF (items 1+3+5): the true G is evaluated at every pass, so E1's contraction ratio is formed between
    consecutive true-residual iterates, as in E14."""
    conf = dict(X.CONF[PLAN[case]["kind"]])
    if arm == "c":
        conf.update(items=(1, 3, 5), e10_variant="V135")
    return conf


def class_arm(arm):
    return "a" if arm == "c" else arm


def march15(cx, case, M, eid, nint, err=None, probe=False, arm=None):
    cs = PLAN[case]
    arm = arm or cs["arm"]
    conf = arm_conf(case, arm)
    h, u0 = cx.S.h_rk3, cx.S.u
    assert u0.dtype == jnp.float64
    cls, cap = make_e15_class(case, class_arm(arm))
    cfg = P.cfg(P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    dt = M * h
    arrs, meta = (None, None) if probe else ck_load(eid)
    e_hist = []
    if arrs is not None:
        hist = {k: jnp.asarray(v) for k, v in arrs.items() if k in ("un2", "fn2", "un1", "fn1", "un", "fn")}
        mem = {"q": [arrs["q0"], arrs["q1"]]} if "q0" in arrs else ({"q": [arrs["q1"]]} if "q1" in arrs else {})
        j0, start, e_hist = int(meta["next_j"]), meta["start"], list(meta.get("e_hist") or [])
        log("%s resumed at interval %d" % (eid, j0))
    else:
        fC_, fG_ = X.counted_rhs(cx)
        rk3s = X.build_rk3(fC_, fG_)
        per, _ = X.per_call_counts(rk3s, u0, h)                  # warm-up of the start interval's kernels, discarded
        S6.sync(cx.start_hist(u0, u0)["Jfn"])
        t1 = time.perf_counter()
        un = u0
        for _ in range(M):
            un = rk3s(un, h)
        un = S6.sync(un)
        w_rk3 = time.perf_counter() - t1
        t1 = time.perf_counter()
        hist = cx.start_hist(u0, un)
        S6.sync(hist["Jfn"])
        w_hist = time.perf_counter() - t1
        mem = X.init_mem(conf["items"], hist)
        start = {"wall_rk3_s": w_rk3, "wall_hist_s": w_hist, "f_calls_rk3": M * per["fC"], "f_calls_hist": 3,
                 "fcount_start": M * per["fC"] + 3}
        if err is not None and 1 in err:
            uref = load_ref(case, "h4", M, un.shape)
            start["err"] = S6.Norm(uref)(un - uref)
            del uref
        j0 = 2
    t1 = time.perf_counter()
    w_ = cls(cx, hist, dt, cfg, vcfg)                              # untimed warm-up step (compilation), discarded
    w_.e_hist = list(e_hist)
    w_.run(dict(mem))
    del w_
    warm = time.perf_counter() - t1
    gc.collect()
    steps = []
    if arrs is not None:
        sd = os.path.join(STEPS, eid.replace("|", "__"))
        steps = [json.load(open(os.path.join(sd, "step_%05d.json" % j))) for j in range(2, j0)]
    status = "ok"
    n_notconv = sum(1 for s in steps if not s.get("converged_clause"))
    for j in range(j0, nint + 1):
        if not probe and guard_hit():
            a = {k: v for k, v in hist.items() if k in ("un2", "fn2", "un1", "fn1", "un", "fn")}
            q = mem.get("q") or []
            if len(q) == 2:
                a["q0"], a["q1"] = q
            elif len(q) == 1:
                a["q1"] = q[0]
            ck_save(eid, a, {"next_j": j, "start": start, "e_hist": e_hist})
            return None
        u, fu, q, info, mo, rec, st = run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm)
        fin = finite(u) and info["status"] != "nonfinite"
        rec["finite"] = fin
        if not fin:
            rec["failed"], rec["fail_reason"] = True, rec["fail_reason"] or "non-finite iterate"
        if fin:
            rec["phys"] = phys3(u)
            rec["E4"] = WK.e4_pr(u, *cx.gas)
            if err is not None and j in err:
                uref = load_ref(case, "h4", j * M, u.shape)
                rec["err"] = S6.Norm(uref)(u - uref)
                del uref
        if not probe:
            write_step(eid, j, rec)
        steps.append(rec)
        log("%s j=%d %s passes=%d G/G0=%.3g e_raw=%s s_hat=%s err=%s wall=%.2fs fail=%s" % (
            eid, j, rec["stop_fired"], rec["passes"], rec.get("G_final_over_G0") or float("nan"), rec["e_raw_final"],
            rec["s_hat_final"], rec.get("err"), rec["wall_s"], rec["failed"]))
        if not rec["converged_clause"]:
            n_notconv += 1
        if rec["failed"]:
            status = "failed_step"
            if not probe:
                save_slice(eid + "|lastgood", hist["un"], cx.gas, (j - 1) * M, {"interval": j - 1})
            break
        mem = mo
        if rec.get("e_raw_final") is not None and math.isfinite(rec["e_raw_final"]):
            e_hist = (e_hist + [float(rec["e_raw_final"])])[-3:]
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u, "fn": fu}
        if j == nint and not probe:
            save_slice(eid, u, cx.gas, j * M)
        del st, q, info
        gc.collect()
        if probe and n_notconv > int(0.1 * (nint - 1)):
            status = "probe_stopped_criterion_unreachable"
            break
    stops = {}
    for s in steps:
        stops[s["stop_fired"]] = stops.get(s["stop_fired"], 0) + 1
    return {"status": status, "case": case, "M": M, "dt": dt, "h_rk3": h, "dx": [float(x) for x in cx.ops.sc.dx],
            "t0": cx.S.t, "arm": arm, "arm_desc": ARM_DESC[arm],
            "conf": {k: (list(v) if isinstance(v, tuple) else v) for k, v in conf.items()}, "cfg": cfg,
            "n_intervals": nint, "n_steps_planned": nint - 1, "n_steps_done": len(steps), "start": start,
            "resumed": arrs is not None, "warmup_s": warm, "steps": steps, "stops": stops,
            "failed_at_interval": next((s["j"] for s in steps if s["failed"]), None),
            "fail_reason": next((s["fail_reason"] for s in steps if s["failed"]), None),
            "n_E1": sum(1 for s in steps if s["stop_fired"] == "E1"),
            "n_1e6": sum(1 for s in steps if s["stop_fired"] == "S0_rel1e-6"),
            "n_floor_accept": sum(1 for s in steps if s["stop_fired"] == "S0_floor_passes"),
            "n_capped": sum(1 for s in steps if s["capped"]), "t_f_ms": cx.t_f, "unit": cx.unit,
            "rk3_fcount_per_step": 3.0 * M, "peak_mem_GB": (E.peak_bytes() or 0) / 1e9}


def run_new(cx, case, M, arm=None):
    p = get_plan(case)
    K = p["K"]
    arm = arm or PLAN[case]["arm"]
    eid = "NEW|%s|x%s|%s" % (case, mt(M), arm)
    return march15(cx, case, M, eid, K // M, err=set(p["err_intervals"][str(M)]), arm=arm)


def run_probe(cx, case, arm):
    """E12 bisection (grid, start at the ladder max, double / halve / bisect); pass = no failed step and >= 90 % of the
    steps by a converged clause (E1 or 1e-6)."""
    eid = "PROBE|%s|%s" % (case, arm)
    sp = os.path.join(RES, "probe_state", eid.replace("|", "__") + ".json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"tried": {}}
    tried = st["tried"]
    gv = grid_values(case)
    cs = PLAN[case]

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
        row = march15(cx, case, M, eid + "|x%s" % mt(M), PROBE_N + 1, probe=True)
        ss = row["steps"]
        nconv = sum(1 for s in ss if s["converged_clause"])
        ok = (len(ss) == PROBE_N and not any(s["failed"] for s in ss) and nconv >= math.ceil(0.9 * PROBE_N))
        tried[str(M)] = {"pass": bool(ok), "n_steps": len(ss), "n_converged": nconv, "stops": row["stops"],
                         "failed_at_interval": row["failed_at_interval"], "fail_reason": row["fail_reason"],
                         "status": row["status"], "wall_s": time.perf_counter() - t1,
                         "inner_cap_hits": sum(s["inner_cap_hits"] for s in ss),
                         "fcount_mean": float(np.mean([s["fcount"] for s in ss])) if ss else None,
                         "wall_mean_s": float(np.mean([s["wall_s"] for s in ss])) if ss else None,
                         "steps": [{k: s.get(k) for k in ("j", "stop_fired", "passes", "inner_its_per_pass",
                                                          "G_final_over_G0", "floor_over_G0", "failed", "fcount",
                                                          "wall_s", "e_raw_final", "s_hat_final")} for s in ss]}
        atomic_json(sp, st)
        log("%s M=%d pass=%s (%d steps, %d converged, %s)" % (eid, M, ok, len(ss), nconv, row["status"]))
        gc.collect()
    P_ = sorted(int(m) for m in tried if passed(int(m)))
    return {"status": "ok", "case": case, "arm": arm, "M_obs": max(P_) if P_ else None, "tried": tried,
            "criterion": "no failed step and >= 90%% of %d steps by a converged clause (E1 or 1e-6)" % PROBE_N,
            "grid": gv, "t_f_ms": cx.t_f, "unit": cx.unit}


# ------------------------------------------------------------------------------------------------ reference re-use check
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def run_refchk(cx, case):
    e12p = e12_plan(case)
    C = sorted(int(c) for c in e12p["C"])
    c1 = C[0]
    h, u0 = cx.S.h_rk3, cx.S.u
    r4 = e12_row("REF4|%s" % case) or {}
    out = {"case": case, "K": e12p["K"], "c_checked": c1, "h_rk3": h, "t0": cx.S.t,
           "e12_h_rk3": r4.get("h_rk3"), "e12_t0": r4.get("t0"), "e12_ref_dir": E12_REFDIR, "checks": {}}
    ok = (r4.get("status") == "ok" and (e12_row("REF2|%s" % case) or {}).get("status") == "ok"
          and r4.get("h_rk3") == h and r4.get("t0") == cx.S.t)
    for tag, nsub in (("h4", 4), ("h2", 2)):
        S6.sync(cx.rk3(u0, h / nsub))
        u = np.asarray(cx.march_rk3(u0, c1 * nsub, h / nsub))
        assert u.dtype == np.float64
        pth = ref_path(case, tag, c1, own=False)
        if not os.path.exists(pth):
            out["checks"][tag] = {"missing": pth}
            ok = False
            continue
        b = np.load(pth)
        bit = bool(u.shape == b.shape and u.dtype == b.dtype and u.tobytes() == b.tobytes())
        rel = [float(np.max(np.abs(u[i] - b[i])) / max(float(np.max(np.abs(b[i]))), 1e-300)) for i in range(u.shape[0])]
        out["checks"][tag] = {"bitwise_equal": bit, "max_rel_diff_per_field": rel,
                              "sha256_recomputed_array": hashlib.sha256(u.tobytes()).hexdigest(),
                              "sha256_stored_array": hashlib.sha256(b.tobytes()).hexdigest()}
        if not (bit or max(rel) <= 1e-12):
            ok = False
    man, missing = {}, []
    for c in C:
        for tag in ("h4", "h2"):
            pth = ref_path(case, tag, c, own=False)
            if os.path.exists(pth):
                man["%s_%06d" % (tag, c)] = sha_file(pth)
            else:
                missing.append("%s_%06d" % (tag, c))
    out["manifest_sha256"] = man
    out["missing"] = missing
    if missing:
        ok = False
    out["status"] = "matched" if ok else "mismatch"
    return out


def run_ref(cx, case, tag):
    """Fallback only (REFCHK mismatch): E15's own reference at the E12 checkpoints (E12 run_ref logic)."""
    p = get_plan(case)
    h, K = cx.S.h_rk3, p["K"]
    nsub = {"h4": 4, "h2": 2}[tag]
    eid = "REF%s|%s" % (tag[1], case)
    u0 = cx.S.u
    arrs, meta = ck_load(eid)
    if arrs is not None:
        u, prev, rows = jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"]
    else:
        u, prev, rows = u0, 0, []
    S6.sync(cx.rk3(u0, h / nsub))
    for c in p["C"]:
        if c <= prev:
            continue
        if guard_hit():
            ck_save(eid, {"u": u}, {"prev": prev, "rows": WK._py(rows)})
            return None
        t1 = time.perf_counter()
        u = cx.march_rk3(u, (c - prev) * nsub, h / nsub)
        r = {"c": c, "wall_s": time.perf_counter() - t1, "finite": finite(u)}
        if r["finite"]:
            save_ref(case, tag, c, u)
            if tag == "h2":
                u4 = jnp.asarray(np.load(os.path.join(REFDIR, case, "h4_%06d.npy" % c)))
                r["d1"] = S6.Norm(u4)(u - u4)
                del u4
        rows.append(r)
        prev = c
        if not r["finite"]:
            return {"status": "nonfinite", "case": case, "tag": tag, "rows": rows}
    return {"status": "ok", "case": case, "tag": tag, "h_rk3": h, "t0": cx.S.t, "K": K, "rows": rows, "t_f_ms": cx.t_f}


# ------------------------------------------------------------------------------------------------ RK3 (Run B)
def run_rk3c(cx, case):
    """E12 run_rk3c logic with the E15 plan: RK3 at h_RK3, instrumented f counter (traced per call, verified at run
    time), wall per interval end of every M (sync before every timer stop, after a warm-up), errors / observed order at
    the reference checkpoints."""
    p = get_plan(case)
    h, K, u0 = cx.S.h_rk3, p["K"], cx.S.u
    Cset = set(p["C"])
    W = p["W"]
    r2 = d1_rows(case)
    eid = "RK3c|%s" % case
    fC, fG = X.counted_rhs(cx)
    rk3 = X.build_rk3(fC, fG)
    per, _ = X.per_call_counts(rk3, u0, h)
    S6.sync(rk3(u0, h))
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, h))
    arrs, meta = ck_load(eid)
    if arrs is not None:
        u, prev, rows, ncall, cum = (jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], int(meta["ncall"]),
                                     float(meta["cum"]))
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
    return {"status": status, "case": case, "h_rk3": h, "K": K, "dx": [float(x) for x in cx.ops.sc.dx], "t0": cx.S.t,
            "rows": rows, "t_f_ms": cx.t_f, "unit": cx.unit,
            "f_calls_per_rk3_step_traced": per["fC"], "fheat_calls_per_rk3_step_traced": per["fG"],
            "f_calls_per_rk3_step_runtime": ver["fC"], "fheat_calls_per_rk3_step_runtime": ver["fG"],
            "wall_per_rk3_step_s": wps, "wall_per_rk3_step_over_t_f": wps * 1e3 / cx.t_f}


# ------------------------------------------------------------------------------------------------ split (Runs B, C)
SPC = {"cond": 0, "dt_ac": 0, "rk3f": 0}
SPLIT_PER = {}


def split_tools(cx, tau):
    """E8 e8_worker.run_SPLIT building blocks as copied verbatim in E12 (rk3f, cond, dt_ac), CFL 0.9; the conduction
    CG tolerance tau is the only parameter (E12: 1e-6 fixed)."""
    ops = cx.ops
    g, R_ = cx.gas
    fC, fG = X.counted_rhs(cx)
    rk3f = X.build_rk3f(fC, fG)
    gs = 1.0 - 1.0 / math.sqrt(2.0)
    dxm = min(ops.sc.dx)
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


def split_substep(rk3f, cond, u, dt):
    u = cond(u, 0.5 * dt)
    SPC["rk3f"] += 1
    u = rk3f(u, dt)
    return S6.sync(cond(u, 0.5 * dt))


def split_fcount(nsub, cg_list):
    per = SPLIT_PER["per"]
    return nsub * per["fC"] + nsub * per["fG"] * SPLIT_PER["tfG_over_tf"] + COST_LK * sum(i + 1 for i in cg_list)


def split_counts(nsub, cg_list):
    per = SPLIT_PER["per"]
    return {"f_calls": nsub * per["fC"], "fheat_calls": nsub * per["fG"], "cg_solves": len(cg_list),
            "cg_its": sum(cg_list), "Lk_apps": sum(i + 1 for i in cg_list)}


def split_warm(cx, rk3f, cond, dt_ac, u0, h):
    per, _ = X.per_call_counts(rk3f, u0, 0.1 * h)
    split_substep(rk3f, cond, u0, 0.1 * h)
    dt_ac(u0)
    ver = X.verify_runtime_counts(cx, X.build_rk3f, (u0, 0.1 * h))
    SPLIT_PER.update(per=per, ver=ver, tfG_over_tf=cx.unit["t_fG_ms"] / cx.t_f)
    for k in SPC:
        SPC[k] = 0


SPLIT_METHOD = ("Strang: conduction dt/2 (SDIRK2 L-stable, gamma = 1 - 1/sqrt2, energy row, rho and m frozen, kappa "
                "frozen at the substep start, Jacobi-CG to tau_CG per stage) - RK3 on f - f_heat - conduction dt/2")


def run_split(cx, case, M, tt):
    tau = TAUS[tt]
    p = get_plan(case)
    h, u0, K = cx.S.h_rk3, cx.S.u, p["K"]
    errj = set(p["err_intervals"][str(M)])
    rk3f, cond, dt_ac, cg_its = split_tools(cx, tau)
    T_int = M * h
    d0 = dt_ac(u0)
    if T_int > d0:
        return {"status": "not_run:ladder_step_exceeds_split_max", "case": case, "M": M, "dt": T_int, "tau_cg": tau,
                "dt_max_at_t0": d0, "dt_max_at_t0_over_h": d0 / h, "t_f_ms": cx.t_f}
    split_warm(cx, rk3f, cond, dt_ac, u0, h)
    cg_its.clear()
    eid = "SPLc|%s|x%s|%s" % (case, mt(M), tt)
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
        r = {"j": j, "c": c, "x": x, "n_substeps": nsub, "n_substeps_planned": n0, "regrid": regrid, "wall_s": wall,
             "cg_its": cg_its[i0:], "fcount": split_fcount(nsub, cg_its[i0:]), "finite": finite(u),
             "counts": dict(split_counts(nsub, cg_its[i0:]), dt_computations=SPC["dt_ac"] - spc0["dt_ac"],
                            conduction_half_steps=SPC["cond"] - spc0["cond"], flow_steps=SPC["rk3f"] - spc0["rk3f"])}
        if r["finite"] and j in errj:
            uref = load_ref(case, "h4", c, u.shape)
            r["err"] = S6.Norm(uref)(u - uref)
            r["phys"] = phys3(u)
            del uref
        rows.append(r)
        if not r["finite"]:
            status = "nonfinite"
            break
        if c == K:
            save_slice(eid, u, cx.gas, c)
    return {"status": status, "case": case, "M": M, "dt": T_int, "h_rk3": h, "tau_cg": tau, "t0": cx.S.t,
            "dx": [float(x) for x in cx.ops.sc.dx], "dt_max_at_t0_over_h": d0 / h,
            "per_flow_step_traced": SPLIT_PER.get("per"), "per_flow_step_runtime": SPLIT_PER.get("ver"),
            "t_fheat_over_t_f_measured": SPLIT_PER.get("tfG_over_tf"), "rows": rows,
            "any_x_above_1": any(r["x"] > 1 + 1e-12 for r in rows), "t_f_ms": cx.t_f, "unit": cx.unit,
            "method": SPLIT_METHOD.replace("tau_CG", "tau_CG = %g" % tau)}


def run_splitfree(cx, case, tt):
    tau = TAUS[tt]
    p = get_plan(case)
    h, u0, K = cx.S.h_rk3, cx.S.u, p["K"]
    rk3f, cond, dt_ac, cg_its = split_tools(cx, tau)
    split_warm(cx, rk3f, cond, dt_ac, u0, h)
    cg_its.clear()
    T = K * h
    cset = {c: c * h for c in p["C"]}
    u, t, n, rows, status, wall, hits = u0, 0.0, 0, [], "ok", 0.0, []
    while t < T * (1 - 1e-14):
        if guard_hit():
            return None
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
        save_slice("SPLFc|%s|%s" % (case, tt), u, cx.gas, K)
    return {"status": status, "case": case, "T_over_h": K, "tau_cg": tau, "n_steps": n, "rows": rows, "hits": hits,
            "per_flow_step_traced": SPLIT_PER.get("per"), "per_flow_step_runtime": SPLIT_PER.get("ver"),
            "t_fheat_over_t_f_measured": SPLIT_PER.get("tfG_over_tf"), "wall_total_s": wall,
            "fcount_total": sum(r["fcount"] for r in rows), "t_f_ms": cx.t_f, "unit": cx.unit,
            "err_T_end": next((r.get("err") for r in rows[::-1] if r.get("hit_checkpoint") == K), None),
            "method": SPLIT_METHOD.replace("tau_CG", "tau_CG = %g" % tau)}


# ------------------------------------------------------------------------------------------------ answer check (Run D)
def run_lock(cx, case, M, arm=None):
    """Lockstep (E14 design): every step starts from the history carried by the tight answer (E14 code, arm T).  The
    final-config step runs from the same history; criterion |u - u_tight| <= 0.1 x one-step error (RK3 h/2)."""
    if E14_CODE not in sys.path:
        sys.path.append(E14_CODE)
    import e14_gpu as T14
    T14._imports()                                    # E14 globals (redirects E8 paths to E14 in memory) ...
    redirect()                                        # ... re-redirected to E15 at once; nothing is written by E14 code
    R.S8.S0Rule = rule_factory
    cs = PLAN[case]
    heater = cs["kind"] == "heater"
    arm = arm or cs["arm"]
    conf = arm_conf(case, arm)
    T14.ITEMS["cur"] = (1, 3) if heater else (1,)      # E14's tight-solve items per kind
    StepE14 = T14.make_step_class()
    cls, cap = make_e15_class(case, class_arm(arm))   # after T14._imports (it re-installs 6c)
    cfg = P.cfg(P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    eid = "LOCK|%s|x%s" % (case, mt(M)) + ("|%s" % arm if arm != cs["arm"] else "")
    arrs, meta = ck_load(eid)
    e_hist, qh = [], []
    if arrs is None:
        hist = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
        k0 = 1
        if heater:
            qh = [hist["Jfn"]]
    else:
        hist = {k: jnp.asarray(v) for k, v in arrs.items() if k in ("un2", "fn2", "un1", "fn1", "un", "fn", "Jfn")}
        qh = [jnp.asarray(arrs[k]) for k in ("q0", "q1") if k in arrs]
        k0, e_hist = int(meta["k_next"]), list(meta.get("e_hist") or [])
        log("%s resumed at step %d" % (eid, k0))
    t1 = time.perf_counter()
    w_ = cls(cx, hist, dt, cfg, vcfg)                 # warm-up (compilation), discarded
    w_.e_hist = list(e_hist)
    w_.run({"q": [np.asarray(x) for x in qh[-2:]]} if (heater and qh) else {})
    del w_
    StepE14(cx, hist, dt, cfg, None).run_arm("T", cap=1)
    S6.sync(cx.march_rk3(hist["un"], 1, hs / 2))
    warm = time.perf_counter() - t1
    gc.collect()
    out_steps = []
    sd = os.path.join(STEPS, eid.replace("|", "__"))
    for k in range(1, k0):
        out_steps.append(json.load(open(os.path.join(sd, "step_%05d.json" % k))))
    status = "ok"
    for k in range(k0, LOCK_N + 1):
        if guard_hit():
            a = {kk: v for kk, v in hist.items()}
            for i, q in enumerate(qh[-2:]):
                a["q%d" % (i if len(qh[-2:]) == 2 else 1)] = q
            ck_save(eid, a, {"k_next": k, "e_hist": e_hist})
            return None
        un = hist["un"]
        nrm = S6.Norm(un)
        uref1 = cx.march_rk3(un, ns, hs)
        uref2 = cx.march_rk3(un, 2 * ns, hs / 2)
        rk3_self = nrm(uref1 - uref2) * 8.0 / 7.0
        rec = {"step": k, "M": M, "dt": dt, "rk3_self_err_est": rk3_self}
        T = StepE14(cx, hist, dt, cfg, None).run_arm("T")
        u_t = T["u"]
        if not finite(u_t):
            rec["tight"] = T14.strip(T)
            rec["status"] = "tight_nonfinite"
            write_step(eid, k, rec)
            out_steps.append(rec)
            status = "tight_nonfinite"
            break
        err_t = nrm(u_t - uref2)
        rec["one_step_err"] = err_t
        rec["tight"] = {kk: T.get(kk) for kk in ("stop", "reached_1e-9", "best_pass", "G_final_true_over_G0", "cost")}
        rec["tight"]["n_passes"] = T["phases"][0]["n_passes"] if T.get("phases") else None
        if k in (1, 2):
            T2 = StepE14(cx, hist, dt, cfg, None).run_arm("T")
            sp = nrm(T2["u"] - u_t) if finite(T2["u"]) else None
            rec["tight_repeat"] = {"stop": T2["stop"], "best_pass": T2["best_pass"],
                                   "G_final_true_over_G0": T2["G_final_true_over_G0"], "diff": sp,
                                   "diff_over_one_step_err": sp / err_t if (sp is not None and err_t > 0) else None}
            del T2
            gc.collect()
        mem = {"q": [np.asarray(x) for x in qh[-2:]]} if (heater and qh) else {}
        u, fu, q, info, mo, srec, st = run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, k, M, arm)
        fin = finite(u) and info["status"] != "nonfinite"
        srec["finite"] = fin
        if fin:
            srec["one_step_err"] = nrm(u - uref2)
            srec["diff_tight"] = nrm(u - u_t)
            srec["answer_ratio"] = srec["diff_tight"] / err_t if err_t > 0 else None
            srec["answer_pass"] = bool(srec["answer_ratio"] is not None and srec["answer_ratio"] <= 0.1)
        rec["final_config"] = srec
        if fin and srec.get("e_raw_final") is not None and math.isfinite(srec["e_raw_final"]) and not srec["failed"]:
            e_hist = (e_hist + [float(srec["e_raw_final"])])[-3:]
        write_step(eid, k, rec)
        out_steps.append(rec)
        log("%s step %d: tight %s best %s G %.1e err %.2e | final %s passes %d ratio %s" % (
            eid, k, T["stop"], T["best_pass"], T["G_final_true_over_G0"], err_t, srec["stop_fired"], srec["passes"],
            srec.get("answer_ratio")))
        if heater:
            qh = (qh + [T["Gd"]["Jfu"]])[-2:]
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u_t, "fn": T["fu"]}
        del T, st, q, info, uref1, uref2
        gc.collect()
    ratios = [s["final_config"].get("answer_ratio") for s in out_steps if s.get("final_config")]
    ratios = [x for x in ratios if x is not None]
    spreads = [s["tight_repeat"]["diff_over_one_step_err"] for s in out_steps if s.get("tight_repeat")
               and s["tight_repeat"].get("diff_over_one_step_err") is not None]
    return {"status": status, "case": case, "M": M, "dt": dt, "h_rk3": h, "nsteps": LOCK_N, "warmup_s": warm,
            "arm": arm, "arm_desc": ARM_DESC[arm], "tight_items": list(T14.ITEMS["cur"]),
            "tight": {"rel": T14.TIGHT_REL, "cap": T14.TIGHT_CAP, "stall": T14.TIGHT_STALL},
            "steps": out_steps, "n_pass": sum(1 for s in out_steps if (s.get("final_config") or {}).get("answer_pass")),
            "ratio_min": min(ratios) if ratios else None, "ratio_median": float(np.median(ratios)) if ratios else None,
            "ratio_max": max(ratios) if ratios else None, "tight_spread_max": max(spreads) if spreads else None,
            "judgeable": bool(spreads) and max(spreads) <= 0.1, "t_f_ms": cx.t_f, "unit": cx.unit}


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
    if done(eid):
        return
    p = eid.split("|")
    kind, case = p[0], p[1]
    cs = PLAN[case]
    if kind in ("NEW", "LOCK", "RK3c", "SPLc", "SPLFc"):
        rc = load_row("REFCHK|%s" % case) or {}
        bad = rc.get("status") is None
        if refs_own(case):
            bad = bad or (load_row("REF4|%s" % case) or {}).get("status") != "ok" or \
                (load_row("REF2|%s" % case) or {}).get("status") != "ok"
        if bad and kind != "LOCK":
            os.makedirs(ENT, exist_ok=True)
            json.dump({"entry_id": eid, "row": {"status": "not_run:reference_unavailable"}, "finished_utc": _now()},
                      open(epath(eid), "w"))
            return
    _imports()
    log("start %s (job %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")))
    try:
        cx = WK.Ctx(cs["state"], cs["grid"])
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:500],
                    "traceback": traceback.format_exc()[-3000:]})
        return
    X.CX = cx
    if kind == "PROBE":
        row = guarded(run_probe, cx, case, p[2])
    elif kind == "REFCHK":
        row = guarded(run_refchk, cx, case)
    elif kind in ("REF4", "REF2"):
        row = guarded(run_ref, cx, case, "h" + kind[3])
    elif kind == "NEW":
        row = guarded(run_new, cx, case, int(p[2][1:]), p[3])
    elif kind == "LOCK":
        row = guarded(run_lock, cx, case, int(p[2][1:]), p[3] if len(p) > 3 else None)
    elif kind == "RK3c":
        row = guarded(run_rk3c, cx, case)
    elif kind == "SPLc":
        row = guarded(run_split, cx, case, int(p[2][1:]), p[3])
    elif kind == "SPLFc":
        row = guarded(run_splitfree, cx, case, p[2])
    else:
        raise ValueError(eid)
    if row is None:
        return
    row["sub"] = SUB
    write(eid, row, {"ctx": cx.ctx.get("env_short")})


def smoke_verdict():
    if not IS_SMOKE:
        return "not-smoke"
    why = []
    for case in SMOKE:
        E_, unres = entries(case)
        if unres:
            return "missing (gates unresolved for %s)" % case
        for eid in E_:
            row = load_row(eid)
            if row is None:
                return "missing %s" % eid
            st = row.get("status", "")
            if eid.startswith("REFCHK"):
                if st != "matched":
                    why.append("%s %s" % (eid, st))
                continue
            if not (st in ("ok", "failed_step") or st.startswith("not_run:ladder")):
                why.append("%s status %s" % (eid, st))
                continue
            if eid.startswith("NEW"):
                ss = row["steps"]
                if not ss or not all(s.get("n_L_exact_prec", 0) > 0 for s in ss):
                    why.append("%s 6c" % eid)
                if not all(s.get("e1_log") and s.get("e_raw_final") is not None and math.isfinite(s["e_raw_final"])
                           for s in ss):
                    why.append("%s E1 log/estimate" % eid)
                if not all(s["stop_fired"] in ("E1", "S0_rel1e-6", "S0_floor_passes") + FAIL_KINDS for s in ss):
                    why.append("%s clause names" % eid)
                if st == "ok" and not any(s.get("err") is not None for s in ss):
                    why.append("%s no error recorded" % eid)
                if eid.endswith("|b") and not all(s["n_refresh"] == s["passes"] == s["n_clear"] for s in ss):
                    why.append("%s rebuild count" % eid)
                if eid.endswith("|a") and not all(s["n_refresh"] == 0 for s in ss):
                    why.append("%s rebuild in arm a" % eid)
                if PLAN[case]["kind"] == "heater" and len(ss) > 1 and not ss[-1].get("item5_applied"):
                    why.append("%s item 5 memory not carried" % eid)
                if not all(s.get("e1_history_L_extra", 0) >= 1 for s in ss):
                    why.append("%s e_est history product not counted" % eid)
            if eid.startswith("LOCK"):
                if not row.get("steps") or not all((s.get("final_config") or {}).get("answer_ratio") is not None
                                                   for s in row["steps"]):
                    why.append("%s answer ratio" % eid)
                if not any(s.get("tight_repeat") for s in row.get("steps", [])):
                    why.append("%s tight repeat" % eid)
            if eid.startswith("RK3c"):
                if row.get("f_calls_per_rk3_step_traced") != row.get("f_calls_per_rk3_step_runtime"):
                    why.append("%s counts traced %s vs run time %s" % (eid, row.get("f_calls_per_rk3_step_traced"),
                                                                       row.get("f_calls_per_rk3_step_runtime")))
                if not any(r.get("p_obs") is not None for r in row["rows"]):
                    why.append("%s order" % eid)
            if eid.startswith("SPL") and st == "ok":
                if row.get("per_flow_step_traced") != {k: int(v) for k, v in (row.get("per_flow_step_runtime") or {}).items()}:
                    why.append("%s split counts" % eid)
            if eid.startswith("PROBE") and "tried" not in row:
                why.append("%s probe record" % eid)
    t6 = load_row("SPLc|Q1a_64|x10|t6")
    t10 = load_row("SPLc|Q1a_64|x10|t10")
    if t6 and t10 and t6.get("status") == "ok" and t10.get("status") == "ok":
        i6 = sum(r["counts"]["cg_its"] for r in t6["rows"])
        i10 = sum(r["counts"]["cg_its"] for r in t10["rows"])
        if not i10 > i6:
            why.append("tau_CG 1e-10 did not raise the CG iterations (%d vs %d)" % (i10, i6))
    return "pass" if not why else "fail: " + "; ".join(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--next")
    ap.add_argument("--remaining")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--smoke-verdict", action="store_true")
    a = ap.parse_args()
    if a.cases:
        print(" ".join(PLAN.keys()))
        return
    if a.next:
        print(next_entry(a.next).replace("|", "__"))
        return
    if a.remaining:
        print(remaining(a.remaining))
        return
    if a.smoke_verdict:
        print(smoke_verdict())
        return
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
