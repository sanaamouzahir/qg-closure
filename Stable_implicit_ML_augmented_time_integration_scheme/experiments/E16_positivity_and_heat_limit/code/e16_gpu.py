"""E16 (spec/SPEC.md): positivity in the first chord pass on the hot conduction bump 64^3 (case A, three arms) and the
heat limit of the adopted configuration on the strong heater 128^3 (case B).  Imports jax only inside run_entry ->
Slurm GPU jobs only, NEVER the ORCD login node.
    python e16_gpu.py --cases            case ids (no jax)
    python e16_gpu.py --next CASE        first unrecorded entry of the case (no jax)
    python e16_gpu.py --remaining CASE   unfinished entries (no jax; +1 while the case-B gate is unresolved)
    python e16_gpu.py --entry ID         run one entry (fresh process per entry; skipped if recorded)
    python e16_gpu.py --smoke-verdict    pass | fail: ...   (E16_SUB=smoke)
Env: E16_SUB=smoke; E16_JOB_T0, E16_GUARD_S (default 18000 s); E16_RES (results override, laptop tests only).

Scheme = the adopted configuration exactly as E15 runs it on the heaters (E15 code imported READ-ONLY; it imports E12,
E10, E8 read-only): E12 arm a (StepR, items 1+2+3+5, tau_in 3e-2, 6c, chord at u_n) -> E12 make_s2_class -> E15
StepE15 (E1 stop with the ruled fail-safe) -> StepE16 here, which only adds (a) the positivity records after the
predictor and after every pass (diagnostic, timed, subtracted from the wall) and (b) the arm change:
  arm i   production (no change);
  arm ii  u0 = u_n (the predictor function in StepR's namespace returns u_n; no predictor solve);
  arm iii first update damped: u1 = u0 + lam delta0, lam = largest of 1, 1/2, ..., 1/64 keeping every component finite
          and rho, p, T > 0 in every cell; the next pass gets the exact linear residual (1 - lam) b + lam r.
No state is ever clipped or modified.  E8/E10/E12/E15/E9 files are never written; their output paths point to E16.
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
E16 = os.path.dirname(HERE)
EXP = os.path.dirname(E16)
E15_CODE = os.path.join(EXP, "E15_final_config_validation", "code")
E12_CODE = os.path.join(EXP, "E12_cheap_variant_decisive", "code")
E10_CODE = os.path.join(EXP, "E10_step_reuse", "code")
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
E9A_CODE = os.path.join(EXP, "E9_sound_in_L", "code", "partA")
HOT_STATES = os.path.join(EXP, "E11_overnight_autonomy", "results", "trackD", "states")   # read-only
HOT_SHA = "66e4703acc4da46fe187d1f5f6728a949d99870a15470639d3a01ef3b9550ab6"
OLD_157C = "E11_overnight_autonomy/results/trackD/d6c/entries/D__D2__H1_128__M1000__n20__pc-l6c.json"
if E15_CODE not in sys.path:
    sys.path.insert(0, E15_CODE)
import e15_gpu as F  # noqa: E402  (pure python at import; imports e12_gpu as X)
X = F.X

SUB = os.environ.get("E16_SUB", "")
IS_SMOKE = SUB.startswith("smoke")
RES = os.environ.get("E16_RES") or (os.path.join(E16, "results", SUB) if SUB else os.path.join(E16, "results"))
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
SLICES = os.path.join(RES, "slices")
LOGS = os.path.join(E16, "logs")
POOL = "/orcd/pool/005/sanaamz/E16" + ("/" + SUB if SUB else "")
REFDIR = os.path.join(POOL, "ref")
CKPT = os.path.join(POOL, "ckpt")
for _k, _v in (("RES", RES), ("ENT", ENT), ("STEPS", STEPS), ("SLICES", SLICES), ("LOGS", LOGS), ("POOL", POOL),
               ("REFDIR", REFDIR), ("CKPT", CKPT), ("SUB", "e16" + ("_" + SUB if SUB else ""))):
    setattr(F, _k, _v)                     # E15 module globals -> E16 (F.redirect() then points E12/E8 here too)

LAMS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)
FIELDS = ("rho", "mx", "my", "mz", "E")
CASES = {
    "HOT_64": {"state": "HOTCOND", "grid": 64, "label": "hot conduction bump 64^3", "unit": "dt_cond",
               "t0": 0.0, "h": 3.2304790146553213e-08, "nsteps": 30, "arms": ["i", "ii", "iii"],
               "Ms": [200, 500, 1000, 3000], "ref_Ms": [200, 500, 1000, 3000], "half_end": 6000, "arn": False,
               "gate": None},
    "H1_128": {"state": "H1", "grid": 128, "label": "strong heater 128^3", "unit": "dt_RK3",
               "t0": 1.1000020, "h": 2.802058165838502e-06, "nsteps": 20, "arms": ["i"],
               "Ms": [1000, 1500, 2000], "ref_Ms": [1000, 1250, 1500, 1750, 2000], "half_end": 4000, "arn": True,
               "gate": {"lo": 1500, "hi": 2000, "between": 1750, "below": 1250}},
}
SMOKE = {
    "HOT_64": dict(CASES["HOT_64"], nsteps=2, Ms=[200, 3000], ref_Ms=[200, 3000], half_end=400,
                   cells=[(200, "i"), (200, "ii"), (200, "iii"), (3000, "i"), (3000, "iii")]),
    "H1_128": dict(CASES["H1_128"], nsteps=2, Ms=[1000], ref_Ms=[1000], half_end=1000, gate=None),
}
PLAN = SMOKE if IS_SMOKE else CASES
ARM_DESC = {"i": "production: u0 = u^P (exact-L SBDF2 predictor), full first pass",
            "ii": "u0 = u_n (no predictor), full first pass",
            "iii": "u0 = u^P, first update damped: u1 = u0 + lam delta0, lam = largest of 1, 1/2, ..., 1/64 keeping "
                   "rho, p, T > 0 and finite in every cell; later passes undamped"}
MAX_ATTEMPTS = {"NEW": 2, "ARN": 2, "REF": 4}


def mt(M):
    return ("%g" % M).replace(".", "p")


# ------------------------------------------------------------------------------------------------ bookkeeping (no jax)
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress%s.log" % ("_" + SUB if SUB else "")), "a") as fh:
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


def cells(case):
    cs = PLAN[case]
    if "cells" in cs:
        return list(cs["cells"])
    return [(M, a) for M in cs["Ms"] for a in cs["arms"]]


def new_id(case, M, arm):
    return "NEW|%s|x%s|%s" % (case, mt(M), arm)


def counts(row):
    """A cell counts if no step failed and >= 90 % of its planned steps were accepted by the E1 clause."""
    if not row or "steps" not in row:
        return False
    ss = row["steps"]
    n = row.get("n_steps_planned") or 0
    return bool(n > 0 and len(ss) == n and not any(s.get("failed") for s in ss)
                and sum(1 for s in ss if s.get("stop_fired") == "E1") >= math.ceil(0.9 * n))


def gate_extra(case):
    """Case B gate: (extra M or None, resolved?)."""
    g = PLAN[case].get("gate")
    if not g:
        return None, True
    lo, hi = load_row(new_id(case, g["lo"], "i")), load_row(new_id(case, g["hi"], "i"))
    if lo is None or hi is None:
        return None, False
    clo, chi = counts(lo), counts(hi)
    if clo and not chi:
        return g["between"], True
    if not clo and not chi:
        return g["below"], True
    return None, True


def entries(case):
    cs = PLAN[case]
    E = []
    if cs["arn"]:
        E.append("ARN|%s" % case)
    E.append("REF|%s" % case)
    E += [new_id(case, M, a) for M, a in cells(case)]
    extra, resolved = gate_extra(case)
    if extra is not None:
        E.append(new_id(case, extra, "i"))
    return E, (0 if resolved else 1)


def next_entry(case):
    E, _ = entries(case)
    return next((e for e in E if not done(e)), "")


def remaining(case):
    E, unres = entries(case)
    return sum(0 if done(e) else 1 for e in E) + unres


def provenance():
    out = {}
    for d in (HERE, E15_CODE, E12_CODE, E10_CODE, E8_CODE, E9A_CODE):
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".json", ".slurm", ".sh")) and not f.startswith("."):
                out[os.path.relpath(os.path.join(d, f), EXP)] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


# ================================================================================================ jax part
PRED = {"orig": None}
_POSJ = {}


def _imports():
    global np, P, C, S6, S8, WK, R, jax, jnp, f_, _n2, E
    F._imports()                                            # E12 + E15 (x64 asserted, E1 rule wired into StepR)
    P, C, S6, S8, WK, R, jax, jnp, f_, _n2, E = F.P, F.C, F.S6, F.S8, F.WK, F.R, F.jax, F.jnp, F.f_, F._n2, F.E
    import numpy as np
    assert jax.config.read("jax_enable_x64"), "float64 mandatory"
    assert float(S8.EPS_C) == 1e-7, S8.EPS_C
    if PRED["orig"] is None:                                # StepR resolves the predictor through E12's shim (R.S8)
        PRED["orig"] = R.S8.pred_exactL_pc
        R.S8.pred_exactL_pc = pred16


def jtime():
    return time.time() - float(os.environ.get("E16_JOB_T0", time.time()))


def guard_hit():
    return jtime() > float(os.environ.get("E16_GUARD_S", "18000"))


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


def ref_file(case, tag, c):
    return os.path.join(REFDIR, case, "%s_%06d.npy" % (tag, c))


def load_ref(case, c, shape):
    a = np.load(ref_file(case, "h", c))
    assert a.dtype == np.float64 and a.shape == tuple(shape), (a.dtype, a.shape)
    return jnp.asarray(a)


# ------------------------------------------------------------------------------------------------ positivity
def _posj(gas):
    if gas not in _POSJ:
        g, Rg = gas

        def fn(u):
            rho = u[0]
            p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
            T = p / (rho * Rg)
            return (jnp.all(jnp.isfinite(u)) & jnp.all(jnp.isfinite(p)) & jnp.all(jnp.isfinite(T))
                    & (jnp.min(rho) > 0) & (jnp.min(p) > 0) & (jnp.min(T) > 0))
        _POSJ[gas] = jax.jit(fn)
    return _POSJ[gas]


def pos_ok(u, gas):
    """Strict positivity test of the damping search: every component finite and rho, p, T > 0 in every cell."""
    return bool(_posj(gas)(u))


def pos_info(u, gas):
    """Diagnostic record: finiteness, min rho / p / T with their cells (non-finite values rank lowest), the first
    non-finite conserved component, and where positivity is lost (first of rho, p, T that is not finite and > 0)."""
    g, Rg = gas
    rho = u[0]
    p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
    T = p / (rho * Rg)
    out = {"finite": bool(S6._isfin(u))}
    lost = None
    for nm, a in (("rho", rho), ("p", p), ("T", T)):
        an = jnp.where(jnp.isfinite(a), a, -jnp.inf)
        i = int(jnp.argmin(an))
        v = f_(a.reshape(-1)[i])
        cell = [int(x) for x in np.unravel_index(i, a.shape)]
        out["min_" + nm], out["argmin_" + nm] = v, cell
        if lost is None and not (math.isfinite(v) and v > 0.0):
            lost = {"field": nm, "cell": cell, "value": v}
    if not out["finite"]:
        fn_ = S6.first_nonfinite(u)
        out["first_nonfinite"] = fn_
        if fn_ is not None:
            out["first_nonfinite"]["field_name"] = FIELDS[fn_["field"]]
            if lost is None:
                lost = {"field": "conserved " + FIELDS[fn_["field"]] + " non-finite", "cell": fn_["cell"],
                        "value": None}
    out["positive"] = lost is None and out["finite"]
    out["lost"] = lost
    return out


def pred16(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
    """Predictor in StepR's namespace.  Arm ii: u0 = u_n (no solve, zero cost).  Arms i, iii: E8's pred_exactL_pc
    unchanged.  Records the positivity of u0 (diagnostic time, subtracted from the wall)."""
    st = F.CUR["st"]
    arm = getattr(st, "e16_arm", "i") if st is not None else "i"
    if arm == "ii":
        ops.un = un                                     # the side effect the predictor has (EnergyRow coupling point)
        uP, info, b = un, {"kind_detail": "none: arm ii, u0 = u_n (no predictor)", "n_A": 0, "fgmres_its": 0,
                           "pc_cg_its": [], "pc_cg_solves": 0, "pc_cg_its_total": 0}, None
    else:
        uP, info, b = PRED["orig"](ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
    if st is not None and hasattr(st, "_e16_pass"):
        t1 = time.perf_counter()
        st._e16_u = uP
        st._e16_pred = pos_info(uP, st.e16_gas)
        st.t_diag += time.perf_counter() - t1
    return uP, info, b


# ------------------------------------------------------------------------------------------------ step class
def make_e16_class(arm):
    StepE15, cap = F.make_e15_class("E16", "a")            # E12 arm a + make_s2_class + E15 E1 wrapper

    class StepE16(StepE15):
        e16_arm = arm

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.e16_gas = (self.ops.sc.g, self.ops.sc.R)
            self._e16_u = None
            self._e16_pred = None
            self._e16_pass = []
            self._e16_lam = None
            self._e16_tried = []
            self._e16_nolam = False
            self.t_damp = 0.0

        def run(self, mem=None):
            me = self
            base0 = R.GCRO

            class GCRO16(base0):
                def solve(self, b, kept):
                    delta, r, dh1, dh2, rec = base0.solve(self, b, kept)
                    w = me.norm.w
                    k = len(me._e16_pass)
                    lam = 1.0
                    if me.e16_arm == "iii" and k == 0 and me._e16_u is not None:
                        t1 = time.perf_counter()
                        d = delta / w
                        sel, tried = None, []
                        for lc in LAMS:
                            cand = (me._e16_u + d) if lc == 1.0 else (me._e16_u + lc * d)
                            ok = pos_ok(cand, me.e16_gas)
                            tried.append({"lambda": lc, "positive": ok})
                            del cand
                            if ok:
                                sel = lc
                                break
                        if sel is None:
                            sel = LAMS[-1]
                            me._e16_nolam = True
                        if sel != 1.0:
                            delta = sel * delta
                            r = (1.0 - sel) * b + sel * r          # exact linear residual of the damped update
                            dh1 = None if dh1 is None else sel * dh1
                            dh2 = None if dh2 is None else sel * dh2
                            rec = dict(rec)
                            bn = rec.get("bnorm") or 0.0
                            rec["final_rel"] = R.l2(r) / bn if bn > 0 else None
                            rec["damped_lambda"] = sel
                        S8._sync_tree(delta)
                        me.t_damp += time.perf_counter() - t1
                        me._e16_lam, me._e16_tried, lam = sel, tried, sel
                    t1 = time.perf_counter()
                    rp = {"pass": k + 1, "lambda": lam}
                    if me._e16_u is not None:
                        unew = me._e16_u + delta / w               # = StepR's u + d (same expression)
                        rp.update(pos_info(unew, me.e16_gas))
                        me._e16_u = unew
                    me._e16_pass.append(rp)
                    me.t_diag += time.perf_counter() - t1
                    return delta, r, dh1, dh2, rec
            R.GCRO = GCRO16
            try:
                return super().run(mem)
            finally:
                R.GCRO = base0
    return StepE16, cap


def e16_fields(st, rec):
    first = None
    p0 = st._e16_pred
    if p0 is not None and not p0["positive"]:
        first = dict(p0["lost"] or {}, stage="u0 (after the predictor)" if st.e16_arm != "ii" else "u0 = u_n", pass_=0)
    else:
        for p in st._e16_pass:
            if "positive" in p and not p["positive"]:
                first = dict(p["lost"] or {}, stage="after pass %d" % p["pass"], pass_=p["pass"])
                break
    rec["e16"] = {"arm": st.e16_arm, "pos_u0": p0, "pos_per_pass": list(st._e16_pass), "lambda": st._e16_lam,
                  "lambda_tried": list(st._e16_tried), "no_positive_lambda": st._e16_nolam,
                  "first_positivity_loss": first, "t_damp_s": st.t_damp}
    rec["accepted_E1"] = rec.get("stop_fired") == "E1"
    return rec


# ------------------------------------------------------------------------------------------------ the march
def march16(cx, case, M, arm, eid):
    cs = PLAN[case]
    nint = cs["nsteps"] + 1
    conf = X.CONF["heater"]
    h, u0 = cx.S.h_rk3, cx.S.u
    assert u0.dtype == jnp.float64
    cls, cap = make_e16_class(arm)
    cfg = P.cfg(P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    dt = M * h
    gas = cx.gas
    fC_, fG_ = X.counted_rhs(cx)
    rk3s = X.build_rk3(fC_, fG_)
    per, _ = X.per_call_counts(rk3s, u0, h)                       # warm-up of the start interval's kernels, discarded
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
    uref = load_ref(case, M, un.shape)
    start = {"wall_rk3_s": w_rk3, "wall_hist_s": w_hist, "f_calls_rk3": M * per["fC"], "f_calls_hist": 3,
             "fcount_start": M * per["fC"] + 3, "err": S6.Norm(uref)(un - uref), "pos": pos_info(un, gas)}
    del uref
    t1 = time.perf_counter()
    w_ = cls(cx, hist, dt, cfg, vcfg)                              # untimed warm-up step (compilation), discarded
    w_.e_hist = []
    w_.run(dict(mem))
    del w_
    warm = time.perf_counter() - t1
    gc.collect()
    steps, e_hist, status = [], [], "ok"
    for j in range(2, nint + 1):
        u, fu, q, info, mo, rec, st = F.run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm)
        e16_fields(st, rec)
        rec["pred_info"] = {k: (info.get("pred") or {}).get(k) for k in ("kind_detail", "n_A", "fgmres_its",
                                                                       "fgmres_status", "pc_cg_solves")}
        fin = F.finite(u) and info["status"] != "nonfinite"
        rec["finite"] = fin
        if not fin:
            rec["failed"], rec["fail_reason"] = True, rec["fail_reason"] or "non-finite iterate"
        if fin:
            uref = load_ref(case, j * M, u.shape)
            rec["err"] = S6.Norm(uref)(u - uref)
            del uref
        write_step(eid, j, rec)
        steps.append(rec)
        fl = rec["e16"]["first_positivity_loss"]
        log("%s j=%d %s passes=%d inner=%s G/G0=%s lam=%s minp_u0=%.3e loss=%s err=%s wall=%.2fs fail=%s" % (
            eid, j, rec["stop_fired"], rec["passes"], rec["inner_its_per_pass"], rec.get("G_final_over_G0"),
            rec["e16"]["lambda"], (rec["e16"]["pos_u0"] or {}).get("min_p", float("nan")),
            fl and (fl.get("stage"), fl.get("field"), fl.get("cell")), rec.get("err"), rec["wall_s"], rec["failed"]))
        if rec["failed"]:
            status = "failed_step"
            F.save_slice(eid + "|lastgood", hist["un"], gas, (j - 1) * M, {"interval": j - 1})
            try:
                F.save_slice(eid + "|failed_iterate", u, gas, j * M, {"interval": j})
            except Exception as ex:
                log("%s failed-iterate slice not saved: %s" % (eid, ex))
            break
        mem = mo
        if rec.get("e_raw_final") is not None and math.isfinite(rec["e_raw_final"]):
            e_hist = (e_hist + [float(rec["e_raw_final"])])[-3:]
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u, "fn": fu}
        if j == nint:
            F.save_slice(eid, u, gas, j * M)
        del st, q, info
        gc.collect()
    stops = {}
    for s in steps:
        stops[s["stop_fired"]] = stops.get(s["stop_fired"], 0) + 1
    row = {"status": status, "case": case, "label": cs["label"], "arm": arm, "arm_desc": ARM_DESC[arm], "M": M,
           "unit": cs["unit"], "dt": dt, "h_unit": h, "dx": [float(x) for x in cx.ops.sc.dx], "t0": cx.S.t,
           "t_end_planned": cx.S.t + nint * dt, "n_intervals": nint, "n_steps_planned": nint - 1,
           "n_steps_done": len(steps), "conf": {k: (list(v) if isinstance(v, tuple) else v) for k, v in conf.items()},
           "cfg": cfg, "start": start, "warmup_s": warm, "steps": steps, "stops": stops,
           "n_E1": sum(1 for s in steps if s["stop_fired"] == "E1"),
           "n_E1_or_1e6": sum(1 for s in steps if s["stop_fired"] in ("E1", "S0_rel1e-6")),
           "failed_at_interval": next((s["j"] for s in steps if s["failed"]), None),
           "fail_reason": next((s["fail_reason"] for s in steps if s["failed"]), None),
           "t_f_ms": cx.t_f, "unit_costs": cx.unit, "rk3_f_calls_per_step": per["fC"],
           "peak_mem_GB": (E.peak_bytes() or 0) / 1e9}
    row["counts"] = counts(row)
    return row


# ------------------------------------------------------------------------------------------------ RK3 reference
def ref_points(case):
    cs = PLAN[case]
    n = cs["nsteps"] + 1
    return sorted({j * M for M in cs["ref_Ms"] for j in range(1, n + 1)})


def run_ref16(cx, case):
    """RK3 at the step unit (E12 instrumented RK3, counted f), states saved at every j*M; then RK3 at unit/2 to
    half_end for the own error (8/7)|u_h - u_h/2|.  Resumable at the guard (checkpoint in the E16 pool)."""
    cs = PLAN[case]
    eid = "REF|%s" % case
    h, u0 = cx.S.h_rk3, cx.S.u
    pts = ref_points(case)
    hpts = [c for c in pts if c <= cs["half_end"]]
    fC, fG = X.counted_rhs(cx)
    rk3 = X.build_rk3(fC, fG)
    per, _ = X.per_call_counts(rk3, u0, h)
    S6.sync(rk3(u0, h))
    S6.sync(rk3(u0, 0.5 * h))
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, h))
    arrs, meta = F.ck_load(eid)
    if arrs is not None:
        u = jnp.asarray(arrs["u"])
        phase, prev, rows, rows2, ncall, cum = (meta["phase"], int(meta["prev"]), meta["rows"], meta["rows2"],
                                                int(meta["ncall"]), float(meta["cum"]))
        log("%s resumed (phase %s, prev %d)" % (eid, phase, prev))
    else:
        u, phase, prev, rows, rows2, ncall, cum = u0, "h", 0, [], [], 0, 0.0
    status = "ok"

    def ck(nxt_phase, nxt_prev):
        F.ck_save(eid, {"u": u}, {"phase": nxt_phase, "prev": nxt_prev, "rows": WK._py(rows), "rows2": WK._py(rows2),
                                  "ncall": ncall, "cum": cum})
    if phase == "h":
        for c in pts:
            if c <= prev:
                continue
            if guard_hit():
                ck("h", prev)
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
            r = {"c": c, "n_steps": n, "wall_s": w, "wall_cum_s": cum, "rk3_calls_cum": ncall,
                 "f_calls_cum": ncall * per["fC"], "finite": fin}
            if fin:
                F.save_ref(case, "h", c, u)
                pi = pos_info(u, cx.gas)
                r["min_rho"], r["min_p"], r["min_T"] = pi["min_rho"], pi["min_p"], pi["min_T"]
            rows.append(r)
            prev = c
            if not fin:
                status = "nonfinite"
                break
        if status != "ok":
            return {"status": status, "case": case, "rows": rows}
        phase, prev, u = "h2", 0, u0
    if phase == "h2":
        for c in hpts:
            if c <= prev:
                continue
            if guard_hit():
                ck("h2", prev)
                return None
            t1 = time.perf_counter()
            for _ in range(2 * (c - prev)):
                u = rk3(u, 0.5 * h)
            u = S6.sync(u)
            w = time.perf_counter() - t1
            r = {"c": c, "wall_s": w, "finite": F.finite(u)}
            if r["finite"]:
                uh = load_ref(case, c, u.shape)
                r["own_err"] = (8.0 / 7.0) * S6.Norm(u)(uh - u)
                r["diff_h_h2"] = S6.Norm(u)(uh - u)
                del uh
            rows2.append(r)
            prev = c
    wps = cum / max(ncall, 1)
    return {"status": status, "case": case, "label": cs["label"], "h_unit": h, "t0": cx.S.t,
            "dx": [float(x) for x in cx.ops.sc.dx], "points": pts, "rows": rows, "own_error_rows": rows2,
            "own_error_rule": "(8/7) |u_h - u_h/2| in the scheme norm of u_h/2, up to %d units" % cs["half_end"],
            "t_f_ms": cx.t_f, "unit_costs": cx.unit, "f_calls_per_rk3_step_traced": per["fC"],
            "fheat_calls_per_rk3_step_traced": per["fG"], "f_calls_per_rk3_step_runtime": ver["fC"],
            "fheat_calls_per_rk3_step_runtime": ver["fG"], "wall_per_rk3_step_s": wps,
            "wall_per_rk3_step_over_t_f": wps * 1e3 / cx.t_f}


# ------------------------------------------------------------------------------------------------ Arnoldi (case B)
def run_arn16(cx, case):
    """E9 Part A2.5 code unchanged (e9aD_gpu.run_X -> arn_from, e9a_gpu.region): 40-vector Arnoldi on h (J - L) from
    a random (seed 9001) and a checkerboard + 1e-2 noise (seed 9002) start at the stored state; then scaled by M."""
    if E9A_CODE not in sys.path:
        sys.path.append(E9A_CODE)
    import e9a_gpu as A9
    import e9aD_gpu as AD
    for k, v in (("np", np), ("jnp", jnp), ("f_", f_), ("_n2", _n2), ("C", C), ("E", C.E), ("WK", WK), ("S6", S6),
                 ("S8", S8), ("P", P), ("jax", jax)):
        setattr(A9, k, v)                                   # module globals in memory (A9._jax_imports NOT called)
    Ms = PLAN[case]["ref_Ms"]
    t1 = time.perf_counter()
    r = AD.run_X(cx, Ms)
    r["wall_s"] = time.perf_counter() - t1
    mx = {}
    for key, part in (("max_im", 1), ("max_re", 0), ("max_abs", None)):
        vals = []
        for nm, a in r["arnoldi"].items():
            lam = a[key]["lambda"]
            vals.append(abs(lam[part]) if part is not None else a[key]["abs"])
        mx[key] = max(vals)
    r["per_unit_max"] = {"abs_Im": mx["max_im"], "abs_Re": mx["max_re"], "abs_lambda": mx["max_abs"]}
    r["scaled_by_M"] = {str(M): {"M_abs_Im": M * mx["max_im"], "M_abs_Re": M * mx["max_re"],
                                 "M_abs_lambda": M * mx["max_abs"]} for M in Ms}
    r["operator"] = "h_RK3 (J - L), J and L (= f_heat Jacobian) both by FD products (c = 1e-7), at u(t0)"
    return r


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


def attempt(eid):
    """Attempt counter (an interrupted march reruns from its start; the reference resumes from its checkpoint).
    Returns False (and records wall_limit_or_crash) once the entry kind's cap is exceeded."""
    ap = os.path.join(RES, "attempts", eid.replace("|", "__") + ".json")
    A = json.load(open(ap)) if os.path.exists(ap) else {"n": 0, "history": []}
    if A["n"] >= MAX_ATTEMPTS[eid.split("|")[0]]:
        os.makedirs(ENT, exist_ok=True)
        rec = {"entry_id": eid, "row": {"status": "wall_limit_or_crash", "attempts": A}, "finished_utc": _now()}
        tmp = epath(eid) + ".tmp"
        json.dump(rec, open(tmp, "w"), indent=1)
        os.replace(tmp, epath(eid))
        log("recorded %s status=wall_limit_or_crash after %d attempts" % (eid, A["n"]))
        return False
    A["n"] += 1
    A["history"].append({"job": os.environ.get("SLURM_JOB_ID"), "start": _now()})
    os.makedirs(os.path.dirname(ap), exist_ok=True)
    json.dump(A, open(ap + ".tmp", "w"), indent=1)
    os.replace(ap + ".tmp", ap)
    return True


def make_ctx(case):
    cs = PLAN[case]
    if cs["state"] == "HOTCOND":
        import e6_state as ST
        ST.STATES.setdefault("HOTCOND", {"source": "e8", "limiters": "on", "heater": False})
        P.E8_STATES = HOT_STATES                            # read-only; only HOTCOND_64 is read from here
    cx = WK.Ctx(cs["state"], cs["grid"])
    if cs["state"] == "HOTCOND":
        assert cx.S.meta.get("u_sha256") == HOT_SHA, ("hot-bump state sha", cx.S.meta.get("u_sha256"))
    assert abs(cx.S.h_rk3 - cs["h"]) <= 1e-9 * cs["h"], ("step unit", cx.S.h_rk3, cs["h"])
    assert abs(cx.S.t - cs["t0"]) <= 5e-6, ("t0", cx.S.t, cs["t0"])
    return cx


def run_entry(eid):
    if done(eid):
        return
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind == "NEW":
        r = load_row("REF|%s" % case)
        if r is None or r.get("status") != "ok":
            write(eid, {"status": "not_run:reference_unavailable", "ref_status": (r or {}).get("status")})
            return
    if not attempt(eid):
        return
    _imports()
    log("start %s (job %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")))
    try:
        cx = make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:500],
                    "traceback": traceback.format_exc()[-3000:]})
        return
    X.CX = cx
    if kind == "REF":
        row = guarded(run_ref16, cx, case)
    elif kind == "ARN":
        row = guarded(run_arn16, cx, case)
    elif kind == "NEW":
        row = guarded(march16, cx, case, int(p[2][1:]), p[3])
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
    for case in PLAN:
        E_, unres = entries(case)
        if unres:
            return "missing (gate unresolved for %s)" % case
        for eid in E_:
            row = load_row(eid)
            if row is None:
                return "missing %s" % eid
            st = row.get("status", "")
            if eid.startswith("REF"):
                if st != "ok":
                    why.append("%s %s" % (eid, st))
                    continue
                if row.get("f_calls_per_rk3_step_traced") != row.get("f_calls_per_rk3_step_runtime"):
                    why.append("%s RK3 counts traced %s vs run time %s" % (eid, row.get("f_calls_per_rk3_step_traced"),
                                                                         row.get("f_calls_per_rk3_step_runtime")))
                if not row.get("own_error_rows") or row["own_error_rows"][-1].get("own_err") is None:
                    why.append("%s own error" % eid)
                continue
            if eid.startswith("ARN"):
                if st != "ok" or "scaled_by_M" not in row or len(row.get("arnoldi", {})) != 2:
                    why.append("%s arnoldi %s" % (eid, st))
                continue
            if st not in ("ok", "failed_step"):
                why.append("%s status %s" % (eid, st))
                continue
            ss = row["steps"]
            if not ss:
                why.append("%s no steps" % eid)
                continue
            if not all(s.get("n_L_exact_prec", 0) > 0 for s in ss):
                why.append("%s 6c" % eid)
            if not all(s.get("e1_log") for s in ss):
                why.append("%s E1 log" % eid)
            if not all(s["n_refresh"] == 0 for s in ss):
                why.append("%s chord rebuilt (arm a expected)" % eid)
            for s in ss:
                e = s.get("e16") or {}
                if e.get("pos_u0") is None:
                    why.append("%s j=%d no u0 positivity record" % (eid, s["j"]))
                if len(e.get("pos_per_pass") or []) != s["passes"]:
                    why.append("%s j=%d pass records %d vs passes %d" % (eid, s["j"], len(e.get("pos_per_pass") or []),
                                                                        s["passes"]))
                if row["arm"] == "iii" and s["passes"] > 0 and e.get("lambda") is None:
                    why.append("%s j=%d lambda missing" % (eid, s["j"]))
                if row["arm"] != "iii" and e.get("lambda") is not None:
                    why.append("%s j=%d lambda set outside arm iii" % (eid, s["j"]))
                if row["arm"] == "ii" and (s.get("pred_info") or {}).get("n_A") not in (0, None):
                    why.append("%s j=%d predictor ran in arm ii" % (eid, s["j"]))
                if row["arm"] in ("i", "iii") and not (s.get("pred_info") or {}).get("n_A"):
                    why.append("%s j=%d predictor did not run" % (eid, s["j"]))
                if not s.get("failed") and s.get("err") is None:
                    why.append("%s j=%d no error" % (eid, s["j"]))
                if s.get("failed") and (e.get("first_positivity_loss") is None and s.get("finite") is False):
                    why.append("%s j=%d non-finite failure without a positivity-loss record" % (eid, s["j"]))
            if row["start"].get("err") is None:
                why.append("%s start error" % eid)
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
