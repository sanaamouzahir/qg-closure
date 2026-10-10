"""E27 lane O1 GATE (weekend orders 2026-10-09, E29 section 0) for the adopted weight set.

The set is read from results/GATE/config.json {"set": <name in results/O1/sets>}.  Every entry = E26's own cell code
(e26_gpu.run_new / run_lock / E16 march16 for the hot bump), UNPAUSED, with ONE change: the weight set (o1_gpu.install_set:
production Horner form + Route-2 preconditioner factors).  Comparators (RK3 at h_RK3, the corrected split ladder and its
own maximum, references) are E26's existing entries (results/entries of E26, unchanged, not rerun).
Entries:
  DET|H1_128|x1000|on1, on2, off1, off2  determinism check: strong heater 128^3, 1000 h_RK3, 2 scheme steps, each in a fresh
        process; 'on' = XLA_FLAGS --xla_gpu_deterministic_ops=true, 'off' = without.  Recorded: every step's G0,
        G_final/G0, passes, inner its, error; the on-pair must agree bitwise.
  NEW|<case>|x<M>|<arm>   error ladders (guarded stepping): TGVL_128 2..150 (gt), Q1a_128 10..400 (g), H1_128 10..1000 (g),
        HOT_64 50..3000 dt_cond (ii5g = E16 arm ii, u0 = u_n, items 1+3+5, guard 1e-3).
  LOCK|<case>|x<M>        answer checks (E15 lockstep vs the tight answer) at E26's lock cells, deterministic flag on.
Every non-DET entry runs with --xla_gpu_deterministic_ops=true (set in os.environ before jax is imported).
Imports jax only inside --entry -> Slurm GPU jobs only.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
GATE = os.environ.get("GATE_RES") or os.path.join(E27, "results", "GATE")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import o1_gpu as O  # noqa: E402  (imports e27_gpu -> e26_gpu; pure python)

Z, F, GD, A4 = O.Z, O.F, O.GD, O.A4
ENT = os.path.join(GATE, "entries")
POOL_GATE = "/orcd/pool/005/sanaamz/E27/gate"
for _k, _v in (("RES", GATE), ("ENT", ENT), ("STEPS", os.path.join(GATE, "steps")),
               ("SLICES", os.path.join(GATE, "slices")), ("POOL", POOL_GATE),
               ("REFDIR", "/orcd/pool/005/sanaamz/E26/ref"),          # E26's own references (heaters, hot bump)
               ("CKPT", os.path.join(POOL_GATE, "ckpt"))):
    setattr(Z, _k, _v)
Z.bind()
DETFLAG = "--xla_gpu_deterministic_ops=true"
# Floor band ON (ruling in force 2026-10-09): the E25 guard WITH the band (byte copy of experiments/E25_e1_guard/code/
# e25_guard.py as committed in c2d64e90; its sha256 is asserted below) replaces E26's band-less copy for every gate cell.
import e25_guard_band_copy as GB  # noqa: E402
BAND_SHA = "d64b2aeaa749a1a33742a8f122fe813cd2c9b1ecc128e52844fc8bf62b3f02ff"
assert O.sha_file(os.path.join(HERE, "e25_guard_band_copy.py")) == BAND_SHA, "band guard copy differs from E25's file"
MAX_ATTEMPTS = 3
LADDER = {"TGVL_128": ("gt", [2, 5, 10, 20, 40, 80, 120, 150]),
          "TGVL_64": ("gt", [20]),                                  # coordinator 2026-10-09: one 64^3 cell
          "Q1a_128": ("g", [10, 20, 50, 90, 100, 300, 400]),
          "H1_128": ("g", [10, 20, 50, 90, 450, 1000]),
          "HOT_64": ("ii5g", [50, 100, 200, 500, 1000, 3000])}
LOCK = {"TGVL_128": [10, 40], "Q1a_128": [20, 90], "H1_128": [90, 450]}
# ceiling diagnostics (added 2026-10-09 ~21:40 after TGV 150x failed with pe_run): the same NEW cell with another weight
# set ('running' = production weights, no swap), ONE change vs the gate cell
ALT = {"TGVL_128": [(150, "running"), (150, "pe_pfloor"), (135, "pe_run")],
       "H1_128": [(10, "running"), (20, "running")]}     # ~22:30: strong-heater 10x/20x errors 30-500x E25's
# answer-check diagnostics (added ~21:55 after the TGV 40x answer check passed 3/10 with pe_run): same lockstep cell with
# another weight set; steps/checkpoints go to their own folders (the lockstep record id is fixed inside E15's run_lock)
ALTLOCK = {"TGVL_128": [(40, "running")]}
# floor-free scheme order (coordinator ~22:05): the whole window marched with the TIGHT solve of the answer check (E14
# arm T: true G, target 1e-9 |G0|, stall rule, answer = smallest true |G|) at every step; error vs the E17 reference
TIGHT = {"TGVL_128": [(20, "pe_run"), (40, "pe_run"), (80, "pe_run"), (20, "running"), (40, "running"), (80, "running")]}


def log(msg):
    os.makedirs(A4.LOGS, exist_ok=True)
    with open(os.path.join(A4.LOGS, "progress_GATE.log"), "a") as fh:
        fh.write("%s %s" % (A4._now(), msg) + chr(10))
    print(msg, flush=True)


A4.log = log
Z.log = log


def config():
    return json.load(open(os.path.join(GATE, "config.json")))


def entries():
    order = config().get("order", ["TGVL_128", "TGVL_64", "H1_128", "Q1a_128", "HOT_64"])
    import re
    # one chain per case subset (optional); ':' separated -- sbatch --export splits on commas (incident 2026-10-09)
    sel = [c for c in re.split(r"[,:+]", os.environ.get("GATE_CASES", "")) if c]
    if sel:
        order = [c for c in order if c in sel]
    E = ["DET|H1_128|x1000|%s" % t for t in ("on1", "on2", "off1", "off2")] if "H1_128" in order else []
    if "H1_128" in order:   # diagnostic (added 2026-10-09 ~21:30): the DET cell with the RUNNING weights (no swap)
        E += ["DIAGRUN|H1_128|x1000|on"]
        E += ["LIMCOUNT|H1_128|ref"]   # ~23:10: positivity-limiter activations of f along the reference trajectory
        E += ["RK3H|H1_128|half"]   # ~23:05: RK3's own order on the strong heater (RK3 at h/2 vs h vs the h/4 ref)
        E += ["RK3H|H1_128|regions"]   # the same with the pre-registered regional errors (first run predates them)
    for c in order:
        arm, Ms = LADDER[c]
        E += ["ALT|%s|x%d|%s" % (c, M, w) for M, w in ALT.get(c, []) if c == "H1_128"]   # first: decides the case
        E += ["NEW|%s|x%d|%s" % (c, M, arm) for M in Ms]
        E += ["ALT|%s|x%d|%s" % (c, M, w) for M, w in ALT.get(c, []) if c != "H1_128"]
        E += ["LOCK|%s|x%d" % (c, M) for M in LOCK.get(c, [])]
        E += ["ALTLOCK|%s|x%d|%s" % (c, M, w) for M, w in ALTLOCK.get(c, [])]
        E += ["TIGHT|%s|x%d|%s" % (c, M, w) for M, w in TIGHT.get(c, [])]
    return E


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def next_entry():
    """First unrecorded entry; '' (the chain stops) as soon as any recorded entry of this subset is a code error, so a
    driver bug cannot burn through the ladder (failed steps / non-finite / floor failures are results, not errors)."""
    for e in entries():
        if done(e):
            try:
                st = str(json.load(open(epath(e)))["row"].get("status"))
            except Exception:
                st = "error:unreadable"
            if (st.startswith("error") or st == "OOM") and e.split("|")[0] in ("DET", "NEW", "LOCK"):
                log("chain stop: %s recorded with status %s" % (e, st))
                return ""                  # diagnostics (ALT, ALTLOCK, TIGHT, DIAGRUN) are recorded and skipped
    for e in entries():
        if not done(e):
            return e
    return ""


def write(eid, row):
    s = config()["set"]
    prov = {os.path.basename(p): O.sha_file(p) for p in (os.path.abspath(__file__), os.path.join(HERE, "o1_gpu.py"),
                                                         os.path.join(HERE, "e27_gpu.py"),
                                                         os.path.join(A4.E26_CODE, "e26_gpu.py"))}
    prov["set:" + s] = O.sha_file(os.path.join(O.SETS, s + ".json"))
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"), "set": s,
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": A4._now(), "code_sha256": prov,
           "xla_flags": os.environ.get("XLA_FLAGS", "")}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(GATE, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


# ================================================================================================ jax part
def run_det(cx, tag, eid):
    s = config()["set"]
    info = O.install_set(s)
    row = F.march15(cx, "H1_128", 1000, eid, 3, probe=True, arm="g")
    keep = ("stop_fired", "passes", "inner_its_per_pass", "G0", "G_final_over_G0", "failed", "fail_reason", "n_f",
            "err", "guard_refusals", "finite")
    out = {"status": "ok", "tag": tag, "set_info": info, "xla_flags": os.environ.get("XLA_FLAGS", ""),
           "steps": [{k: st.get(k) for k in keep} for st in (row.get("steps") or [])],
           "start_err": (row.get("start") or {}).get("err"), "mheat_counts": O.mh_counts()}
    out["fingerprint"] = json.dumps([[repr(st.get("G0")), repr(st.get("G_final_over_G0")), st.get("passes"),
                                      st.get("inner_its_per_pass"), repr(st.get("err"))] for st in out["steps"]])
    return out


def run_diagrun(cx, eid):
    """The DET cell (strong heater 1000 h, 2 steps, flag on) with the RUNNING weights: is the step-1 floor failure of
    the new set a weight effect?  ONE change vs DET|...|on1: no weight swap (production weights and preconditioner)."""
    row = F.march15(cx, "H1_128", 1000, eid, 3, probe=True, arm="g")
    keep = ("stop_fired", "passes", "inner_its_per_pass", "G0", "G_final_over_G0", "failed", "fail_reason", "n_f",
            "err", "guard_refusals", "finite")
    out = {"status": "ok", "weights": "running (production)", "xla_flags": os.environ.get("XLA_FLAGS", ""),
           "steps": [{k: st.get(k) for k in keep} for st in (row.get("steps") or [])]}
    out["fingerprint"] = json.dumps([[repr(st.get("G0")), repr(st.get("G_final_over_G0")), st.get("passes"),
                                      st.get("inner_its_per_pass"), repr(st.get("err"))] for st in out["steps"]])
    return out


def run_new_gate(cx, case, M, arm):
    s = config()["set"]
    info = O.install_set(s)
    eid = "NEW|%s|x%d|%s" % (case, M, arm)
    if case == "HOT_64":
        assert arm == "ii5g"
        row = Z.G.march16(cx, "HOT_64", M, "ii", eid)
        if row is None:
            return None
        row["arm"], row["arm_desc"] = arm, "hot bump: u0 = u_n (E16 arm ii), items 1+3+5, E1 + guard 1e-3"
        row.update({k: v for k, v in Z.common(cx, case).items() if k not in row})
        row["recon"] = cx.recon_info["flag"]
        row = Z.summarize_steps(row, case, M)
    else:
        row = Z.run_new(cx, case, M, arm, eid)
        if row is None:
            return None
    row["set_info"] = info
    row["mheat_counts"] = O.mh_counts()
    row["dt"] = M * cx.S.h_rk3
    row["M"] = M
    return row


def run_alt(cx, case, M, which):
    eid = "ALT|%s|x%d|%s" % (case, M, which)
    info = None if which == "running" else O.install_set(which)
    arm = LADDER[case][0]
    row = Z.run_new(cx, case, M, arm, eid)
    if row is None:
        return None
    row["alt_weights"] = which
    row["set_info"] = info
    row["mheat_counts"] = O.mh_counts()
    row["dt"] = M * cx.S.h_rk3
    row["M"] = M
    return row


def run_altlock(cx, case, M, which):
    info = None if which == "running" else O.install_set(which)
    for m in (F, Z):
        m.STEPS = os.path.join(GATE, "steps_altlock_%s" % which)
        m.CKPT = os.path.join(POOL_GATE, "ckpt_altlock_%s" % which)
    assert F.STEPS.endswith("steps_altlock_%s" % which)
    row = Z.run_lock(cx, case, M)
    if row is None:
        return None
    row["alt_weights"] = which
    row["set_info"] = info
    row["mheat_counts"] = O.mh_counts()
    return row


def run_tightmarch(cx, case, M, which):
    """March the gate window with the answer check's tight solve at every step (E15 run_lock's tight engine, E14 arm T),
    history carried by the tight answers; errors vs the reference at the gate checkpoints; per step: stop, best pass,
    true |G|/|G0|, cost."""
    import gc
    info = None if which == "running" else O.install_set(which)
    if F.E14_CODE not in sys.path:
        sys.path.append(F.E14_CODE)
    import e14_gpu as T14
    T14._imports()
    F.redirect()
    F.R.S8.S0Rule = F.rule_factory
    T14.ITEMS["cur"] = (1,)
    StepE14 = T14.make_step_class()
    conf = F.arm_conf(case, LADDER[case][0])
    cfg = F.P.cfg(F.P.NEW, tau_in=conf["tau_in"])
    h = cx.S.h_rk3
    dt = M * h
    ns = F.WK.nsub_of(M)
    hs = dt / ns
    t0 = time.perf_counter()
    hist = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    C = set(Z.checkpoints(case))
    n = Z.nint_of(case, M)
    errs, steps = {}, []
    if M in C:
        errs[M] = Z.nrm_err(hist["un"], Z.load_ref(case, "h4", M, hist["un"].shape))
    status = "ok"
    for j in range(2, n + 1):
        t1 = time.perf_counter()
        T = StepE14(cx, hist, dt, cfg, None).run_arm("T")
        u_t = T["u"]
        rec = {"j": j, "stop": T.get("stop"), "best_pass": T.get("best_pass"),
               "G_final_true_over_G0": T.get("G_final_true_over_G0"), "cost": T.get("cost"),
               "wall_s": time.perf_counter() - t1}
        if not F.finite(u_t):
            rec["finite"] = False
            steps.append(rec)
            status = "tight_nonfinite"
            break
        c = j * M
        if c in C:
            errs[c] = Z.nrm_err(u_t, Z.load_ref(case, "h4", c, u_t.shape))
            rec["err"] = errs[c]
        steps.append(rec)
        log("TIGHT %s x%d %s step %d: %s G %.2e err %s" % (case, M, which, j, rec["stop"],
                                                           rec["G_final_true_over_G0"] or -1, rec.get("err")))
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u_t, "fn": T["fu"]}
        del T
        gc.collect()
    return {"status": status, "case": case, "M": M, "dt": dt, "weights": which, "set_info": info, "errs": errs,
            "steps": steps, "tight": {"rel": T14.TIGHT_REL, "cap": T14.TIGHT_CAP, "stall": T14.TIGHT_STALL},
            "wall_s": time.perf_counter() - t0, "mheat_counts": O.mh_counts(),
            "what": "tight-solve trajectory (answer-check engine at every step): floor-free scheme error"}


T_BG = 1.0e-3        # the case's initial cold background temperature (case name ..._T01e-3_...)


def region_masks(cx, uref):
    """Regions defined BEFORE looking at errors (spec/O1_gate_spec.md addendum): front band = cells with
    1.05 T_bg < T_ref < 20 T_bg, dilated by 2 cells (periodic); hot = T_ref >= 20 T_bg outside the band; cold = the rest."""
    jnp = Z.jnp
    T = cx.ops.sc.temperature(uref)
    band = (T > 1.05 * T_BG) & (T < 20.0 * T_BG)
    d = band
    for ax in range(3):
        for sh in (-2, -1, 1, 2):
            d = d | jnp.roll(band, sh, axis=ax)
    hot = (T >= 20.0 * T_BG) & ~d
    cold = ~d & ~hot
    return {"front": d, "hot": hot, "cold": cold}


def region_err(u, uref, masks):
    jnp = Z.jnp
    s = jnp.max(jnp.abs(uref.reshape(5, -1)), axis=1)
    s = jnp.where(s == 0, 1.0, s).reshape((5, 1, 1, 1))
    e2 = (((u - uref) / s) ** 2).mean(axis=0)
    out = {}
    for k, m in masks.items():
        n = int(jnp.sum(m))
        out[k] = {"n_cells": n, "rms": float(jnp.sqrt(jnp.sum(jnp.where(m, e2, 0.0)) / max(n, 1)))}
    return out


def run_limcount(cx, case):
    """Positivity-limiter activations of f (JAX-Fluids counter: interpolation-limited faces, flux-limiter sum 1-theta;
    E17's counted f) at u(t0) and at every reference checkpoint state up to 1000 h; plus the region sizes there."""
    jnp, np = Z.jnp, Z.np
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp                              # E17's module global (its own _imports is not run on this path)
    fc = jax_jit(Z.L.make_counted(cx.ops.RC))
    rows = []
    _, c0 = fc(cx.S.u)
    T0 = cx.ops.sc.temperature(cx.S.u)
    rows.append({"c": 0, "counts": [float(x) for x in np.asarray(c0)], "T_min": float(jnp.min(T0)),
                 "T_max": float(jnp.max(T0)), "n_cells_T_le_1.0001_Tbg": int(jnp.sum(T0 <= 1.0001 * T_BG))})
    for c in [c for c in Z.checkpoints(case) if c <= 1000]:
        a = Z.load_ref(case, "h4", c, cx.S.u.shape)
        _, cc = fc(a)
        T = cx.ops.sc.temperature(a)
        m = region_masks(cx, a)
        rows.append({"c": c, "counts": [float(x) for x in np.asarray(cc)], "T_min": float(jnp.min(T)),
                     "T_max": float(jnp.max(T)), "n_cells_T_le_1.0001_Tbg": int(jnp.sum(T <= 1.0001 * T_BG)),
                     "region_cells": {k: int(jnp.sum(v)) for k, v in m.items()}})
        log("LIMCOUNT %s c %d counts %s" % (case, c, rows[-1]["counts"]))
    return {"status": "ok", "case": case, "rows": rows, "T_bg": T_BG,
            "what": "limiter counts of f along the h/4 reference; background cells at T_bg"}


def jax_jit(f):
    import jax
    return jax.jit(f)


def run_rk3half(cx, case):
    """RK3 at h_RK3/2 with the counted linear-weight f (E26 rk3_counted), errors vs the E26 reference (RK3 at h/4) at
    the case checkpoints up to 1000 h; with E26's RK3-at-h row this gives RK3's own observed order on the case."""
    h, u = cx.S.h_rk3, cx.S.u
    u1 = u
    rk3 = Z.rk3_counted(cx)
    C = [c for c in Z.checkpoints(case) if c <= 1000]
    rows, prev, t0 = [], 0, time.perf_counter()
    for c in C:
        for _ in range(2 * (c - prev)):
            u = rk3(u, h / 2)
        for _ in range(c - prev):
            u1 = rk3(u1, h)                        # RK3 at h alongside (regional errors need its state too)
        u = Z.S6.sync(u)
        u1 = Z.S6.sync(u1)
        prev = c
        ref = Z.load_ref(case, "h4", c, u.shape)
        m = region_masks(cx, ref)
        rows.append({"c": c, "err": Z.nrm_err(u, ref), "err_h": Z.nrm_err(u1, ref), "finite": F.finite(u),
                     "region_err_half": region_err(u, ref, m), "region_err_h": region_err(u1, ref, m),
                     "wall_cum_s": time.perf_counter() - t0})
        log("RK3H %s c %d err h/2 %.3e h %.3e" % (case, c, rows[-1]["err"], rows[-1]["err_h"]))
    return {"status": "ok", "case": case, "rows": rows, "errs": {r["c"]: r["err"] for r in rows},
            "method": "SSP-RK3 at h_RK3/2, counted linear-weight f (positivity limiters on)"}


def run_lock_gate(cx, case, M):
    s = config()["set"]
    info = O.install_set(s)
    row = Z.run_lock(cx, case, M)
    if row is None:
        return None
    row["set_info"] = info
    row["mheat_counts"] = O.mh_counts()
    assert row["mheat_counts"]["n_prec_objects"] > 0, "LOCK: the Route-2 preconditioner was never built"
    return row


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind == "DET" and p[3].startswith("off"):
        os.environ["XLA_FLAGS"] = " ".join(x for x in os.environ.get("XLA_FLAGS", "").split() if "deterministic" not in x)
    else:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return
    cs = Z.CASES[case]
    Z._imports(bool(cs.get("hot")))
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, cs["fam"], band=True)
    assert GB.GUARD["c"] == 1e-3 and GB.GUARD["theta_clause"] is False, GB.GUARD
    assert GB.BAND["on"] and GB.BAND["gcro_patched"], GB.BAND
    if cs.get("hot"):
        Z.X.CONF["heater"] = dict(Z.X.CONF["heater"], items=GD.e1_items("heater"), e10_variant="V135")
    log("start %s (job %s, %s) XLA_FLAGS=%r" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"),
                                               os.environ.get("XLA_FLAGS")))
    try:
        cx = Z.make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800]})
        return
    O._capture()
    if kind == "DET":
        row = Z.guarded(run_det, cx, p[3], eid)
    elif kind == "DIAGRUN":
        row = Z.guarded(run_diagrun, cx, eid)
    elif kind == "NEW":
        row = Z.guarded(run_new_gate, cx, case, int(p[2][1:]), p[3])
    elif kind == "LOCK":
        row = Z.guarded(run_lock_gate, cx, case, int(p[2][1:]))
    elif kind == "LIMCOUNT":
        row = Z.guarded(run_limcount, cx, case)
    elif kind == "RK3H":
        row = Z.guarded(run_rk3half, cx, case)
    elif kind == "TIGHT":
        row = Z.guarded(run_tightmarch, cx, case, int(p[2][1:]), p[3])
    elif kind == "ALTLOCK":
        row = Z.guarded(run_altlock, cx, case, int(p[2][1:]), p[3])
    elif kind == "ALT":
        row = Z.guarded(run_alt, cx, case, int(p[2][1:]), p[3])
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return
    row["guard"] = dict(GB.GUARD)
    row["band"] = {k: v for k, v in GB.BAND.items() if isinstance(v, (int, float, bool, str, type(None)))}
    write(eid, row)


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not done(e)))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
