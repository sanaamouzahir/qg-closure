"""E33 driver (spec/E33_spec.md): every arm as ONE change against the E31 scheme, built as an ADD-ON to the E31 runner.
experiments/E31_lock_scheme/code/e31_run.py is imported, never edited: the arms enter through module-level names the
runner resolves at call time (step_setup, run_one_step, post_step, KEEP_RAMP, CV, H_RAMP; the e15 stop rule F.E1Rule;
the predictor in e10_reuse's S8 shim).  test_e33.drift_check asserts that the runner still resolves exactly these
names, and that its run_entry still installs the base in the order replicated below; if lane R changes either, the
check fails and this file is updated (README.md, 'Runner coupling').

Entry ids  E33|<arms>|<case>|x<M>|<mode>[+opt...]
  arms   'base' (no switch: identity rows) | one arm (T1, T2a, T2b, T2c, T2d, T3a, T3b, T4a, T4b, T7) | T8 combination
         'T2c+T3a+T4a' (alternatives T2b/T2c/T2d, T3a/T3b, T4a/T4b never together; T1 alone)
  mode   base | ext (E31 windows) | ts100 (one-step cell, Table C3);  opts: weno5z, allst, rampie, conv
Base = the E31 runner's configuration as installed by its own run_entry (weight set E31.SET, ramp start, Table 1); when
E31 Stage 3 is confirmed the runner carries the approved start / set and E33 inherits them (BASE is recorded per entry).
Results: E33/results/<lane>/entries, steps; states /orcd/pool/005/sanaamz/E33/states/<lane>/.
    python e33_run.py --selftest            laptop: drift check + switch registry (no jax)
    python e33_run.py --plan <arms>         laptop: the E33 ids of <arms> over the E31 queues' OURS / ONE cells
    python e33_run.py --identity ID         laptop: T8 identity check of an E33 entry against the E31 base cell
    python e33_run.py --t1-tables           laptop: T1 mechanism-ledger tables (markdown) from the recorded T1 entries
    python e33_run.py --entry ID            GPU job only
"""
import gc
import hashlib
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E33 = os.path.dirname(HERE)
EXP = os.path.dirname(E33)
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
for _p in (E31C, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import e31_run as E31  # noqa: E402  (sets the deterministic XLA flag before any jax import; asserted there)
import e33_arms as A  # noqa: E402
import e33_ledger as LG  # noqa: E402

F = E31.F
LANE = os.environ.get("E33_LANE") or E31.LANE
RES33 = os.path.join(E33, "results")
LRES33 = os.path.join(RES33, LANE)
ENT33 = os.path.join(LRES33, "entries")
STEPS33 = os.path.join(LRES33, "steps")
LOGS33 = os.path.join(E33, "logs")
POOL33 = "/orcd/pool/005/sanaamz/E33"
SPEC = os.path.join(E33, "spec", "E33_spec.md")
OPTS = ("weno5z", "allst", "rampie", "conv")
E33_FILES = ("e33_run.py", "e33_arms.py", "e33_ledger.py")
EXTRA_KEEP_RAMP = ("e33_t1", "e33_t2", "e33_t4a", "e33_t2_shadow", "e33_fired", "e33_u_sha", "d_per_pass",
                   "contraction_per_pass", "floor_over_G0", "floor_passes", "stall_pass")
# the E31 names the add-on relies on (drift check): function -> names it must resolve as module globals
RELIES = {"march": ("step_setup", "run_one_step", "post_step"), "ramp_start": ("run_one_step", "post_step", "KEEP_RAMP",
          "ramp_sizes"), "one_step": ("step_setup", "run_one_step", "post_step"), "ramp_sizes": ("H_RAMP",),
          "f_law": ("CV",)}
RUN_ENTRY_SEQUENCE = ("setup_process", "make_ctx31", "O._capture", "forbid_rk3", "stall2g_install",
                      "install_ramp_predictor", "install_conv", "O.install_set", "OG.heat_form_install",
                      "install_lim_hook")
RUN_ENTRY_OPTS = {"lim", "weno5z", "allst", "oracle", "ts1", "conv", "rampie"}


def redirect():
    """E31's output globals -> E33 (resolved at call time by every E31 function); references stay E31's."""
    for k, v in (("LRES", LRES33), ("ENT", ENT33), ("STEPS", STEPS33), ("LOGS", LOGS33), ("POOL", POOL33),
                 ("STATES", os.path.join(POOL33, "states", LANE))):
        setattr(E31, k, v)


redirect()


def spec_version():
    try:
        head = open(SPEC, encoding="utf-8").read(2000)
    except OSError:
        return None
    m = re.search(r"E33 version ([0-9.]+)", head)
    line = next((x for x in head.splitlines() if "E33 version" in x), None)
    return {"version": m.group(1) if m else None, "line": line[:200] if line else None}


# ------------------------------------------------------------------------------------------------ ids
def parse33(eid):
    p = eid.split("|")
    assert len(p) == 5 and p[0] == "E33", eid
    arms = A.parse_arms(p[1])
    case = p[2]
    assert case in E31.CASES31, eid
    assert p[3].startswith("x"), eid
    M = float(p[3][1:].replace("p", "."))
    M = int(M) if M == int(M) else M
    mode_full = p[4]
    mode = mode_full.split("+")[0]
    opts = tuple(mode_full.split("+")[1:])
    assert mode in ("base", "ext", "ts100"), eid
    assert set(opts) <= set(OPTS), (eid, opts)
    if "weno5z" in opts:
        assert case in E31.WENO_CASES, eid
    kind = "ONE" if mode == "ts100" else "OURS"
    return {"arms": arms, "case": case, "M": M, "mode": mode, "opts": opts, "kind": kind,
            "fam": E31.CASES31[case]["fam"]}


def id33(arms, e31_id):
    """E31 'OURS|c|xM|mode+opts' / 'ONE|c|xM|ts100+opts' -> 'E33|<arms>|c|xM|mode+opts' (the '+lim' instruments
    option of E31 is dropped: T1 supersedes it)."""
    kind, case, mx, mode = e31_id.split("|")
    parts = [x for x in mode.split("+") if x != "lim"]
    return "E33|%s|%s|%s|%s" % (A.arms_token(arms), case, mx, "+".join(parts))


def plan(arms_tok):
    arms = A.parse_arms(arms_tok)
    ids, skipped = [], []
    for lane in ("R", "S", "K"):
        p = os.path.join(E31C, "queue_%s.txt" % lane)
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            lines = fh.readlines()
        for x in lines:
            e = x.split("#")[0].strip()
            if not e or not e.startswith(("OURS|", "ONE|")):
                continue
            e33 = id33(arms, e)
            if e33 in ids or e33 in [s[0] for s in skipped]:
                continue
            q = parse33(e33)
            noop, na = A.noop_arms(arms, q["case"], q["M"], q["fam"], "ramp", A.ramp_sizes_h, "conv" in q["opts"],
                                   q["kind"])
            if na:
                skipped.append((e33, "n/a: " + na))
            elif arms and set(noop) == set(arms):
                skipped.append((e33, "= base by construction: " + "; ".join(noop.values())))
            else:
                ids.append(e33)
    return ids, skipped


# ------------------------------------------------------------------------------------------------ install
class State:
    def __init__(self):
        self.reset(frozenset(), None, None)

    def reset(self, arms, case, fam):
        self.arms, self.case, self.fam = arms, case, fam
        self.fired = {a: 0 for a in A.ARMS}
        self.ritz = {"armed": False, "done": False}
        self.t4a = []
        self.saved = {}
        self.ns = None
        self.tools = None
        self.base_rule = None
        self.orig = {}


ST = State()


def install_arms(arms, case, ns=None, tools=None):
    """Install the switches of `arms` over the base the E31 run_entry sequence has installed.  Patches (and records for
    restore()): F.E1Rule (T2*), E31.step_setup / run_one_step / post_step (bookkeeping wrappers; class and item arms),
    E31.KEEP_RAMP (E33 fields kept on ramp steps), E31.CV (T3 on H: item 3 off -> 2 f per Krylov vector), the predictor
    in F.R.S8 (T4*), E31.H_RAMP (T7).  With no switch on, every numerics object is left as it is (test_e33 proves it)."""
    fam = E31.CASES31[case]["fam"]
    ST.reset(frozenset(arms), case, fam)
    ST.ns, ST.tools = ns, tools
    sv = ST.saved
    sv.update(E1Rule=F.E1Rule, CONVERGED=F.CONVERGED, step_setup=E31.step_setup, run_one_step=E31.run_one_step,
              post_step=E31.post_step, KEEP_RAMP=E31.KEEP_RAMP, CV=E31.CV, H_RAMP=E31.H_RAMP)
    ST.base_rule = F.E1Rule
    ST.orig = {"step_setup": E31.step_setup, "run_one_step": E31.run_one_step, "post_step": E31.post_step}
    if "T2a" in arms:
        F.E1Rule = A.make_t2a_rule(F.E1Rule, E31.STALL)
    for a in ("T2b", "T2c", "T2d"):
        if a in arms:
            F.E1Rule = A.make_onepass_rule(F.E1Rule, a)
    if arms & set(A.RULE_ARMS):
        F.CONVERGED = tuple(F.CONVERGED) + tuple(c for c in A.E33_CONVERGED if c not in F.CONVERGED)
    if ("T3a" in arms or "T3b" in arms) and fam == "H":
        E31.CV = dict(E31.CV, H=2)
    if "T4a" in arms or "T4b" in arms:
        R = getattr(F, "R", None)
        assert R is not None and hasattr(R, "S8"), "T4: the predictor lives in e10_reuse's S8 shim (after _imports)"
        sv["pred"] = R.S8.pred_exactL_pc
        A.PRED.update(force_un=False, n_un=0, n_orig=0)
        R.S8.pred_exactL_pc = A.make_pred_wrapper(R.S8.pred_exactL_pc, "T4b" in arms)
    if "T7" in arms:
        E31.H_RAMP = float(A.PARAMS["T7_h_ramp"])
    E31.KEEP_RAMP = tuple(E31.KEEP_RAMP) + tuple(k for k in EXTRA_KEEP_RAMP if k not in E31.KEEP_RAMP)
    E31.step_setup = step_setup33
    E31.run_one_step = run_one_step33
    E31.post_step = post_step33
    return ST


def restore():
    sv = ST.saved
    if not sv:
        return
    F.E1Rule, F.CONVERGED = sv["E1Rule"], sv["CONVERGED"]
    E31.step_setup, E31.run_one_step, E31.post_step = sv["step_setup"], sv["run_one_step"], sv["post_step"]
    E31.KEEP_RAMP, E31.CV, E31.H_RAMP = sv["KEEP_RAMP"], sv["CV"], sv["H_RAMP"]
    if "pred" in sv:
        F.R.S8.pred_exactL_pc = sv["pred"]
    A.SHADOW["on"] = False
    ST.saved = {}


def step_setup33(cx, case):
    """E31.step_setup with the BASE rule visible to its Table-1 assertions, then the class / item arms."""
    arm_rule = F.E1Rule
    F.E1Rule = ST.base_rule
    try:
        S = ST.orig["step_setup"](cx, case)
    finally:
        F.E1Rule = arm_rule
    S = A.apply_class_arms(S, ST.arms, ST.fam, ST.ns, ST.tools, ST.ritz)
    if ST.arms:
        S["table1"] = dict(S["table1"], e33_arms=A.arms_token(ST.arms), e33_rule=F.E1Rule.__name__)
    return S


def _sha(u):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(u)).tobytes()).hexdigest()


def run_one_step33(S, cx, hist, dt, mem, e_hist, j, M):
    """E31.run_one_step + T1 Ritz arming (first scheme step), T4a restart, T2 shadow sample, per-step fired flags and
    the end-state sha (outside the step's timers)."""
    arms = ST.arms
    ramp = bool(E31.RAMPSTEP["on"])
    if "T1" in arms and not ramp and not ST.ritz["done"]:
        ST.ritz["armed"] = True
    out = ST.orig["run_one_step"](S, cx, hist, dt, mem, e_hist, j, M)
    ST.ritz["armed"] = False
    if "T1" in arms and not ramp:
        ST.ritz["done"] = True
    u, fu, q, info, mo, rec, st = out
    fired = {}
    if "T4a" in arms:
        fired["T4a"] = False
        if rec.get("stop_fired") == "nonfinite_before_solve" and getattr(st, "_e33_fu0_finite", None) is False:
            first = {"fired": True, "stop_first": rec.get("stop_fired"), "n_f_first": int(rec.get("n_f") or 0),
                     "wall_first_s": float(rec.get("wall_s") or 0.0), "G0_first": repr(rec.get("G0")),
                     "ramp": ramp, "j": j}
            E31.log("E33 T4a: f(u^P) non-finite at %s j=%s (dt %.4g units): restarting the step from u0 = u_n" % (
                "ramp" if ramp else "march", j, dt / cx.S.h_rk3))
            del out, st, info
            gc.collect()
            A.PRED["force_un"] = True
            try:
                out = ST.orig["run_one_step"](S, cx, hist, dt, mem, e_hist, j, M)
            finally:
                A.PRED["force_un"] = False
            u, fu, q, info, mo, rec, st = out
            first["stop_retry"] = rec.get("stop_fired")
            rec["e33_t4a"] = first
            rec["n_f"] = int(rec.get("n_f") or 0) + first["n_f_first"]
            rec["wall_s"] = float(rec.get("wall_s") or 0.0) + first["wall_first_s"]
            ST.fired["T4a"] += 1
            ST.t4a.append(first)
            fired["T4a"] = True
    rule = getattr(st, "_e1_rule", None)
    if "T2a" in arms:
        n = int(getattr(rule, "e33_would_defer", 0) or 0)
        fired["T2a"] = n > 0
        ST.fired["T2a"] += int(n > 0)
    for a in ("T2b", "T2c", "T2d"):
        if a in arms:
            fired[a] = rec.get("stop_fired") == A.ONEPASS[a]
            if fired[a]:
                ST.fired[a] += 1
                if A.shadow_selected(ST.fired[a]):
                    rec["e33_t2_shadow"] = shadow_pass2(S, cx, hist, dt, mem, e_hist, j, M, rec)
    for a in ("T3a", "T3b", "T4b", "T7"):
        if a in arms:
            fired[a] = True                                     # static arms: the change acts on every step
            ST.fired[a] += 1
    rec["e33_fired"] = fired
    try:
        if bool(E31.Z.F.finite(u)):
            rec["e33_u_sha"] = _sha(u)
    except Exception:
        pass
    return out


def shadow_pass2(S, cx, hist, dt, mem, e_hist, j, M, rec):
    """Spec T2b-T2d: run pass 2 in a SHADOW (a separate step object from the same inputs; deterministic, so its pass 1
    equals the fired step's -- checked).  Its f, wall, heat counters and stall2g counters never enter the cell."""
    snap_stall = dict(E31.STALL)
    mh = S["cap"].get("mh")
    t1 = time.perf_counter()
    A.SHADOW["on"] = True
    A.PRED["force_un"] = bool(rec.get("e33_t4a"))            # a restarted step's shadow starts where it did
    ritz = dict(ST.ritz)
    ST.ritz["armed"] = False
    try:
        outS = F.run_step(S["cls"], S["cap"], cx, hist, dt, S["cfg"], S["vcfg"], mem, list(e_hist), j, M, S["arm"])
    except Exception as ex:
        return {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:300]}
    finally:
        A.SHADOW["on"] = False
        A.PRED["force_un"] = False
        S["cap"]["mh"] = mh
        E31.STALL.clear()
        E31.STALL.update(snap_stall)
        ST.ritz.update(ritz)
    recS = outS[5]
    d = recS.get("d_per_pass") or []
    lg = recS.get("e1_log") or []
    e1 = rec.get("e_raw_final")
    e2 = lg[2].get("e_raw") if len(lg) > 2 else None
    G = rec.get("G_norms_true") or []
    GS = recS.get("G_norms_true") or []
    res = {"j": j, "pass1_identical": (G[:2] == GS[:2]) and (recS.get("G0") == rec.get("G0")),
           "d1": d[0] if d else None, "d2": d[1] if len(d) > 1 else None, "e_est_pass1": e1, "e_est_pass2": e2,
           "stop": recS.get("stop_fired"), "passes": recS.get("passes"), "n_f_shadow": recS.get("n_f"),
           "wall_shadow_s": time.perf_counter() - t1}
    res["d2_over_e_est"] = (res["d2"] / e1) if (res["d2"] is not None and e1) else None
    del outS
    gc.collect()
    return res


def post_step33(S, st, rec, fam, ramp=False):
    ST.orig["post_step"](S, st, rec, fam, ramp)
    t4 = rec.get("e33_t4a")
    if t4:
        ovh = int(t4["n_f_first"])
        lw = E31.f_law(dict(rec, n_f=int(rec["n_f"]) - ovh), fam, ramp)
        lw.update(restart_overhead_f=ovh, n_f_total=int(rec["n_f"]),
                  note="T4a: law checked on the restarted step; the failed attempt's f is charged on top")
        rec["f_law"] = lw
    t1 = getattr(st, "_e33_t1", None)
    if t1 is not None:
        rec["e33_t1"] = A.to_host(t1)
    rule = getattr(st, "_e1_rule", None)
    if rule is not None and getattr(rule, "e33_stat", None) is not None:
        rec["e33_t2"] = A.to_host(rule.e33_stat)
    if ST.arms:
        rec["e33_arms"] = A.arms_token(ST.arms)
    return rec


# ------------------------------------------------------------------------------------------------ GPU tools (T1)
def gpu_ns():
    import types
    return types.SimpleNamespace(R=F.R, S8=F.S8, f_=F.f_, _n2=F._n2, jnp=F.jnp, isfin=lambda x: bool(F.S6._isfin(x)))


def gpu_tools(cx, fam):
    """T1 instruments on the GPU: o1_frozen capture mode (limiter decisions as masks; its own counted f), the
    o2_stall HLLC selection codes (K family), the Arnoldi Ritz run and the diagnostic true linear residual."""
    import types
    import jax
    import o1_frozen as FR
    import o2_stall as S2
    jnp = F.jnp
    Z = E31.Z
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = jnp
    fns = FR.install(cx.ops.RC, Z.L.make_counted)
    assert FR.FZ["mode"] == "off", FR.FZ
    selftest = FR.selftest(fns, cx.ops._f, cx.S.u)
    assert selftest["off_vs_production_bitwise"], selftest
    ms_j = jax.jit(lambda m, pm: jnp.stack([jnp.asarray(x, dtype=jnp.int64) for x in A.mask_stats(m, pm, jnp)]))
    ms0_j = jax.jit(lambda m: jnp.stack([jnp.asarray(x, dtype=jnp.int64) for x in A.mask_stats(m, None, jnp)]))
    gas = cx.gas
    hj = jax.jit(lambda u: S2.hllc_codes(u, gas))
    hd = jax.jit(lambda c, pc: jnp.stack(A.hllc_changes(c, pc, jnp)))
    m40 = int(A.PARAMS["T1_ritz_m"])

    def lim(u):
        _, _, masks = fns["cap"](u)
        return masks

    def mstats(m, pm):
        a = ms0_j(m) if pm is None else ms_j(m, pm)
        return [int(x) for x in a]

    def hllc(u):
        return hj(u) if fam == "K" else None

    def hdiff(c, pc):
        if c is None or pc is None:
            return None
        return [int(x) for x in hd(c, pc)]

    def dot(a, b):
        return float(jnp.sum(a * b))

    def ritz(st, b, cap):
        w = st.norm.w
        mh = cap.get("mh")
        snap = A.snapshot_counters(mh)
        try:
            def op(v):
                Av = st.Aparts(v / w, diag=True)[0] * w
                return mh.apply(Av / w) * w
            r = A.arnoldi_ritz(op, b, m40, dot)
        finally:
            A.restore_counters(mh, snap)
        r["what"] = "Ritz values of M^-1 A (scaled space, Arnoldi %d from the first right side)" % m40
        return r

    def true_rel(st, b, out):
        w = st.norm.w
        Ad = st.Aparts(out[0] / w, diag=True)[0] * w
        bn = float(jnp.sqrt(jnp.sum(b * b)))
        return float(jnp.sqrt(jnp.sum((b - Ad) ** 2))) / bn if bn > 0 else None
    return types.SimpleNamespace(R=F.R, lim=lim, mstats=mstats, hllc=hllc, hdiff=hdiff, ritz=ritz,
                                 true_rel=true_rel, selftest=selftest)


# ------------------------------------------------------------------------------------------------ entry
def epath33(eid):
    return os.path.join(ENT33, eid.replace("|", "__") + ".json")


def done33(eid):
    return os.path.exists(epath33(eid))


def provenance33():
    out = dict(E31.provenance())
    for f in E33_FILES:
        p = os.path.join(HERE, f)
        out["E33/" + f] = E31.sha_file(p) if os.path.exists(p) else None
    return out


def write33(eid, row):
    q = parse33(eid)
    rec = {"entry_id": eid, "lane": LANE, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURMD_NODENAME"),
           "gpu": E31.GPU.get("kind"), "finished_utc": E31._now(), "code_sha256": provenance33(),
           "xla_flags": os.environ.get("XLA_FLAGS", ""), "refs_registry": E31.refs().get(E31.ref_key(q["case"])),
           "recon_arm": E31.RUN["recon"], "e33_spec": spec_version()}
    E31.atomic_json(epath33(eid), rec)
    E31.log("recorded %s status=%s" % (eid, row.get("status")))


def base_record():
    return {"weight_set": E31.SET, "start": "ramp (E31 spec 4.2)", "ramp_predictor": E31.RAMP_PREDICTOR["mode"],
            "h_ramp": E31.H_RAMP, "blend": "none (E31 Stage 4 not ruled)",
            "note": "the E31 runner's configuration as its run_entry installs it; update when Stage 3 is confirmed"}


def finalize(row, q):
    steps = row.get("steps") or ([row["step"]] if row.get("step") else [])
    e = {"arms": A.arms_token(q["arms"]), "switch_record": A.switch_record(q["arms"]), "base": base_record(),
         "fired_steps": dict(ST.fired), "fired_any": LG.fired_any(row) if row.get("steps") is not None else None,
         "t4a_restarts": list(ST.t4a), "t2_shadow": LG.shadow_stats(steps), "predictor_calls": dict(A.PRED),
         "spec": spec_version()}
    if "T1" in q["arms"] and row.get("steps") is not None:
        e["t1_ledger"] = LG.cell_ledger(row, q["fam"])
        e["t1_selftest"] = getattr(ST.tools, "selftest", None)
    if "T1" in q["arms"]:
        e["costs"] = "NOT REPORTED (T1: diagnostics pollute f and wall; spec T1)"
    return e


def run_entry33(eid):
    if done33(eid):
        print("already recorded: %s" % eid)
        return 0
    q = parse33(eid)
    arms, case, M, mode, opts, kind, fam = q["arms"], q["case"], q["M"], q["mode"], q["opts"], q["kind"], q["fam"]
    noop, na = A.noop_arms(arms, case, M, fam, "ramp", A.ramp_sizes_h, "conv" in opts, kind)
    if na or (arms and set(noop) == set(arms)):
        write33(eid, {"status": "not_run:" + ("not_applicable" if na else "identical_to_base"),
                      "why": na or "; ".join(noop.values()), "e33": {"arms": A.arms_token(arms), "noop": noop}})
        return 0
    E31.REFMODE["legacy"] = False
    if "rampie" in opts:
        E31.RAMP_PREDICTOR["mode"] = "ie"
    starter = "ramp"
    E31.SAVE_ALL["on"] = ("allst" in opts) or case == "HOT_64"
    E31.RUN["recon"] = "WENO5Z" if "weno5z" in opts else "UPWIND5"
    if not E31.claim(eid):
        print("== %s claimed by another live job" % eid)
        return 4
    n = E31.attempts_bump(eid, +1)
    if n > E31.MAX_ATTEMPTS:
        write33(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return 0
    d0 = E31.setup_process(case)
    if d0 is None:
        E31.attempts_bump(eid, -1)
        print("== no GPU visible to JAX: nothing recorded", flush=True)
        return 3
    E31.log("start %s (job %s, %s) arms=%s" % (eid, os.environ.get("SLURM_JOB_ID"), E31.GPU.get("kind"),
                                               A.arms_token(arms)))
    try:
        cx = E31.make_ctx31(case)
    except Exception as ex:
        import traceback
        write33(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                      "traceback": traceback.format_exc()[-3000:]})
        return 0
    # ---- the base, exactly as E31.run_entry installs it (order drift-checked against RUN_ENTRY_SEQUENCE)
    E31.O._capture()
    E31.forbid_rk3(cx)
    E31.stall2g_install()
    E31.install_ramp_predictor()
    if "conv" in opts:
        E31.install_conv()
    info = E31.O.install_set(E31.SET)
    hf = E31.OG.heat_form_install()
    assert hf == "T", hf
    # ---- the arms (one switch each; nothing else)
    tools = gpu_tools(cx, fam) if "T1" in arms else None
    install_arms(arms - set(noop), case, ns=gpu_ns(), tools=tools)
    t0 = time.perf_counter()
    try:
        nint = None if kind == "ONE" else E31.n_intervals(case, M, "OURS", mode)
        save_c = set()
        if kind == "OURS" and mode == "ext" and E31.CASES31[case]["K"]:
            save_c.add(int(math.floor(E31.CASES31[case]["K"] / M + 1e-9)) * M)
        if kind == "OURS":
            row = E31.Z.guarded(E31.march, cx, case, M, nint, eid, mode, starter, save_c)
        else:
            row = E31.Z.guarded(E31.one_step, cx, case, M, eid)
        if row is None:
            E31.attempts_bump(eid, -1)
            return 0
        row.update({k: v for k, v in E31.common31(cx, case).items() if k not in row})
        row["kind"], row["mode"], row["entry_wall_s"] = kind, mode, time.perf_counter() - t0
        row["starter_opt"] = starter
        row["set_info"] = info
        row["heat_form"] = hf
        row["mheat_counts_process"] = E31.O.mh_counts()
        row["guard"] = dict(E31.GB.GUARD)
        row["band"] = {k: v for k, v in E31.GB.BAND.items() if isinstance(v, (int, float, bool, str, type(None)))}
        row["stall2g_counts"] = dict(E31.STALL)
        row["asserts"] = {"det_flag_set_before_jax_import": (not E31.JAX_BEFORE)
                          and E31.DETFLAG in os.environ["XLA_FLAGS"], "rk3_start_forbidden": True,
                          "band_off": E31.GB.BAND["on"] is False,
                          "rk3_f_calls_in_start": (row.get("start") or {}).get("f_calls_rk3", 0)}
        assert row["asserts"]["rk3_f_calls_in_start"] == 0
        row["recon_arm"] = E31.RUN["recon"]
        row["live_stencil"] = cx.recon_info["flag"]
        row["e33"] = finalize(row, q)
        row["e33"]["noop_arms"] = noop
    finally:
        restore()
    write33(eid, row)
    return 0


# ------------------------------------------------------------------------------------------------ laptop checks
def drift_check():
    """The E31 names the add-on patches must still be resolved by the runner at call time, and run_entry must still
    install the base in RUN_ENTRY_SEQUENCE order with the option set E33 knows.  Raises on any drift."""
    import inspect
    out = {}
    for fn, names in RELIES.items():
        co = getattr(E31, fn).__code__.co_names
        miss = [n for n in names if n not in co]
        assert not miss, "E31.%s no longer resolves %s as globals: the E33 add-on would not reach it" % (fn, miss)
    out["globals"] = "ok (%s)" % ", ".join("%s->%s" % (k, "/".join(v)) for k, v in RELIES.items())
    src = inspect.getsource(E31.run_entry)
    pos = []
    for name in RUN_ENTRY_SEQUENCE:
        i = src.find(name + "(")
        assert i >= 0, "E31.run_entry no longer calls %s" % name
        pos.append(i)
    assert pos == sorted(pos), "E31.run_entry install order changed: %s" % (
        sorted(zip(pos, RUN_ENTRY_SEQUENCE)),)
    calls = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_.]*(?:install|_install)[A-Za-z0-9_]*)\(", src))
    known = {"stall2g_install", "install_ramp_predictor", "install_conv", "O.install_set", "OG.heat_form_install",
             "install_lim_hook"}
    new = sorted(calls - known)
    assert not new, "E31.run_entry installs something E33 does not replicate: %s" % new
    m = re.search(r"assert set\(opts\) <= (\{[^}]*\})", src)
    import ast
    assert m and ast.literal_eval(m.group(1)) == RUN_ENTRY_OPTS, "E31.run_entry option set changed: %s" % (m and m.group(1))
    out["run_entry"] = "ok (install order and option set unchanged)"
    sig = inspect.signature(E31.run_one_step)
    assert list(sig.parameters) == ["S", "cx", "hist", "dt", "mem", "e_hist", "j", "M"], sig
    sig = inspect.signature(E31.post_step)
    assert list(sig.parameters) == ["S", "st", "rec", "fam", "ramp"], sig
    out["signatures"] = "ok"
    return out


def base_id(eid):
    q = parse33(eid)
    kind = "ONE" if q["kind"] == "ONE" else "OURS"
    return "%s|%s|%s|%s" % (kind, q["case"], eid.split("|")[3], eid.split("|")[4])


def load_e31(e31_id):
    """The E31 base cell (any lane folder) with its step records."""
    for lane in ("R", "S", "K"):
        d = os.path.join(E31.RES, lane)
        p = os.path.join(d, "entries", e31_id.replace("|", "__") + ".json")
        if os.path.exists(p):
            return LG.load_cell(os.path.join(d, "entries"), os.path.join(d, "steps"), e31_id)
    return None


def identity(eid):
    """T8 identity check: an E33 cell on which no switch fired must reproduce the E31 base cell bit for bit (per-step
    numbers; end-state sha where both carry one).  Valid only on the same GPU kind (deterministic ops are per device)."""
    row = LG.load_cell(ENT33, STEPS33, eid)
    if row is None:
        return {"eid": eid, "status": "E33 cell not recorded"}
    b = load_e31(base_id(eid))
    if b is None:
        return {"eid": eid, "base": base_id(eid), "status": "base cell not recorded"}
    fired = LG.fired_any(row)
    rs_a = ((row.get("start") or {}).get("ramp_steps")) or []
    rs_b = ((b.get("start") or {}).get("ramp_steps")) or []
    ok_r, d_r = LG.identity_check(rs_a, rs_b)
    ok_s, d_s = LG.identity_check(row.get("steps") or [], b.get("steps") or [])
    return {"eid": eid, "base": base_id(eid), "fired_any": fired, "ramp_identical": ok_r, "steps_identical": ok_s,
            "first_difference": d_r or d_s, "verdict": ("n/a (an arm fired)" if fired else
                                                       ("IDENTICAL" if (ok_r and ok_s) else "DIFFERS: finding"))}


def t1_tables():
    cells = []
    if os.path.isdir(ENT33):
        for f in sorted(os.listdir(ENT33)):
            eid = f[:-5].replace("__", "|")
            if not f.endswith(".json") or not eid.startswith("E33|T1|"):
                continue
            q = parse33(eid)
            row = LG.load_cell(ENT33, STEPS33, eid)
            cells.append((q["case"], q["fam"], "WENO5Z" if "weno5z" in q["opts"] else "UPWIND5", row))
    return LG.t1_tables(cells)


def main():
    a = sys.argv[1:]
    if "--selftest" in a:
        print(json.dumps({"drift": drift_check(), "arms": list(A.ARMS), "spec": spec_version()}, indent=1))
    elif "--plan" in a:
        ids, skipped = plan(a[a.index("--plan") + 1])
        print("\n".join(ids))
        for e, why in skipped:
            print("# %s  -- %s" % (e, why))
    elif "--identity" in a:
        print(json.dumps(identity(a[a.index("--identity") + 1].replace("__", "|")), indent=1, default=str))
    elif "--t1-tables" in a:
        print(t1_tables())
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        parse33(eid)
        sys.exit(run_entry33(eid))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
