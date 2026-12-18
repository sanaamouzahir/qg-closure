"""hm_kh2d_run.py -- the "HERMES 2-D test" job: 2-D C0 (Lecoanet KH, drho/rho0 = 1, 256 x 512 x 5, paper-anchored), list A
rungs (CFL 0.5 / 0.35 / 0.25 / 0.18 = rungs 0-3, the HERM campaign's; rung 4 = CFL 0.65, dt 4.975e-4, pa's formula as
ht_spec rung 4), t 0 -> 8, saves t 0, 2, 4, 6, 8.  Spec: docs/SPEC_locked_test_job_20261217.md (17 Dec).

ADDITIVE beside hm_c0_run.py (efa0e09b; not edited; its helpers are imported).  The scheme code is the herm_hermes repo
(env HH_ROOT = a pinned checkout = 8f8838b7 + the logging commit 9d8b7901, additive files only):
  HERMES  cli.make_scheme("hermes", ...) = HERMESND, rules hermes_lock_20261208: hermes_lock.NDLock + core.lock_rules.PassLock
          through jax_nd/hermes_lock.make_passes._passes_v3 (the LOCKED in-loop HERMES; configs/schemes/hermes.yaml gate,
          pieces false), network LPW_s2 (uncoupled n2w12, 565 params, sha 5817a175), base HERMND g10p + lock6.
          Logging ON: jax_nd/hermes_judge.bind(SW_DEFAULT) = the same loop line for line + record-only pass rows
          (cos, |c_k|, rho_k, rejection reason + k, would-be exit decision); default switches = the lock bit for bit.
  HERM    cli.make_scheme("herm_nd", ...) = HERMND g10p + lock6 (the HERM-locked of the campaign; G1 lab = repo).
          Logging ON: HookLog on the pass_hook (|d_k|, <d_k, d_(k-1)>, |d_k - d_(k-1)| raw uncharged stop-test inner
          product, cos; rejection reason + k).  Noexit arms (both schemes): the would-be exit decision, evaluated with
          its action disabled by the pure lock.exit_decide (HookLog eval).
Arms (every output labels the exit rule ON / OFF):
  HL  HERMES-locked   exit rule ON  (flags lock6)
  RL  HERM-locked     exit rule ON  (flags lock6)
  HX  HERMES-noexit   exit rule OFF (flags lock6 with exit_rule False: jax_nd/lock.install skips install_exit_rule)
  RX  HERM-noexit     exit rule OFF
  HERM-locked reuse switch HM_HERM_REUSE (no default): "lab" = RL rungs 0-3 are the lab campaign runs
  (HERM_RUN/runs/C0/rung<r>, states t 0..8), not run here; "run" = RL rungs 0-3 run here on the repo code.  RL rung 4
  (CFL 0.65) always runs here.  Arms HL / RL are queued first (priority 0), HX / RX after (priority 1).
Phases:
  gate   G1 lab pa HERM = repo HERM (C0 production grid, 3 steps, every key bitwise; hm_c0's G1, here on HH_ROOT and on
         every extra root in HM_G1_ROOTS); G2 HERMES-zero (logging ON) = HERM bitwise over G_STEPS steps; G3 the network
         (565 params, n2w12, file sha); G4 price of one fire in f (timed alone); G5 the exit flag reaches the scheme in
         every arm (flags, describe, r4_exit_installed, the judge loop installed on HERMES arms); G6 exit OFF == ON bitwise
         (HERMES and HERM) over the stretch where the ON run's exit rule never acted; G7 logging ON == logging OFF
         bitwise, HERMES-locked (judge rows) and HERM-locked (HookLog pass rows): states, passes, ledger, lock counts,
         v3 counters, exit log; G9 the noexit arms' would-be exit evaluator (HookLog eval) is inert, same checks; G8 rung builder: the rung-0..3 copy = PA.build
         (dt, cfl, n_out) and rung 4 dt = 4.975e-4.
  child  one (arm, rung) run t 0 -> T_END, resumable (hm_c0's checkpoint / witness / dye code)
  pool   every unfinished task packed on one GPU (fixed share per process), crashed tasks relaunched (<= 2 per segment)
  post   errors HERMES vs HERM (stop-test weighted norm + rel L2 per field, population = the full field, all
         256 x 512 x 5 cells), ref_h2 errors as a side column, cost f + f_fd dedup (hm_resumes 6810e082), fires apart."""
import argparse
import csv
import glob
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import hm_c0_run as B                                                   # noqa: E402  (helpers only; not edited)

CID = "C0"
COEF = 2e-05
CFL_EXTRA = 0.65                                                        # rung 4 (list A, ht_spec C_EXTRA_CFL)
RUNGS = (0, 1, 2, 3, 4)
ARMS = {
    "HL": dict(label="HERMES-locked", scheme="hermes", exit=True, prio=0),
    "RL": dict(label="HERM-locked", scheme="herm", exit=True, prio=0),
    "HX": dict(label="HERMES-noexit", scheme="hermes", exit=False, prio=1),
    "RX": dict(label="HERM-noexit", scheme="herm", exit=False, prio=1),
}
PAIRS = (("HL", "RL", "main"), ("HX", "RX", "main"), ("HL", "RX", "cross"), ("HX", "RL", "cross"))
N_SCALE = B.N_SCALE
T_END = B.T_END
T_SAVE = B.T_SAVE
T_ERR = B.T_ERR
CKPT_DT = float(os.environ.get("HM_TEST_CKPT_DT") or B.CKPT_DT)       # HM_TEST_*: G10 subprocesses only (job unsets)
STOP_CKPT_T = float(os.environ.get("HM_TEST_STOP_CKPT_T") or -1.0)     # G10: stop (as on TERM) STOP_PAST steps after
STOP_PAST = int(os.environ.get("HM_TEST_STOP_PAST") or 0)               #   the first full checkpoint at t >= STOP_CKPT_T
G10_DUMP = bool(os.environ.get("HM_TEST_G10_DUMP"))                     # G10: per-step state hashes + grid states
RESUME_OLD = bool(os.environ.get("HM_TEST_RESUME_OLD"))                 # G10 probe: ignore the saved scheme state
BRANCH_T = 1.0                                                          # production: u+q kept at t 1 (probe branch)
PROBE_T_END = 4.0                                                       # probe tasks: old-style restart at 1 -> t 4
PROBE_TASKS = (("HL", 0), ("HL", 4), ("RL", 4))                         # probe tasks (production references exist)
G_STEPS = int(os.environ.get("HM_G_STEPS") or 40)
SHARE_GB = float(os.environ.get("HM_SHARE_GB") or 12.0)                 # GPU memory share per process (HERMES peak ~7 GB)
NPROC_MAX = int(os.environ.get("HM_NPROC_MAX") or 10)
CARD_FRAC = 0.90


def pack(card_gb):
    """the production packing: (memory fraction per process, processes per GPU) -- the pool AND every gate use this"""
    fr = min(CARD_FRAC, SHARE_GB / card_gb)
    return fr, max(1, min(NPROC_MAX, int(CARD_FRAC / fr + 1e-9)))
RELAUNCH_MAX = 2
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E", "rho_c", "rho_dye")
STOP = {"flag": False}
wjson, rjson, sha_file, sname, same_bits, max_abs_diff, to_np = (B.wjson, B.rjson, B.sha_file, B.sname, B.same_bits,
                                                                  B.max_abs_diff, B.to_np)


def _term(sig, frm):
    STOP["flag"] = True


def exit_lbl(arm):
    return "exit rule ON" if ARMS[arm]["exit"] else "exit rule OFF"


def arm_lbl(arm):
    return "%s (%s)" % (ARMS[arm]["label"], exit_lbl(arm))


def tdir(out, arm, rung, probe=False):
    return os.path.join(out, "runs", CID + ("_probe" if probe else ""),
                        "%s_exit%s_rung%d" % (ARMS[arm]["label"].replace("-", "_"), "ON" if ARMS[arm]["exit"] else "OFF",
                                              int(rung)))


def reuse_mode():
    m = os.environ.get("HM_HERM_REUSE")
    if m not in ("lab", "run"):
        raise SystemExit("hm_kh2d: HM_HERM_REUSE must be 'lab' or 'run' (got %r); it has no default" % m)
    return m


def herm_run():
    return os.environ.get("HERM_RUN") or "/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/campaign_2d_2"


def lab_herm_dir(rung):
    return os.path.join(herm_run(), "runs", CID, "rung%d" % int(rung))


# ------------------------------------------------------------------------------------------------ case + scheme
def build_case(rung):
    """rungs 0-3: herm_hermes paper_anchored.build (the campaign's); rung 4: the same body with CFL 0.65 appended to the
    family's ladder (pa's dt formula: dt = 0.1 / ceil(0.1 s0 / (dx_min CFL)), s0 = max(c+|u|)(u0))"""
    B.hh_paths()
    from herm_hermes.cases import paper_anchored as PA
    if int(rung) < 4:
        return PA.build(CID, rung=int(rung), coef=COEF, n_scale=N_SCALE)
    return _build_extra(PA, CFL_EXTRA, 4)


def _build_extra(PA, cfl_x, rung_id):
    import math
    from herm_hermes.cases import jaxfluids_common as JC
    from herm_hermes.operators.jaxfluids import context as CX
    sp = PA.spec(CID, COEF, N_SCALE)
    cx = CX.make_context(sp)
    c = PA.case(CID)
    fam = c["fam"]
    s0, dxm = float(cx.smax(cx.S.u)), min(float(v) for v in cx.ops.sc.dx)
    rg = list(PA.rungs(fam, s0, dxm))
    n_out = int(math.ceil(PA.DT_OUT * s0 / (dxm * cfl_x)))
    dt = PA.DT_OUT / n_out
    rg.append((cfl_x, dt, n_out, int(round(PA.T_END / dt))))
    cfl, dt, n_out, n_steps = rg[rung_id]
    layout = "slab" if c["dim"] == 2 else "d3"
    meta = dict(case_id=CID, family=fam, law=c["law"], D_target=c["D"], coef=sp["coef"], nu=sp["nu"], K=sp["law"],
                paper=c["paper"], role=c["role"], rung=int(rung_id), cfl=cfl, n_per_out=n_out, rungs=rg,
                t_early=PA.T_EARLY[fam], dye=(fam == "C"), n_scale=float(N_SCALE),
                extra_rung="CFL %g appended to family %s's ladder (hm_kh2d; ht_spec rung 4)" % (cfl_x, fam))
    return JC.to_case(cx, "PA_%s" % CID, c["dim"], layout, dt, PA.T_END, PA.T_SAVE[fam], meta, t0=0.0)


def flags_of(arm):
    B.hh_paths()
    from herm_hermes.schemes.herm.jax_nd import lock as JL
    fl = dict(JL.FLAGS_LOCK6)
    fl["exit_rule"] = bool(ARMS[arm]["exit"])
    return fl


class HookLog:
    """record-only logger on the scheme's pass_hook (rhem3 / hermes_lock emit begin / pass / end events; the hook's
    return value is not read by the loops).  Two parts, each switchable:
      cos   (HERM arms; HERMES arms have the judge rows): per pass |d_k| (the event's stop-test norm value), <d_k, d_(k-1)>
            and |d_k - d_(k-1)| in the RAW uncharged stop-test inner product (sch.p._p, as the judge rows), cos; d_(k-1)
            = the previous pass's plain d of the same attempt (full or piece); one row per rejected attempt (reason, k =
            the last pass that reached the hook).
      eval  (noexit arms): the would-be budget-exit decision with its action disabled, from the PURE jax_nd/lock.exit_decide
            on the same arguments the locked loops pass (full members only, as install_exit_rule): a plain (HERM kind)
            pass with its own decision (act, test) and (nd, q); a corrected / after pass that continues with (nD, q_rule).
            floor = o['newton_tol'], e_ref = sch._v3_eref at the attempt's h, theta = sch.theta, budget = lock.BUDGET.
    Lists sch.hook_log / sch.hook_rejects / sch.exit_eval (cleared in place by the writer)."""

    def __init__(self, sch, cos, ev):
        from herm_hermes.schemes.herm.jax_nd import lock as JL
        self.JL, self.sch, self.cos, self.ev = JL, sch, bool(cos), bool(ev)
        self.raw = getattr(sch.p, "_p", sch.p)
        self.inner = sch.pass_hook
        self.st = dict(att=0, kind=None, d_prev=None, nd_prev=None, k_last=None, e_ref=None)
        sch.hook_log, sch.hook_rejects, sch.exit_eval = [], [], []
        sch.hook_logger = self
        sch.pass_hook = self

    def __call__(self, ev):
        try:
            self._note(ev)
        except Exception as ex:  # noqa: BLE001  (record-only: never alters the run)
            self.sch.hook_log.append(dict(log_error="%s: %s" % (type(ex).__name__, str(ex)[:200])))
        return self.inner(ev) if self.inner is not None else None

    def _note(self, ev):
        e, kind, st, sch = ev.get("ev"), ev.get("kind"), self.st, self.sch
        if e == "begin":
            st.update(att=st["att"] + 1, kind=kind, d_prev=None, nd_prev=None, k_last=None,
                      e_ref=(sch._v3_eref.get(float(ev["h"])) if kind == "full" and "h" in ev else None))
            return
        if e == "end":
            if not ev.get("ok") and self.cos:
                sch.hook_rejects.append(dict(att=st["att"], kind=kind, k=st["k_last"], reason=str(ev.get("reason"))))
            return
        if e != "pass":
            return
        k, d, nd = int(ev["k"]), ev.get("d"), ev.get("nd")
        st["k_last"] = k
        if self.cos:
            r = dict(att=st["att"], piece=(kind == "piece"), k=k, nd=(None if nd is None else float(nd)),
                     nd_prev=st["nd_prev"], dot=None, ndiff=None, cos=None, q=(None if ev.get("q") is None else float(ev["q"])),
                     act=ev.get("act"), test=ev.get("test"), lock=ev.get("lock"))
            if d is not None and st["d_prev"] is not None:
                r["ndiff"] = float(self.raw.norm(d - st["d_prev"]))
                r["dot"] = float(self.raw.dot(d, st["d_prev"]))
                den = (r["nd"] or 0.0) * (st["nd_prev"] or 0.0)
                r["cos"] = r["dot"] / den if den > 0.0 else None
            sch.hook_log.append(r)
            st.update(d_prev=d, nd_prev=r["nd"])
        if self.ev and kind == "full":
            lock = ev.get("lock")
            act, test = ev.get("act"), ev.get("test")
            if lock in (None, "HERM", "herm"):
                res, ndx, q = ((act, test) if act is not None else (None, None)), ev.get("nd"), ev.get("q")
            elif act is None:
                res, ndx, q = (None, None), ev.get("nD"), ev.get("q")
            else:
                return
            if ndx is None:
                return
            _, info = self.JL.exit_decide(res, k, float(ndx), float(ev["nu"]), q, float(sch.o["newton_tol"]), st["e_ref"],
                                          float(sch.theta), self.JL.BUDGET)
            if info is not None:
                sch.exit_eval.append(dict(info, att=st["att"], lock=lock, would_reject=bool(info["acted"]), acted=False,
                                          note="evaluated with the action disabled (noexit arm)"))


def make_integ(case, arm, net, log=True, ev=None):
    """net: weights path, or 'zero' (HERMES with the zero corrector, G2 only).  log: pass logging ON (HERMES: bind
    SW_DEFAULT around the construction; HERM: HookLog cos part).  ev: the would-be exit evaluator (default: on for the
    noexit arms when log is on)"""
    root = B.hh_paths()
    from herm_hermes import cli
    cfg = os.path.join(root, "configs")
    opts = dict(flags=flags_of(arm))
    ev = (log and not ARMS[arm]["exit"]) if ev is None else bool(ev)
    if ARMS[arm]["scheme"] == "herm":
        integ = cli.make_scheme("herm_nd", case, cfg, options=opts)[0]
    else:
        from herm_hermes.core import judge_rules as JR
        from herm_hermes.schemes.herm.jax_nd import hermes_judge as HJ
        restore = HJ.bind(JR.SW_DEFAULT) if log else None
        try:
            integ = cli.make_scheme("hermes", case, cfg, corrector_params=(None if net == "zero" else net), options=opts)[0]
        finally:
            if restore is not None:
                restore()
    cos = log and ARMS[arm]["scheme"] == "herm"
    if cos or ev:
        HookLog(integ._sch, cos, ev)
    return integ


def verify_scheme(integ, arm, log=True):
    """G5 / child start: the exit flag and the loop really reach the scheme"""
    from herm_hermes.core import judge_rules as JR
    sch = integ._sch
    desc = integ.describe()
    want = bool(ARMS[arm]["exit"])
    got = dict(flags=dict(getattr(sch, "hl_flags", {}) or {}), describe_exit_rule=desc.get("exit_rule"),
               r4_exit_installed=bool(getattr(sch, "r4_exit_installed", False)),
               r4_exit_act=bool(getattr(sch, "r4_exit_act", False)), exit_budget=desc.get("exit_budget"),
               rule_version=desc.get("rule_version"), hermes_lock=type(getattr(sch, "hermes_lock", None)).__name__,
               judge_switches=getattr(sch, "judge_switches", None), has_judge_log=hasattr(sch, "judge_log"),
               passes_v3=getattr(getattr(sch, "_passes_v3", None), "__qualname__", None),
               hook_cos=getattr(getattr(sch, "hook_logger", None), "cos", False),
               hook_exit_eval=getattr(getattr(sch, "hook_logger", None), "ev", False))
    bad = []
    if got["flags"].get("exit_rule") is not want:
        bad.append("hl_flags exit_rule %r" % got["flags"].get("exit_rule"))
    if got["describe_exit_rule"] is not want:
        bad.append("describe exit_rule %r" % got["describe_exit_rule"])
    if got["r4_exit_installed"] is not want or got["r4_exit_act"] is not want:
        bad.append("r4_exit_installed/act %r/%r" % (got["r4_exit_installed"], got["r4_exit_act"]))
    if want and got["exit_budget"] != 19:
        bad.append("exit_budget %r" % got["exit_budget"])
    if ARMS[arm]["scheme"] == "hermes":
        if got["rule_version"] in (None, "") or "hermes_lock_20261208" not in str(got["rule_version"]):
            bad.append("rule_version %r" % got["rule_version"])
        if got["hermes_lock"] != "NDLock":
            bad.append("hermes_lock %r" % got["hermes_lock"])
        if log and (got["judge_switches"] != JR.SW_DEFAULT or not got["has_judge_log"]):
            bad.append("judge loop not installed with SW_DEFAULT (%r)" % got["judge_switches"])
        if not log and got["has_judge_log"]:
            bad.append("judge loop installed although logging is off")
    else:
        if got["hermes_lock"] != "NoneType":
            bad.append("HERM arm carries a hermes_lock")
        if got["hook_cos"] is not bool(log):
            bad.append("HERM pass logger %r with log %r" % (got["hook_cos"], log))
    if got["hook_exit_eval"] is not bool(log and not want):
        bad.append("exit evaluator %r (want %r)" % (got["hook_exit_eval"], bool(log and not want)))
    got.update(ok=not bad, bad=bad, arm=arm, label=arm_lbl(arm))
    return got


# ------------------------------------------------------------------------------------------------ child
def child(a):
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGUSR1, _term)
    B.hh_paths()
    import jax
    import jax.numpy as jnp
    from herm_hermes.cases.twod import dye as DY
    from herm_hermes.core import StepFailure
    import hashlib
    import hm_kh2d_state as ST
    arm, rung = a.arm, int(a.rung)
    probe = bool(getattr(a, "probe", False))
    d = tdir(a.out, arm, rung, probe)
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    case = build_case(rung)
    dt = float(case.dt)
    if rung < 4:
        hm_ = rjson(os.path.join(lab_herm_dir(rung), "meta.json"))
        if not hm_ or hm_.get("dt_repr") != repr(dt) or float(hm_.get("coef")) != COEF:
            wjson(os.path.join(d, "fail.json"), dict(why="dt or coef differ from the lab HERM task", herm=lab_herm_dir(rung),
                                                     herm_dt=(hm_ or {}).get("dt_repr"), dt=repr(dt),
                                                     herm_coef=(hm_ or {}).get("coef"), coef=COEF))
            return 4
    net = a.net if ARMS[arm]["scheme"] == "hermes" else None
    integ = make_integ(case, arm, net, log=True)
    vs = verify_scheme(integ, arm, log=True)
    if not vs["ok"]:
        wjson(os.path.join(d, "fail.json"), dict(why="scheme check failed", verify=vs))
        return 4
    sch = integ._sch
    desc = integ.describe()
    meta_p = os.path.join(d, "meta.json")
    meta = rjson(meta_p)
    netinfo = B.net_info(net) if net else None
    if meta is None:
        np.save(os.path.join(d, "norm_w.npy"), np.asarray(case.problem.w))
        meta = dict(case=CID, arm=arm, arm_label=arm_lbl(arm), exit_rule=exit_lbl(arm), rung=rung, cfl=case.meta["cfl"],
                    dt=dt, dt_repr=repr(dt), t_end=T_END, t_save=list(T_SAVE), coef=COEF, n_scale=N_SCALE,
                    h_rk3=case.meta["h_rk3"], flux_d=case.meta["flux_d"], lambda_max=case.meta["lambda_max"], net=netinfo,
                    verify=vs, lock=dict(rule_version=desc.get("rule_version"), gate=desc.get("gate"),
                                         net_checksum=desc.get("net_checksum"), exit_rule=desc.get("exit_rule"),
                                         exit_budget=desc.get("exit_budget"), flags=desc.get("flags")),
                    logging="ON (hermes_judge SW_DEFAULT pass rows)" if net else "pass records only (HERM: no PassLock)",
                    hh_root=os.environ["HH_ROOT"], hh_commit=os.environ.get("HH_COMMIT"), lab_tree=os.environ.get("HM_TREE"),
                    scheme=("HERMES locked (herm_hermes hermes_lock / PassLock) on HERMND" if net else "HERM (HERMND g10p)"),
                    dye="herm_hermes.cases.twod.dye.Dye beside the flow", resume=("checkpoint every %g with the full scheme state (hm_kh2d_state %s): exact resume, no "
                                "ramp; a checkpoint without it (older tree, probe branch): start ramp, flagged in "
                                "resume_inexact.json" % (CKPT_DT, ST.FMT)),
                    probe=(dict(restart_t=BRANCH_T, t_end=PROBE_T_END, reference=tdir(a.out, arm, rung)) if probe else None),
                    herm_reuse=os.environ.get("HM_HERM_REUSE"))
        wjson(meta_p, meta)
    elif float(meta["dt"]) != dt or (net and meta["net"]["sha256_file"] != sha_file(net)) or meta["arm"] != arm:
        raise SystemExit("hm_kh2d: dt, network or arm differ from this task's meta.json")
    D = DY.Dye(jax, jnp, case.meta["context"].ops.sc.dx)
    ck = rjson(os.path.join(d, "ckpt.json"))
    full, rmode, inexact = None, "fresh", None
    if ck:
        p = os.path.join(d, ck.get("npy") or "ckpt.npy")
        fz = ck.get("full")
        why_bad = None
        if not os.path.isfile(p) or sha_file(p) != ck["sha256"]:
            why_bad = "latest u + q file fails its sha"
        elif fz and (not os.path.isfile(os.path.join(d, fz["file"])) or ST.sha256(os.path.join(d, fz["file"])) != fz["sha256"]):
            why_bad = "latest scheme-state file fails its sha"
        if why_bad is not None:
            pv = ck.get("prev")
            pp = os.path.join(d, pv["npy"]) if pv else None
            if not pv or not os.path.isfile(pp) or sha_file(pp) != pv["sha256"]:
                raise SystemExit("hm_kh2d: %s and no valid previous slot" % why_bad)
            ck = dict(pv, full=None, fallback_from=dict(t=ck["t"], k=ck["k"], why=why_bad))
            p, fz = pp, None
        U = np.load(p)
        u, q, t, k = jnp.asarray(U[:5]), jnp.asarray(U[5:]), float(ck["t"]), int(ck["k"])
        if fz and not RESUME_OLD:
            # exact resume: the saved scheme state into this fresh integrator; the start ramp is skipped
            ST.restore(integ, ST.load(os.path.join(d, fz["file"]), fz["sha256"]))
            S0 = integ._S
            if S0 is None or not same_bits(to_np(S0["u"]), U[:5]) or float(S0["t"]) != t:
                raise SystemExit("hm_kh2d: restored scheme state does not match the checkpoint's u / t")
            vs2 = verify_scheme(integ, arm, log=True)
            hk_ = getattr(sch, "hook_logger", None)
            chain = [sch.pass_hook] + [c.cell_contents for c in (getattr(sch.pass_hook, "__closure__", None) or ())]
            if not vs2["ok"] or (hk_ is not None and not any(x is hk_ for x in chain)):
                wjson(os.path.join(d, "fail.json"), dict(why="scheme check failed after the state restore", verify=vs2))
                return 4
            u, t = S0["u"], float(ck.get("t_loop", t))
            full, rmode = fz, "exact"
        elif k == 0 and t == 0.0:
            rmode = "ramp from t 0 (= the fresh start)"
        else:
            rmode = "ramp (inexact)"
            inexact = dict(t=t, k=k, why=("forced (HM_TEST_RESUME_OLD)" if fz else
                                         ("previous slot (u + q), start ramp: %s at t %s" % (
                                             ck["fallback_from"]["why"], ck["fallback_from"]["t"]))
                                         if ck.get("fallback_from") else
                                         "checkpoint without the scheme state (older tree, start ramp, or probe branch)"))
    else:
        u = case.u0
        q = DY.initial_augmented(np, jnp, u)[5:]
        t, k = 0.0, 0
    wit_p, wit_j = os.path.join(d, "witness.npy"), os.path.join(d, "witness.json")
    W_prev = None
    if ck and os.path.isfile(wit_j) and os.path.isfile(wit_p):
        wj = rjson(wit_j)
        if wj and abs(float(wj["ckpt_t"]) - t) < 0.5 * dt and int(wj["ckpt_k"]) == k and sha_file(wit_p) == wj["sha256"]:
            W_prev = (np.load(wit_p), wj)
    seg = os.path.join(d, "seg_%02d" % len(glob.glob(os.path.join(d, "seg_*"))))
    os.makedirs(seg)
    if inexact is not None:
        ri = rjson(os.path.join(d, "resume_inexact.json"), []) or []
        ri.append(dict(inexact, seg=os.path.basename(seg), utc=time.strftime("%FT%TZ", time.gmtime())))
        wjson(os.path.join(d, "resume_inexact.json"), ri)
    wjson(os.path.join(seg, "start.json"), dict(t0=t, k0=k, resumed=bool(ck), resume_mode=rmode,
                                                resume_inexact=inexact is not None, job=os.environ.get("SLURM_JOB_ID"),
                                                restart=os.environ.get("SLURM_RESTART_COUNT"), arm_label=arm_lbl(arm),
                                                utc=time.strftime("%FT%TZ", time.gmtime())))
    fs = open(os.path.join(seg, "steps.jsonl"), "w", buffering=1)
    fp = open(os.path.join(seg, "passes.jsonl"), "w", buffering=1)
    fj = open(os.path.join(seg, "judge_log.jsonl"), "w", buffering=1) if net else None
    fr = open(os.path.join(seg, "judge_rejects.jsonl"), "w", buffering=1) if net else None
    hk = getattr(sch, "hook_logger", None)
    fhl = open(os.path.join(seg, "herm_pass_log.jsonl"), "w", buffering=1) if (hk is not None and hk.cos) else None
    fhr = open(os.path.join(seg, "herm_rejects.jsonl"), "w", buffering=1) if (hk is not None and hk.cos) else None
    fev = open(os.path.join(seg, "exit_eval.jsonl"), "w", buffering=1) if (hk is not None and hk.ev) else None
    fx = open(os.path.join(seg, "exit_log.jsonl"), "w", buffering=1)
    f_of = case.problem.f
    if full is None:
        box = dict(u=u, f=f_of(u, t), t=t, nx=len(getattr(sch, "r4_log", [])))
    else:                                       # as the uninterrupted run left it after step k (+ witness at k + 2)
        S0 = integ._S
        box = dict(u=S0["u"], f=S0["f"], t=float(S0["t"]), nx=len(getattr(sch, "r4_log", [])), wk=k + 2,
                   wct=float(ck["t"]), wck=k)
    fg = open(os.path.join(seg, "g10_states.jsonl"), "w", buffering=1) if G10_DUMP else None

    def hsh(x):
        return hashlib.sha256(np.ascontiguousarray(to_np(x)).tobytes()).hexdigest()

    def advance(u1, f1, t1, kk):
        """hm_c0_run.child's advance, verbatim: dye, saves, rolling checkpoint, witness"""
        nonlocal q
        h = float(t1) - float(box["t"])
        if h > 0.0:
            q = D.step(q, box["u"], box["f"], u1, f1, h)
        box.update(u=u1, f=f1, t=float(t1))
        for ts in on_grid(float(t1), T_SAVE):
            np.save(os.path.join(d, sname(ts)), np.concatenate([to_np(u1), to_np(q)]))
        if fg is not None:
            fg.write(json.dumps(dict(k=kk, t=float(t1), u_sha=hsh(u1), q_sha=hsh(q))) + "\n")
            if (on_grid(float(t1), [CKPT_DT * round(float(t1) / CKPT_DT)])
                    and CKPT_DT * round(float(t1) / CKPT_DT) > G10_TRES + 1e-9):
                np.save(os.path.join(d, "g10_t%.4f.npy" % (CKPT_DT * round(float(t1) / CKPT_DT))),
                        np.concatenate([to_np(u1), to_np(q)]))
        bj = os.path.join(d, "branch_t%g.json" % BRANCH_T)
        if not probe and on_grid(float(t1), [BRANCH_T]) and not os.path.isfile(bj):
            pb = os.path.join(d, "branch_t%g.npy" % BRANCH_T)
            np.save(pb, np.concatenate([to_np(u1), to_np(q)]))
            wjson(bj, dict(t=float(t1), k=kk, sha256=sha_file(pb), seg=os.path.basename(seg),
                           after_inexact_resume=os.path.isfile(os.path.join(d, "resume_inexact.json"))))
        if on_grid(float(t1), [CKPT_DT * round(float(t1) / CKPT_DT)]):
            save_ck(u1, float(t1), kk)
            box.update(wk=kk + 2, wct=float(t1), wck=kk)
        if kk == box.get("wk"):
            V = np.concatenate([to_np(u1), to_np(q)])
            if ck and not box.get("cmp_done"):
                box["cmp_done"] = True
                cmp = dict(t=float(t1), k=kk, ckpt_t=box["wct"], ckpt_k=box["wck"], witness=W_prev is not None)
                if W_prev is not None:
                    Wv, wj = W_prev
                    cmp.update(witness_seg=wj.get("seg"), witness_t=wj.get("t"), witness_k=wj.get("k"),
                               bitwise=same_bits(V, Wv), max_abs=max_abs_diff(V, Wv),
                               max_abs_ch=[max_abs_diff(V[c], Wv[c]) for c in range(V.shape[0])],
                               rel_l2_flow=float(np.linalg.norm(V[:5] - Wv[:5]) / np.linalg.norm(Wv[:5])),
                               same_step=(int(wj.get("k", -1)) == kk))
                wjson(os.path.join(seg, "resume_cmp.json"), cmp)
            np.save(wit_p + ".tmp.npy", V)
            os.replace(wit_p + ".tmp.npy", wit_p)
            wjson(wit_j, dict(t=float(t1), k=kk, ckpt_t=box["wct"], ckpt_k=box["wck"], sha256=sha_file(wit_p),
                              seg=os.path.basename(seg)))

    def flush_logs(kk, t_step):
        """the record-only logs of the step just done, written and dropped from memory (lists cleared IN PLACE: the
        judge loop holds the same list objects)"""
        if fj is not None:
            for r in sch.judge_log:
                fj.write(json.dumps(dict(r, step_k=kk, t_step=t_step, arm=arm, arm_label=arm_lbl(arm),
                                         judge_arm=r.get("arm")), default=str) + "\n")
            del sch.judge_log[:]
            for r in sch.judge_rejects:
                fr.write(json.dumps(dict(r, step_k=kk, t_step=t_step, arm_label=arm_lbl(arm)), default=str) + "\n")
            del sch.judge_rejects[:]
        for fh_, lst in ((fhl, getattr(sch, "hook_log", None)), (fhr, getattr(sch, "hook_rejects", None)),
                         (fev, getattr(sch, "exit_eval", None))):
            if fh_ is not None and lst is not None:
                for r in lst:
                    fh_.write(json.dumps(dict(r, step_k=kk, t_step=t_step, arm=arm, arm_label=arm_lbl(arm)), default=str)
                              + "\n")
                del lst[:]
        lg = getattr(sch, "r4_log", None)
        if lg is not None and len(lg) > box["nx"]:
            for r in lg[box["nx"]:]:
                fx.write(json.dumps(dict(r, step_k=kk, t_step=t_step, arm_label=arm_lbl(arm)), default=str) + "\n")
            box["nx"] = len(lg)

    def log(rec, kk, kind):
        row = rec.as_row()
        row.update(seg=os.path.basename(seg), k=kk, row=kind, ledger=rec.ledger, piece_levels=rec.piece_levels,
                   arm=arm, exit_rule=exit_lbl(arm))
        fs.write(json.dumps(row, default=str) + "\n")
        for p in rec.passes:
            pr = p.as_dict()
            pr.update(seg=os.path.basename(seg), k=kk, t=rec.t, accepted=rec.accepted, kind=rec.kind)
            fp.write(json.dumps(pr, default=str) + "\n")

    def save_ck(uu, tt, kk):
        """u + q in two alternating slots (latest + previous); the scheme state ONLY for the latest, in one file
        ckpt_state.pkl (tmp + fsync + rename, sha in ckpt.json, verified on load; a bad latest falls back to the
        previous slot's u + q with the start ramp, flagged).  The state goes in only when uu is the integrator's current
        state (the start ramp's earlier states get u + q only)"""
        U = np.concatenate([to_np(uu), to_np(q)])
        old = rjson(os.path.join(d, "ckpt.json"), {}) or {}
        slot = "B" if old.get("slot") == "A" else "A"
        p = os.path.join(d, "ckpt_%s.npy" % slot)
        with open(p + ".tmp", "wb") as fh:
            np.save(fh, U)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(p + ".tmp", p)
        prev = (dict(t=old["t"], k=old["k"], t_loop=old.get("t_loop"), npy=old["npy"], sha256=old["sha256"])
                if old.get("npy") and old.get("slot") in ("A", "B") else None)
        js = dict(t=tt, k=kk, t_loop=float(t), sha256=sha_file(p), npy=os.path.basename(p), slot=slot,
                  seg=os.path.basename(seg), full=None, prev=prev)
        S_ = integ._S
        if S_ is not None and uu is S_["u"] and float(S_["t"]) == tt:
            tree, rp = ST.capture(integ)
            pf = os.path.join(d, "ckpt_state.pkl")
            js["full"] = dict(file=os.path.basename(pf), sha256=ST.dump(pf, tree), fmt=ST.FMT, skipped=rp["skipped"],
                              L=rp["L"], sizes_mb=rp["sizes_mb"])
            if STOP_CKPT_T >= 0.0 and tt >= STOP_CKPT_T - 0.5 * dt and "stop_k" not in box:
                box["stop_k"] = kk + STOP_PAST
                wjson(os.path.join(seg, "stop.json"), dict(ckpt_k=kk, ckpt_t=tt, stop_k=kk + STOP_PAST))
        wjson(os.path.join(d, "ckpt.json"), js)

    def on_grid(tt, grid):
        return [g for g in grid if abs(tt - g) < 0.5 * dt]

    def mem_peak():
        try:
            return int((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0))
        except Exception:  # noqa: BLE001
            return None

    status, err, w0 = "running", None, time.time()
    try:
        if full is None:
            u, t, srecs = integ.start(u, t, dt)
            S = integ._S
            for j, (tt, key) in enumerate(((float(S["t"]) - 2.0 * dt, "q"), (float(S["t"]) - dt, "m"), (float(S["t"]), ""))):
                advance(S["u" + key], S["f" + key], tt, k + j)
            for r in srecs:
                log(r, k, "start")
            flush_logs(k, float(srecs[0].t) if srecs else t)
            k += 2
        while t < T_END - 0.5 * dt and not STOP["flag"]:
            u, rec = integ.step(u, t, dt)
            t = rec.t + rec.dt
            k += 1
            S = integ._S
            log(rec, k, "step")
            flush_logs(k, float(rec.t))
            advance(S["u"], S["f"], float(S["t"]), k)
            if "stop_k" in box and k >= box["stop_k"]:
                STOP["flag"] = True
        status = "term" if STOP["flag"] and t < T_END - 0.5 * dt else "ok"
    except StepFailure as ex:
        status, err = "failed", str(ex)
        try:
            flush_logs(k, t)
        except Exception:  # noqa: BLE001
            pass
    for fh in (fs, fp, fj, fr, fx, fhl, fhr, fev, fg):
        if fh is not None:
            fh.close()
    if os.environ.get("HM_SMOKE") or G10_DUMP:
        np.save(os.path.join(seg, "last.npy"), np.concatenate([to_np(u), to_np(q)]))
    end = dict(status=status, err=err, t_reached=float(t), k=k, wall_s=time.time() - w0, arm=arm, arm_label=arm_lbl(arm),
               exit_rule=exit_lbl(arm), ledger_total=dict(integ.ledger.counts()),
               lock_counts=getattr(integ, "lock_counts", {}), v3cnt={kk_: int(v) for kk_, v in sch.v3cnt.items()
                                                                      if isinstance(v, (int, np.integer))},
               resume_mode=rmode, gpu_peak_bytes=mem_peak(), utc=time.strftime("%FT%TZ", time.gmtime()), rule_version=desc.get("rule_version"))
    wjson(os.path.join(seg, "end.json"), end)
    if status == "term":
        return 75
    if status != "ok":
        wjson(os.path.join(d, "fail.json"), end)
        return 4
    wjson(os.path.join(d, "end.json"), dict(end, rc=0))
    return 0


# ------------------------------------------------------------------------------------------------ gate
def _march(case, integ, n):
    """n full steps after the start; per step: state, passes, decision, ledger delta, exit-acted count"""
    sch = integ._sch
    dt = float(case.dt)
    u, t, _ = integ.start(case.u0, 0.0, dt)
    out = dict(u=[to_np(u)], npass=[], dec=[], led=[], acted=[], tests=[], jl=0, hl=0, xe=0, xe_would=0)
    for _ in range(n):
        u, rec = integ.step(u, t, dt)
        t = rec.t + rec.dt
        out["u"].append(to_np(u))
        out["npass"].append(int(rec.n_passes))
        out["dec"].append(str(rec.decision))
        out["led"].append(dict(rec.ledger))
        out["acted"].append(int(sch.v3cnt.get("r4_pass_budget", 0)))
        out["tests"].append(int(sch.v3cnt.get("r4_exit_tests", 0)))
        if hasattr(sch, "judge_log"):
            out["jl"] += len(sch.judge_log)
            del sch.judge_log[:]
            del sch.judge_rejects[:]
        if hasattr(sch, "hook_log"):
            out["hl"] += len(sch.hook_log)
            out["xe"] += len(sch.exit_eval)
            out["xe_would"] += sum(1 for x in sch.exit_eval if x.get("would_reject"))
            out["hook_errors"] = out.get("hook_errors", 0) + sum(1 for x in sch.hook_log if "log_error" in x)
            del sch.hook_log[:]
            del sch.hook_rejects[:]
            del sch.exit_eval[:]
    out["v3cnt"] = {k_: int(v) for k_, v in sch.v3cnt.items() if isinstance(v, (int, np.integer))}
    out["r4_log_len"] = len(getattr(sch, "r4_log", []) or [])
    out["lock"] = dict(getattr(integ, "lock_counts", {}) or {})
    out["ledger_total"] = dict(integ.ledger.counts())
    return out


def _same_runs(A, Bm, upto):
    """bitwise states 0..upto and equal pass counts / decisions / ledgers of steps 1..upto"""
    bad = []
    for i in range(upto + 1):
        if not same_bits(A["u"][i], Bm["u"][i]):
            bad.append("state %d (max abs %s)" % (i, max_abs_diff(A["u"][i], Bm["u"][i])))
            break
    for i in range(upto):
        if A["npass"][i] != Bm["npass"][i] or A["dec"][i] != Bm["dec"][i] or A["led"][i] != Bm["led"][i]:
            bad.append("step %d passes/decision/ledger" % (i + 1))
            break
    return bad


def gate(a):
    B.hh_paths()
    import jax
    g = os.path.join(a.out, "gate")
    os.makedirs(g, exist_ok=True)
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()), gpu=str(jax.devices()[0]), hh_commit=os.environ.get("HH_COMMIT"),
               hh_root=os.environ.get("HH_ROOT"), g_steps=G_STEPS, n_scale=N_SCALE)
    ok = True
    # G1 lab pa HERM = repo HERM (hm_c0's G1, on every root)
    roots = [os.environ["HH_ROOT"]] + [x for x in (os.environ.get("HM_G1_ROOTS") or "").split(":") if x]
    res["G1"] = {}
    for ri, root in enumerate(roots):
        drv = os.path.join(root, "tests", "identity", "jaxfluids_driver.py")
        args = json.dumps(dict(cid=CID, coef=COEF, n_scale=float(os.environ.get("HM_G1_NSCALE", "1.0")), dye=1))
        env = dict(os.environ, HERM_HERMES_SOURCE_ND=a.lab, PYTHONPATH=os.path.join(root, "src"))
        outs, why = {}, None
        for side in ("lab", "repo"):
            outs[side] = os.path.join(g, "g1_%d_%s.npz" % (ri, side))
            with open(os.path.join(g, "g1_%d_%s.log" % (ri, side)), "w") as fh:
                rc = subprocess.call([sys.executable, "-B", drv, side, "pa", args, "3", outs[side]], env=env, stdout=fh,
                                     stderr=subprocess.STDOUT)
            if rc:
                why = "%s side rc %d" % (side, rc)
        commit = (open(os.path.join(root, "COMMIT.txt")).read().strip() if os.path.isfile(os.path.join(root, "COMMIT.txt"))
                  else None)
        if why:
            res["G1"][root] = dict(ok=False, why=why, commit=commit)
            ok = False
            continue
        L, R = np.load(outs["lab"]), np.load(outs["repo"])
        bad = [k for k in sorted(set(L.files) | set(R.files))
               if k not in L.files or k not in R.files or L[k].shape != R[k].shape or not same_bits(L[k], R[k])]
        res["G1"][root] = dict(ok=not bad, differ=bad, keys=sorted(L.files), commit=commit,
                               herm_npass=L["herm_npass"].tolist() if "herm_npass" in L.files else None)
        ok &= not bad
    res["G1_ok"] = all(v.get("ok") for v in res["G1"].values())
    # G8 rung builder
    B.hh_paths()
    from herm_hermes.cases import paper_anchored as PA
    c0 = PA.build(CID, rung=0, coef=COEF, n_scale=N_SCALE)
    x0 = _build_extra(PA, PA.CFL["C"][0], 4)                       # the appended formula at CFL 0.5 = PA rung 0
    c4 = build_case(4)
    g8 = dict(pa_rung0=[c0.meta["cfl"], repr(float(c0.dt)), c0.meta["n_per_out"]],
              copy_rung0=[x0.meta["cfl"], repr(float(x0.dt)), x0.meta["n_per_out"]],
              rung4=[c4.meta["cfl"], repr(float(c4.dt)), c4.meta["n_per_out"]],
              norm_w_same=bool(np.array_equal(np.asarray(c0.problem.w), np.asarray(c4.problem.w))),
              u0_same=same_bits(to_np(c0.u0), to_np(c4.u0)))
    g8["same_problem_w"] = bool(np.array_equal(np.asarray(c0.problem.w), np.asarray(x0.problem.w)))
    g8["ok"] = (g8["pa_rung0"] == g8["copy_rung0"] and g8["same_problem_w"] and g8["norm_w_same"] and g8["u0_same"] and c4.meta["cfl"] == 0.65
                and (N_SCALE != 1.0 or "%.4g" % float(c4.dt) == "0.0004975"))
    res["G8"] = g8
    ok &= g8["ok"]
    del x0, c4
    # G3 network
    try:
        ni = B.net_info(a.net)
        good = ni["n_params"] == 565 and ni["arch"] == "n2w12" and ni["sha256_file"].startswith(a.sha or "")
        res["G3"] = dict(ni, ok=good, want=a.sha)
    except Exception as ex:  # noqa: BLE001
        res["G3"], good = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex)), False
    ok &= good
    # G5 the exit flag reaches the scheme (every arm, logging as in production), construction only
    res["G5"] = {}
    for arm in ARMS:
        integ = make_integ(c0, arm, a.net if ARMS[arm]["scheme"] == "hermes" else None, log=True)
        res["G5"][arm] = verify_scheme(integ, arm, log=True)
        ok &= res["G5"][arm]["ok"]
        del integ
    # G2 / G6 / G7: G_STEPS steps of rung 0, each run in its own scheme instance
    runs = {}
    for name, arm, net, lg, ev in (("RL", "RL", None, True, None), ("RL_nolog", "RL", None, False, False),
                                   ("RX", "RX", None, True, None), ("RX_nolog", "RX", None, False, False),
                                   ("HL", "HL", a.net, True, None), ("HL_nolog", "HL", a.net, False, False),
                                   ("HX", "HX", a.net, True, None), ("HX_noeval", "HX", a.net, True, False),
                                   ("ZL", "HL", "zero", True, None)):
        integ = make_integ(c0, arm, net, log=lg, ev=ev)
        w0 = time.time()
        try:
            runs[name] = _march(c0, integ, G_STEPS)
            runs[name]["wall_s"] = time.time() - w0
        except Exception as ex:  # noqa: BLE001
            runs[name] = dict(fail="%s: %s" % (type(ex).__name__, str(ex)[:300]))
        del integ
    fails = {k: v["fail"] for k, v in runs.items() if "fail" in v}
    if fails:
        res["G2"] = res["G6"] = res["G7"] = res["G9"] = dict(ok=False, why=fails)
        ok = False
    else:
        bad = _same_runs(runs["RL"], runs["ZL"], G_STEPS)
        res["G2"] = dict(ok=not bad, bad=bad, steps=G_STEPS, passes=sum(runs["RL"]["npass"]),
                         fallback_steps=sum(1 for x in runs["RL"]["dec"] if x == "fallback"),
                         zero_lock_counts=runs["ZL"]["lock"], zero_judge_rows=runs["ZL"]["jl"])
        ok &= not bad
        g6 = {}
        for on, off in (("HL", "HX"), ("RL", "RX")):
            acted = runs[on]["acted"]
            first = next((i for i, x in enumerate(acted) if x > 0), None)
            upto = G_STEPS if first is None else first             # steps 1..first are before the first exit act
            bd = _same_runs(runs[on], runs[off], upto)
            # the stretch must be non-empty AND the ON run's exit rule must have been EVALUATED (and not acted) inside
            # it, else OFF == ON proves nothing; its length is whatever the physics gives (incident 17 Dec: a fixed
            # minimum of 10 steps failed a bitwise-clean 7-step stretch of HERM-locked, first act at step 8)
            tests_in = runs[on]["tests"][upto - 1] if upto > 0 else 0
            g6[on + "_vs_" + off] = dict(ok=(not bd) and upto >= 1 and tests_in > 0, bad=bd, compared_steps=upto,
                                         exit_tests_in_stretch=tests_in,
                                         exit_acted_in_on_run=acted[-1] if acted else 0,
                                         first_act_step=(None if first is None else first + 1),
                                         exit_after_fire_on=runs[on]["lock"].get("exit_after_fire"),
                                         fires_on=runs[on]["lock"].get("fires"), fires_off=runs[off]["lock"].get("fires"),
                                         passes_compared=sum(runs[on]["npass"][:upto]))
        res["G6"] = dict(g6, ok=all(v["ok"] for v in g6.values()))
        ok &= res["G6"]["ok"]
        def inert(x, y, rows_key):
            bd = _same_runs(runs[x], runs[y], G_STEPS)
            eq = dict(lock_equal=runs[x]["lock"] == runs[y]["lock"],
                      ledger_equal=runs[x]["ledger_total"] == runs[y]["ledger_total"],
                      v3cnt_equal=runs[x]["v3cnt"] == runs[y]["v3cnt"],
                      r4_log_equal=runs[x]["r4_log_len"] == runs[y]["r4_log_len"])
            rows = runs[x][rows_key]
            return dict(eq, ok=(not bd) and all(eq.values()) and rows > 0 and not runs[x].get("hook_errors"), bad=bd,
                        rows=rows, hook_errors=runs[x].get("hook_errors", 0), fires=runs[x]["lock"].get("fires"),
                        passes=sum(runs[x]["npass"]))
        # G7 logging ON == OFF: HERMES (judge rows) and HERM (hook pass rows)
        g7 = dict(HERMES_locked=inert("HL", "HL_nolog", "jl"), HERM_locked=inert("RL", "RL_nolog", "hl"))
        res["G7"] = dict(g7, ok=all(v["ok"] for v in g7.values()))
        ok &= res["G7"]["ok"]
        # G9 the would-be exit evaluator of the noexit arms is inert (counters incl. exit counters, r4 log)
        g9 = dict(HERMES_noexit=inert("HX", "HX_noeval", "xe"), HERM_noexit=inert("RX", "RX_nolog", "xe"))
        for kk, (x, on) in dict(HERMES_noexit=("HX", "HL"), HERM_noexit=("RX", "RL")).items():
            g9[kk].update(would_reject_rows=runs[x]["xe_would"], on_arm_exit_acts=runs[on]["acted"][-1] if runs[on]["acted"] else 0)
        res["G9"] = dict(g9, ok=all(v["ok"] for v in g9.values()))
        ok &= res["G9"]["ok"]
        res["walls_s_per_step_alone"] = {k: v["wall_s"] / G_STEPS for k, v in runs.items()}
    # G4 price of one fire in f, timed alone (hm_c0's G4)
    try:
        from herm_hermes.correctors import n2
        P, _ = n2.load_params(a.net)
        fire = n2.fire_fn(P, "slab")
        u0, f, dt = c0.u0, c0.problem.f, float(c0.dt)
        dk = f(u0, 0.0) * dt
        dp = 0.5 * dk
        jax.block_until_ready(f(u0, 0.0))
        jax.block_until_ready(fire(dk, dp))

        def tmed(fn, n=40):
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                jax.block_until_ready(fn())
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts))
        tf, tn = tmed(lambda: f(u0, 0.0)), tmed(lambda: fire(dk, dp))
        res["G4"] = dict(ok=True, f_s=tf, fire_s=tn, fire_in_f=tn / tf, gpu=str(jax.devices()[0]))
    except Exception as ex:  # noqa: BLE001
        res["G4"] = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
        ok = False
    res["ok"] = bool(ok)
    wjson(os.path.join(g, "gate.json"), res)
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) and "ok" in v else v) for k, v in res.items()
                      if k not in ("G1",)}, default=str))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ G10 exact resume
G10_TEND, G10_CKDT, G10_TRES = 0.04, 0.01, 0.02          # run to 0.04, rolling checkpoint every 0.01, resume from 0.02
G10_RUNGS = (0, 4)
G10_PAST = {0: 0, 4: 5}                                   # stop AT the 0.02 checkpoint (rung 0) / 5 steps past it (rung 4)
G10_CORRUPT = ("RL", 4)                                   # the cell whose latest state file is corrupted (fallback case)
G10_DIR, G10_JSON = "gate10_v2", "g10_v2.json"            # v1 (gate10 / g10.json, 18 Dec) kept untouched
G10_DROP = ("wall", "seg", "utc")


def _g10_rows(task, seg, fname, kkey, kmin):
    p = os.path.join(task, seg, fname)
    out = []
    for r in (B.read_jsonl([p]) if os.path.isfile(p) else []):
        kk = r.get(kkey)
        if kk is None or int(kk) <= kmin:
            continue
        out.append({x: v for x, v in r.items() if x not in G10_DROP})
    return out


def gate10(a):
    """G10 exact resume (rc 3 on fail): per arm (4) x rung (0, 4), production grid, the production child code, packed as
    the pool packs (pack(card): processes per GPU and memory share are the pool's, imported, never a literal):
      U  uninterrupted, t 0 -> 0.04 (rolling checkpoint every 0.01)
      I  the same run, stopped as on TERM STOP_PAST steps after its first full checkpoint at t >= 0.02 (rung 0: AT it;
         rung 4: 5 steps past it); the child writes seg_00/stop.json (the checkpoint's own k)
      R  I resumed (exact path) -> 0.04
      O  (record-only effect-size probe) a copy of I resumed the old way: start ramp from u + q
      C  (fallback case, one cell) a copy of I with its latest scheme-state file corrupted: must resume from the previous
         slot (u + q, start ramp), flagged resume_inexact with the reason, and finish (rc 0)
    Expected indices are READ from the run (ckpt.json / stop.json / start.json), never computed from dt.
    R == U bitwise after the resume point: per-step u and dye hashes, step rows (ledger incl. f / f_fd / nn), pass rows,
    decision logs, end totals, last state; the witness at k + 2 (rung 4) bitwise."""
    import shutil
    import hm_resumes as HR
    g = os.path.join(a.out, G10_DIR)
    os.makedirs(g, exist_ok=True)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 8)
    card = B.card_gb()
    fr, npar = pack(card)                                  # the pool's production packing
    thr = str(max(1, cpus // npar))
    base = dict(os.environ, HM_TEST_TEND=repr(G10_TEND), HM_TEST_CKPT_DT=repr(G10_CKDT), HM_TEST_G10_DUMP="1",
                XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr,
                OMP_NUM_THREADS=thr, MKL_NUM_THREADS=thr, OPENBLAS_NUM_THREADS=thr)
    for k_ in ("HM_TEST_STOP_CKPT_T", "HM_TEST_STOP_PAST", "HM_TEST_RESUME_OLD", "HM_T_END", "HM_TEST_NSCALE", "HM_SMOKE"):
        base.pop(k_, None)
    cells = [(arm, r) for arm in ARMS for r in G10_RUNGS]

    def runall(jobs):
        """jobs: (name, out, arm, rung, env extra); npar (= production packing) at a time; returns {name: rc}"""
        todo, run_, rcs = list(jobs), {}, {}
        while todo or run_:
            for nm, (pp, fh) in list(run_.items()):
                if pp.poll() is not None:
                    fh.close()
                    rcs[nm] = pp.returncode
                    del run_[nm]
            while todo and len(run_) < npar:
                nm, out_, arm_, r_, ex = todo.pop(0)
                fh = open(os.path.join(g, "child_%s.log" % nm), "a")
                pp = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "child", "--out", out_, "--arm", arm_,
                                       "--rung", str(r_), "--net", a.net], env=dict(base, **ex), stdout=fh,
                                      stderr=subprocess.STDOUT)
                run_[nm] = (pp, fh)
                assert len(run_) <= pack(card)[1]          # machine check: never more processes than production
            time.sleep(5)
        return rcs
    t0 = time.time()
    jobs = []
    for arm, r in cells:
        jobs.append(("U_%s%d" % (arm, r), os.path.join(g, "U"), arm, r, {}))
        jobs.append(("I_%s%d" % (arm, r), os.path.join(g, "I"), arm, r,
                     dict(HM_TEST_STOP_CKPT_T=repr(G10_TRES), HM_TEST_STOP_PAST=str(G10_PAST[r]))))
    rc1 = runall(jobs)
    jobs = []
    for arm, r in cells:
        di, do = tdir(os.path.join(g, "I"), arm, r), tdir(os.path.join(g, "O"), arm, r)
        if os.path.isdir(di) and not os.path.isdir(do):
            shutil.copytree(di, do)
        jobs.append(("R_%s%d" % (arm, r), os.path.join(g, "I"), arm, r, {}))
        jobs.append(("O_%s%d" % (arm, r), os.path.join(g, "O"), arm, r, dict(HM_TEST_RESUME_OLD="1")))
    ca, cr = G10_CORRUPT
    di, dc = tdir(os.path.join(g, "I"), ca, cr), tdir(os.path.join(g, "C"), ca, cr)
    corrupt = dict(cell="%s%d" % (ca, cr))
    if os.path.isdir(di) and not os.path.isdir(dc):
        shutil.copytree(di, dc)
        ckc = rjson(os.path.join(dc, "ckpt.json"), {}) or {}
        sf = os.path.join(dc, (ckc.get("full") or {}).get("file") or "ckpt_state.pkl")
        if os.path.isfile(sf):
            with open(sf, "r+b") as fh:                    # flip one byte in the middle of the latest state file
                fh.seek(os.path.getsize(sf) // 2)
                b0 = fh.read(1)
                fh.seek(-1, 1)
                fh.write(bytes([b0[0] ^ 0xFF]))
            corrupt.update(latest_t=ckc.get("t"), latest_k=ckc.get("k"), prev=ckc.get("prev"))
        jobs.append(("C_%s%d" % (ca, cr), os.path.join(g, "C"), ca, cr, {}))
    rc2 = runall(jobs)
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()), hh_commit=os.environ.get("HH_COMMIT"),
               lab_tree=os.environ.get("HM_TREE"), t_end=G10_TEND, ckpt_dt=G10_CKDT, resume_t=G10_TRES,
               stop_past_save=G10_PAST, packing=dict(card_gb=card, frac=fr, processes=npar, threads=thr),
               wall_s=None, rc_phase1=rc1, rc_phase2=rc2, cells={}, probe={}, corrupt=corrupt)
    ok = True
    for arm, r in cells:
        nm = "%s%d" % (arm, r)
        dU, dI, dO = (tdir(os.path.join(g, x), arm, r) for x in ("U", "I", "O"))
        c = dict(arm_label=arm_lbl(arm), rung=r, bad=[])
        bad = c["bad"]
        if rc1.get("U_" + nm) != 0 or rc1.get("I_" + nm) != 75 or rc2.get("R_" + nm) != 0:
            bad.append("rc U %s I %s (want 75) R %s" % (rc1.get("U_" + nm), rc1.get("I_" + nm), rc2.get("R_" + nm)))
        sj = rjson(os.path.join(dI, "seg_00", "stop.json"), {}) or {}
        st1 = rjson(os.path.join(dI, "seg_01", "start.json"), {}) or {}
        k0 = int(st1.get("k0", -1))
        ck_k = sj.get("ckpt_k")
        # machine check: the resume point is the checkpoint's own k (read from the run, not computed)
        c.update(resume_k=k0, ckpt_k=ck_k, stop_k=sj.get("stop_k"), resume_t=st1.get("t0"), resume_mode=st1.get("resume_mode"))
        if ck_k is None or k0 != int(ck_k) or st1.get("resume_mode") != "exact":
            bad.append("resume point k %s != the checkpoint's k %s, or mode %r" % (k0, ck_k, st1.get("resume_mode")))
        n_after = 0
        for fname, kkey in (("g10_states.jsonl", "k"), ("steps.jsonl", "k"), ("passes.jsonl", "k"),
                            ("judge_log.jsonl", "step_k"), ("judge_rejects.jsonl", "step_k"),
                            ("herm_pass_log.jsonl", "step_k"), ("herm_rejects.jsonl", "step_k"),
                            ("exit_eval.jsonl", "step_k"), ("exit_log.jsonl", "step_k")):
            A_ = _g10_rows(dU, "seg_00", fname, kkey, k0)
            R_ = _g10_rows(dI, "seg_01", fname, kkey, k0)
            I_ = _g10_rows(dI, "seg_00", fname, kkey, k0)
            c["rows_" + fname] = [len(A_), len(R_)]
            if A_ != R_:
                i = next((j for j, (x, y) in enumerate(zip(A_, R_)) if x != y), min(len(A_), len(R_)))
                diff = (sorted(kx for kx in set(A_[i]) | set(R_[i]) if A_[i].get(kx) != R_[i].get(kx))
                        if i < min(len(A_), len(R_)) else "length %d vs %d" % (len(A_), len(R_)))
                bad.append("%s differs from row %d (%s): %s" % (fname, i, (A_[i] if i < len(A_) else {}).get(kkey), diff))
            if I_ != A_[:len(I_)]:
                bad.append("%s: the interrupted run differs from U before its stop" % fname)
            if fname == "g10_states.jsonl":
                n_after = len(R_)
        c["steps_after_resume"] = n_after
        if n_after < 20:
            bad.append("only %d steps after the resume" % n_after)
        eU, eR = rjson(os.path.join(dU, "end.json"), {}) or {}, rjson(os.path.join(dI, "end.json"), {}) or {}
        for kx in ("t_reached", "k", "ledger_total", "lock_counts", "v3cnt"):
            if eU.get(kx) != eR.get(kx):
                bad.append("end %s differs" % kx)
        lU, lR = os.path.join(dU, "seg_00", "last.npy"), os.path.join(dI, "seg_01", "last.npy")
        if not (os.path.isfile(lU) and os.path.isfile(lR) and same_bits(np.load(lU), np.load(lR))):
            bad.append("last state not bitwise")
        wc = rjson(os.path.join(dI, "seg_01", "resume_cmp.json"))
        c["witness"] = wc
        if G10_PAST[r] >= 2 and not (wc and wc.get("bitwise")):
            bad.append("witness at k + 2 not bitwise")
        cki = rjson(os.path.join(dI, "ckpt.json"), {}) or {}
        fz = cki.get("full") or {}
        c.update(state_mb=(os.path.getsize(os.path.join(dI, fz["file"])) / 1e6 if fz and os.path.isfile(os.path.join(dI, fz["file"]))
                           else None), state_sizes_mb=fz.get("sizes_mb"), state_skipped=fz.get("skipped"), L=fz.get("L"))
        c["ok"] = not bad
        ok &= c["ok"]
        res["cells"][nm] = c
        # record-only probe: old-style (start ramp) resume vs uninterrupted
        pz = dict(arm_label=arm_lbl(arm), rung=r, rc=rc2.get("O_" + nm), resume_t=st1.get("t0"),
                  valid=(rc1.get("U_" + nm) == 0 and rc2.get("O_" + nm) == 0 and k0 >= 0))
        wp = os.path.join(dU, "norm_w.npy")
        for tt in (G10_TRES + G10_CKDT, G10_TRES + 2 * G10_CKDT):
            fu, fo = os.path.join(dU, "g10_t%.4f.npy" % tt), os.path.join(dO, "g10_t%.4f.npy" % tt)
            if os.path.isfile(fu) and os.path.isfile(fo) and os.path.isfile(wp):
                cm = compare(np.load(fo), np.load(fu), np.load(wp))
                pz["t%.2f" % tt] = dict(wnorm_rel=cm["wnorm_rel"], rel_l2_flow=cm["rel_l2_flow"], bitwise=cm["bitwise"],
                                        rel_l2_rho_dye=cm.get("rel_l2_rho_dye"))
        sU = _g10_rows(dU, "seg_00", "steps.jsonl", "k", k0) if k0 >= 0 else []
        pO = os.path.join(dO, "seg_01", "steps.jsonl")
        rO = B.read_jsonl([pO]) if os.path.isfile(pO) else []
        if sU and rO and pz["valid"]:
            fU = sum(HR.f_all(x.get("ledger")) for x in sU)
            fO = sum(HR.f_all(x.get("ledger")) for x in rO)
            nU = len(sU)
            pz.update(steps=nU, f_per_step_uninterrupted=fU / nU, f_per_step_old_resume=fO / nU,
                      d_f_per_step=(fO - fU) / nU,
                      old_resume_mode=(rjson(os.path.join(dO, "seg_01", "start.json"), {}) or {}).get("resume_mode"),
                      passes_uninterrupted=sum(int(x.get("n_passes") or 0) for x in sU),
                      passes_old_resume=sum(int(x.get("n_passes") or 0) for x in rO))
        res["probe"][nm] = pz
    # the fallback case: corrupted latest state -> previous slot, start ramp, flagged, finished
    dc = tdir(os.path.join(g, "C"), ca, cr)
    stc = rjson(os.path.join(dc, "seg_01", "start.json"), {}) or {}
    ric = rjson(os.path.join(dc, "resume_inexact.json"), []) or []
    pv = corrupt.get("prev") or {}
    corrupt.update(rc=rc2.get("C_%s%d" % (ca, cr)), resume_mode=stc.get("resume_mode"), resume_k=stc.get("k0"),
                   resume_t=stc.get("t0"), flags=ric, end=os.path.isfile(os.path.join(dc, "end.json")))
    corrupt["ok"] = bool(corrupt["rc"] == 0 and corrupt["end"] and stc.get("resume_mode") == "ramp (inexact)"
                         and pv and stc.get("k0") == pv.get("k") and ric and "fails its sha" in str(ric[-1].get("why")))
    ok &= corrupt["ok"]
    res["wall_s"] = time.time() - t0
    res["ok"] = bool(ok)
    wjson(os.path.join(a.out, "gate", G10_JSON), res)
    # scratch cap: the gate's checkpoint files are test artefacts, dropped once the verdict is written (logs, per-step
    # hashes, last states and probe states stay)
    freed = 0
    for x in glob.glob(os.path.join(g, "*", "runs", CID, "*", "ckpt_*")):
        freed += os.path.getsize(x)
        os.remove(x)
    res["gate_ckpt_files_removed_gb"] = freed / 1e9
    wjson(os.path.join(a.out, "gate", G10_JSON), res)
    print(json.dumps(dict(ok=ok, cells={k_: v["ok"] for k_, v in res["cells"].items()}, corrupt=corrupt["ok"],
                          wall_s=res["wall_s"])))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ pool
def tasks_of():
    """HM_TASKS = "HL:0,1;RX:4" (smoke) or default: every arm x every rung, minus RL rungs 0-3 when HM_HERM_REUSE=lab;
    ordered: priority (HL, RL first), then most steps first (rung 3, 2, 1, 0, 4)"""
    spec = os.environ.get("HM_TASKS")
    if spec:
        out = []
        for part in [x for x in spec.split(";") if x]:
            arm, rs = part.split(":")
            if arm not in ARMS:
                raise SystemExit("hm_kh2d: arm %s unknown" % arm)
            out += [(arm, int(r)) for r in rs.split(",") if r != ""]
    else:
        reuse = reuse_mode()
        out = [(arm, r) for arm in ARMS for r in RUNGS if not (arm == "RL" and r < 4 and reuse == "lab")]
    steps = {0: 20880, 1: 29760, 2: 41680, 3: 57840, 4: 16080}
    return prio_order(sorted(out, key=lambda x: (ARMS[x[0]]["prio"], -steps[x[1]], list(ARMS).index(x[0]))))


def prio_order(tasks, spec=None):
    """HM_PRIO = "RX:1;HX:1;RX:2" (18 Dec): the named (arm, rung) tasks move to the FRONT in that order; the rest keep
    their order.  Reorder only: the task set is asserted unchanged; a named task outside the set is refused.
    Unset = today's order."""
    spec = os.environ.get("HM_PRIO") if spec is None else spec
    if not spec:
        return list(tasks)
    front = []
    for part in [x.strip() for x in spec.split(";") if x.strip()]:
        arm, r = part.split(":")
        key = (arm.strip(), int(r))
        if key not in tasks:
            raise SystemExit("hm_kh2d: HM_PRIO names %s:%d, not a task of this job" % key)
        if key not in front:
            front.append(key)
    out = front + [x for x in tasks if x not in front]
    assert sorted(out) == sorted(tasks) and len(set(out)) == len(out), "HM_PRIO changed the task set"
    return out


def pool(a):
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGUSR1, _term)
    if not (rjson(os.path.join(a.out, "gate", "gate.json"), {}) or {}).get("ok"):
        raise SystemExit("hm_kh2d: gate not ok")
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    tasks = tasks_of()
    # checkpoint footprint (scratch cap, coordinator 17-18 Dec): per run 2 u + q slots (7 x 256 x 512 x 5 float64) + ONE
    # scheme state (latest only; size measured by G10) + the t = 1 branch, + one state in flight (tmp); <= 40 GB
    g10 = rjson(os.path.join(a.out, "gate", G10_JSON), {}) or {}
    st_mb = max([float(c.get("state_mb") or 0.0) for c in (g10.get("cells") or {}).values()] or [0.0])
    uq_mb = 7 * 256 * 512 * 5 * 8 / 1e6 * N_SCALE ** 2
    n_runs = len(tasks) + (len(PROBE_TASKS) if not os.environ.get("HM_TASKS") else 0)
    proj = (n_runs * (st_mb + 3 * uq_mb) + st_mb) / 1e3
    now = sum(os.path.getsize(x) for x in glob.glob(os.path.join(a.out, "runs", "*", "*", "ckpt*"))
              + glob.glob(os.path.join(a.out, "runs", "*", "*", "branch_*"))) / 1e9
    fp = dict(state_mb=st_mb, uq_mb=uq_mb, runs=n_runs, projected_gb=proj, on_disk_now_gb=now, cap_gb=40.0,
              ok=bool(st_mb > 0 and proj <= 40.0), utc=time.strftime("%FT%TZ", time.gmtime()))
    wjson(os.path.join(a.out, "log", "ckpt_footprint.json"), fp)
    if not fp["ok"]:
        print("hm_kh2d: checkpoint footprint over the cap or unmeasured: %s" % json.dumps(fp))
        return 3
    probes = ([(arm, r, True) for arm, r in PROBE_TASKS if (arm, r) in tasks]
              if not os.environ.get("HM_TASKS") and os.environ.get("HM_PROBE", "1") != "0" else [])
    todo = [x for x in [(arm, r, False) for arm, r in tasks] + probes
            if not os.path.isfile(os.path.join(tdir(a.out, *x), "end.json"))
            and not os.path.isfile(os.path.join(tdir(a.out, *x), "fail.json"))]

    def ready(task):
        """a probe task starts once its production task kept u + q at t = BRANCH_T (copied in as an old-style
        checkpoint: the probe's first segment is the start-ramp restart; its own later resumes are exact)"""
        arm_, r_, pr_ = task
        if not pr_:
            return True
        pd = tdir(a.out, arm_, r_, True)
        if os.path.isfile(os.path.join(pd, "ckpt.json")):
            return True
        bj = rjson(os.path.join(tdir(a.out, arm_, r_), "branch_t%g.json" % BRANCH_T))
        bp = os.path.join(tdir(a.out, arm_, r_), "branch_t%g.npy" % BRANCH_T)
        if not bj or not os.path.isfile(bp) or sha_file(bp) != bj["sha256"]:
            return False
        os.makedirs(pd, exist_ok=True)
        U = np.load(bp)
        np.save(os.path.join(pd, "ckpt.npy"), U)
        wjson(os.path.join(pd, "ckpt.json"), dict(t=bj["t"], k=bj["k"], sha256=sha_file(os.path.join(pd, "ckpt.npy")),
                                                  npy="ckpt.npy", seg="branch", full=None, branch=bj))
        return True
    card = B.card_gb()
    fr, nmax = pack(card)
    wjson(os.path.join(a.out, "log", "plan.json"), dict(tasks=tasks, probes=probes, todo=todo, hm_prio=os.environ.get("HM_PRIO"), card_gb=card, share_gb=SHARE_GB, frac=fr,
                                                       nproc=nmax, herm_reuse=os.environ.get("HM_HERM_REUSE"),
                                                       utc=time.strftime("%FT%TZ", time.gmtime())))
    running, relaunch, plan = {}, {}, []
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 8)
    thr = str(max(1, cpus // nmax))

    def plog(**kw):
        with open(os.path.join(a.out, "log", "pool.jsonl"), "a") as f2:
            f2.write(json.dumps(dict(kw, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
    while todo or running:
        for key, (p, fh, task) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[key]
            d = tdir(a.out, *task)

            done = os.path.isfile(os.path.join(d, "end.json"))
            failed = os.path.isfile(os.path.join(d, "fail.json"))
            plog(task=key, rc=rc, done=done, failed=failed)
            if not done and not failed and rc != 75 and not STOP["flag"]:
                n = relaunch.get(key, 0)
                if n < RELAUNCH_MAX:                            # a crash (e.g. rc -11): relaunch from the checkpoint
                    relaunch[key] = n + 1
                    todo.insert(0, task)
                    plog(task=key, relaunch=n + 1, why="rc %s without end.json / fail.json" % rc)
        if STOP["flag"]:
            for key, (p, fh, task) in running.items():
                p.send_signal(signal.SIGTERM)
            for key, (p, fh, task) in running.items():
                p.wait()
            return 75
        while len(running) < nmax:
            task = next((x for x in todo if ready(x)), None)
            if task is None:
                break
            todo.remove(task)
            arm, r, pr = task
            key = ("PB_" if pr else "") + "%s%d" % (arm, r)
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr,
                       OMP_NUM_THREADS=thr, MKL_NUM_THREADS=thr, OPENBLAS_NUM_THREADS=thr)
            if pr:
                env["HM_T_END"] = repr(PROBE_T_END)
            fh = open(os.path.join(a.out, "log", "task_%s.log" % key), "a")
            p = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "child", "--out", a.out, "--arm", arm,
                                  "--rung", str(r), "--net", a.net] + (["--probe"] if pr else []), env=env, stdout=fh,
                                 stderr=subprocess.STDOUT)
            running[key] = (p, fh, task)
            plan.append(dict(task=key, frac=fr, threads=thr, utc=time.strftime("%FT%TZ", time.gmtime())))
            wjson(os.path.join(a.out, "log", "packing.json"), dict(card_gb=card, nproc=nmax, launched=plan))
        if not running and todo and not any(ready(x) for x in todo):
            plog(dropped=["%s%d%s" % (x[0], x[1], "_probe" if x[2] else "") for x in todo],
                 why="nothing running and no task ready (probe branch never written)")
            todo = []
        time.sleep(10)
    bad = ["%s%d" % x for x in tasks if not os.path.isfile(os.path.join(tdir(a.out, *x), "end.json"))]
    wjson(os.path.join(a.out, "done_pool.json"), dict(ok=not bad, not_finished=bad))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ post (CPU)
def wnorm(x, w):
    """the stop-test norm: sqrt(sum_f w_f^2 sum_cells x_f^2) over the 5 flow fields (heat.Prob3D.dot / norm)"""
    x = np.asarray(x, np.float64)[:5]
    return float(np.sqrt(np.sum((np.asarray(w, np.float64).reshape(5, *([1] * (x.ndim - 1))) ** 2) * x * x)))


def compare(A, H, w):
    """HERMES state A vs HERM state H (both [rho, rho u, rho v, rho w, E, rho c, rho_dye]); population: every cell of
    the 256 x 512 x 5 grid"""
    dA = A - H
    out = dict(wnorm_abs=wnorm(dA, w), wnorm_rel=wnorm(dA, w) / wnorm(H, w),
               rel_l2_flow=float(np.linalg.norm(dA[:5]) / np.linalg.norm(H[:5])), bitwise=same_bits(A, H))
    for i, nm in enumerate(FIELDS[:A.shape[0]]):
        nh = float(np.linalg.norm(H[i]))
        out["rel_l2_" + nm] = float(np.linalg.norm(dA[i])) / nh if nh > 0 else None
    return out


def dedup_nn(task):
    """network fires (ledger keys nn*) over seg_*/steps.jsonl with the superseded rows dropped (hm_resumes's rule)"""
    import hm_resumes as HR
    segs = sorted(glob.glob(os.path.join(task, "seg_*")))
    starts = [rjson(os.path.join(s, "start.json"), {}) or {} for s in segs]
    nn = 0
    for i, s in enumerate(segs):
        t_next = float(starts[i + 1]["t0"]) if i + 1 < len(segs) and "t0" in starts[i + 1] else None
        p = os.path.join(s, "steps.jsonl")
        for r in (HR.rows_of(p) if os.path.isfile(p) else []):
            _, ramp, full, t_end, _, _, _ = HR.norm(r)
            if t_next is not None and t_end is not None and t_end > t_next + 1e-9:
                continue
            nn += sum(int(n) for op, n in (r.get("ledger") or {}).items() if str(op).startswith("nn"))
    return nn


def judge_csv(task, out_csv, fname="judge_log.jsonl"):
    from_cols = None
    rows = 0
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fo:
        w = None
        for s in sorted(glob.glob(os.path.join(task, "seg_*"))):
            p = os.path.join(s, fname)
            if not os.path.isfile(p):
                continue
            for r in B.read_jsonl([p]):
                r["seg"] = os.path.basename(s)
                if w is None:
                    from_cols = list(r.keys())
                    w = csv.DictWriter(fo, fieldnames=from_cols, extrasaction="ignore", lineterminator="\n")
                    w.writeheader()
                w.writerow(r)
                rows += 1
    return rows


def first_inexact(d, src):
    """t of the first resume that did not continue bit for bit (None: none so far).  This job: resume_inexact.json
    (old-style checkpoints, probe branch).  Lab HERM runs: every restart (seg_* with t0 > 0) used the start ramp."""
    if src == "this job":
        ri = rjson(os.path.join(d, "resume_inexact.json"), []) or []
        return min([float(x["t"]) for x in ri] or [None]) if ri else None
    ts = [float((rjson(os.path.join(s_, "start.json"), {}) or {}).get("t0") or 0.0)
          for s_ in sorted(glob.glob(os.path.join(d, "seg_*")))]
    ts = [x for x in ts if x > 0.0]
    return min(ts) if ts else None


def flagged(t, t_inexact):
    return t_inexact is not None and t > t_inexact + 1e-9


def post(a):
    out = a.out
    reuse = reuse_mode()
    import hm_resumes as HR
    try:
        import hm_c0_wall as HW
    except Exception:  # noqa: BLE001
        HW = None
    price = (rjson(os.path.join(out, "gate", "gate.json"), {}) or {}).get("G4", {}).get("fire_in_f")
    refs = os.path.join(herm_run(), "runs", CID)
    rs_out = os.path.join(out, "report", "resumes")
    runs, pairs = [], []
    lab_w = None
    for r in RUNGS:
        dirs = {}
        for arm in ARMS:
            if arm == "RL" and r < 4 and reuse == "lab":
                dirs[arm] = (lab_herm_dir(r), "lab campaign_2d_2 (reused)")
            else:
                dirs[arm] = (tdir(out, arm, r), "this job")
        w = None
        for arm, (d, src) in dirs.items():
            m = rjson(os.path.join(d, "meta.json"), {}) or {}
            row = dict(case=CID, rung=r, arm=arm, arm_label=arm_lbl(arm), exit_rule=exit_lbl(arm), source=src, dir=d,
                       cfl=m.get("cfl"), dt=m.get("dt"), done=os.path.isfile(os.path.join(d, "end.json")),
                       first_inexact_resume_t=first_inexact(d, src))
            row["saves_flagged"] = [t for t in T_SAVE if flagged(t, row["first_inexact_resume_t"])]
            if w is None and os.path.isfile(os.path.join(d, "norm_w.npy")) and src == "this job":
                w = np.load(os.path.join(d, "norm_w.npy"))
            try:
                if os.path.isdir(d):
                    rr = HR.one(d, "%s_rung%d" % (arm, r), rs_out, 5)
                    dd = rr["tables"]["dedup"]
                    row.update(n_resumes=rr["n_resumes"], steps=dd["steps"], passes=dd["passes"],
                               passes_per_step=dd["passes_per_step"], fallback_pct=dd["fallback_pct"],
                               f_plus_f_fd_dedup=dd["f"], steps_check=(dd["steps"] + 3 * (rr["n_resumes"] + 1)))
            except Exception as ex:                             # record-only
                row["cost_err"] = "%s: %s" % (type(ex).__name__, ex)
            if src == "this job" and os.path.isdir(d):
                if ARMS[arm]["scheme"] == "herm":
                    row["herm_pass_rows"] = judge_csv(d, os.path.join(out, "report", "passlog", "%s_rung%d.csv" % (arm, r)),
                                                      "herm_pass_log.jsonl")
                if not ARMS[arm]["exit"]:
                    row["exit_eval_rows"] = judge_csv(d, os.path.join(out, "report", "exit_eval", "%s_rung%d.csv" % (arm, r)),
                                                      "exit_eval.jsonl")
            if ARMS[arm]["scheme"] == "hermes" and os.path.isdir(d):
                row["nn_fires_dedup"] = dedup_nn(d)
                row["nn_fire_price_in_f"] = price
                row["nn_fires_in_f"] = row["nn_fires_dedup"] * price if price else None
                row["judge_rows"] = judge_csv(d, os.path.join(out, "report", "judge", "%s_rung%d.csv" % (arm, r)))
            try:
                if src == "this job" and HW is not None and os.path.isdir(d):
                    wt = HW.hermes_totals_v2(d, price)
                    row.update(wall_h=wt.get("wall_h"), wall_h_steps_dedup=wt.get("wall_h_steps_dedup"))
                elif HW is not None and os.path.isdir(d):
                    wl = HW.pa_wall.run_wall(d, strict=False)
                    row.update(wall_h=(wl["wall_s_all_segments"] / 3600.0 if wl.get("wall_s_all_segments") else None))
            except Exception as ex:  # noqa: BLE001
                row["wall_err"] = "%s: %s" % (type(ex).__name__, ex)
            for t in T_ERR:                                     # side column: error against the campaign's ref_h2
                ph, pr, pu = (os.path.join(refs, "ref_h", sname(t)), os.path.join(refs, "ref_h2", sname(t)),
                              os.path.join(d, sname(t)))
                if os.path.isfile(pr) and os.path.isfile(pu):
                    R = np.load(pr)[:5]
                    nr = float(np.linalg.norm(R))
                    row["ref_h2_err_t%g" % t] = float(np.linalg.norm(np.load(pu)[:5] - R)) / nr
                    if os.path.isfile(ph):
                        row["ref_floor_t%g" % t] = (8.0 / 7.0) * float(np.linalg.norm(np.load(ph)[:5] - R)) / nr
            runs.append(row)
        if w is not None and lab_w is None:
            lp = os.path.join(lab_herm_dir(0), "norm_w.npy")
            lab_w = dict(lab_equal=(bool(np.array_equal(np.load(lp).reshape(-1), np.asarray(w).reshape(-1)))
                                    if os.path.isfile(lp) else None), w=np.asarray(w).reshape(-1).tolist())
        for x, y, kind in PAIRS:
            pr = dict(case=CID, rung=r, hermes=arm_lbl(x), herm=arm_lbl(y), kind=kind,
                      herm_source=dirs[y][1], population="full field: all 256 x 512 x 5 cells; norm = stop-test weighted "
                                                          "p.norm over the 5 flow fields; rel L2 per field")
            fx_, fy_ = first_inexact(*dirs[x]), first_inexact(*dirs[y])
            for t in (0.0,) + tuple(T_ERR):
                pr["t%g_flagged" % t] = flagged(t, fx_) or flagged(t, fy_)
                pa_, pb_ = os.path.join(dirs[x][0], sname(t)), os.path.join(dirs[y][0], sname(t))
                if w is not None and os.path.isfile(pa_) and os.path.isfile(pb_):
                    for kk, v in compare(np.load(pa_), np.load(pb_), w).items():
                        pr["t%g_%s" % (t, kk)] = v
            pairs.append(pr)
    # effect-size probe (record-only): old-style restart at t = BRANCH_T vs the production run, at the next saves
    probes = []
    for arm, r in PROBE_TASKS:
        dP, dR = tdir(out, arm, r, True), tdir(out, arm, r)
        if not os.path.isdir(dP):
            continue
        pz = dict(arm_label=arm_lbl(arm), rung=r, restart_t=BRANCH_T, reference_first_inexact=first_inexact(dR, "this job"))
        wp = os.path.join(dR, "norm_w.npy")
        for t in T_ERR:
            if t > PROBE_T_END + 1e-9:
                continue
            fa, fb = os.path.join(dP, sname(t)), os.path.join(dR, sname(t))
            if os.path.isfile(fa) and os.path.isfile(fb) and os.path.isfile(wp):
                cm = compare(np.load(fa), np.load(fb), np.load(wp))
                pz["t%g" % t] = dict(wnorm_rel=cm["wnorm_rel"], rel_l2_flow=cm["rel_l2_flow"], bitwise=cm["bitwise"],
                                     reference_flagged=flagged(t, pz["reference_first_inexact"]))
        rows_p = [x for s_ in sorted(glob.glob(os.path.join(dP, "seg_*"))) for x in B.read_jsonl([os.path.join(s_, "steps.jsonl")])
                  if os.path.isfile(os.path.join(s_, "steps.jsonl"))]
        rows_r = [x for s_ in sorted(glob.glob(os.path.join(dR, "seg_*"))) for x in B.read_jsonl([os.path.join(s_, "steps.jsonl")])
                  if os.path.isfile(os.path.join(s_, "steps.jsonl"))]
        tmax = max([float(x.get("t") or 0) for x in rows_p] or [0.0])
        sel_r = {int(x["k"]): x for x in rows_r if x.get("row") == "step" and BRANCH_T < float(x["t"]) <= tmax}
        if sel_r and rows_p:
            fP = sum(HR.f_all(x.get("ledger")) for x in rows_p)
            fR = sum(HR.f_all(x.get("ledger")) for x in sel_r.values())
            pz.update(steps=len(sel_r), f_per_step_reference=fR / len(sel_r), f_per_step_probe=fP / len(sel_r),
                      d_f_per_step=(fP - fR) / len(sel_r), probe_t_reached=tmax)
        probes.append(pz)
    os.makedirs(os.path.join(out, "report"), exist_ok=True)
    wjson(os.path.join(out, "report", "kh2d_c0.json"),
          dict(price_fire_in_f=price, herm_reuse=reuse, norm_w=lab_w, runs=runs, pairs=pairs, probe=probes,
               resume_flag_rule="a save is flagged when its time is after the run's first inexact (start-ramp) resume; "
                                "a pair is flagged when either side is; report clean and flagged pairs apart",
               cost_definition="f + f_fd ledger calls over every seg_*/steps.jsonl, superseded (redone) rows dropped "
                               "(hm_resumes 6810e082), start ramps kept; network fires (nn*) separately",
               error_definition="||u_HERMES(t) - u_HERM(t)|| at the save times, stop-test weighted norm (abs and / "
                                "||u_HERM||) and rel L2 per field; population = the full field"))
    for name, rows in (("kh2d_c0_runs.csv", runs), ("kh2d_c0_pairs.csv", pairs)):
        keys = []
        for x in rows:
            keys += [k for k in x if k not in keys]
        with open(os.path.join(out, "report", name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
            wr.writeheader()
            for x in rows:
                wr.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in x.items()})
    print(json.dumps(dict(runs=len(runs), pairs=len(pairs), norm_w=lab_w), default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("gate", "gate10", "child", "pool", "post"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--rung", type=int)
    ap.add_argument("--net")
    ap.add_argument("--sha", default="")
    ap.add_argument("--lab")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(gate=gate, gate10=gate10, child=child, pool=pool, post=post)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
