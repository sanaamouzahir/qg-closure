"""j4_capt3.py -- S-cap-T3: in-loop data generation (Sanaa's direct order, 1 Dec 2026): the held capture job S-cap
(j4_cap.py, 6491ae09) with the best linear map A-L1 under S-stop's stop variant T3.  New file; no existing file is edited.
j4_cap (capture, layout, label route, checks 2 / 3, byte ledger), j4_ss (the T3 wrappers) and j4_sc (S-cheap's child)
are imported and run UNCHANGED; this file composes them, as j4_sf_entry.py composes j4_ss with S-cheap's child.

  stencil    A-L1 only (J4a's file, sha256 084780b8...: the adopted, tested map).  R-1 is not a launch value here: its
             check-1 reference (S-fit's F1T3 runs) and its guard (S-fit's fit record) do not exist yet.
  T3         S-stop's variant: on the pass right after a fire, rhem3's theta stop is kept only if |d_k| <= theta e_ref
             (F = 1); floor stop, rate reject, exit rule unchanged; a variant only removes stops (theta_added must be 0).
             Installed by j4_ss.run_child (its wrappers of eq_passes.install_corr), around S-cheap's child (C2's
             settings: ALT, gate 0.4, exit rule ON) = S-stop's arm A3, the command S-stop ran (j4_ss.cmd_ss 'A3').
  runs (9)   7 captures: KHr_64 N 192, 203, 215; TGVk0p2_64 N 147, 156, 165; KHk0p0336_64 N 192 ('H': diagnosis only,
             never in a fit); 2 plain HERM runs, scalars only: KHk0p0336_64 N 192, KHr_64 N 192 (S-cap's, unchanged).
  capture    as S-cap: every third step, the first full attempt; the first fire, the plain pass after it, every later
             fire; the deployed d_k / d_(k-1), D_(k-1), c, the iterate, u*, d_tight; one npz per labelled step.
  labels     S-cap's routes (the present route, v2_stageb.ustar, class M / L; then Newton from the accepted state when
             it differs from the present Newton's start), plus TO_LANE_053 section 5:
               a) the last Newton iterate is kept when a Newton run of the route ends at its 20 iterations with a finite
                  residual <= 1e-10 (1 + |u|) (rhem3.fixed_point_full_nk's own number), rule 'newton_maxit20_last_1e-10',
                  Newton's own residual in the record (only when no 1e-11 label exists)
               b) per record: label residual / |e| (label residual = |Psi_dep(u*) - u*|_S, the deployed map)
               c) per captured step, label-free: |u_accepted - u_0|_S
               d) smoke only, log only: one Newton run with the inner solves 10x tighter (solve_tol TIGHT / 10, GMRES
                  rtol 1e-11) on the first captured step the present route fails on; never a label
  bytes      the estimate from S-stop A3's passes.csv of the seven rungs (+ the smoke); refuse above 32 GB (exit 2); each
             child claims its bytes from the job's ledger before its first array (S-cap's).
  checks     gating: (1) each capture run == S-stop's A3 run of that rung (j4_sx.identity: passes.csv identical, pieces,
             steps, ledger, errors; read, never rerun); each HERM run == the ladder's HERM; (2) offline c == stored c to
             1e-6; (3) every stored array finite; plus T3 itself on every capture run: variant T3, 0 violations,
             theta_added 0, the cross-check against passes.csv ok.  Any failure: no DONE, exit 5.
  smoke      (exit 5 before the runs on failure) KHr_64 N 215, 31 steps, capturing 21, 24, 27, 30: >= 3 of 4 labelled
             (any rule; the rules are counted), checks 2 / 3, >= 1 fire, T3 counters, the tight probe (log); the T3 check
             with --check: KHk0p0336_64 N 192, 3 steps (S-stop's smoke rung: theta_added 0, 0 violations, no gate after a
             fire, >= 1 pass after a fire, cross-check ok); HERM on KHr_64 N 192, 7 steps.
Writes only NIGHT/cap_t3.  Exit rule ON on every run.
    python j4_capt3.py run ... --child sc --variant T3 --every 3 --budget DIR [--held-out] [--check] [--tight-probe]
    python j4_capt3.py run ... --child plain --every 3 --budget DIR                                        (HERM)
    python j4_capt3.py all      --night NIGHT [--sstop sstop] [--j2 j2r2] [--cf CF] [--smoke-only] [--cpus 16]
    python j4_capt3.py tables   --night NIGHT
    python j4_capt3.py plan     --night NIGHT                                                 (prints, writes nothing)
    python j4_capt3.py estimate --passes P1 [P2 ...]                       (offline: the byte estimate, writes nothing)
    python j4_capt3.py check    --dir CAPDIR [--cf CF]                                        (checks 2, 3 of a folder)"""
import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_cap as CAP  # noqa: E402  (no jax at import)
import j4_ss as SS  # noqa: E402  (no jax at import)

SC, SX, HI, J = CAP.SC, CAP.SX, CAP.HI, CAP.J
LABEL = "S-cap-T3"
RULE = CAP.RULE                                          # "exit rule ON"
SUB = "cap_t3"
STENCIL = "A-L1"
VARIANT = "T3"
SS_AID = "A3"                                            # S-stop's arm: A-L1, ALT, gate 0.4, T3 (C2's settings)
SS_SUB = "sstop"
SS_TABLE_SHA_PREFIX = "bd1006fe"                         # report/ss_table.csv, ORCD == laptop copy (FROM_LANE_078 s2)
CAP_RUNGS, HERM_RUNGS, HELD = CAP.CAP_RUNGS, CAP.HERM_RUNGS, CAP.HELD
EVERY, CAP_GB = CAP.EVERY, CAP.CAP_GB
NPROC_MAX = CAP.NPROC_MAX
SMOKE_CAP, SMOKE_CAP_STEPS, SMOKE_FROM = CAP.SMOKE_CAP, CAP.SMOKE_CAP_STEPS, CAP.SMOKE_FROM
SMOKE_LABEL_MIN = CAP.SMOKE_LABEL_MIN
SMOKE_HERM, SMOKE_STEPS = CAP.SMOKE_HERM, CAP.SMOKE_STEPS
SMOKE_T3, SMOKE_T3_STEPS = SS.SMOKE_RUNG, SS.SMOKE_STEPS  # KHk0p0336_64 N 192, 3 steps, --check
SMOKE_EXTRA_STEPS = 5                                    # bytes of the smoke: 4 captured steps + the T3 check's step 0
LAST_TOL, LAST_MAXIT = 1e-10, 20                         # TO_LANE_053 s5 a: one third of the solver's floor 3e-10
RULE_LAST = "newton_maxit20_last_1e-10"
PROBE_TIGHTER, PROBE_RTOL = 10.0, 1e-11                  # TO_LANE_053 s5 d: inner solves 10x tighter (log only)
# ORCD-only values (TO FILL; nothing in the job depends on them, the job computes its own estimate and refuses):
ORCD_TO_FILL = dict(           # filled 2 Dec 2026 from ORCD (nothing in the job depends on them; recorded only)
    a3_run_wall_s={"KHr_64 N 192": 357, "KHr_64 N 203": 372, "KHr_64 N 215": 381, "TGVk0p2_64 N 147": 452,
                   "TGVk0p2_64 N 156": 427, "TGVk0p2_64 N 165": 417, "KHk0p0336_64 N 192": 557},
                               # the last field of NIGHT/sstop/done/A3_..._<case>_N<N>.rc; all < 15 min
    a3_bytes_gb=30.839,        # 'estimate' on S-stop A3's seven passes.csv (all labelled; + smoke <= 0.439): 1,048
                               # records, under the 32 GB cap (test 6 asserts it on the real files)
    disk_free_gb="launch value CAPT3_DISK_F (free GB of the quota file right before sbatch; echoed in the slurm log)")


def say(m):
    print("[j4_capt3 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ================================================================================================ labels (pure parts)
def last_ok(c, tol=LAST_TOL, maxit=LAST_MAXIT):
    """TO_LANE_053 s5 a: a Newton run that ended at its iteration cap (maxit 20, its 20) with a finite residual
    <= tol (rhem3.fixed_point_full_nk's res = |Phi(u) - u| / (1 + |u|)) and a kept iterate"""
    r = c.get("res")
    return bool(c.get("u") is not None and c.get("status") == "maxit" and c.get("maxit") == maxit
                and c.get("its") == maxit and r is not None and math.isfinite(float(r)) and float(r) <= tol)


def pick_last(calls, tol=LAST_TOL, maxit=LAST_MAXIT):
    """the kept last iterate: the qualifying Newton run with the smallest residual (None if none)"""
    ok = [c for c in calls if last_ok(c, tol, maxit)]
    return min(ok, key=lambda c: float(c["res"])) if ok else None


def label_routes_t3(cap, present, newton_from, resid_fn, probe=None):
    """S-cap's two routes (j4_cap.label_two_routes, unchanged), then rule a); the tight probe (d) where the present
    route failed.  present / newton_from append every Newton run to cap['_nk_calls'] (dict: src, status, res, its,
    maxit, u = the run's last iterate on the host).  resid_fn(cap, u) = |Psi_dep(u) - u|_S / nu (the deployed map,
    S-cap's res_over_nu).  -> (u* or None, info)"""
    cap["_nk_calls"] = []
    us, ui = CAP.label_two_routes(cap, present, newton_from)
    calls = cap.pop("_nk_calls", [])
    ui = dict(ui, newton_calls=[{k: v for k, v in c.items() if k != "u"} for c in calls])
    if us is None:
        c = pick_last(calls)
        if c is not None:
            try:
                rn = float(resid_fn(cap, c["u"]))
            except Exception as ex:                      # noqa: BLE001  recorded: no label from this route
                rn = None
                ui["kept_last_note"] = "deployed-map residual raised %s: %s" % (type(ex).__name__, str(ex)[:200])
            if rn is not None and math.isfinite(rn):
                us = c["u"]
                ui.update(route="newton_last_iterate", method="newton", rule=RULE_LAST, label_ok=True, res_over_nu=rn,
                          newton_res=float(c["res"]), kept_last=dict(source=c.get("src"), res=float(c["res"]),
                                                                    its=c.get("its"), tol=LAST_TOL))
    if probe is not None and ui.get("route") != "present":
        probe(cap, ui)
    cap["_label_info"] = dict(rule=ui.get("rule") if us is not None else None, route=ui.get("route"),
                              res_over_nu=ui.get("res_over_nu") if us is not None else None,
                              newton_res=ui.get("newton_res") if us is not None else None)
    return us, ui


def label_t3(sch, tight_probe=False):
    """the live scheme's label route: S-cap's present route (v2_stageb.ustar) and extra start, each Newton run's last
    iterate kept (record-only wrapper of sch.fixed_point_full_nk for the call), rule a), the tight probe (d, once per
    child, log only), and d_tight (v2_unroll.phi_forward)"""
    import v2_unroll as U
    import v2_ops3d as O
    import v2_stageb as VS
    import n2d3_names as NM
    from v2_guard import scheme_guarded
    ops, C = O.Ops3D(sch), U.scheme_constants()
    probed = dict(done=not tight_probe)

    def sj_of(cap):
        if "_Sj" not in cap:
            S = {k: np.asarray(v) for k, v in cap["S"].items() if k != "t"}
            Sj = {k: VS.ops_dev(v) for k, v in S.items()}
            Sj["t"] = cap["S"]["t"]
            cap["_Sj"] = Sj
        return cap["_Sj"]

    @contextlib.contextmanager
    def keep_newton(cap, src):
        """record only: every sch.fixed_point_full_nk call returns unchanged; its last iterate and info are kept"""
        had = "fixed_point_full_nk" in sch.__dict__
        old = sch.__dict__.get("fixed_point_full_nk")
        f0 = sch.fixed_point_full_nk

        def fpn(S, h, u_start, tol=1e-12, maxit=12, rtol=1e-8):
            u2, info = f0(S, h, u_start, tol=tol, maxit=maxit, rtol=rtol)
            try:
                cap.setdefault("_nk_calls", []).append(dict(
                    src=src, status=("converged" if info.get("converged") else info.get("reason", "maxit")),
                    res=info.get("res"), its=info.get("its"), maxit=int(maxit), tol=float(tol), rtol=float(rtol),
                    gmres_its=[g[0] for g in info.get("gmres", [])],
                    u=(np.asarray(u2, np.float64) if not info.get("converged") else None)))
            except Exception:                            # noqa: BLE001  record only
                pass
            return u2, info
        sch.fixed_point_full_nk = fpn
        try:
            yield
        finally:
            if had:
                sch.fixed_point_full_nk = old
            else:
                sch.__dict__.pop("fixed_point_full_nk", None)

    def present(cap):
        Sj = sj_of(cap)
        cls = "M" if cap["outcome"] == "accepted" else "L"
        try:
            with keep_newton(cap, "present"):
                us, ui = VS.ustar(ops, C, sch, Sj, cap["h"], VS.ops_dev(CAP.start_of(cap)), cls, cap["nu"])
        except Exception as ex:                          # noqa: BLE001  recorded: the route gave no label
            return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, cls=cls,
                              raised="%s: %s" % (type(ex).__name__, str(ex)[:300]))
        ui = dict(ui, cls=cls)
        ok = us is not None and VS.label_ok(ui)
        return (np.asarray(us, np.float64) if ok else None), ui

    def newton(cap, u0, solve_tol, rtol, src):
        Sj = sj_of(cap)
        t0 = time.time()
        keep = (sch._fcache, sch.o.get("jf"))
        try:
            with keep_newton(cap, src):
                with scheme_guarded(sch, dict(solve_tol=solve_tol, warm_start="off")):
                    sch._fcache, sch.o["jf"] = None, NM.NEWTON_JF
                    try:
                        u2, info = sch.fixed_point_full_nk(Sj, cap["h"], VS.ops_dev(u0), tol=float(NM.NEWTON_TOL),
                                                           maxit=LAST_MAXIT, rtol=rtol)
                    finally:
                        sch._fcache, sch.o["jf"] = keep
        except Exception as ex:                          # noqa: BLE001
            return None, dict(status="raised %s: %s" % (type(ex).__name__, str(ex)[:200]), wall_s=time.time() - t0)
        xi = dict(status="converged" if info.get("converged") else info.get("reason", "maxit"), res=info.get("res"),
                  its=info.get("its"), gmres=info.get("gmres"), wall_s=time.time() - t0, solve_tol=solve_tol, rtol=rtol)
        return (u2 if info.get("converged") else None), xi

    def resid(cap, u):
        return float(U.wnorm(U.phi_forward(ops, C, sj_of(cap), cap["h"], VS.ops_dev(u))[1], ops.w)) / float(cap["nu"])

    def newton_from(cap, u0):
        """S-cap's extra start (v2_stageb.ustar's Newton settings: exact J.f, TIGHT solves, 1e-11, maxit 20, 1e-10)"""
        u2, xi = newton(cap, u0, O.TIGHT, 1e-10, "extra")
        if u2 is None:
            return None, xi
        try:
            xi["res_over_nu"] = resid(cap, u2)
        except Exception as ex:                          # noqa: BLE001
            xi["res_over_nu"] = None
            xi["res_note"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        return np.asarray(u2, np.float64), xi

    def probe(cap, ui):
        """d) once per child, log only: Newton from the present route's start, inner solves 10x tighter"""
        if probed["done"]:
            return
        probed["done"] = True
        _, xi = newton(cap, CAP.start_of(cap), float(O.TIGHT) / PROBE_TIGHTER, PROBE_RTOL, "probe")
        cap.pop("_nk_calls", None)                       # the probe never feeds a label (called after the label)
        xi = {k: v for k, v in xi.items() if k != "gmres"}
        ui["tight_probe"] = dict(xi, start="the present route's start", note="log only, never a label (TO_LANE_053 s5 d)")

    def label(cap):
        return label_routes_t3(cap, present, newton_from, resid, probe if tight_probe else None)

    def tight(cap, u):
        return np.asarray(U.phi_forward(ops, C, sj_of(cap), cap["h"], VS.ops_dev(u))[1], np.float64)
    return label, tight


# ================================================================================================ extra columns (b, c)
def extra_step_cols(cap, w):
    """c) label-free: |u_accepted - u_0|_S (u_0 = the attempt's start); the label route's numbers (a)"""
    li = cap.get("_label_info") or {}
    ua, u0 = cap.get("u_acc"), cap.get("u0")
    am = CAP.nrmS(ua - u0, w) if (ua is not None and u0 is not None) else None
    er = cap.get("e_ref")
    rn = li.get("res_over_nu")
    return dict(acc_minus_start=am, acc_minus_start_over_e_ref=(am / er if am is not None and er else None),
                ustar_newton_res=li.get("newton_res"), ustar_kept_last=int(li.get("rule") == RULE_LAST),
                label_res=(float(rn) * float(cap["nu"]) if rn is not None else None))


def extra_record_cols(row, label_res):
    """b) per record: the label residual over |e| (|u* - u|, the e_dep and e_tight targets)"""
    out = dict(label_res=label_res)
    for k, nk in (("label_res_over_norm_e", "norm_ustar_minus_u"), ("label_res_over_norm_e_dep", "norm_e_dep"),
                  ("label_res_over_norm_e_tight", "norm_e_tight")):
        x = row.get(nk)
        out[k] = (label_res / x) if (label_res is not None and x) else None
    return out


@contextlib.contextmanager
def t3_columns():
    """S-cap's step_scalars / capture_step with the columns of b) and c) added: swapped IN MEMORY for the call of
    j4_cap.after_march (it looks them up as module globals), restored after"""
    s0, c0 = CAP.step_scalars, CAP.capture_step

    def step_scalars(cap, us, ui, w):
        row = s0(cap, us, ui, w)
        row.update(extra_step_cols(cap, w))
        tp = ui.get("tight_probe")
        if tp:
            row.update(tight_probe_status=tp.get("status"), tight_probe_res=tp.get("res"), tight_probe_its=tp.get("its"))
        return row

    def capture_step(cap, us, tight, w, fire_ix=None, fire_log=None, step=None):
        arr, rows, sc = c0(cap, us, tight, w, fire_ix, fire_log, step)
        lr = extra_step_cols(cap, w)["label_res"]
        for r in rows:
            r.update(extra_record_cols(r, lr))
        if sc:
            sc["label_res"] = np.float64(lr if lr is not None else np.nan)
            nr = (cap.get("_label_info") or {}).get("newton_res")
            sc["ustar_newton_res"] = np.float64(nr if nr is not None else np.nan)
        return arr, rows, sc
    CAP.step_scalars, CAP.capture_step = step_scalars, capture_step
    try:
        yield
    finally:
        CAP.step_scalars, CAP.capture_step = s0, c0


# ================================================================================================ the child
def run_child(a):
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    import v2_rec as R
    plain = a.child == "plain"
    BOX = R.install(K, CAP.want_every(a.every, a.steps_from), pick=(None if plain else CAP.pick_cap))
    ACC = CAP.install_acc(K, BOX)
    if plain:
        rc = HI.run_one(a)                               # hn_inloop's own path (the ladder's HERM command)
    else:
        rc = SS.run_child(a)                             # S-stop's child: T3 wrappers around S-cheap's child, unchanged
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    try:
        lab = label_t3(BOX["sch"], tight_probe=bool(a.tight_probe)) if BOX["sch"] is not None else (None, None)
        with t3_columns():
            st = CAP.after_march(a, BOX, ACC, d, label_fn=lab[0], tight_fn=lab[1])
    except Exception as ex:                              # noqa: BLE001  recorded: the run itself is not lost
        st = dict(ok=False, why="raised %s: %s" % (type(ex).__name__, str(ex)[:300]))
        os.makedirs(os.path.join(d, "cap"), exist_ok=True)
        J.wjson(os.path.join(d, "cap", "cap_stat.json"), st)
    say("capture %s N %s (%s): %s" % (a.case, a.N, "HERM" if plain else VARIANT,
                                      {k: st.get(k) for k in ("ok", "steps", "labelled", "records", "why")}))
    return rc


# ================================================================================================ driver
def job_dir(a):
    return os.path.join(a.night, SUB)


def cmd_t3(a, H, case, N, max_steps=None, check=False, probe=False, steps_from=None):
    """(cmd, env, base) of a capture run: S-stop's A3 command (j4_ss.cmd_ss: hn_inloop's command, arm LIN_ALT_g0.4,
    exit on, + --stencil A-L1 --cf --child sc --variant T3) with this file as the script and S-cap's flags"""
    base = SX.base_of(H, SS.tag_ss(SS_AID), bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, SS.HN_ARM, "on", HI.attempt_root(base), max_steps)
    cmd[2] = os.path.join(CODE, "j4_capt3.py")
    cmd += ["--stencil", STENCIL, "--cf", SC.cf_dir(a), "--child", "sc", "--variant", VARIANT]
    cmd += (["--check"] if check else [])
    cmd += ["--every", str(EVERY), "--budget", os.path.join(H, "done"), "--cap-gb", str(CAP_GB)]
    cmd += (["--held-out"] if case in HELD else []) + (["--steps-from", str(int(steps_from))] if steps_from else [])
    cmd += (["--tight-probe"] if probe else [])
    return cmd, env, base


def cmd_herm(a, H, case, N, max_steps=None):
    """S-cap's HERM command (j4_cap.child_of plain: hn_inloop's HERM command + --child plain --every --budget --cap-gb)
    with this file as the script"""
    cmd, env, base = CAP.child_of(a, H, case, N, max_steps=max_steps, plain=True)
    cmd = list(cmd)
    cmd[2] = os.path.join(CODE, "j4_capt3.py")
    return cmd, env, base


def plan(a, H):
    out = []
    for c, N in CAP_RUNGS:
        cmd, env, base = cmd_t3(a, H, c, N)
        out.append(("capt3_%s_N%04d" % (c, N), "cap", c, N, cmd, env, base))
    for c, N in HERM_RUNGS:
        cmd, env, base = cmd_herm(a, H, c, N)
        out.append(("herm_%s_N%04d" % (c, N), "HERM", c, N, cmd, env, base))
    return out


def a3_base(a):
    return SX.base_of(os.path.join(a.night, a.sstop), SS.tag_ss(SS_AID))


def ref_dir(a, case, N, plain=False):
    """the reference run of check 1 (read only): S-stop's A3 run (capture), the ladder's HERM (plain)"""
    if plain:
        return SX.j2_run(a, "HERM", case, N)
    return HI.run_dir(a3_base(a), case, N)


def reads(a):
    n = a.night
    return [n, os.path.join(n, a.sstop), os.path.join(n, a.j2), os.path.join(n, "lin"), os.path.join(n, "j4a"),
            SC.cf_dir(a), os.path.join(n, "sc"), os.path.join(n, "cap"), os.path.join(n, "af")]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    if h != os.path.realpath(os.path.join(a.night, SUB)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, SUB))
        raise SystemExit(2)


def stencil_guard(a):
    p = os.path.join(SC.cf_dir(a), "W", "A-L1.npz")
    sha = SC.sha256(p) if os.path.exists(p) else None
    if not sha or not sha.startswith(CAP.AL1_SHA_PREFIX):
        say("STOP: %s is not J4a's A-L1 (sha256 %s, required %s...)" % (p, sha, CAP.AL1_SHA_PREFIX))
        raise SystemExit(2)
    return dict(stencil=STENCIL, path=p, sha256=sha, variant=VARIANT)


def sstop_guard(a):
    """S-stop done, its table the one read on the laptop (sha256 prefix), A3 ok on the seven rungs (its own row)"""
    S = os.path.join(a.night, a.sstop)
    tab = os.path.join(S, "report", "ss_table.csv")
    miss = []
    if not os.path.exists(os.path.join(S, "done", "DONE")):
        miss.append("S-stop not done (%s)" % os.path.join(S, "done", "DONE"))
    sha = SC.sha256(tab) if os.path.isfile(tab) else None
    if not sha or not sha.startswith(SS_TABLE_SHA_PREFIX):
        miss.append("S-stop's table %s sha256 %s (required %s...)" % (tab, sha, SS_TABLE_SHA_PREFIX))
    rows = HI._rcsv(tab) if sha else []
    for c, N in CAP_RUNGS:
        r = [x for x in rows if x.get("arm_id") == SS_AID and x.get("case") == c and str(x.get("N")) == str(N)]
        if not r or not CAP._truth(r[0].get("ok")) or str(r[0].get("sstop_theta_added")) not in ("0", "0.0"):
            miss.append("A3 %s N %d: no ok row with theta_added 0 in ss_table.csv" % (c, N))
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)
    return dict(ss_table=tab, sha256=sha)


def estimate_rows(paths):
    """the byte estimate of S-cap (j4_cap.estimate_run, unchanged) on a list of (case, N, passes.csv)"""
    rows = []
    for c, N, p in paths:
        e = CAP.estimate_run(p)
        rows.append(dict(case=c, N=N, heldout=("H" if c in HELD else ""), ref=os.path.dirname(p), **e))
    tot = sum(r["bytes"] for r in rows)
    smoke_b = max([r["bytes"] / max(r["steps"], 1) for r in rows] or [0]) * SMOKE_EXTRA_STEPS
    return dict(rows=rows, total_bytes=tot, total_gb=tot / 1e9, smoke_gb_max=smoke_b / 1e9, cap_gb=CAP_GB,
                ok=(tot + smoke_b) <= CAP_GB * 1e9,
                rule="per captured step the bytes of a labelled step (an unlabelled one writes none; FROM_LANE_067 b); "
                     "the reference run (S-stop's A3) is this run (check 1); smoke: %d steps at the largest mean per "
                     "captured step" % SMOKE_EXTRA_STEPS)


def refs_and_estimate(a, H):
    paths, miss = [], []
    for c, N in CAP_RUNGS:
        r = ref_dir(a, c, N)
        p = r and os.path.join(r, "passes.csv")
        if not p or not os.path.exists(p):
            miss.append("A3 %s N %d (%s)" % (c, N, r))
            continue
        paths.append((c, N, p))
    for c, N in HERM_RUNGS:
        r = ref_dir(a, c, N, plain=True)
        if not r or not os.path.exists(os.path.join(r, "passes.csv")):
            miss.append("HERM %s N %d (%s)" % (c, N, r))
    if miss:
        say("STOP: the reference runs of check 1 are missing: %s" % miss)
        raise SystemExit(2)
    est = estimate_rows(paths)
    J.wjson(os.path.join(H, "done", "bytes_estimate.json"), est)
    HI._wcsv(os.path.join(H, "report", "capt3_bytes_estimate.csv"), est["rows"])
    say("byte estimate (S-stop A3's passes.csv): %.2f GB (+ smoke <= %.2f GB), cap %.0f GB" % (
        est["total_gb"], est["smoke_gb_max"], CAP_GB))
    if not est["ok"]:
        say("STOP: the estimate is above %.0f GB: nothing run" % CAP_GB)
        raise SystemExit(2)
    return est


def t3_ok(ss, need_check=False, need_after_fire=False):
    """the T3 gate on a run's sstop_variant.json: variant T3, 0 violations, theta_added 0, no gate open after a fire,
    the cross-check against passes.csv ok; with need_check the run's asserts were on; with need_after_fire >= 1 pass
    after a fire logged.  -> (ok, why)"""
    ss = ss or {}
    cnt = ss.get("counts") or {}
    why = []
    if ss.get("variant") != VARIANT:
        why.append("variant %r" % ss.get("variant"))
    if ss.get("violations") != 0:
        why.append("violations %r" % ss.get("violations"))
    if cnt.get("theta_added") != 0:
        why.append("theta_added %r" % cnt.get("theta_added"))
    if ss.get("gate_open_after_fire") != 0:
        why.append("gate_open_after_fire %r" % ss.get("gate_open_after_fire"))
    if not (ss.get("cross_check") or {}).get("ok"):
        why.append("cross-check %r" % (ss.get("cross_check") or {}).get("problems"))
    if need_check and not ss.get("check"):
        why.append("--check was off")
    if need_after_fire and int(ss.get("after_fire_logged") or 0) < 1:
        why.append("no pass after a fire logged")
    return not why, why


def rules_count(steps_rows):
    out = {}
    for r in steps_rows:
        if str(r.get("label_ok")) == "1":
            k = r.get("ustar_rule") or "?"
            out[k] = out.get(k, 0) + 1
    return out


def smoke_items(a, H):
    """(key, case, N, kind, cmd, env): the capture smoke (T3, tight probe), the T3 check (--check), HERM"""
    c, N = SMOKE_CAP
    cmd1, env1, _ = cmd_t3(a, H, c, N, max_steps=SMOKE_CAP_STEPS, probe=True, steps_from=SMOKE_FROM)
    c2, N2 = SMOKE_T3
    cmd2, env2, _ = cmd_t3(a, H, c2, N2, max_steps=SMOKE_T3_STEPS, check=True)
    c3, N3 = SMOKE_HERM
    cmd3, env3, _ = cmd_herm(a, H, c3, N3, max_steps=SMOKE_STEPS)
    return [("cap", c, N, "cap", cmd1, env1), ("t3check", c2, N2, "t3check", cmd2, env2), ("herm", c3, N3, "herm", cmd3, env3)]


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    import hl_driver as D
    res, ok, procs = dict(tree_commit=J.tree(), label=LABEL, rule=RULE, runs=[]), True, []
    for key, c, N, kind, cmd, env in smoke_items(a, H):
        lg = open(os.path.join(H, "log", "smoke_%s.log" % key), "a")
        procs.append((key, c, N, kind, cmd, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
    cmap = CAP.cmap_of(STENCIL, SC.cf_dir(a))
    peaks = []
    for key, c, N, kind, cmd, pr, lg in procs:
        rc = pr.wait()
        lg.close()
        d = D.run_folder(cmd[cmd.index("--out-root") + 1], HI.ARM, c, N) + "_smoke"
        st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), {}) or {}
        r = CAP._peak(c, N, d, rc)
        peaks.append(r.get("peak_bytes") or 0)
        g = bool(J.nof_accept(d, rc)[0] and st.get("ok"))
        row = dict(run=key, case=c, N=N, rc=rc, dir=d, cap_ok=st.get("ok"), steps=st.get("steps"),
                   labelled=st.get("labelled"), records=st.get("records"), why=st.get("why"), failed=r.get("failed"))
        sp = os.path.join(d, "cap", "steps.csv")
        sr = HI._rcsv(sp) if os.path.exists(sp) else []
        row["labels_by_rule"] = rules_count(sr)
        if kind in ("cap", "t3check"):
            ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
            tok, twhy = t3_ok(ss, need_check=(kind == "t3check"), need_after_fire=(kind == "t3check"))
            ch = CAP.check_dir(os.path.join(d, "cap"), cmap)
            row.update(t3_ok=tok, t3_why=twhy, t3_counts=ss.get("counts"), t3_cross_check=ss.get("cross_check"),
                       after_fire_logged=ss.get("after_fire_logged"), check23=ch)
            g = g and tok and ch["ok"]
        if kind == "cap":
            want = list(range(SMOKE_FROM, SMOKE_CAP_STEPS, EVERY))
            lab = {int(x["step"]): int(x["label_ok"]) for x in sr if x.get("step") not in (None, "")}
            nl = sum(lab.get(s_, 0) for s_ in want)
            ch = row["check23"]
            row.update(label_steps=want, labelled_of_four=nl, label_by_step=lab,
                       ustar_log=os.path.join(d, "cap", "ustar_log.jsonl"),
                       label_gate="%d of %d labelled, any rule (need >= %d)" % (nl, len(want), SMOKE_LABEL_MIN),
                       tight_probe=[{k: x.get(k) for k in ("step", "tight_probe_status", "tight_probe_res",
                                                            "tight_probe_its")} for x in sr if x.get("tight_probe_status")])
            g = g and ch["fires"] >= 1 and nl >= SMOKE_LABEL_MIN
        try:
            row["prefix_vs_reference"] = SX.prefix_compare(ref_dir(a, c, N, plain=(kind == "herm")), d)
        except Exception as ex:                          # noqa: BLE001  record only
            row["prefix_vs_reference"] = dict(ok=None, why="%s: %s" % (type(ex).__name__, str(ex)[:200]))
        row["ok"] = g
        ok = ok and g
        res["runs"].append(row)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s %s" % ("OK" if ok else "STOP", [(x["run"], x["ok"]) for x in res["runs"]]))
    return res


def runs(a, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = max(1, min(nproc, NPROC_MAX, int(a.cpus)))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes (host memory: <= %d)" % (mf, nproc, NPROC_MAX))
    tasks = []
    for i, (tid, kind, c, N, cmd, env, base) in enumerate(plan(a, H)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i,
                             done=lambda base=base, c=c, N=N: CAP.cap_run_dir(base, c, N) is not None))
    return cs.run_dag(H, tasks, nproc, "S-cap-T3, %d runs" % len(tasks))


def tables(a, H):
    """the gating checks per run (1, 2, 3 and T3), the run table, all steps / records.  -> list of failures"""
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    cmap = CAP.cmap_of(STENCIL, SC.cf_dir(a))
    runs_, steps, recs, bad = [], [], [], []
    for tid, kind, c, N, cmd, env, base in plan(a, H):
        plain = kind == "HERM"
        d = CAP.cap_run_dir(base, c, N)
        row = dict(run=tid, case=c, N=N, arm=("HERM" if plain else "%s A-L1 ALT gate 0.4 %s" % (SS_AID, VARIANT)),
                   stencil=("" if plain else STENCIL), variant=("" if plain else VARIANT),
                   heldout=("H" if c in HELD else ""), rule=RULE, dir=d)
        if d is None:
            row.update(ok=False, why="no finished run")
            bad.append(tid + ": no finished run")
            runs_.append(row)
            continue
        st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), {}) or {}
        r = ref_dir(a, c, N, plain=plain)
        idn = SX.identity(r, d)
        pc = (idn.get("passes.csv") or {}).get("identical")
        sp = os.path.join(d, "cap", "steps.csv")
        row.update(reference=r, check1_identity=bool(idn.get("ok")), check1_passes_csv_identical=pc,
                   check1_detail=json.dumps(idn, default=str)[:1500], cap_ok=st.get("ok"), why=st.get("why"),
                   steps=st.get("steps"), labelled=st.get("labelled"), records=st.get("records"),
                   labels_by_rule=json.dumps(rules_count(HI._rcsv(sp) if os.path.exists(sp) else [])),
                   gb=(st.get("size") or {}).get("gb"), granted=(st.get("size") or {}).get("granted"))
        g = bool(idn.get("ok")) and pc is True and bool(st.get("ok"))
        if not plain:
            ch = CAP.check_dir(os.path.join(d, "cap"), cmap)
            ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
            tok, twhy = t3_ok(ss)
            a3 = (J.rjson(os.path.join(r, "sstop_variant.json"), {}) or {}) if r else {}
            cnt, cnt3 = ss.get("counts") or {}, a3.get("counts") or {}
            row.update(files=ch["files"], fires=ch["fires"], check2_c_ok=ch["c_ok"], check2_c_max_rel=ch["c_max_rel"],
                       check3_finite=ch["finite"], t3_ok=tok, t3_why="; ".join(twhy),
                       t3_after_fire=ss.get("after_fire_logged"), t3_changed=cnt.get("changed"),
                       t3_theta_removed=cnt.get("theta_removed"), t3_theta_added=cnt.get("theta_added"),
                       t3_cross_check=(ss.get("cross_check") or {}).get("ok"),
                       t3_counts_equal_A3=(cnt == cnt3 if cnt3 else None))
            g = g and ch["ok"] and bool((st.get("size") or {}).get("granted")) and tok
            J.wjson(os.path.join(d, "cap", "checks23.json"), ch)
        row["ok"] = g
        if not g:
            bad.append("%s: identity %s (passes.csv %s), capture %s, c check %s, finite %s, T3 %s" % (
                tid, idn.get("ok"), pc, st.get("ok"), row.get("check2_c_ok"), row.get("check3_finite"), row.get("t3_ok")))
        runs_.append(row)
        for f, acc in (("steps.csv", steps), ("records.csv", recs)):
            p = os.path.join(d, "cap", f)
            if os.path.exists(p):
                acc += [dict(x, run=tid) for x in HI._rcsv(p) if not x.get("empty")]
    HI._wcsv(os.path.join(rep, "capt3_runs.csv"), runs_)
    HI._wcsv(os.path.join(rep, "capt3_steps_all.csv"), steps or [dict(empty=1)])
    HI._wcsv(os.path.join(rep, "capt3_records_all.csv"), recs or [dict(empty=1)])
    J.wjson(os.path.join(rep, "capt3_status.json"), dict(
        label=LABEL, stencil=STENCIL, variant=VARIANT, rule=RULE, failed=bad, runs=len(runs_), tree_commit=J.tree(),
        orcd_to_fill=ORCD_TO_FILL, checks=(
            "1: the run == the reference run (S-stop's A3 / the ladder's HERM): j4_sx.identity; 2: offline c == stored "
            "c to %g (S-norm, relative); 3: every stored field array finite; T3: variant T3, 0 violations, theta_added "
            "0, no gate after a fire, cross-check ok" % CAP.C_TOL)))
    say("tables: %d runs, failed %s" % (len(runs_), bad))
    return bad


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "tables", "check", "plan", "estimate"))
    ap.add_argument("--night")
    ap.add_argument("--sstop", default=SS_SUB)
    ap.add_argument("--j2", default="j2r2")
    ap.add_argument("--cf")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--dir")
    ap.add_argument("--passes", nargs="+")
    # the child (hn_inloop's / S-cheap's / S-stop's arguments, then S-cap's, then this file's)
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on", "off"))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--stencil", choices=(STENCIL,))
    ap.add_argument("--child", choices=("sc", "plain"))
    ap.add_argument("--variant", choices=(VARIANT,))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--every", type=int, default=EVERY)
    ap.add_argument("--steps-from", type=int, default=0)
    ap.add_argument("--budget")
    ap.add_argument("--cap-gb", type=float, default=CAP_GB)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--tight-probe", action="store_true")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.sub = SUB
    if a.cmd == "run":
        if a.child is None or not a.budget:
            raise SystemExit("j4_capt3 run: --child and --budget are required")
        if a.exit != "on":
            raise SystemExit("j4_capt3 run: exit rule ON only")
        if a.child == "sc" and (a.stencil != STENCIL or a.variant != VARIANT):
            raise SystemExit("j4_capt3 run: the capture child is A-L1 under T3 (got %r, %r)" % (a.stencil, a.variant))
        if a.child == "plain" and (a.arm != "HERM" or a.variant or a.stencil):
            raise SystemExit("j4_capt3 run: the plain child is HERM, no stencil, no variant")
        return run_child(a)
    if a.cmd == "estimate":
        rows = []
        for p in a.passes or []:
            rows.append(("?", 0, p))
        est = estimate_rows(rows)
        print(json.dumps(dict(est, rows=[{k: r[k] for k in ("ref", "steps", "records", "fires", "later_fires", "gb")}
                                         for r in est["rows"]]), indent=1, default=str))
        return 0 if est["ok"] else 2
    if a.cmd == "check":
        r = CAP.check_dir(a.dir, CAP.cmap_of(STENCIL, SC.cf_dir(a)))
        print(json.dumps(r, default=str, indent=1))
        return 0 if r["ok"] else 5
    if not a.night:
        raise SystemExit("j4_capt3: --night is required")
    H = job_dir(a)
    if a.cmd == "plan":
        for x in plan(a, H):
            print(x[0], " ".join(x[4]))
        return 0
    out_guard(a, H)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    os.environ["HN_SUB"] = SUB
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    sg = stencil_guard(a)
    old = J.rjson(os.path.join(H, "done", "capt3_stencil.json"))
    if old and old.get("sha256") != sg["sha256"]:
        say("STOP: the stencil file changed since this job's first segment")
        return 2
    J.wjson(os.path.join(H, "done", "capt3_stencil.json"), dict(sg, sstop=sstop_guard(a), orcd_to_fill=ORCD_TO_FILL))
    refs_and_estimate(a, H)
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
