"""hfa.py -- NN2 + halves full runs vs ARK3 at exact equal error, KH and TGV 64^3 (spec
experiments/S5_3d/spec/HALVES_FULLT_VS_ARK3_spec.md v1.4; decisions in ../LOG.md).

Thin driver: nothing numerical is written here (L004 / L009 / L011).  Number paths reused:
  arms       nnj.run_arm (rhem3 RULES_G7, march3, start 'ramp1d') inside s5_run.cell, the ft3d wiring (warm start off),
             with rhem3's fallback_schedule 'halves' (cf983b31) and substep_net 'on' (NN2 in every piece) / 'off'
  ARK3       s5_run.run_ark3 (integrators/baseline/ark3.py) inside s5_run.cell
  reference  the E31 RK3 h_RK3/4 files (s5_run.Case / e31 ref_path), EXTENDED by the same RK3 step (integrators/baseline/
             rk3.make_rk3, the ft3d.ref8 path) from the last stored state, after a bit-exact reproduction check of it
  errors     scheme norm = the e31 err_at formula Norm(u_ref)(u - u_ref); relative l2 = ft3d.rel_l2
  units      a3c_hunits.dt_over_h_fullT (the shared full-T h_RK3)
What this file adds (records only): one window per case (T - t0 = WINDOW h_RK3), the ladders in whole step counts, the
per-step record of every attempt (rejected ones included, every pass) and every fallback piece (rhem3 piece_log), the
acoustic CFL of every observed state, break classification, and the exact integer ARK3 search (no interpolation).
Every run is executed ONCE (spec v1.4): s5_run.cell with repeats 0; its single wall (compile included) is a by-product.

    python -B hfa.py plan                                                                      (no jax)
    <jax python> -B hfa.py ref    --out OUT --work WORK --case C
    <jax python> -B hfa.py arms   --out OUT --work WORK --case C --arm nn2_halves|plain_halves [--net DIR --expect-sha S]
    <jax python> -B hfa.py ark3   --out OUT --work WORK --case C --allow-ark3
    python -B hfa_report.py --out OUT --price-root P                                           (no jax)
Exit 0 ok; 1 an item failed (an .error.json row, the next item runs); 2 refused."""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "ark3_comparator", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import a3c as A  # noqa: E402  (its path setup; imports c3d first: XLA flags, S5_SOLVE_TOL, s5_run before any jax)
import a3c_hunits as A_HU  # noqa: E402  (the shared h_RK3 unit)

C = A.C
CAMPAIGN = "halves_fullT_vs_ark3_3d"
WINDOW = 2000                                   # spec v1.4: T - t0 = 2000 h_RK3, every rung of a case
LADDER_N = {"KHr_64": [100, 80, 65, 50, 40, 33, 25, 20],        # dt/h = 20, 25, 30.8, 40, 50, 60.6, 80, 100
            "TGVL_64": [80, 65, 50, 40, 33, 25, 20]}            # dt/h = 25, 30.8, 40, 50, 60.6, 80, 100
GRID_EVERY = 100                               # the common error grid: every 100 h_RK3 (+ T)
NET_SHA = A.NET_SHA                            # arm (a)'s ruled weights (spec 2); a job input (follow-up: retrained)
OPTS_ALL = {"jf": "fd", "piece_stop": "relative", "pred": "quintic", "pred_after_fallback": "free", "inexact": "on",
            "skip_after_fallback": "on", "warm_start": "on"}
ARMS = {"nn2_halves": dict(net=True, substep_net="on",
                           words="Picard + NN2, halves fallback, NN2 in the attempt and in every piece"),
        "plain_halves": dict(net=False, substep_net="off", words="plain Picard, halves fallback, no net"),
        # spec HALVES_FD_RELSTOP v1 1.3 + Sanaa's additions (3 Nov): the declared bundle of ALL changes (arm 3) and the
        # single-change ablations on top of NN2 + halves; rhem3 options, each off by default (off = bit-identical)
        "nn2_halves_all": dict(net=True, substep_net="on", opts=dict(OPTS_ALL),
                               words="Picard + NN2, halves fallback, all changes: J.f by finite difference, relative "
                                     "piece stop, quintic predictor, inexact inner solves, no full-dt attempt right after "
                                     "a fallback, warm-started shifted solves"),
        "nn2_halves_fd": dict(net=True, substep_net="on", opts={"jf": "fd"},
                              words="Picard + NN2, halves fallback, J.f by finite difference"),
        "nn2_halves_rel": dict(net=True, substep_net="on", opts={"piece_stop": "relative"},
                               words="Picard + NN2, halves fallback, relative piece stop"),
        "nn2_halves_q": dict(net=True, substep_net="on", opts={"pred": "quintic", "pred_after_fallback": "free"},
                             words="Picard + NN2, halves fallback, quintic predictor"),
        "nn2_halves_inx": dict(net=True, substep_net="on", opts={"inexact": "on"},
                               words="Picard + NN2, halves fallback, inexact inner solves"),
        "nn2_halves_skip": dict(net=True, substep_net="on", opts={"skip_after_fallback": "on"},
                                words="Picard + NN2, halves fallback, no full-dt attempt right after a fallback"),
        "nn2_halves_warm": dict(net=True, substep_net="on", opts={"warm_start": "on"},
                                words="Picard + NN2, halves fallback, warm-started shifted solves")}
# HALVES_FLOORFIX (3 Nov, floor diagnosis halves_fd_relstop/floor_checks + DIAG_error_floor_20261103.md): every arm
# below is arm 4's settings (OPTS_ALL; the job runs them with net 14ac168d) + ONE declared change over the previous one:
#   ff_B   = arm 4 + the piece-stop BUG FIX (floor_checks/04): e_ref capped by the last ACCEPTED step's estimate, and a
#            theta piece stop also needs the old absolute rule min(1, q)|D| <= 1e-7 (1 + |u^P|)
#   ff_C   = ff_B + every iteration stop tightened: start ramp 1e-12, piece floor 1e-12, piece abs 1e-12, full-step
#            floor (newton_tol) 1e-12 (theta unchanged)
#   ff_A1  = ff_C + exact numerics: exact J.f (jf 'exact'), exact shifted solves (inexact 'off'; S5_SOLVE_TOL 1e-12)
#   ff_A2  = ff_A1 + theta 0.001 (full step) and theta_piece 0.001: converged to the floor
#   ff_A3  = ff_A2 + the start from EXACT history (reference states at t0, t0 + dt, t0 + 2 dt; start_exact 'on')
FF_FIX = {"piece_eref": "capped", "piece_stop_cap": 1.0e-7}
FF_TIGHT = {"start_tol": 1.0e-12, "piece_floor": 1.0e-12, "piece_abs_tol": 1.0e-12, "newton_tol": 1.0e-12}
FF_EXACT = {"jf": "exact", "inexact": "off"}
FF_THETA = {"theta": 1.0e-3, "piece_theta": 1.0e-3}
FF_OPTS = {"ff_B": dict(OPTS_ALL, **FF_FIX),
           "ff_C": dict(OPTS_ALL, **dict(FF_FIX, **FF_TIGHT)),
           "ff_A1": dict(OPTS_ALL, **dict(FF_FIX, **dict(FF_TIGHT, **FF_EXACT))),
           "ff_A2": dict(OPTS_ALL, **dict(FF_FIX, **dict(FF_TIGHT, **dict(FF_EXACT, **FF_THETA))))}
FF_OPTS["ff_A3"] = dict(FF_OPTS["ff_A2"], start_exact="on")
#   ff_D   = ff_A2 settings, but the one-step order-4 MEMBER alone: every macro step is ONE member solve of size dt
#            (member_only 'on', fallback_schedule 'whole', no halving); the run's dt = the piece size h.  No full-dt
#            attempt ever runs, so the relative piece stop has no estimate: the pieces stop on the abs rule at 1e-12
FF_OPTS["ff_D"] = dict(FF_OPTS["ff_A2"], member_only="on", fallback_schedule="whole", piece_halve="off")
FF_WORDS = {"ff_B": "arm 4 settings + the piece-stop bug fix (e_ref capped by the last accepted estimate; theta stop "
                    "also under the old absolute 1e-7 rule)",
            "ff_C": "ff_B + every iteration stop tightened to 1e-12 (start ramp, piece floor, piece abs, full-step floor)",
            "ff_A1": "ff_C + exact J.f and exact 1e-12 shifted solves",
            "ff_A2": "ff_A1 + theta 0.001 (full step and pieces)",
            "ff_A3": "ff_A2 + the start from exact history (reference states)",
            "ff_D": "the one-step order-4 member alone at piece size h = dt (tight stops, exact numerics, no halving)"}
for _k, _o in FF_OPTS.items():
    ARMS[_k] = dict(net=True, substep_net="on", opts=dict(_o), words=FF_WORDS[_k], floorfix=True, continue_on_break=True)
# beat_ark3_night (spec BEAT_ARK3_NIGHT_20261104, 4 Nov; PLAN.md in experiments/S5_3d/beat_ark3_night): net 14ac168d.
#   bn_B      the control = ff_B exactly (production stops + the piece-stop bug fix), rerun in this tree
#   bn_est    bn_B + the action-free estimate (est_mode 'bound': no E^-1 action per kept step)
#   bn_tol    bn_B + every solve not under the inexact rule at 1e-10 instead of 1e-12 (solve_tol)
#   bn_all    bn_B + every lever above (a DECLARED bundle; the single-change arms attribute it)
#   bn_win    bn_B + the levers the job's pre-registered rule picks from the single-change arms (bn_pick.py writes
#             them to $OUT/json/.../bn_win_opts.json before bn_win runs; never edited by hand)
# order diagnostics (lever 5), every one ff_A2's tight stops + ONE change:
#   dg_A2     ff_A2 itself (control at the new rungs)          dg_plain  ff_A2 without the net (plain Picard)
#   dg_Lfrz   ff_A2 + L_refresh 'frozen' (W-form, lagged L)    dg_rat    ff_A2 + the rational predictor (history / start)
#   dg_D      ff_D (the one-step member alone at h = dt)
BN_B = dict(FF_OPTS["ff_B"])
BN_LEVERS = {"bn_est": {"est_mode": "bound"}, "bn_tol": {"solve_tol": 1.0e-10}, "bn_pair": {"einv_pair": "on"}}
BN_GATED = {"bn_pair": "pair_probe"}          # run only when the stage-0 timing probe passed (bn_probe.py)
BN_WORDS = {"bn_B": "control: production stops + the piece-stop bug fix (= ff_B), rerun in this tree",
            "bn_est": "control + the action-free estimate (no E^-1 action for the estimate of a kept step)",
            "bn_tol": "control + 1e-10 (instead of 1e-12) for every shifted solve outside the inexact rule",
            "bn_pair": "control + the real and complex solve of every E^-1 action fused into one lockstep GMRES",
            "bn_all": "control + every lever of this campaign (declared bundle)",
            "bn_all_np": "control + every lever of this campaign except the fused solve (declared bundle; the probe failed)",
            "bn_win": "control + the levers picked by the pre-registered rule (bn_pick.py)",
            "dg_A2": "tight stops, exact numerics, theta 0.001 (= ff_A2)",
            "dg_plain": "tight stops, exact numerics, theta 0.001, plain Picard (no net)",
            "dg_Lfrz": "tight stops, exact numerics, theta 0.001, L kept at the start of every attempt / piece",
            "dg_rat": "tight stops, exact numerics, theta 0.001, rational predictor (not quintic)",
            "dg_D": "the one-step member alone at piece size h = dt (tight stops, exact numerics) (= ff_D)",
            "dg_Dev": "the member alone (= ff_D) with L re-formed at EVERY pass of the piece (L at the member's own root)",
            "dg_L0": "tight stops, exact numerics, theta 0.001, plain Picard, L = 0 (no stiffness in the weights)",
            "dg_L0D": "the member alone (= ff_D) with L = 0, plain Picard (no stiffness in the weights)",
            "aa_ctl": "control without the net (plain Picard), production stops + the piece-stop bug fix",
            "aa": "plain Picard + Anderson acceleration of the full-step passes (depth 4), stop and rate on the residual, "
                  "windowed rate test (declared bundle, R4 L2-1 + L2-3)"}
BN_OPTS = {"bn_B": dict(BN_B)}
for _k, _o in BN_LEVERS.items():
    BN_OPTS[_k] = dict(BN_B, **_o)
BN_OPTS["bn_all"] = dict(BN_B)
for _o in BN_LEVERS.values():
    BN_OPTS["bn_all"].update(_o)
BN_OPTS["bn_all_np"] = dict(BN_B)
for _k, _o in BN_LEVERS.items():
    if _k not in BN_GATED:
        BN_OPTS["bn_all_np"].update(_o)
DG_OPTS = {"dg_A2": dict(FF_OPTS["ff_A2"]), "dg_plain": dict(FF_OPTS["ff_A2"]),
           "dg_Lfrz": dict(FF_OPTS["ff_A2"], L_refresh="frozen"),
           "dg_rat": dict(FF_OPTS["ff_A2"], pred="rational"), "dg_D": dict(FF_OPTS["ff_D"]),
           "dg_Dev": dict(FF_OPTS["ff_D"], L_refresh="every"), "dg_L0": dict(FF_OPTS["ff_A2"], L_mode="zero"),
           "dg_L0D": dict(FF_OPTS["ff_D"], L_mode="zero")}
AA_OPTS = {"aa_ctl": dict(BN_B), "aa": dict(BN_B, pass_accel="anderson", aa_depth=4, aa_mix=1.0)}
for _k, _o in list(BN_OPTS.items()) + list(DG_OPTS.items()) + list(AA_OPTS.items()):
    plain_ = _k in ("dg_plain", "aa_ctl", "aa", "dg_L0", "dg_L0D")
    ARMS[_k] = dict(net=not plain_, substep_net="off" if plain_ else "on", opts=dict(_o), words=BN_WORDS[_k],
                    floorfix=True, continue_on_break=True)
ARMS["bn_win"] = dict(net=True, substep_net="on", opts=None, words=BN_WORDS["bn_win"], floorfix=True,
                      continue_on_break=True, opts_file="bn_win_opts.json")
# g10 full-run comparison (spec experiments/S5_3d/spec/G10_LOCK_AND_FULLRUN_spec.md v1, 4 Nov; g10_fullrun/LOG.md): every
# arm selects the LOCKED rule set by ONE rhem3 option (preset 'g10' = g7 + the 7 switches, rhem3.PRESETS); the net is a
# job input (66884ca4 / 14ac168d / 97f70692) and goes into the arm id (arm_id); g10_plain = no net.
#   g10_id  the identity stage: g10 minus switch 7 (est_mode back to 'sharp') and minus the e_ref bug fix (piece_eref
#           'attempt', piece_stop_cap None) = job 27818706's arm 4 (nn2_halves_all) options, compared bit for bit
G10_ID_OVERRIDE = {"est_mode": "sharp", "piece_eref": "attempt", "piece_stop_cap": None}
G10_WORDS = {"g10_net": "g10 (locked): Picard + NN2 in the attempt and in every halves piece",
             "g10_plain": "g10 (locked): plain Picard, no net",
             "g10_id": "identity: g10 minus switch 7 and minus the e_ref bug fix (= job 27818706's arm 4 options)"}
ARMS["g10_net"] = dict(net=True, substep_net="on", opts={"preset": "g10"}, words=G10_WORDS["g10_net"], floorfix=True,
                       continue_on_break=True)
ARMS["g10_plain"] = dict(net=False, substep_net="off", opts={"preset": "g10"}, words=G10_WORDS["g10_plain"],
                         floorfix=True, continue_on_break=True)
ARMS["g10_id"] = dict(net=True, substep_net="on", opts={"preset": "g10", "preset_override": dict(G10_ID_OVERRIDE)},
                      words=G10_WORDS["g10_id"], floorfix=True, continue_on_break=True)
# g10s (spec G10_STOP_FIX v2.1): g10_plain / g10_net exactly, with the rhem3 preset 'g10s' = g10 + one stop rule for full
# steps and pieces (F(q) |D_k| <= 0.1 e_ref from accepted full steps only, or <= 1e-10 (1 + |u^P|); no estimate at the
# predictor; no 1e-7 piece cap).  The g10 arms above are untouched (bit-identical dicts).
G10_WORDS["g10s_net"] = ("g10s: the unified stop of full steps and pieces: Picard + NN2 in the attempt and in every "
                         "halves piece")
G10_WORDS["g10s_plain"] = "g10s: the unified stop of full steps and pieces: plain Picard, no net"
ARMS["g10s_net"] = dict(net=True, substep_net="on", opts={"preset": "g10s"}, words=G10_WORDS["g10s_net"], floorfix=True,
                        continue_on_break=True)
ARMS["g10s_plain"] = dict(net=False, substep_net="off", opts={"preset": "g10s"}, words=G10_WORDS["g10s_plain"],
                          floorfix=True, continue_on_break=True)


def expected_options(spec):
    """the scheme options an arm must END with: the wiring's base (warm start off, halves, the arm's substep_net), the
    arm's own options on top, and -- when the arm names a rhem3 preset -- the preset's effective switches on top of both
    (rhem3: a preset wins over every other option; preset_override changes a switch).  Without a preset this is exactly
    the dict the arms() option check always built"""
    want = dict(warm_start="off", fallback_schedule="halves", substep_net=spec["substep_net"])
    want.update(spec.get("opts") or {})
    if want.get("preset") is not None:
        from integrators.scheme import rhem3 as R3p
        want.update(R3p.preset_switches(want["preset"], want.get("preset_override")))
    return want


def bn_win_opts_path(out):
    return os.path.join(out, "json", CAMPAIGN, "bn_win_opts.json")


WINDOWS_ALLOWED = (400, 2000)                   # --window-h (Slurm-allowed): 2000 = this campaign, 400 = job 27564772's
ARK3_NMAX = 4 * WINDOW                          # the search never goes past dt = h_RK3 / 4 (the reference's own step)
MAX_PROBES = 30                                 # per target
MAX_TRIES = 2                                   # an error row (code error, not a break) is retried once on requeue
BREAK_EXC = (ValueError, FloatingPointError, ArithmeticError)   # numerical failures (LinAlgError is a ValueError) --
#   a BREAK only when raised inside the numerics (integrators/), never in this driver / the wiring (is_numeric_tb)
H4_RE = __import__("re").compile(r"^h4_(\d{6})\.npy$")


class Refused(Exception):
    pass


def say(msg):
    print("[hfa %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def fin(x):
    return A._fin(x)


def code_commit():
    """the deployed commit: the 40-hex token of DEPLOY_COMMIT.txt ('commit <sha>' line, deploy.sh).  Fixes the provenance
    defect of job 27728303 (a3c.code_commit returned the first word, the literal 'commit')"""
    import re
    p = os.path.join(SI, "DEPLOY_COMMIT.txt")
    if not os.path.isfile(p):
        return None
    for tok in open(p, encoding="utf-8").read().split():
        if re.fullmatch(r"[0-9a-f]{40}", tok):
            return tok
    return None


def wjson(p, obj):
    A.wjson(p, obj)


def plan(_a=None):
    out = []
    for c, Ns in LADDER_N.items():
        for N in Ns:
            out.append((c, N, WINDOW / float(N)))
    return out


def grid(window, every):
    g = list(range(int(every), int(window) + 1, int(every)))
    if int(window) not in g:
        g.append(int(window))
    return g


def arm_id(arm, sha):
    """the folder of an arm's rows: the net arm carries its weights' sha prefix (the retrained follow-up writes beside)"""
    return arm if not ARMS[arm]["net"] else "%s__w%s" % (arm, sha[:8])


# ------------------------------------------------------------------------------------------------ the reference
def ref_dir(work, case):
    return os.path.join(work, "reference", case)


def ref_json(out, case):
    return os.path.join(out, "json", CAMPAIGN, "reference", "%s.json" % case)


BASE_DIRS = {"KHr_64": "/orcd/pool/005/sanaamz/E31/DS/ref/KHr_64",      # spec v1.3: the references to extend (STOP
             "TGVL_64": "/orcd/pool/005/sanaamz/E31/DS/ref/TGV64"}      # on any other folder)


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def refs_json_check(case):
    """the E31 runner's results/refs.json as the runner resolves it (R31.RES): absent -> its built-in registry; present ->
    sha256 recorded, and REFUSED when it remaps this case's reference key (spec v1.3 item 6)"""
    R31 = getattr(case, "R31", None)
    if R31 is None:
        return dict(path=None, note="16^3 wiring case: no E31 runner")
    p = os.path.join(R31.RES, "refs.json")
    out = dict(path=p, exists=os.path.exists(p), ref_key=R31.ref_key(case.name))
    if out["exists"]:
        out["sha256"] = sha256_file(p)
        with open(p, encoding="utf-8") as fh:
            keys = [k for k in json.load(fh) if not k.startswith("_")]
        out["keys"] = keys
        if out["ref_key"] in keys:
            raise Refused("%s: %s remaps the reference key %s (STOP)" % (case.name, p, out["ref_key"]))
    main = os.environ.get("HFA_MAIN_EXPERIMENTS")      # the main tree's copy (record only; never read by the runner here)
    if main:
        pm = os.path.join(main, "E31_lock_scheme", "results", "refs.json")
        out["main_tree_refs_json"] = dict(path=pm, exists=os.path.exists(pm),
                                          sha256=sha256_file(pm) if os.path.exists(pm) else None)
    return out


def reference_key(case, rrec):
    """the reference in effect, recorded explicitly (fixes the 27728303 defect: refs.json lists only the KH keys, so the
    Taylor-Green reference was not named anywhere): the E31 runner's key for the case, whether refs.json lists it, and
    the base folder actually read (BASE_DIRS-asserted at the ref stage)"""
    R31 = getattr(case, "R31", None)
    rj = refs_json_check(case) if R31 is not None else {}
    key = rj.get("ref_key") if rj else None
    return dict(case=case.name, ref_key=key, base_dir=rrec.get("base_dir"), c_base=rrec.get("c_base"),
                listed_in_refs_json=bool(rj.get("exists") and key in (rj.get("keys") or [])),
                source=("refs.json" if rj.get("exists") and key in (rj.get("keys") or []) else
                        "the E31 runner's built-in registry (refs.json %s)" % (
                            "does not list it" if rj.get("exists") else "absent")) if rj else "no E31 runner",
                refs_json_sha256=rj.get("sha256") if rj else None)


def provenance(a, what, case=None):
    """every loaded module file of the repository (path, sha256, inside the stamped tree or not), written to the run
    outputs.  The approved fallback (2 Nov): the E31 runner chain loads from the MAIN tree; with HFA_MAINALL set (the
    job), every repository module loaded from outside the stamped tree must be listed in that manifest (every .py of the
    main tree's E*/X* code folders, shas read on ORCD at deploy) with the same sha256, else REFUSED.  HFA_MAINCHAIN (the
    core chain, also sha-gated by hfa.slurm before python starts) is checked the same way."""
    root = os.path.normcase(os.path.realpath(SI))
    mroot_ = os.environ.get("HFA_MAIN_ROOT")
    mreal = os.path.normcase(os.path.realpath(mroot_)) if mroot_ else None
    mods, outside, other = [], [], []
    for nm, m in sorted(list(sys.modules.items())):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        rf = os.path.normcase(os.path.realpath(f))
        lf = rf.replace("\\", "/")
        repo = any(x in lf for x in ("/integrators/", "/experiments/", "/ml3d/"))
        if not repo:
            if mreal and rf.startswith(mreal + os.sep) and "site-packages" not in lf:   # e.g. the main tree's JAXFLUIDS
                other.append(dict(module=nm, path=f, sha256=sha256_file(f)))           # source: recorded only
            continue
        inside = rf.startswith(root + os.sep) or (os.path.normcase(os.path.abspath(f)).startswith(
            os.path.normcase(os.path.abspath(SI)) + os.sep) and not (mreal and rf.startswith(mreal + os.sep)))
        mods.append(dict(module=nm, path=f, sha256=sha256_file(f), inside_tree=inside))
        if not inside:
            outside.append(f)
    # the main-tree import chain (spec item 6 fallback, approved 2 Nov): every loaded module listed in the job's
    # sha-gated manifest must still carry the gated sha256 (else REFUSED)
    mroot, gated, bad, unlisted = os.environ.get("HFA_MAIN_ROOT"), 0, [], []
    man = os.environ.get("HFA_MAINCHAIN")

    def load_man(pth):
        want = {}
        with open(pth, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    h_, rel_ = line.split(None, 1)
                    want[os.path.normcase(os.path.realpath(os.path.join(mroot, rel_.strip().lstrip("*"))))] = h_
        return want
    if mroot:
        want = {}
        for pth in (os.environ.get("HFA_MAINALL"), man):
            if pth:
                want.update(load_man(pth))
        for m in mods:
            k = os.path.normcase(os.path.realpath(m["path"]))
            if k in want:
                gated += 1
                m["gated_sha256"] = want[k]
                if want[k] != m["sha256"]:
                    bad.append(m["path"])
            elif not m["inside_tree"] and os.environ.get("HFA_MAINALL"):
                unlisted.append(m["path"])
    rec = dict(what=what, case=getattr(case, "name", None), tree=SI, n_modules=len(mods), modules=mods,
               main_chain_manifest=man, main_all_manifest=os.environ.get("HFA_MAINALL"),
               main_chain_gated_loaded=gated, main_chain_mismatch=bad, outside_tree_unlisted=unlisted,
               other_main_tree_modules=other,
               outside_tree=outside, S5_EXPERIMENTS=os.environ.get("S5_EXPERIMENTS"),
               INTEGRATORS_EXPERIMENTS=os.environ.get("INTEGRATORS_EXPERIMENTS"),
               refs_json=refs_json_check(case) if case is not None else None,
               code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID"), utc=C.utc())
    wjson(os.path.join(a.out, "json", CAMPAIGN, "provenance", "%s.json" % what), rec)
    if bad:
        raise Refused("main-tree module(s) changed since the gate: %s" % bad[:3])
    if unlisted:      # their sha256 is in the record either way; refused only with HFA_MAINALL_STRICT=1 (the manifest is a
        #               glob of the main tree's code folders, depth <= 3: a module outside it would otherwise end the
        #               job at its first stage; listed-but-changed modules are ALWAYS refused, above)
        msg = "module(s) loaded from outside the stamped tree and not in the main-tree manifest: %s" % unlisted[:3]
        if os.environ.get("HFA_MAINALL_STRICT") == "1":
            raise Refused(msg)
        say("WARNING (recorded in %s): %s" % (what, msg))
    if outside and os.environ.get("HFA_TREE_STRICT") == "1":
        raise Refused("%d repository module(s) loaded from outside the stamped tree %s, e.g. %s" % (
            len(outside), SI, outside[:3]))
    return rec


def base_of(case, a):
    """(base dir, last stored c) of the existing h_RK3/4 reference: the E31 files (s5_run.Case -> e31 ref_path) or, in the
    laptop tests only, a toy base written by `ref --toy-base`"""
    if getattr(a, "toy_base", None):
        d = os.path.join(a.work, "toybase", case.name)
    else:
        p0 = case.R31.ref_path(case.name, 0)
        if p0 is None:
            raise Refused("%s: no stored reference file at c = 0" % case.name)
        d = os.path.dirname(p0)
        want = BASE_DIRS.get(case.name)
        if want is None or os.path.realpath(d) != os.path.realpath(want):
            raise Refused("%s: the stored reference folder is %s, not %s (STOP)" % (case.name, d, want))
    cs = sorted(int(m.group(1)) for m in (H4_RE.match(f) for f in os.listdir(d)) if m)
    if not cs:
        raise Refused("%s: no h4_*.npy under %s" % (case.name, d))
    last = cs[-1]
    if cs != list(range(0, last + 1)):
        raise Refused("%s: the stored reference under %s is not contiguous 0..%d" % (case.name, d, last))
    return d, last


class Ref:
    """the reference at integer c: the stored base file (c <= c_base) or the extension file (c > c_base, grid only)"""

    def __init__(self, case, base, c_base, ext):
        self.case, self.base, self.c_base, self.ext = case, base, int(c_base), ext
        R31 = getattr(case, "R31", None)
        self.Norm = R31.Z.S6.Norm if R31 is not None else case.cx.S6.Norm

    def path(self, c):
        if abs(c - round(c)) > 1e-9:
            return None
        c = int(round(c))
        p = os.path.join(self.base if c <= self.c_base else self.ext, "h4_%06d.npy" % c)
        return p if os.path.exists(p) else None

    def state(self, c):
        import numpy as np
        import jax.numpy as jnp
        p = self.path(c)
        if p is None:
            return None
        a = np.load(p)
        assert a.dtype == np.float64 and a.shape == tuple(self.case.u0.shape), (p, a.dtype, a.shape)
        return jnp.asarray(a)

    def err(self, c, u):
        ur = self.state(c)
        return None if ur is None else float(self.Norm(ur)(u - ur))


def _save_npy(path, u):
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(u))
    os.replace(tmp, path)


def ref(a):
    """extend the existing h/4 reference to the window: (1) the stored c 0 file = u0 and, from the stored state at
    c_base - 1, four h/4 RK3 steps reproduce the stored c_base file BIT-EXACTLY (else refused); (2) h/4 from the stored
    c_base state to WINDOW, saved on the grid; (3) h/8 from u0 over the WHOLE window 0 -> WINDOW (base and extension),
    |h4 - h8| in both norms at every grid point, at c_base and at T (the reference's own error); sha256 of every file
    read and written"""
    import nnj as NJ                                    # FIRST (s5_run asserts jax is not imported yet)
    import numpy as np
    import jax
    import ft3d as F
    from integrators.baseline import rk3 as RK
    final = ref_json(a.out, a.case)
    if os.path.exists(final):
        r0 = C.load(final)
        if r0.get("complete") and r0.get("own_error_at_c_base") and r0.get("files_read_sha256"):
            say("ref %s: done" % a.case)
            return 0
    window = int(a.window or WINDOW)
    every = int(a.grid_every or GRID_EVERY)
    case = NJ.case_of(a.case)
    A.need64(case.u0, "%s u0" % a.case)
    prov = provenance(a, "ref__%s" % a.case, case)
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    if getattr(a, "toy_base", None):                    # laptop tests only: a base written the same way (h/4 from u0)
        if os.environ.get("SLURM_JOB_ID"):
            raise Refused("--toy-base is a laptop-test switch")
        d = os.path.join(a.work, "toybase", case.name)
        u = case.u0
        _save_npy(os.path.join(d, "h4_%06d.npy" % 0), u)
        for c in range(1, int(a.toy_base) + 1):
            for _ in range(4):
                u = step(u, case.h / 4)
            _save_npy(os.path.join(d, "h4_%06d.npy" % c), u)
    base, cb = base_of(case, a)
    if cb >= window:
        raise Refused("%s: the stored reference already reaches c %d >= the window %d (nothing to extend)" % (
            a.case, cb, window))
    out = dict(case=a.case, base_dir=base, c_base=cb, window=window, grid=grid(window, every), h_rk3=case.h,
               t0=case.t0, T=case.t0 + window * case.h, rule="RK3 (integrators/baseline/rk3.make_rk3) at h_RK3/4 from "
               "the stored state at c_base; h/8 check from u0 over the whole window", utc=C.utc(),
               code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID"), device=C.device(),
               refs_json=prov["refs_json"])
    rf = Ref(case, base, cb, ref_dir(a.work, a.case))
    gb = [c for c in out["grid"] if c <= cb]
    out["files_read_sha256"] = {str(c): dict(path=rf.path(c), sha256=sha256_file(rf.path(c)))
                                for c in sorted(set([0, cb - 1, cb] + gb))}
    u_0 = rf.state(0)
    out["base_c0_equals_u0"] = bool(np.array_equal(np.asarray(u_0), np.asarray(case.u0)))
    if not out["base_c0_equals_u0"]:
        out["complete"] = False
        wjson(final.replace(".json", ".refused.json"), out)
        raise Refused("%s: the stored c 0 file is not the case's u0 (c <-> t0 + c h alignment fails)" % a.case)
    um1, ub = rf.state(cb - 1), rf.state(cb)
    u = um1
    for _ in range(4):
        u = step(u, case.h / 4)
    same = bool(np.array_equal(np.asarray(u), np.asarray(ub)))
    out["bitexact_last_stored"] = same
    out["last_stored_max_abs_diff"] = float(np.max(np.abs(np.asarray(u) - np.asarray(ub))))
    if not same:
        out["complete"] = False
        wjson(final.replace(".json", ".refused.json"), out)
        raise Refused("%s: four h/4 RK3 steps from the stored c %d do not reproduce the stored c %d bit-exactly "
                      "(max |diff| %.3g)" % (a.case, cb - 1, cb, out["last_stored_max_abs_diff"]))
    gx = [c for c in out["grid"] if c > cb]
    t1 = time.perf_counter()
    u = ub
    for c in range(cb + 1, window + 1):
        for _ in range(4):
            u = step(u, case.h / 4)
        if c in gx:
            if not bool(jax.numpy.all(jax.numpy.isfinite(u))):
                raise Refused("%s: the h/4 reference is non-finite at c %d" % (a.case, c))
            _save_npy(os.path.join(rf.ext, "h4_%06d.npy" % c), u)
    jax.block_until_ready(u)
    out["wall_h4_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    u = case.u0
    own = {}
    chk = sorted(set(out["grid"] + [cb]))
    for c in range(1, window + 1):
        for _ in range(8):
            u = step(u, case.h / 8)
        if c in chk:
            u4 = rf.state(c)
            own[str(c)] = dict(rel_l2=F.rel_l2(u4, u), scheme_norm=float(rf.Norm(u)(u4 - u)),
                               part="base" if c <= cb else "extension")
    jax.block_until_ready(u)
    out["wall_h8_s"] = time.perf_counter() - t1
    out["h8_rule"] = "RK3 at h_RK3/8 from u0 (c 0) to the window end: the base and the extension"
    out["own_error_h4_vs_h8"] = own
    out["own_error_at_T"] = own.get(str(window))
    out["own_error_at_c_base"] = own.get(str(cb))
    out["stored_files"] = [rf.path(c) for c in gx]
    out["files_written_sha256"] = {str(c): dict(path=rf.path(c), sha256=sha256_file(rf.path(c))) for c in gx}
    out["complete"] = all(rf.path(c) is not None for c in gx) and all(
        fin(v["rel_l2"]) and fin(v["scheme_norm"]) for v in own.values())
    wjson(final, out)
    say("ref %s: base %s (c <= %d, last state reproduced bit-exactly), extension to %d on %d grid points; own error at T "
        "%s" % (a.case, base, cb, window, len(gx), out["own_error_at_T"]))
    return 0 if out["complete"] else 1


def load_ref(a, case):
    rj = ref_json(a.out, case.name)
    if not os.path.exists(rj):
        raise Refused("%s: no reference record %s (run the ref stage first)" % (case.name, rj))
    r = C.load(rj)
    if not r.get("complete"):
        raise Refused("%s: the reference record is not complete" % case.name)
    return Ref(case, r["base_dir"], r["c_base"], ref_dir(a.work, case.name)), r


# ------------------------------------------------------------------------------------------------ shared wiring
_CUR = {"substep_net": "off", "arm_opts": {}, "steps": None, "wrapped": False, "sch": None}
_ERRS = {"rel": {}, "scheme": {}}                 # the errors observed so far in the current run (kept on an exception)


def _clean(x):
    """JSON scalars / lists / dicts only (no arrays)"""
    if isinstance(x, (bool, int, str)) or x is None:
        return x
    if isinstance(x, float):
        return x
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items() if not hasattr(v, "shape")}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x if not hasattr(v, "shape")]
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


PIECE_ARRAYS = ("u_start", "u_end", "iterates", "parent_uP")


def _install_log(sch):
    """record only: every step's attempts (rhem3 _last_st['attempts']: every pass of every attempt, the rejected ones
    included) and its fallback pieces (rhem3 piece_log, arrays dropped at once), counter diff, ledger, wall"""
    sch.piece_log = []
    step0 = sch.step
    box = _CUR["steps"]
    # per-attempt ledger (item 1, record only): attempt j = the ledger from the end of attempt j - 1 (the first: from the
    # entry of _solve_g7, so its operator setup at the start is in it) to the end of attempt j's pass loop, accepted or
    # rejected; main, the learned-start rate fallback and the rule-5 retry each own one
    att = {"snap": None, "list": []}
    solve0, passes0 = sch._solve_g7, sch._passes_g7

    def solve_g7(*a, **k):
        att["snap"] = sch.led.snapshot()
        return solve0(*a, **k)

    def passes_g7(*a, **k):
        name = a[9] if len(a) > 9 else k.get("attempt")
        st_ = a[1] if len(a) > 1 else k.get("st")      # the step state: its 'attempts' list grows by one per attempt record
        n0 = len((st_ or {}).get("attempts") or [])
        ok = False
        try:
            r = passes0(*a, **k)
            ok = True
            return r
        finally:
            d = sch.led.diff(att["snap"] or {})
            att["snap"] = sch.led.snapshot()
            rbf = len((st_ or {}).get("attempts") or []) == n0    # refused before its first pass: no attempt record
            att["list"].append(dict(attempt=name, accepted=ok, refused_before_first_pass=bool(rbf),
                                    ledger={"%s|%s" % ck: int(n) for ck, n in sorted(d.items())}))
    sch._solve_g7, sch._passes_g7 = solve_g7, passes_g7

    def harvest(st_before, s0, S, dt, rec, fail):
        st = getattr(sch, "_last_st", None)
        atts = (st or {}).get("attempts") if st is not None and st is not st_before else None
        pcs = []
        for p in sch.piece_log:
            for k in PIECE_ARRAYS:
                p.pop(k, None)
            pcs.append(_clean(p))
        del sch.piece_log[:]
        led_fail = None
        if rec is None:                                  # a failing step: its own ledger since the step began
            led_fail = {"%s|%s" % ck: int(n) for ck, n in sorted(sch.led.diff(att.get("l0") or {}).items())}
        rec = rec or {}
        al, att["list"] = att["list"], []
        for x in al:                                     # converged = the pass loop returned; accepted = the step kept it
            x["converged"] = x.pop("accepted")
            x["accepted"] = bool(x["converged"] and not rec.get("substep_fallback") and not fail)
        box.append(dict(attempt_ledgers=al, i=len(box), t_from=float(S["t"]), t=float(S["t"]) + float(dt), dt=float(dt),
                        kind=rec.get("kind"), fell_back=bool(rec.get("substep_fallback")),
                        fallback_reason=rec.get("fallback_reason"), attempt_reason=rec.get("attempt_reason"),
                        npass=rec.get("npass"), stop=rec.get("stop"), attempts=_clean(atts or []), pieces=pcs,
                        counters=_clean(sch.cnt.diff(s0)),
                        ledger=_clean(led_fail if led_fail is not None else (rec.get("ledger") or {})),
                        substep_net=_clean(rec.get("substep_net")), wall_s=rec.get("wall_s"), failed=fail))
        if att.get("fd0") is not None:                   # HALVES_FD_RELSTOP arms only (record only): this step's diffs
            box[-1]["fd_jv"] = {k: int(v) - int(att["fd0"].get(k, 0)) for k, v in sch.fdjv.items()}
            box[-1]["piece_stop_counts"] = {k: int(v) - int(att["ps0"].get(k, 0)) for k, v in sch.piece_stop_cnt.items()}
            box[-1]["predictor"] = (st or {}).get("pred_decision") if st is not st_before else None
            box[-1]["skip_counts"] = {k: int(v) - int(att["sk0"].get(k, 0)) for k, v in sch.skipcnt.items()}
            box[-1]["skip_state_after"] = dict(sch._skip)
            if sch.solve_log is not None:                # inexact: every solve of the step: [role, shift, tol, its, rel]
                box[-1]["solves_inexact"] = [list(x) for x in sch.solve_log[att["sl0"]:]]

    def step(S, dt, tight=False):
        st_before = getattr(sch, "_last_st", None)
        s0 = sch.cnt.snap()
        att["l0"] = sch.led.snapshot()
        att["list"], att["snap"] = [], None
        if _CUR["arm_opts"]:
            att["fd0"], att["ps0"], att["sk0"] = dict(sch.fdjv), dict(sch.piece_stop_cnt), dict(sch.skipcnt)
            att["sl0"] = len(sch.solve_log) if sch.solve_log is not None else 0
        if os.environ.get("HFA_TEST_RAISE_STEP") and len(box) >= int(os.environ["HFA_TEST_RAISE_STEP"]):
            if os.environ.get("SLURM_JOB_ID"):          # laptop tests only: an exception escaping the march (item 5)
                raise Refused("HFA_TEST_RAISE_STEP is a laptop-test switch")
            raise KeyError("test: forced exception at formula step %d" % len(box))
        try:
            S2, rec = step0(S, dt, tight=tight)
        except Exception as ex:                          # noqa: BLE001  recorded, re-raised unchanged
            harvest(st_before, s0, S, dt, None, "%s: %s" % (type(ex).__name__, str(ex)[:300]))
            raise
        harvest(st_before, s0, S, dt, rec, None)
        return S2, rec
    sch.step = step


def wire_scheme():
    """every rhem3 scheme of this process: warm start off (the ft3d rule), fallback_schedule 'halves', substep_net of the
    arm; the per-step record installed"""
    import nnj as NJ
    if _CUR["wrapped"]:
        return
    orig = NJ.scheme
    test = {}
    if os.environ.get("HFA_TEST_OPTS"):               # laptop tests only (forced rejections); refused inside Slurm
        if os.environ.get("SLURM_JOB_ID"):
            raise Refused("HFA_TEST_OPTS is a laptop-test switch; it must not be set in a Slurm job")
        test = json.loads(os.environ["HFA_TEST_OPTS"])

    def scheme_hfa(case, **kw):
        opts = dict(kw.pop("opts", None) or {})
        opts.update(test)
        opts.update(warm_start="off", fallback_schedule="halves", substep_net=_CUR["substep_net"])
        opts.update(_CUR["arm_opts"])                  # the arm's own rhem3 options (HALVES_FD_RELSTOP arms; {} otherwise)
        sch = orig(case, opts=opts, **kw)
        _CUR["sch"] = sch
        if hasattr(sch, "start_log"):                  # record only: the start-ramp solves and the start errors
            sch.start_log = []
            _wrap_start(sch)
        if _CUR["steps"] is not None:
            _install_log(sch)
        return sch
    NJ.scheme = scheme_hfa
    _CUR["wrapped"] = True


def make_refgen(case, rf):
    """the reference state at c (units of h_RK3) when 4c is an integer: the stored h/4 file at floor(c), then the
    remaining h/4 RK3 steps (integrators/baseline/rk3.make_rk3 on case.prob._f -- the reference's own step, bit-exact
    continuation, checked at the ref stage); None when 4c is not an integer or the file is not stored"""
    box = {}

    def at(c):
        k4 = int(round(4.0 * float(c)))
        if abs(4.0 * float(c) - k4) > 1e-6 or k4 < 0:
            return None
        b = k4 // 4
        u = rf.state(b)
        if u is None:
            return None
        if k4 - 4 * b:
            if "step" not in box:
                import jax
                from integrators.baseline import rk3 as RK
                box["step"] = RK.make_rk3(case.prob._f, jit=jax.jit)
            for _ in range(k4 - 4 * b):
                u = box["step"](u, case.h / 4)
        return u
    return at


def _wrap_start(sch):
    """record only: after the start, the errors of its three levels against the reference (rel l2 and scheme norm; None
    when the level is off the h/4 lattice); start_exact 'on': exact_start_fn from the same reference states"""
    gen, case, rf = _CUR.get("refgen"), _CUR.get("case"), _CUR.get("rf")
    if gen is None:
        return
    import ft3d as F
    if sch.o.get("start_exact") == "on":
        def exact_start_fn(t0, dt):
            c1 = (float(t0) - case.t0) / case.h + float(dt) / case.h
            u1, u2 = gen(c1), gen(c1 + float(dt) / case.h)
            if u1 is None or u2 is None:
                raise TypeError("start_exact: c %.6g / %.6g is off the stored h/4 lattice (a code / ladder error)" % (
                    c1, c1 + float(dt) / case.h))
            return u1, u2
        sch.exact_start_fn = exact_start_fn
    st0 = sch.start_ramp1d

    def start_wrap(u0, t0, dt):
        S, recs = st0(u0, t0, dt)
        out = []
        for key, back in (("uq", 2.0), ("um", 1.0), ("u", 0.0)):
            c = (float(S["t"]) - back * float(dt) - case.t0) / case.h
            ur = gen(c)
            out.append(dict(level=key, c=c, rel_l2=(F.rel_l2(S[key], ur) if ur is not None else None),
                            scheme_norm=(float(rf.Norm(ur)(S[key] - ur)) if ur is not None else None)))
        _CUR["start_err"] = dict(levels=out, start=("exact history" if sch.o.get("start_exact") == "on" else "ramp1d"),
                                 rule="reference at c by h/4 RK3 from the stored file at floor(c); record only")
        return S, recs
    sch.start_ramp1d = start_wrap


def leaf_summary(sd, h_rk3):
    """the accepted step sizes ('leaves'): a kept formula step = dt; a fallback step = its accepted pieces (ok); histogram
    in units of h_RK3 and the sum of h^5 (the order-4 member's local error scale)"""
    hist, s5, n = {}, 0.0, 0
    for s in sd or []:
        if s.get("failed"):
            continue
        hs = [float(s["dt"])] if not s.get("fell_back") else [float(p["h"]) for p in s.get("pieces") or [] if p.get("ok")]
        for hh in hs:
            k = "%.4g" % (hh / h_rk3)
            hist[k] = hist.get(k, 0) + 1
            s5 += hh ** 5
            n += 1
    return dict(leaf_hist_dt_over_h=dict(sorted(hist.items(), key=lambda kv: float(kv[0]))), leaf_sum_h5=s5, n_leaves=n)


def wire_case(a, name):
    """the case with the window and the extended reference as its error source (scheme norm; rel l2 beside)"""
    import nnj as NJ
    import ft3d as F
    case = NJ.case_of(name, int(a.window or WINDOW))
    A.need64(case.u0, "%s u0" % name)
    rf, rrec = load_ref(a, case)
    rrec["_record_sha256"] = sha256_file(ref_json(a.out, name))
    rrec["_reference_key"] = reference_key(case, rrec)
    for k_ in ("files_read_sha256", "files_written_sha256"):      # the reference files are unchanged since written
        for c_, d_ in (rrec.get(k_) or {}).items():
            if sha256_file(d_["path"]) != d_["sha256"]:
                raise Refused("%s: reference file %s changed since the ref stage" % (name, d_["path"]))
    W_ = int(case.spec["cend"])
    if int(rrec["window"]) != W_ and not (W_ < int(rrec["window"]) and W_ in [int(c) for c in rrec["grid"]]
                                          and W_ in WINDOWS_ALLOWED):
        raise Refused("%s: reference window %s != run window %s" % (name, rrec["window"], case.spec["cend"]))
    G = set(int(c) for c in rrec["grid"] if int(c) <= W_)
    rel = {}

    def err(c, u):                                     # the common grid only (+ T, which is on it)
        c = int(round(c))
        if c not in G:
            return None
        e = rf.err(c, u)
        if e is not None:
            rel[c] = F.rel_l2(u, rf.state(c))
            _ERRS["scheme"][c] = e
            if c == W_:                                # beat_ark3_night (record only): the error at T by field and band
                try:
                    _ERRS["fields_bands_T"] = field_band_errors(u, rf.state(c))
                except Exception as ex:                # noqa: BLE001  a record, never a failure of the run
                    _ERRS["fields_bands_T"] = {"error": "%s: %s" % (type(ex).__name__, str(ex)[:200])}
        return e
    case.err = err
    case.ref_state = rf.state
    return case, rf, rrec, rel


BANDS = ((0, 4), (4, 8), (8, 16), (16, 24), (24, 1000))     # |k| (integer wavenumber index) shells of the 64^3 box
FIELD_NAMES = ("rho", "rho_u", "rho_v", "rho_w", "E")


def field_band_errors(u, ur):
    """record only (beat_ark3_night, lever 5): the error at T per conserved field, relative to that field's reference l2
    norm, and its split over |k| shells (FFT over the three space axes; Parseval: the band parts' squares sum to the
    field total).  Used to test whether the order-2 error lives in the stiff (high-k, energy) modes."""
    import numpy as np
    a, b = np.asarray(u), np.asarray(ur)
    out = {"bands_k": [list(x) for x in BANDS], "fields": FIELD_NAMES[:a.shape[0]], "rule": "|e_i|/|u_ref,i| (l2 over "
           "the grid); band part = |P_band e_i| / |u_ref,i| with P_band the |k| shell (Parseval)"}
    n = a.shape[1:]
    ks = np.meshgrid(*[np.fft.fftfreq(m) * m for m in n], indexing="ij")
    kk = np.sqrt(sum(k * k for k in ks))
    rows = {}
    for i in range(a.shape[0]):
        e = a[i] - b[i]
        den = float(np.sqrt(np.sum(b[i] * b[i])))
        E_ = np.fft.fftn(e)
        tot = float(np.sum(np.abs(E_) ** 2))
        parts = [float(np.sum(np.abs(E_[(kk >= lo) & (kk < hi)]) ** 2)) for lo, hi in BANDS]
        rows[FIELD_NAMES[i] if i < len(FIELD_NAMES) else str(i)] = dict(
            rel=float(np.sqrt(np.sum(e * e))) / den if den > 0 else None,
            bands=[(float(np.sqrt(x / tot)) * float(np.sqrt(np.sum(e * e))) / den) if (tot > 0 and den > 0) else None
                   for x in parts])
    out["per_field"] = rows
    return out


def watched(case, base, mon):
    """the cold (= only) run: finiteness and acoustic CFL of every observed state, the last observed time (L018)"""
    import jax.numpy as jnp
    import nnj as NJ

    def run_(c_, M_, obs=None):
        if obs is None:
            return base(c_, M_)
        dt = float(case.spec["cend"]) * case.h / round(float(case.spec["cend"]) / float(M_))

        def obs2(t, u):
            ok = bool(jnp.all(jnp.isfinite(u)))
            mon["n_obs"] += 1
            mon["t_last"] = float(t)
            if not ok and mon["t_first_nonfinite"] is None:
                mon["t_first_nonfinite"] = float(t)
            mon["cfl"].append([float(t), NJ.acfl(case, u, dt) if ok else None])
            obs(t, u)
        return base(c_, M_, obs=obs2)
    return run_


def new_mon():
    return {"n_obs": 0, "t_last": None, "t_first_nonfinite": None, "cfl": []}


def is_numeric_tb(tb):
    """True iff the exception was raised inside the numerics: the innermost repository frame lies under integrators/
    (rhem3 / ark3 / rk3 / rhs / tools); a frame of this driver or the experiment wiring after it -> a code error"""
    fr = [os.path.normcase(f.filename).replace("\\", "/") for f in traceback.extract_tb(tb)]
    own = [i for i, f in enumerate(fr) if "/integrators/" in f or "/experiments/" in f or "/ml3d/" in f]
    return bool(own) and "/integrators/" in fr[own[-1]]


def _so_far(rel, mon):
    """item 5: what the run did up to an exception that escaped the march -- the live scheme's ledger (by key and by
    component) and counters, the errors observed so far on the grid (both norms), the CFL series"""
    sch = _CUR.get("sch")
    out = dict(errors=dict(sorted((str(k), v) for k, v in _ERRS["scheme"].items())),
               errors_rel_l2={str(k): v for k, v in sorted(rel.items())}, cfl_series=list(mon.get("cfl") or []),
               so_far="recorded at the exception (the run did not finish)")
    if sch is not None:
        led = getattr(sch, "led", None)
        if led is not None:
            out.update(ledger=led.totals_by_key(), ledger_by_comp=led.totals_by_comp())
        cnt = getattr(sch, "cnt", None)
        out["counters"] = dict(cnt.d) if cnt is not None else dict(getattr(sch, "c", {}) or {})
    return out


def one_run(case, sname, M, N, mon, rel, extra):
    """s5_run.cell with repeats 0 (the run executed ONCE, spec v1.4); returns (row, kind) kind 'completed' | 'broke' |
    'error'.  A numerical exception (BREAK_EXC) is a break of the run (its type, message, where it stopped); any other
    exception is a code error (an .error.json row, retried once on requeue)"""
    import ft3d as F
    import jax
    import nnj as NJ
    S5R = NJ.S5R
    rel.clear()
    _ERRS["scheme"].clear()
    _ERRS.pop("fields_bands_T", None)
    mon.clear()
    mon.update(new_mon())
    _CUR["sch"] = None
    t0 = time.time()
    try:
        row = S5R.cell(case, sname, M, 0)
        exc = None
    except BREAK_EXC as ex:
        if not is_numeric_tb(ex.__traceback__):
            row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
                   "traceback": traceback.format_exc()[-5000:], "note": "raised outside integrators/: a code error"}
            row.update(_so_far(rel, mon))
            row.update(extra)
            return row, "error"
        Nt = int(N)
        row = {"dt": float(case.spec["cend"]) * case.h / Nt, "Nt_planned": Nt, "h_rk3": case.h,
               "T": case.t0 + float(case.spec["cend"]) * case.h, "status": "broke:exception", "exception": "%s: %s" % (type(ex).__name__, str(ex)[:1500]),
               "traceback": traceback.format_exc()[-4000:], "t_end": mon["t_last"]}
        exc = ex
    except Exception as ex:                              # noqa: BLE001
        row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
               "traceback": traceback.format_exc()[-5000:]}
        row.update(_so_far(rel, mon))
        row.update(extra)
        return row, "error"
    if exc is not None:
        row.update(_so_far(rel, mon))
    cT = row.get("c_T")
    cT = int(round(cT)) if fin(cT) and abs(cT - round(cT)) < 1e-6 else None
    cfl = [x[1] for x in mon["cfl"] if fin(x[1])]
    row.update(errors_rel_l2={str(k): v for k, v in sorted(rel.items())},
               err_T_rel_l2=rel.get(cT) if cT is not None else None, err_T_scheme_norm=row.get("err_T"),
               t_first_nonfinite=mon["t_first_nonfinite"], t_last_observed=mon["t_last"], n_observed=mon["n_obs"],
               cfl_series=mon["cfl"], acoustic_cfl_max=max(cfl) if cfl else None, N=N, window=case.spec["cend"],
               wall_single_s=row.get("wall_cold_s"), wall_note="the run was executed once (spec v1.4): this wall "
               "includes the JIT compile of the process's first run of this shape; a by-product, never a cost",
               x64=bool(jax.config.read("jax_enable_x64")), wall_measure_s=time.time() - t0,
               err_T_fields_bands=_ERRS.get("fields_bands_T"))
    done = (exc is None and str(row.get("status", "")).startswith("ok") and row.get("finite_end") is True and
            row.get("Nt") == N and row.get("lands_on_T") is True and mon["t_first_nonfinite"] is None and
            fin(row.get("err_T_rel_l2")))
    if exc is None and not done:
        row["broke_reason"] = F.blowup_of(row, mon["t_first_nonfinite"])
        if str(row.get("status", "")).startswith("ok") and row.get("finite_end") and not fin(row.get("err_T_rel_l2")):
            row["broke_reason"] = "completed, but no finite error at T (reference missing at T?)"
            row.update(extra)
            return row, "error"                          # not a break: a wiring fault (L026: never passes silently)
    elif exc is not None:
        row["broke_reason"] = "%s at t = %s after %d observed states" % (row["exception"][:300], mon["t_last"],
                                                                          mon["n_obs"])
    row["completed"] = bool(done)
    row.update(extra)
    return row, ("completed" if done else "broke")


def _tries(path):
    """(counter file, number of CODE-ERROR rows written for this run so far): a start is never counted, so a
    pre-emption or the self-requeue never uses up a try (review 1)"""
    att = path.replace(".json", ".attempts.json")
    n = int(C.load(att)["n"]) if os.path.exists(att) else 0
    return att, n


def _count_error(att, n):
    wjson(att, dict(n=n + 1, utc=C.utc(), job=os.environ.get("SLURM_JOB_ID")))


# ------------------------------------------------------------------------------------------------ the arms
def run_path(out, aid, case, N):
    return os.path.join(out, "json", CAMPAIGN, "runs", aid, "%s_N%04d.json" % (case, int(N)))


def ladder_path(out, aid, case):
    return os.path.join(out, "json", CAMPAIGN, "ladders", aid, "%s.json" % case)


def ladder_of(a):
    if a.Ns:
        return [int(x) for x in a.Ns.split(",")]
    if a.case not in LADDER_N:
        raise Refused("case %s is not in the scope %s" % (a.case, list(LADDER_N)))
    return list(LADDER_N[a.case])


def arms(a):
    import nnj as NJ
    S5R = NJ.S5R
    if a.arm not in ARMS:
        raise Refused("unknown arm %s (offered %s)" % (a.arm, list(ARMS)))
    spec = ARMS[a.arm]
    if spec.get("opts_file"):                          # bn_win: the options the pre-registered pick wrote (job output)
        pth = bn_win_opts_path(a.out)
        if not os.path.exists(pth):
            raise Refused("arm %s: %s is missing (run bn_pick.py first)" % (a.arm, pth))
        rec_ = C.load(pth)
        if not rec_.get("complete"):
            raise Refused("arm %s: %s is not complete" % (a.arm, pth))
        spec = dict(spec, opts=dict(rec_["opts"]), words=spec["words"] + ": " + ", ".join(rec_.get("picked") or
                                                                                          ["none (= control)"]))
    Ns = ladder_of(a)
    net, ninfo, sha = None, None, ""
    if spec["net"]:
        if not a.net or not a.expect_sha:
            raise Refused("arm %s needs --net and --expect-sha (job inputs; never defaulted, L026)" % a.arm)
        if len(a.expect_sha) != 64:
            raise Refused("--expect-sha must be the full sha256 (got %r)" % a.expect_sha)
        net, ninfo = C.load_net(a.net, a.expect_sha)
        if ninfo["sha256"] != a.expect_sha:
            raise Refused("net %s: sha256 %s, expected %s" % (a.net, ninfo["sha256"], a.expect_sha))
        if ninfo["variant"] != "picard":
            raise Refused("net %s is a %s net; the arm needs the Picard-target in-loop net" % (a.net, ninfo["variant"]))
        sha = ninfo["sha256"]
    aid = arm_id(a.arm, sha)
    if a.window and int(a.window) != WINDOW:          # another window: its own rows (N alone would collide)
        aid = "%s__T%d" % (aid, int(a.window))
    case, rf, rrec, rel = wire_case(a, a.case)
    _CUR.update(refgen=make_refgen(case, rf), case=case, rf=rf)
    provenance(a, "arms__%s__%s__start" % (a.case, aid), case)
    wire_scheme()
    _CUR["substep_net"] = spec["substep_net"]
    _CUR["arm_opts"] = dict(spec.get("opts") or {})
    key = "hfa_" + aid
    name = ("g7_" + aid) if spec["net"] else None
    NJ.ARM_NETS[key] = (None, name)
    NJ.ARM_WORDS[key] = spec["words"]
    nets = {name: net} if name else {}
    mon = new_mon()
    S5R.RUNNERS["rhem3_" + key] = watched(case, lambda c_, M_, obs=None: NJ.run_arm(c_, M_, key, nets, obs=obs), mon)
    rc, stop, done = 0, "ladder exhausted (no break)", []
    for N in Ns:
        p = run_path(a.out, aid, a.case, N)
        if os.path.exists(p):
            row = C.load(p)
        else:
            att, n = _tries(p)
            if n >= MAX_TRIES:
                stop = "N %d: code error, given up after %d attempts (%s)" % (N, n, att)
                rc = 1
                break
            M = float(case.spec["cend"]) / N
            _CUR["steps"] = []
            _CUR["start_err"] = None
            extra = dict(case=a.case, arm=a.arm, arm_id=aid, arm_words=spec["words"], M=M, N=N, campaign=CAMPAIGN,
                         net=ninfo, substep_net=spec["substep_net"],
                         fallback_schedule=expected_options(spec)["fallback_schedule"],
                         warm_start=expected_options(spec)["warm_start"],
                         code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID"),
                         node=os.environ.get("SLURMD_NODENAME"), device=C.device(), solve_tol=os.environ.get(
                             "S5_SOLVE_TOL"), reference=dict(base_dir=rrec["base_dir"], c_base=rrec["c_base"],
                                                             own_error_at_T=rrec.get("own_error_at_T"),
                                                             record_sha256=rrec["_record_sha256"]),
                         path="nnj.run_arm (fallback_schedule halves) inside s5_run.cell, repeats 0",
                         arm_options=dict(spec.get("opts") or {}), reference_key=rrec.get("_reference_key"))
            row, kind = one_run(case, "rhem3_" + key, M, N, mon, rel, extra)
            row["steps_detail"] = _CUR["steps"] or []
            _CUR["steps"] = None
            if kind != "error":
                opts = row.get("scheme_options") or {}
                want_ = expected_options(spec)                       # an arm's own options override the base ones;
                #                                                      a rhem3 preset's switches override both (g10)
                th_ = want_.pop("theta", None)                       # an RHEM2 keyword, not in sch.o: via floor_knobs
                bad = {k: opts.get(k) for k, v in sorted(want_.items()) if opts and opts.get(k) != v}
                sch_ = _CUR.get("sch")
                if th_ is not None and (sch_ is None or float(sch_.floor_knobs["theta"]) != float(th_)):
                    bad["theta"] = getattr(sch_, "floor_knobs", {}).get("theta")
                if spec.get("opts") and sch_ is not None:      # record only: the FD J.f and piece-stop counters
                    row["fd_jv"] = dict(getattr(sch_, "fdjv", {}) or {})
                    row["piece_stop_counts"] = dict(getattr(sch_, "piece_stop_cnt", {}) or {})
                    row["skip_counts"] = dict(getattr(sch_, "skipcnt", {}) or {})
                    from integrators.scheme import rhem3 as R3_
                    row["piece_floor"] = R3_.PIECE_FLOOR
                    row["inexact_rule"] = dict(eta=R3_.INEXACT_ETA, cap=R3_.INEXACT_CAP, floor=R3_.INEXACT_FLOOR)
                    row["piece_rule"] = dict(theta=R3_.PIECE_THETA, power=R3_.PIECE_EST_POWER, floor=R3_.PIECE_FLOOR)
                    row["skip_rule"] = dict(m=R3_.SKIP_M, qhat=R3_.SKIP_QHAT)
                    row["fd_eps_rule"] = "sqrt(eps_mach) (1 + |u|) / |v|, sqrt(eps_mach) = %r" % R3_.FD_EPS
                    sl_ = getattr(sch_, "solve_log", None)
                    if sl_ is not None:                        # inexact: how many solves, the tolerances used
                        row["n_solves_inexact"] = len(sl_)
                        row["inexact_tol_min"] = min((x[2] for x in sl_), default=None)
                        row["inexact_tol_max"] = max((x[2] for x in sl_), default=None)
                if sch_ is not None and hasattr(sch_, "floor_knobs"):     # record only (HALVES_FLOORFIX)
                    row["floor_knobs"] = dict(sch_.floor_knobs)
                    row["halve_counts"] = dict(sch_.halve_cnt)
                    ss_ = dict(sch_.stop_sum)
                    ss_["total"] = ss_["start"] + ss_["pieces"] + ss_["formula"]
                    ss_["rule"] = "sum of F(q)|D| = q/(1-q)|D| (q = min(0.98, rate)) at acceptance, scheme norm"
                    row["stop_error_sum"] = ss_
                    row["piece_cap_counts"] = dict(sch_.capcnt)
                    row["pair_counts"] = dict(getattr(sch_, "paircnt", {}) or {})     # beat_ark3_night (record)
                    row["aa_counts"] = dict(getattr(sch_, "aacnt", {}) or {})
                    row["start_solves"] = list(sch_.start_log or [])
                    row["piece_stop_counts"] = dict(getattr(sch_, "piece_stop_cnt", {}) or {})
                    row["fd_jv"] = dict(getattr(sch_, "fdjv", {}) or {})
                    fk_ = sch_.floor_knobs                   # the EFFECTIVE values (the module constants above are the
                    row["piece_floor"] = fk_["piece_floor"]  # defaults; an arm's options override them)
                    row["piece_rule"] = dict(theta=fk_["piece_theta"], power=row.get("piece_rule", {}).get("power"),
                                             floor=fk_["piece_floor"], cap=fk_["piece_stop_cap"], eref=fk_["piece_eref"])
                    row["inexact_rule"] = dict(eta=fk_["inexact_eta"], cap=fk_["inexact_cap"], floor=fk_["inexact_floor"])
                if want_.get("preset") is not None:              # g10 (record): the preset name, its override and
                    pr_ = getattr(sch_, "preset_record", None) or {}  # EVERY effective switch, from the live scheme
                    from integrators.scheme import rhem3 as R3g
                    row["rule_preset"] = dict(
                        name=pr_.get("name"), override=pr_.get("override"),
                        switches_effective={k: opts.get(k) for k in sorted(R3g.PRESETS[want_["preset"]])},
                        switches_by_number=[dict(n=n_, words=w_, effective={k: opts.get(k) for k in d_})
                                            for n_, w_, d_ in R3g.G10_SWITCHES] if want_["preset"] in ("g10", "g10s") else None,
                        scheme_record=pr_)
                    if want_["preset"] == "g10s":                # record only: the stop-fix switches on top of g10
                        row["rule_preset"]["g10s_switches"] = [dict(n=n_, words=w_, effective={k: opts.get(k) for k in d_})
                                                               for n_, w_, d_ in R3g.G10S_SWITCHES]
                row["start_errors"] = _CUR.get("start_err")
                row.update(leaf_summary(row["steps_detail"], case.h))
                row["window_h_rk3"] = int(case.spec["cend"])
                # the rate threshold of the halves pieces (_onestep_1d_solve: `rate > o["picard_rate"]` after 3
                # refreshes, rhem3.py:1087) = the g7 option set's picard_rate (RULES_G7, rhem3.py:306, merged in
                # RHEM3.__init__ :485; nnj.scheme starts from RULES_G7), recorded per row
                row["piece_rate_threshold"] = opts.get("picard_rate")
                row["piece_reject_rule"] = opts.get("piece_reject")
                if bad or (not opts and row.get("status") != "broke:exception"):
                    row.update(status="error:options", error="scheme options %s are not the arm's (or missing)" % bad)
                    kind = "error"
            row["dt_over_h_rk3"] = A_HU.dt_over_h_fullT(row.get("dt") or M * case.h, case.h, "fullT")
            sd = row["steps_detail"]
            row["formula_steps_completed"] = sum(1 for s_ in sd if not s_.get("failed"))
            row["break_step_index"] = (row["formula_steps_completed"] if not row.get("completed") else None)
            row["break_step_message"] = next((s_["failed"] for s_ in sd if s_.get("failed")), row.get("fail_reason"))
            if kind == "error":
                _count_error(att, n)
                wjson(p.replace(".json", ".error.json"), row)
                say("%s %s N %d: ERROR %s" % (a.case, aid, N, row.get("error") or row.get("broke_reason")))
                stop = "N %d: code error (see the .error.json row; retried on requeue)" % N
                rc = 1
                break
            wjson(p, row)
            say("%s %s N %d (dt %.4g, dt/h %.4g): %s, rel l2 at T %s, scheme norm %s, fallbacks %s, CFL max %s, wall %s s"
                % (a.case, aid, N, row.get("dt") or float("nan"), row["dt_over_h_rk3"],
                   "completed" if row.get("completed") else "BROKE (%s)" % row.get("broke_reason"),
                   row.get("err_T_rel_l2"), row.get("err_T_scheme_norm"), row.get("nsubfb"),
                   row.get("acoustic_cfl_max"), row.get("wall_single_s")))
        done.append(N)
        if not row.get("completed"):
            stop = "broke at N %d (dt/h %.4g): %s" % (N, row.get("dt_over_h_rk3") or float("nan"), row.get("broke_reason"))
            if spec.get("continue_on_break"):            # HALVES_FLOORFIX: a stalled / broken rung is recorded, the
                say("%s %s: %s -- recorded, the next rung runs" % (a.case, aid, stop))   # ladder goes on
                continue
            break
    comp = [N for N in done if C.load(run_path(a.out, aid, a.case, N)).get("completed")]
    wjson(ladder_path(a.out, aid, a.case), dict(case=a.case, arm=a.arm, arm_id=aid, ladder=Ns, run=done, stop=stop,
                                                 largest_dt_not_broken_N=min(comp) if comp else None,
                                                 complete=bool(rc == 0), net=ninfo, utc=C.utc()))
    say("%s %s ladder: run %s; stop: %s" % (a.case, aid, done, stop))
    provenance(a, "arms__%s__%s__end" % (a.case, aid), case)
    return rc



# ------------------------------------------------------------------------------------------------ ARK3
def ark3_path(out, case, N, window=None, variant="cold"):
    """window None / WINDOW: the campaign's folder (unchanged); another window (beat_ark3_night, 4 Nov): its own folder
    ark3/<case>__T<window>/ (the step count alone would collide across windows); variant 'warm' (beat_ark3_night, R2
    fairness): ark3/<case>[__T<window>]__warm/"""
    sub = case if (window is None or int(window) == WINDOW) else "%s__T%d" % (case, int(window))
    if variant != "cold":
        sub += "__" + variant
    return os.path.join(out, "json", CAMPAIGN, "ark3", sub, "N%05d.json" % int(N))


def match_path(out, aid, case, N, norm="rel_l2", variant="cold"):
    """norm 'rel_l2' (the campaign's folder, unchanged) | 'scheme' (beat_ark3_night: the same exact search on the scheme
    norm, its own folder match_scheme/); variant 'warm': the warm-started ARK3 (folders match__warm / match_scheme__warm)"""
    f = "match" if norm == "rel_l2" else "match_scheme"
    if variant != "cold":
        f += "__" + variant
    return os.path.join(out, "json", CAMPAIGN, f, aid, "%s_N%04d.json" % (case, int(N)))


def ark3_warm_class(base_cls):
    """beat_ark3_night (R2 fairness flag): ARK3 with WARM-STARTED stage solves -- stage i's shifted solve starts from the
    previous step's stage-i solution (L3D.solve_x0: the guess kept only when |r0| < |b|; same operator, preconditioner,
    tolerance S5_SOLVE_TOL and cap), exactly the warm rule our arms use (same shift, same role, same dt).  Its residual
    is charged as one more gmres_it_r (rhem3.solve's rule).  Integrators/baseline/ark3.py is not changed."""
    class ARK3Warm(base_cls):
        _hfa_warm = True

        def __init__(self, *a_, **k_):
            super().__init__(*a_, **k_)
            self._ws, self._si = {}, 0

        def _stages(self, un, t, h):
            self._si = 0
            return super()._stages(un, t, h)

        def _solve(self, L, v, h):
            from integrators.baseline import ark3 as A3_
            self._si += 1
            self.c["n_S_real"] += 1
            ss = getattr(self.p, "solves", None)
            n0 = len(ss) if isinstance(ss, list) else None
            fresh = LG_.setup_is_fresh(L, A3_.G, h)
            key = (self._si, float(h))
            prev = self._ws.get(key)
            with self.led.atomic("solve_r"):
                w, _ = self.timer.time("solve_r", L.solve_x0, A3_.G, v, h, None if prev is None else prev[4])
            self._ws[key] = w
            ss = getattr(self.p, "solves", None)
            rec = ss[-1] if (n0 is not None and isinstance(ss, list) and len(ss) > n0) else None
            LG_.charge_solve_inner(self.led, "r", rec, fresh)
            if rec is not None and rec.get("warm") and rec.get("nA_r0"):
                self.led.info("gmres_it_r", int(rec["nA_r0"]))
                self.led.info("warm_resid_r", int(rec["nA_r0"]))
            return w
    from integrators.tools import ledger3d as LG_
    return ARK3Warm


def ark3(a):
    import nnj as NJ
    S5R = NJ.S5R
    A.ark3_gate(a)
    case, rf, rrec, rel = wire_case(a, a.case)
    provenance(a, "ark3__%s__start" % a.case, case)
    from integrators.baseline import ark3 as A3m       # item 5: the live ARK3 instance (its ledger at an exception)
    variant = getattr(a, "ark3_variant", None) or "cold"
    if variant not in ("cold", "warm"):
        raise Refused("--ark3-variant %s is not cold | warm" % variant)
    if variant == "warm" and not getattr(A3m.ARK3, "_hfa_warm", False):
        A3m.ARK3 = ark3_warm_class(A3m.ARK3)            # beat_ark3_night: warm-started stage solves (R2 fairness)
    if not getattr(A3m.ARK3, "_hfa_capture", False):
        base_cls = A3m.ARK3

        class ARK3Cap(base_cls):
            _hfa_capture = True

            def __init__(self, *a_, **k_):
                super().__init__(*a_, **k_)
                _CUR["sch"] = self
        A3m.ARK3 = ARK3Cap
    mon = new_mon()
    S5R.RUNNERS["ark3_hfa"] = watched(case, S5R.RUNNERS["ark3"], mon)
    rc = [0]
    cache = {}
    win = int(a.window or WINDOW)                       # beat_ark3_night: the ARK3 runs and the arm rows of ONE window
    norm = getattr(a, "norm", None) or "rel_l2"          # beat_ark3_night: the norm of the exact search
    if norm not in ("rel_l2", "scheme"):
        raise Refused("--norm %s is not rel_l2 | scheme" % norm)

    def E(N):
        """the ARK3 run with N steps over the window (cached, run once): (rel l2 at T or None, completed)"""
        N = int(N)
        if N in cache:
            return cache[N]
        p = ark3_path(a.out, a.case, N, win, variant)
        if not os.path.exists(p):
            att, n = _tries(p)
            if n >= MAX_TRIES:
                raise Refused("ARK3 N %d: code error, given up after %d attempts" % (N, n))
            M = float(case.spec["cend"]) / N
            extra = dict(case=a.case, arm="ark3", M=M, N=N, campaign=CAMPAIGN, code_commit=code_commit(), window_h_rk3=win,
                         ark3_variant=variant,
                         job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), device=C.device(),
                         solve_tol=os.environ.get("S5_SOLVE_TOL"), path="s5_run.run_ark3 inside s5_run.cell, repeats 0",
                         reference=dict(base_dir=rrec["base_dir"], c_base=rrec["c_base"],
                                        own_error_at_T=rrec.get("own_error_at_T"),
                                        record_sha256=rrec["_record_sha256"]))
            row, kind = one_run(case, "ark3_hfa", M, N, mon, rel, extra)
            row["dt_over_h_rk3"] = A_HU.dt_over_h_fullT(row.get("dt") or M * case.h, case.h, "fullT")
            row["break_step_index"] = (int(row.get("steps") or 0) if not row.get("completed") else None)
            if kind == "error":
                _count_error(att, n)
                wjson(p.replace(".json", ".error.json"), row)
                rc[0] = 1
                raise Refused("ARK3 N %d: code error %s" % (N, row.get("error") or row.get("broke_reason")))
            wjson(p, row)
            say("%s ARK3 N %d (dt/h %.4g): %s, rel l2 at T %s, wall %s s" % (
                a.case, N, row["dt_over_h_rk3"], "completed" if row["completed"] else "BROKE (%s)" % row["broke_reason"],
                row.get("err_T_rel_l2"), row.get("wall_single_s")))
        r = C.load(p)
        ek = "err_T_rel_l2" if norm == "rel_l2" else "err_T_scheme_norm"
        cache[N] = (float(r[ek]) if (r.get("completed") and fin(r.get(ek))) else None, bool(r.get("completed")))
        return cache[N]

    # the arm rows of this case (every arm folder: the retrained follow-up's beside the current one)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.out, "json", CAMPAIGN, "runs", "*", "%s_N*.json" % a.case))):
        if p.endswith((".error.json", ".attempts.json")):
            continue
        r_ = C.load(p)
        if int(r_.get("window_h_rk3") or r_.get("window") or WINDOW) != win:     # beat_ark3_night: same window only
            continue
        if getattr(a, "arm_prefix", None) and not any(str(r_.get("arm_id", "")).startswith(x)
                                                      for x in a.arm_prefix.split(",")):
            continue
        rows.append(r_)
    if not rows:
        raise Refused("%s: no arm rows yet (window %d)" % (a.case, win))
    try:
        for N in sorted({int(r["N"]) for r in rows}, reverse=True):          # equal dt (also at a breaking arm dt)
            E(N)
        for r in sorted(rows, key=lambda r: (r["arm_id"], -int(r["N"]))):
            if not r.get("completed"):
                continue
            mp = match_path(a.out, r["arm_id"], a.case, r["N"], norm, variant)
            if os.path.exists(mp):
                continue
            ek_ = "err_T_rel_l2" if norm == "rel_l2" else "err_T_scheme_norm"
            if not fin(r.get(ek_)):
                continue
            m = search(E, float(r[ek_]), int(r["N"]), nmax=int(a.nmax or 4 * win))
            m["norm"] = norm
            m["ark3_variant"] = variant
            m.update(case=a.case, arm_id=r["arm_id"], N_arm=int(r["N"]), e_arm_rel_l2=r["err_T_rel_l2"], window_h_rk3=win,
                     e_arm_scheme_norm=r.get("err_T_scheme_norm"), utc=C.utc())
            wjson(mp, m)
            say("%s %s N %d (e %.3g): ARK3 N* %s (err %s), N*-1 err %s; %s" % (
                a.case, r["arm_id"], r["N"], r["err_T_rel_l2"], m.get("N_star"), m.get("err_N_star"),
                m.get("err_N_star_minus_1"), m["verdict"]))
    except Refused as ex:
        say("ARK3 %s: STOPPED: %s" % (a.case, ex))
        return 1
    provenance(a, "ark3__%s__end" % a.case, case)
    return rc[0]


def search(E, e, N0, nmax, max_probes=MAX_PROBES):
    """the exact integer search (spec v1.3/v1.4): N* with err(N*) <= e and err(N* - 1) > e (or N* - 1 broke), both
    MEASURED; probes are guided by the measured order-3 slope (never used as a result).  E(N) -> (err or None, completed).
    Returns the record: N_star, the two runs, every probe, non-monotone flag, verdict."""
    probes = []

    def ev(N):
        v = E(N)
        if N not in [x[0] for x in probes]:
            probes.append((int(N), v[0], v[1]))
        return v

    def meets(v):
        return v[1] and v[0] is not None and v[0] <= e

    lo, hi = None, None                                  # lo: misses (err > e) or broke; hi: meets
    N = int(N0)
    for _ in range(max_probes):
        v = ev(N)
        if meets(v):
            hi = N if hi is None or N < hi else hi
        elif lo is None or N > lo:
            lo = N
        if hi is not None and lo is not None and hi - lo == 1:
            break
        if hi is not None and lo is not None and lo > hi:   # a miss above a meet: err(N) not monotone -> stop, record
            break
        if hi is None:                                   # go up
            ref = [(n, x) for n, x, ok in probes if ok and x is not None and x > 0]
            if ref:
                n1, x1 = max(ref, key=lambda t: t[0])
                g = int(math.ceil(n1 * (x1 / e) ** (1.0 / 3.0)))
            else:
                g = 2 * N
            N = max(N + 1, g, (lo or 0) + 1)
            if N > nmax:
                if nmax in [x[0] for x in probes]:
                    break
                N = nmax
            continue
        if lo is None:                                   # go down
            x1 = E(hi)[0]
            g = int(math.floor(hi * (x1 / e) ** (1.0 / 3.0))) if x1 and x1 > 0 else hi // 2
            N = max(1, min(hi - 1, g))
            if N < 1 or hi == 1:
                break
            continue
        vl, vh = E(lo), E(hi)                            # refine inside (lo, hi)
        if vl[1] and vl[0] and vh[0] and vl[0] > 0 and vh[0] > 0 and vl[0] != vh[0]:
            s = math.log(vh[0] / vl[0]) / math.log(float(hi) / lo)
            g = int(round(lo * (e / vl[0]) ** (1.0 / s))) if s < 0 else (lo + hi) // 2
        else:
            g = (lo + hi) // 2
        N = min(hi - 1, max(lo + 1, g))
        if N in [x[0] for x in probes]:
            break
    out = dict(e_target=e, N_eq_dt=int(N0), probes=[dict(N=n, err=x, completed=ok) for n, x, ok in sorted(probes)],
               n_probes=len(probes))
    if hi is None:
        out.update(N_star=None, verdict="ARK3 does not reach this error up to N = %d (dt = window / %d)" % (nmax, nmax))
        return out
    if lo is not None and lo > hi:
        out.update(N_star=hi, err_N_star=E(hi)[0], non_monotone=True,
                   non_monotone_runs=[dict(N=n, err=x, completed=ok) for n, x, ok in sorted(probes)],
                   verdict="err(N) NOT monotone: N %d meets but N %d > N %d misses; measured runs: %s" % (
                       hi, lo, hi, sorted((n, x) for n, x, ok in probes)))
        return out
    if lo is None or hi - lo != 1:
        out.update(N_star=hi, verdict="search did not close (probe cap %d): N* - 1 not measured" % max_probes)
        out["err_N_star"] = E(hi)[0]
        return out
    vh, vl = E(hi), E(lo)
    if lo >= 2 and vl[1]:                                # the local monotonicity check: one more run at N* - 2
        ev(lo - 1)
        out["probes"] = [dict(N=n, err=x, completed=ok) for n, x, ok in sorted(probes)]
        out["n_probes"] = len(probes)
    out.update(N_star=hi, err_N_star=vh[0], N_star_minus_1=lo, err_N_star_minus_1=vl[0], broke_N_star_minus_1=not vl[1])
    # monotonicity: any measured run above N* that misses, or below N* - 1 that meets
    nm = [dict(N=n, err=x, completed=ok) for n, x, ok in probes if (n > hi and not (ok and x is not None and x <= e)) or
          (n < lo and ok and x is not None and x <= e)]
    out["non_monotone"] = bool(nm)
    out["non_monotone_runs"] = nm
    if not vl[1]:
        out["verdict"] = "ARK3 breaks before reaching this error (N* - 1 = %d breaks; N* = %d meets it)" % (lo, hi)
    else:
        out["verdict"] = "exact: N* = %d meets (err %.4g <= %.4g), N* - 1 = %d misses (err %.4g)" % (hi, vh[0], e, lo,
                                                                                                vl[0])
    if nm:
        out["verdict"] += "; err(N) NOT monotone among the measured runs (%s)" % nm
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "cases", "ref", "arms", "ark3"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--allow-ark3", action="store_true")
    ap.add_argument("--Ns", default=None, help=argparse.SUPPRESS)        # tests only: the ladder (step counts)
    ap.add_argument("--window", default=None, help=argparse.SUPPRESS)    # tests only
    ap.add_argument("--grid-every", default=None, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--toy-base", default=None, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--nmax", default=None, help=argparse.SUPPRESS)      # tests only
    ap.add_argument("--rungs", default=None, help="arms only: the step counts to run (comma list; job use allowed)")
    ap.add_argument("--window-h", default=None, help="arms / ark3: the window in h_RK3, one of %s" % (WINDOWS_ALLOWED,))
    ap.add_argument("--ark3-variant", default=None, help="ark3 only: cold (default, as stored) | warm (warm-started "
                    "stage solves; beat_ark3_night)")
    ap.add_argument("--norm", default=None, help="ark3 only: rel_l2 (default) | scheme -- the norm of the exact search")
    ap.add_argument("--arm-prefix", default=None, help="ark3 only: match only arm rows whose arm id starts with one of "
                    "these (comma list; beat_ark3_night)")
    a = ap.parse_args(argv)
    test_only = [k for k in ("Ns", "window", "grid_every", "toy_base", "nmax") if getattr(a, k)]
    try:
        if test_only and os.environ.get("SLURM_JOB_ID"):
            raise Refused("test-only switches %s inside Slurm" % test_only)
        if a.rungs and a.cmd != "arms":
            raise Refused("--rungs is for the arms command only")
        if a.window_h and a.cmd not in ("arms", "ark3"):
            raise Refused("--window-h is for the arms and ark3 commands only")
        if (a.arm_prefix or a.norm or a.ark3_variant) and a.cmd != "ark3":
            raise Refused("--arm-prefix / --norm / --ark3-variant are for the ark3 command only")
        if a.rungs:
            Ns_ = [int(x) for x in a.rungs.split(",")]
            if not Ns_ or min(Ns_) < 3:
                raise Refused("--rungs %s: every step count must be >= 3" % a.rungs)
            a.Ns = ",".join(str(x) for x in Ns_)
        if a.window_h:
            if int(a.window_h) not in WINDOWS_ALLOWED:
                raise Refused("--window-h %s is not one of %s" % (a.window_h, WINDOWS_ALLOWED))
            a.window = str(int(a.window_h)) if int(a.window_h) != WINDOW else None
        if a.cmd == "plan":
            for c, N, M in plan():
                print("%s N %d dt/h_RK3 %.4g (window %d h_RK3)" % (c, N, M, WINDOW))
            return 0
        if a.cmd == "cases":
            print(" ".join(LADDER_N))
            return 0
        if not (a.out and a.work and a.case):
            raise Refused("--out, --work and --case are required")
        return {"ref": ref, "arms": arms, "ark3": ark3}[a.cmd](a)
    except Exception as e:                                # noqa: BLE001
        if type(e).__name__ != "Refused":
            raise
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
