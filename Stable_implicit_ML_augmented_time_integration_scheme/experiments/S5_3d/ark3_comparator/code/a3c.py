"""a3c.py -- the 3-D ARK3 comparator, ONE job (spec experiments/S5_3d/spec/ARK3_COMPARATOR_3D_spec.md v2, 1 Nov 2026).
Decisions and deviations: ../LOG.md.  Sanaa lifted the "no ARK3 on ORCD" gate on 1 Nov (spec section 0): ARK3 runs only
with --allow-ark3 AND C3D_ARK3_RULED=1 inside Slurm (the c3d.py gate, same rule, checked here too).

Thin driver: nothing numerical is written here (L004 / L009 / L011).  The number paths are reused:
  A  full-T ARK3     s5_run.run_ark3 (integrators/baseline/ark3.py ARS(3,4,3), march with its finiteness / blow-up /
                     admissibility guard) inside s5_run.cell (1 cold + `repeats` timed runs), on nnj.case_of(case, c_end)
                     with the windows of ft3d.ladder (job 27564772's starts, T, references); errors in both norms at every
                     reference point (s5_run.Case.err = the scheme norm; ft3d.rel_l2 = the relative l2) -- the ft3d.run
                     wiring, one wrapper per process (not nested).  Plus the RK3 stability probe (s5_run.run_rk3).
  B  per-step ARK3   the recorded march of job 27483236's arm picard_loop1 (c3d.make_scheme + c3d.march_with, the net
                     66884ca4 in the loop, rules g7, switches off), and at every formula step from the same state u_n:
                     u_ref = c3d.reference (RK3 h_RK3/4 from u_n), c3d.ark3_ladder with the longer sub-step ladder B_SUBS
                     (c3d's own ARK3 costing path).  Paired with 27483236 step by step (its done record and items).
  C  halves          the same recorded march; at every formula step six arms replay the production step as paid
                     (c3d.completed_step) with rhem3's fallback_schedule 'ramp' | 'halves' and substep_net 'off' | 'on',
                     per-piece records (rhem3 piece_log: size, depth, passes, rates, net passes, rejection rule, ledger,
                     wall) and the error at every piece end (c3d.reference from u_n to the piece end) and at step end.
  report             (no jax) tables, the all-columns csv, PNG plots + CAPTIONS.md (a3c_report.py).

    python -B a3c.py plan                                                                   (no jax)
    <jax python> -B a3c.py fullt    --out OUT --case C --method ark3|rk3probe --old-fullt OLDF [--repeats 3] --allow-ark3
    <jax python> -B a3c.py perstep  --out OUT --cell CELL --net DIR --expect-sha SHA --old OLDH --allow-ark3
    <jax python> -B a3c.py halves   --out OUT --cell CELL --net DIR --expect-sha SHA --old OLDH
    python -B a3c.py report   --out OUT --old-fullt OLDF --old OLDH [--fb FBOUT]               (no jax; a3c_report.py)
OLDF = job 27564772's output (run_fullT3d), OLDH = job 27483236's (run_highq), FBOUT = the fallback study's (run_fb):
all READ only.  Exit 0 ok; 1 an item failed (written as .error.json / .failed.json, the next one runs); 2 refused."""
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
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code"), os.path.join(S5, "fallback_study", "code"),
           os.path.join(S5, "conduction_sweep", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import c3d as C  # noqa: E402  (sets the XLA deterministic flag and S5_SOLVE_TOL before any jax import; imports s5_run)

# laptop tests only: fewer timing repeats (the toy stages on a CPU); refused inside Slurm (never on a priced run)
if os.environ.get("A3C_TEST_REPS"):
    if os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("REFUSED: A3C_TEST_REPS is a laptop-test switch; it must not be set in a Slurm job")
    C.REPLAY_REPS = C.WALL_REPS = C.NEWTON_REPS = int(os.environ["A3C_TEST_REPS"])

CAMPAIGN = "ark3_comparator_3d"
NET_SHA = "66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab"   # job 27483236's arm picard_loop1 net
OLD_ARM = "picard_loop1"
A_CASES = ("KHr_64", "TGVL_64", "H1_64", "Q1a_64", "HOT_64")
# PRE-REGISTERED (1 Nov, before any run) -- the ARK3 full-T ladders, in M = dt / h_RK3 (tables / canvases show dt):
# A_FIXED = 1 x h_RK3 (and 2-3 small rungs) + EVERY Picard rung of job 27564772 (so every Picard dt has an ARK3 run at
# the same dt); A_EXT = beyond the largest Picard dt, run in order while the previous rung was stable and its error at T
# did not exceed the largest Picard / Picard + NN2 error at T in BOTH norms (spec 1A); M <= c_end (N_t >= 1).
A_FIXED = {"KHr_64": [1, 2.5, 5, 10, 15, 20, 25, 30, 40],
           "TGVL_64": [1, 2.5, 5, 10, 20, 25, 30, 40, 50],
           "H1_64": [1, 3, 10, 28.25, 56.5, 113, 170, 226, 300, 400],
           "Q1a_64": [1, 3, 10, 16.75, 33.5, 67, 100, 134, 200],
           "HOT_64": [1, 2, 4, 16, 50, 100, 200, 400, 800, 1550]}
A_EXT = {"KHr_64": [60, 80, 100, 133, 200, 400], "TGVL_64": [75, 100, 133, 200, 400],
         "H1_64": [600, 800, 1131, 1696, 3393], "Q1a_64": [300, 505, 1010], "HOT_64": [3100, 6200]}
RK3_PROBE = {"H1_64": [2.5, 3, 4, 6], "Q1a_64": [2.5, 3, 4, 6], "HOT_64": [2.5, 3, 4, 6]}   # spec 1, the RK3 probe
B_CELLS = tuple(c["cell"] for c in C.HQ_CELLS)          # the 8 high-q cells of job 27483236
B_SUBS = (1, 2, 4, 8, 16, 32, 64)                      # ARK3 sub-steps per formula step dt (c3d ARK3_SUB was 1-8)
# part C (spec v2 1b): the arms.  net = NN2 66884ca4 in the full-step attempt; substep_net = also in the fallback pieces;
# schedule = the fallback pieces: 'ramp' dt (1/16, 1/16, 1/8, 1/4, 1/2) (today) | 'halves' dt (1/2, 1/2) (Sanaa)
C_ARMS = {"plain_ramp": dict(net=False, substep_net="off", schedule="ramp"),
          "plain_halves": dict(net=False, substep_net="off", schedule="halves"),
          "nn2_ramp": dict(net=True, substep_net="off", schedule="ramp"),
          "nn2_ramp_subnet": dict(net=True, substep_net="on", schedule="ramp"),
          "nn2_halves": dict(net=True, substep_net="off", schedule="halves"),
          "nn2_halves_subnet": dict(net=True, substep_net="on", schedule="halves", diag=True),
          # on top of arm (4), one change each (DESIGN_halving_start_history_20261101.md section 4, Sanaa 1 Nov):
          "nn2_halves_subnet_S1": dict(net=True, substep_net="on", schedule="halves", piece_start="uq_half"),
          "nn2_halves_subnet_S2": dict(net=True, substep_net="on", schedule="halves", piece_start="hermite3")}
S_ARMS = ("nn2_halves_subnet_S1", "nn2_halves_subnet_S2")
S_KILL_FRAC = 0.5          # PRE-REGISTERED: an S arm is killed at the first cell where its guard falls back on > half of
#                            the pieces it applies to (design section 4); later cells skip it (marker file)
S_ACCEPT = dict(cells=4, error_ratio=1.05)   # PRE-REGISTERED: S1 / S2 accepted iff, against arm (4), the paid cost (sum
#                            over the cell's steps, f-eq) falls in >= 4 of the 8 cells with the step-end error unchanged
#                            (sum over the cell's steps of e_ref, scheme norm: ratio <= 1.05)
C_WORDS = {"plain_ramp": "plain Picard, ramp fallback (reference)",
           "plain_halves": "plain Picard, halves fallback (reference)",
           "nn2_ramp": "(1) Picard + NN2, ramp fallback, no net in the pieces (today's scheme)",
           "nn2_ramp_subnet": "(2) Picard + NN2, ramp fallback, NN2 in the pieces",
           "nn2_halves": "(3) Picard + NN2, halves fallback, no net in the pieces",
           "nn2_halves_subnet": "(4) Picard + NN2, halves fallback, NN2 in both halves (Sanaa's proposal; + start "
                                "diagnostic D)",
           "nn2_halves_subnet_S1": "(4) + S1: piece 1 starts from u_Q at the half point (guarded)",
           "nn2_halves_subnet_S2": "(4) + S2: piece 2 starts from the 3-node Hermite (guarded)"}
PAIR_WITH = {"plain_ramp": "plain_picard", "nn2_ramp": "picard_nn2"}   # fbs.pair_item arm names (27483236's methods)
MAX_TRIES = 2                                           # part A: attempts per rung across requeues
PAIR_REL = 1e-9                                         # recomputed vs stored e_ref of the march's own step (relative)


class Refused(Exception):
    pass


def say(msg):
    print("[a3c %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def tag(x):
    return ("%g" % float(x)).replace(".", "p").replace("-", "m")


def _fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def ark3_gate(a):
    """the c3d.py ARK3 gate (c3d.py main: --allow-ark3 + C3D_ARK3_RULED=1 inside Slurm), lifted by Sanaa on 1 Nov"""
    if not getattr(a, "allow_ark3", False):
        raise Refused("ARK3 needs --allow-ark3 (the c3d gate; Sanaa lifted it on 1 Nov, spec section 0)")
    if os.environ.get("SLURM_JOB_ID") and os.environ.get("C3D_ARK3_RULED") != "1":
        raise Refused("ARK3 inside Slurm needs C3D_ARK3_RULED=1 (the c3d gate; Sanaa lifted it on 1 Nov)")


def need64(u, what):
    """float64 or refuse (the 1 Nov cond3d incident: a float32 state in a fresh process)"""
    import jax
    if not bool(jax.config.read("jax_enable_x64")):
        raise Refused("%s: jax x64 is OFF in this process (float64 mandatory)" % what)
    dt = str(getattr(u, "dtype", ""))
    if dt != "float64":
        raise Refused("%s: dtype %s, not float64" % (what, dt))
    return dt


def code_commit():
    p = os.path.join(SI, "DEPLOY_COMMIT.txt")
    return open(p).read().split()[0] if os.path.isfile(p) else None


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    C.dump(path, obj)


def plan(_a=None):
    out = []
    for c in A_CASES:
        out.append((c, "ark3", "fixed", list(A_FIXED[c])))
        out.append((c, "ark3", "extension (in order, while stable and not past the largest Picard error)", list(A_EXT[c])))
        if c in RK3_PROBE:
            out.append((c, "rk3probe", "fixed", list(RK3_PROBE[c])))
    for cell in B_CELLS:
        out.append((cell, "halves (part C, FIRST)", "arms", list(C_ARMS)))
        out.append((cell, "perstep (part B)", "ARK3 sub-steps per dt", list(B_SUBS)))
    for cell in COND_CELLS:
        out.append((cell, "cond ark3 (part A)", "x the sweep's h_RK3 up to the largest Picard dt, + the Picard dts, then "
                    "x %g beyond (while stable and not past the largest Picard error)" % COND_EXT, list(COND_ARK3_MULTS)))
        out.append((cell, "cond rk3 (part B)", "x the sweep's h_RK3", list(COND_RK3_MULTS)))
    return out


# ------------------------------------------------------------------------------------------------ part A
def picard_max(old, case):
    """the largest Picard / Picard + NN2 error at T of job 27564772 for the case over its STABLE rungs, per norm (READ
    only; refuses on a
    missing or non-finite set: a guard never defaults to pass, L026)"""
    rel, sch, n = [], [], 0
    for arm in ("plain_picard", "picard_inloop_nn2"):
        for p in sorted(glob.glob(os.path.join(old, "json", "cells", arm, "%s_M*.json" % case))):
            if p.endswith(".error.json"):
                continue
            r = json.load(open(p))
            n += 1
            if not r.get("stable"):                      # an unstable rung never sets the cap (s5_run 'stable')
                continue
            if _fin(r.get("err_T_rel_l2")):
                rel.append(float(r["err_T_rel_l2"]))
            if _fin(r.get("err_T_scheme_norm")):
                sch.append(float(r["err_T_scheme_norm"]))
    if not rel or not sch:
        raise Refused("%s: no finite Picard error at T under %s (%d rows)" % (case, old, n))
    return dict(rel_l2=max(rel), scheme_norm=max(sch), n_rows=n, source=os.path.abspath(old))


def cell_path(out, folder, case, M):
    return os.path.join(out, "json", CAMPAIGN, "fullt", folder, "%s_M%s.json" % (case, tag(M)))


def fullt(a):
    import nnj as NJ
    import ft3d as F
    S5R = NJ.S5R
    if a.method == "ark3":
        ark3_gate(a)
    if a.case not in A_CASES and not a.Ms:
        raise Refused("case %s is not in the scope %s" % (a.case, A_CASES))
    if a.Ms:                                            # tests only: own rungs / window
        fixed = [float(x) for x in a.Ms.split(",")]
        ext = [float(x) for x in (a.ext or "").split(",") if x]
        cend = int(a.cend)
    else:
        fixed = list(A_FIXED[a.case]) if a.method == "ark3" else list(RK3_PROBE.get(a.case, []))
        ext = list(A_EXT[a.case]) if a.method == "ark3" else []
        cend = F.ladder(a.case)[2]
        if not fixed:
            raise Refused("method %s has no rungs for %s" % (a.method, a.case))
    pmax = None
    if a.method == "ark3":
        if a.pic_max:
            pmax = dict(rel_l2=float(a.pic_max), scheme_norm=float(a.pic_max), n_rows=0, source="--pic-max (tests)")
        else:
            if not a.old_fullt:
                raise Refused("--old-fullt (job 27564772's output) is required for the extension rule")
            pmax = picard_max(a.old_fullt, a.case)
    folder = "ark3" if a.method == "ark3" else "rk3_probe"
    case = NJ.case_of(a.case, cend)
    cend = int(round(float(case.spec["cend"])))
    dt0 = need64(case.u0, "%s u0" % a.case)
    if case.ref_state(cend) is None:
        raise Refused("no reference at T = t0 + %d h_RK3 for %s" % (cend, a.case))
    rel, first = {}, [None]
    err_scheme = case.err

    def err_both(c, u):                                    # ft3d.run's wiring: scheme norm returned, rel l2 kept beside
        e = err_scheme(c, u)
        if e is not None:
            ur = case.ref_state(c)
            if ur is not None:
                rel[int(round(c))] = F.rel_l2(u, ur)
        return e
    case.err = err_both

    def finite_dev(u):
        import jax.numpy as jnp
        return bool(jnp.all(jnp.isfinite(u)))

    def watched(base):
        def run_(c_, M_, obs=None):
            if obs is None:
                return base(c_, M_)

            def obs2(t, u):                                # cold run: finiteness of every observed state (L018)
                if first[0] is None and not finite_dev(u):
                    first[0] = float(t)
                obs(t, u)
            return base(c_, M_, obs=obs2)
        return run_
    sname = "ark3_a3c" if a.method == "ark3" else "rk3_a3c"
    S5R.RUNNERS[sname] = watched(S5R.RUNNERS["ark3" if a.method == "ark3" else "rk3"])
    rc = 0

    def rung(M):
        nonlocal rc
        final = cell_path(a.out, folder, a.case, M)
        if os.path.exists(final):
            return C.load(final)
        att = final.replace(".json", ".attempts.json")    # requeue guard: a rung that keeps failing is tried MAX_TRIES
        n_try = int(C.load(att)["n"]) if os.path.exists(att) else 0   # times, then recorded as given up (a row)
        if n_try >= MAX_TRIES:
            say("%s %s M %g: given up after %d attempts (see %s)" % (a.case, a.method, M, n_try, att))
            return None
        wjson(att, dict(n=n_try + 1, utc=C.utc(), job=os.environ.get("SLURM_JOB_ID")))
        rel.clear()
        first[0] = None
        t0 = time.time()
        try:
            row = S5R.cell(case, sname, M, int(a.repeats))
            cT = row.get("c_T")
            cT = int(round(cT)) if _fin(cT) and abs(cT - round(cT)) < 1e-6 else None
            row.update(errors_rel_l2={str(k): v for k, v in sorted(rel.items())},
                       err_T_rel_l2=rel.get(cT) if cT is not None else None, err_T_scheme_norm=row.get("err_T"),
                       t_first_nonfinite=first[0], blowup=F.blowup_of(row, first[0]))
        except Exception as ex:                           # noqa: BLE001  one rung's failure is a row (retried on resume)
            row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
                   "traceback": traceback.format_exc()[-5000:]}
            rc = 1
        row.update(case=a.case, arm=("ark3" if a.method == "ark3" else "rk3"), method=a.method, M=M, campaign=CAMPAIGN,
                   code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"),
                   device=C.device(), dtype=dt0, solve_tol=os.environ.get("S5_SOLVE_TOL"), cend_window=cend,
                   path="s5_run.run_%s inside s5_run.cell (ft3d wiring)" % ("ark3" if a.method == "ark3" else "rk3"))
        bad = str(row.get("status", "")).startswith("error")
        row["attempt"] = n_try + 1
        import jax
        row["x64"] = bool(jax.config.read("jax_enable_x64"))
        wjson(final.replace(".json", ".error.json") if bad else final, row)
        say("%s %s dt %.4g: %s  rel l2 at T %s  scheme norm %s  wall %s s  blow-up %s  (%.0f s)" % (
            a.case, a.method, M * case.h, row.get("status"), row.get("err_T_rel_l2"), row.get("err_T"), row.get("wall_s"),
            row.get("blowup"), time.time() - t0))
        return None if bad else row

    rows = {}
    for M in fixed:
        rows[M] = rung(M)
    ext_done, stop = [], "no extension rungs"
    if ext:
        stop = "extension list exhausted"
        for M in ext:
            if M > cend:
                stop = "M %g > c_end %d (N_t would be 0)" % (M, cend)
                break
            last = rows[max(rows)]
            if last is None:
                stop = "the previous rung M %g has no row (error; retried on requeue)" % max(rows)
                break
            if not last.get("stable"):
                stop = "ARK3 failed at M %g (status %s, %s)" % (max(rows), last.get("status"), last.get("blowup"))
                break
            er, es = last.get("err_T_rel_l2"), last.get("err_T_scheme_norm")
            if (_fin(er) and _fin(es) and float(er) > pmax["rel_l2"] and float(es) > pmax["scheme_norm"]):
                stop = "ARK3 error at M %g (rel l2 %.3g, scheme norm %.3g) exceeds the largest Picard error in both norms" % (
                    max(rows), float(er), float(es))
                break
            rows[M] = rung(M)
            ext_done.append(M)
        else:
            last = rows[max(rows)]
            stop = "extension list exhausted (last rung M %g: %s)" % (max(rows), (last or {}).get("status"))
    if a.method == "ark3":
        wjson(os.path.join(a.out, "json", CAMPAIGN, "fullt", "ladders", "%s.json" % a.case),
              dict(case=a.case, fixed=fixed, extension_planned=ext, extension_run=ext_done, stop=stop,
                   picard_max=pmax, cend=cend, h_rk3=case.h, complete=all(rows[m] is not None for m in rows),
                   bracketed=_bracketed(rows, pmax), utc=C.utc()))
        say("%s ARK3 ladder: fixed %s, extension run %s; stop: %s" % (a.case, fixed, ext_done, stop))
    return rc


def _bracketed(rows, pmax):
    """per norm: does a stable ARK3 run reach an error >= the largest Picard error (so every Picard error is inside or
    below ARK3's measured range)?  yes / no (the gap is listed)"""
    out = {}
    for k, pk in (("err_T_rel_l2", "rel_l2"), ("err_T_scheme_norm", "scheme_norm")):
        es = [float(r[k]) for r in rows.values() if r and r.get("stable") and _fin(r.get(k))]
        out[pk] = dict(ark3_max=max(es) if es else None, picard_max=pmax[pk],
                       bracketed=bool(es and max(es) >= pmax[pk]))
    return out


# ------------------------------------------------------------------------------------------------ shared: the march
def _load_old(old, cell, i=None):
    base = os.path.join(old, "json", C.CAMPAIGN, OLD_ARM)
    p = os.path.join(base, "done", "%s.json" % C.cell_tag(cell)) if i is None else os.path.join(
        base, "items", "%s__step%d.json" % (C.cell_tag(cell), int(i)))
    return C.load(p) if (old and os.path.exists(p)) else None


def _net_checks(a):
    toy = C.parse_cell(a.cell)[0] == "toy"
    if not toy:
        if a.expect_sha != NET_SHA:                        # never defaulted (L026)
            raise Refused("--expect-sha must be %s (got %s)" % (NET_SHA, a.expect_sha))
        if not a.old:
            raise Refused("--old (job 27483236's output) is required for %s" % a.cell)
        if a.cell not in B_CELLS:
            raise Refused("%s is not one of the 8 high-q cells %s" % (a.cell, B_CELLS))
    if not a.expect_sha:
        raise Refused("--expect-sha required")
    net, ninfo = C.load_net(a.net, a.expect_sha)
    if ninfo["sha256"] != a.expect_sha:
        raise Refused("net %s: sha256 %s, expected %s" % (a.net, ninfo["sha256"], a.expect_sha))
    if ninfo["variant"] != "picard":
        raise Refused("net %s is %s, the arm needs the Picard-target in-loop net" % (a.net, ninfo["variant"]))
    od = _load_old(a.old, a.cell)
    if a.old and od is None:
        raise Refused("%s: no done record of job 27483236's arm %s under %s" % (a.cell, OLD_ARM, a.old))
    return net, ninfo, od


def _march(a, part, net, od, want_step, do_step):
    """the recorded march of 27483236's arm picard_loop1 (fbs.run's pattern); do_step(cx, i, S_hist, S_new, srec, hid,
    prev) -> list of per-item pairing verdicts (True / False / None = nothing to pair with), at every formula step whose
    items are not all written (want_step(i)).  The march record carries the pairing counts; any False, or any None on a
    real cell (L026: a missing partner never passes), makes complete False and the exit code 1."""
    cx = C.context(a.cell, C.setup_root(a.out))
    cx["cell"] = a.cell
    dt0 = need64(cx["u0"], "%s u0" % a.cell)
    toy = C.parse_cell(a.cell)[0] == "toy"
    grab = C.Grab(sel=())                               # the recorder of the recorded run (kappa per row, as 27483236)
    sch = C.make_scheme(cx, net, grab)                  # every switch off: the recorded march
    box = {"hid": None, "prev": None, "kinds": [], "pairs": []}
    errs = []
    step0 = sch.step

    def step_hook(S, dt, tight=False):
        box["hid"] = C.hidden_of(sch)
        return step0(S, dt, tight=tight)
    sch.step = step_hook

    def on_formula(i, S_hist, S_new, srec, att):
        prev = box["prev"]
        box["prev"] = srec.get("kind")
        counts = C.step_total(srec)
        row = dict(i=int(i), kind=srec.get("kind"), t=float(S_hist["t"]), completed=C.completed_kind(srec),
                   after_fallback=prev == "three_step_substep_fallback", counts=counts)
        if od is not None:
            ps = [x for x in od.get("per_step", []) if int(x.get("i", -1)) == int(i)]
            row["paired_with_27483236"] = bool(ps and ps[0].get("kind") == row["kind"] and ps[0].get("counts") == counts)
        box["kinds"].append(row)
        if not want_step(i):
            return
        t0 = time.time()
        try:
            pv = do_step(cx, i, S_hist, S_new, srec, box["hid"], prev) or []
            box["pairs"] += [(int(i), v) for v in pv]
        except Exception as e:                           # noqa: BLE001  recorded, the march goes on
            errs.append((i, "%s: %s" % (type(e).__name__, e)))
            wjson(os.path.join(a.out, "json", CAMPAIGN, part, "failed", "%s__step%d.failed.json" % (C.cell_tag(a.cell), i)),
                  dict(error=traceback.format_exc()[-3000:]))
            say("  step %d: FAILED %s" % (i, errs[-1][1]))
        say("  step %d: %.0f s" % (i, time.time() - t0))
    t0 = time.time()
    res = C.march_with(cx, sch, grab, on_formula)
    del sch.step
    nform = cx["Nt"] - 3
    ncomp = len(box["kinds"])
    paired = None if od is None else (all(x.get("paired_with_27483236") for x in box["kinds"]) and
                                      ncomp == len(od.get("per_step", [])))
    mp = os.path.join(a.out, "json", CAMPAIGN, part, "march", "%s.json" % C.cell_tag(a.cell))
    prevm = C.load(mp) if os.path.exists(mp) else {}
    pairs = [list(x) for x in (prevm.get("item_pairing") or [])] + [list(x) for x in box["pairs"]]
    n_false = sum(1 for _i, v in pairs if v is False)
    n_none = sum(1 for _i, v in pairs if v is None)
    pair_ok = n_false == 0 and (toy or n_none == 0) and (paired is not False) and (toy or paired is True)
    wjson(mp, dict(cell=a.cell, case=cx["case"], dt=cx["dt"], h_rk3=cx["h_rk3"], words=cx["words"],
                   acoustic_cfl_u0=cx.get("acfl_u0"), status=res["status"], fail_reason=res.get("fail_reason"),
                   n_formula_planned=nform, n_formula_completed=ncomp, per_step=box["kinds"],
                   paired_with_27483236=paired, item_pairing=pairs, n_items_not_paired=n_false,
                   n_items_without_partner=n_none, errors=errs, wall_run_s=time.time() - t0,
                   complete=bool(not errs and ncomp == nform and pair_ok), dtype=dt0, utc=C.utc(), device=C.device(),
                   code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID")))
    say("%s %s: march %s, %d / %d formula steps, march paired with 27483236: %s, items not paired %d, without partner "
        "%d, %d error(s) (%.0f s)" % (part, a.cell, res["status"], ncomp, nform, paired, n_false, n_none, len(errs),
                                      time.time() - t0))
    return 0 if (not errs and pair_ok) else 1


def _same(a, b, rel=0.0):
    if _fin(a) and _fin(b):
        return abs(float(a) - float(b)) <= rel * max(abs(float(b)), 1e-300) if rel else float(a) == float(b)
    return False


def _done(a, part, arms_left):
    mp = os.path.join(a.out, "json", CAMPAIGN, part, "march", "%s.json" % C.cell_tag(a.cell))
    if not os.path.exists(mp):
        return False
    m = C.load(mp)
    return bool(m.get("complete")) and not any(arms_left(i) for i in range(int(m["n_formula_planned"])))


# ------------------------------------------------------------------------------------------------ part B
def b_item_path(out, cell, i):
    return os.path.join(out, "json", CAMPAIGN, "perstep", "items", "%s__step%d.json" % (C.cell_tag(cell), int(i)))


def perstep(a):
    ark3_gate(a)
    net, ninfo, od = _net_checks(a)
    import jax.numpy as jnp

    def do_step(cx, i, S, S_new, srec, hid, prev):
        norm = cx["prob"].norm
        enorm = lambda v: float(jnp.linalg.norm(jnp.ravel(v)))      # noqa: E731
        h = float(cx["dt"])
        un, tn = S["u"], float(S["t"])
        uref, refinfo = C.reference(cx, un, tn, h, norm)
        e_new = float(norm(S_new["u"] - uref))
        oi = _load_old(a.old, a.cell, i)
        pair = None
        if oi is not None:
            oc = ((oi.get("completed") or {}).get("picard_nn2")) or {}
            pair = dict(t_new=tn, t_old=oi.get("t"), ref_own_new=refinfo["e_ref_own"],
                        ref_own_old=(oi.get("reference") or {}).get("e_ref_own"), e_ref_march_state=e_new,
                        e_ref_old_completed_picard_nn2=oc.get("e_ref"))
            pair["t_equal"] = _same(pair["t_new"], pair["t_old"])
            pair["ref_equal"] = _same(pair["ref_own_new"], pair["ref_own_old"])
            pair["state_equal"] = _same(e_new, oc.get("e_ref"), PAIR_REL)
            pair["paired"] = bool(pair["t_equal"] and pair["ref_equal"] and pair["state_equal"])
        comp = C.ark3_ladder(cx, un, tn, h, uref, norm, enorm, subs=B_SUBS)
        for r in comp:
            ws = [float(w) for w in (r.get("wall_all") or []) if _fin(w)]
            r.update(wall_min=min(ws) if ws else None, wall_max=max(ws) if ws else None,
                     dt_over_h_rk3=float(r["dt"]) / float(cx["h_rk3"]),
                     acoustic_cfl_u0=(float(cx["acfl_u0"]) * float(r["dt"]) / h) if _fin(cx.get("acfl_u0")) else None,
                     krylov_vectors=int(sum(int(n) for k, n in (r.get("counts") or {}).items() if "gmres_it_" in k)),
                     shifted_solves=int(sum(int(n) for k, n in (r.get("counts") or {}).items() if k.endswith(
                         ("solve_r", "solve_c")))),
                     stability="stable" if r.get("stable") else "unstable")
        wjson(b_item_path(a.out, a.cell, i),
              dict(cell=a.cell, case=cx["case"], step=int(i), dt=h, t=tn, words=cx["words"], h_rk3=cx["h_rk3"],
                   dt_over_h_rk3=h / float(cx["h_rk3"]), acoustic_cfl_u0=cx.get("acfl_u0"),
                   N=cx["N"], n_vec=int(un.size), points=int(un.size // un.shape[0]), net=ninfo, device=C.device(),
                   step_kind=srec.get("kind"), prev_step_kind=prev, reference=refinfo, competitors=comp, pairing=pair,
                   subs=list(B_SUBS), utc=C.utc(), code_commit=code_commit()))
        say("  step %d: ARK3 errors %s; paired %s" % (i, ["%.3g" % float(r["err"]) for r in comp],
                                                       None if pair is None else pair["paired"]))
        return [None if pair is None else bool(pair["paired"])]
    want = lambda i: not os.path.exists(b_item_path(a.out, a.cell, i))   # noqa: E731
    if _done(a, "perstep", want):
        say("perstep %s: SKIP (done)" % a.cell)
        return 0
    return _march(a, "perstep", net, od, want, do_step)


# ------------------------------------------------------------------------------------------------ part C
def c_item_path(out, arm, cell, i):
    return os.path.join(out, "json", CAMPAIGN, "halves", arm, "items", "%s__step%d.json" % (C.cell_tag(cell), int(i)))


def kill_path(out, arm):
    return os.path.join(out, "json", CAMPAIGN, "halves", "killed", "%s.json" % arm)


def piece_diag(cx, S, h, pc, norm, enorm):
    """arm D (measurement only, never priced; a private scheme whose ledger is discarded): at one fallback piece, every
    candidate start against the piece's own root u* (rhem3.onestep_full_nk, the data-lane Newton-Krylov from the 'auto'
    start): rho = |start - u*| / |start_auto - u*| (scheme norm; raw l2 beside), the 'auto' branch, and the true
    contraction e_(k+1) / e_k of the piece's recorded pass iterates.  Candidates evaluated at the piece end s1 (units of
    dt from t_n): taylor2, rational, u0, u_Q (quintic Hermite through u_(n-2), u_(n-1), u_n), hermite3 (u_(n-1), u_n and
    the piece start, when the piece starts after t_n), parent_mid (cubic Hermite through u_n and the rejected attempt's
    predictor u_P)."""
    from integrators.scheme import rhem3 as R3
    prob = cx["prob"]
    u0, t0, hp = pc.get("u_start"), float(pc["t0"]), float(pc["h"])
    if u0 is None:
        return dict(status="no start state recorded")
    fsch = C.make_scheme(cx, None)
    tn = float(S["t"])
    s0, s1 = (t0 - tn) / h, (t0 + hp - tn) / h
    out = {"s0": s0, "s1": s1}
    try:
        setup, _G, uP0 = fsch._onestep_ops(u0, t0, hp)
        setup(u0)
        cand = {"taylor2": uP0("taylor2"), "rational": uP0("rational")}
        auto = uP0()
        out["auto_branch_recomputed"] = fsch._auto_branch
        if not prob.admissible(auto):
            auto, out["auto_branch_recomputed"] = u0, "u0 (auto guess inadmissible)"
        cand["auto"], cand["u0"] = auto, u0
        cand["uq"] = R3.hermite_eval((-2.0, -1.0, 0.0), (S["uq"], S["um"], S["u"]), (S["fq"], S["fm"], S["f"]), s1, h)
        if s0 > 1e-9:
            cand["hermite3"] = R3.hermite_eval((-1.0, 0.0, s0), (S["um"], S["u"], u0),
                                               (S["fm"], S["f"], fsch.f(u0, t0)), s1, h)
        uPp = pc.get("parent_uP")
        if uPp is not None:
            cand["parent_mid"] = R3.hermite_eval((0.0, 1.0), (S["u"], uPp), (S["f"], fsch.f(uPp, tn + h)), s1, h)
        ustar, info = fsch.onestep_full_nk(u0, t0, hp, auto)
        out["root"] = dict(converged=bool(info.get("converged")), its=info.get("its"), res=info.get("res"),
                           reason=info.get("reason"))
        if info.get("converged") and bool(prob.xp.all(prob.xp.isfinite(ustar))):
            ea = float(norm(auto - ustar))
            ear = float(enorm(auto - ustar))
            out["e_auto"] = ea
            out["rho"] = {k: (float(norm(v - ustar)) / ea if ea > 0 else float("nan")) for k, v in cand.items()}
            out["rho_raw"] = {k: (float(enorm(v - ustar)) / ear if ear > 0 else float("nan")) for k, v in cand.items()}
            its = pc.get("iterates") or []
            e = [float(norm(v - ustar)) for v in its]
            out["e_pass"] = e
            out["true_contraction"] = [e[k + 1] / e[k] if e[k] > 0 else float("nan") for k in range(len(e) - 1)]
        out["status"] = "ok"
    except Exception as ex:                              # noqa: BLE001  a diagnostic failure is a record, never a stop
        out["status"] = "failed: %s: %s" % (type(ex).__name__, str(ex)[:200])
    finally:
        if hasattr(prob, "take"):
            prob.take()
    return out


def halves(a, table=None, words=None, arm_nets=None):
    """part C.  table / words / arm_nets (the 3-D NN2 retrain's halves costing, 2 Nov; None = part C exactly as before):
    the arm table (C_ARMS form, + 'scheme_opts': extra rhem3 options of the arm's replays only, e.g. the Anderson twin),
    its words, and {arm: (net, info)} = the arm's OWN net in its replays (the recorded march keeps a.net = 66884ca4)"""
    import fbs
    import jax.numpy as jnp
    from integrators.scheme import rhem3 as R3
    custom = table is not None
    table = C_ARMS if table is None else table
    words = C_WORDS if words is None else words
    arm_nets = arm_nets or {}
    net, ninfo, od = _net_checks(a)
    arms = [x for x in (a.arms.split(",") if a.arms else table)]
    bad = [x for x in arms if x not in table]
    if bad:
        raise Refused("unknown arm(s) %s (offered %s)" % (bad, ", ".join(table)))
    killed = [x for x in arms if os.path.exists(kill_path(a.out, x))]
    if killed:
        say("halves %s: arms killed earlier (pre-registered guard rule), skipped here: %s" % (a.cell, killed))
    arms = [x for x in arms if x not in killed]

    def do_step(cx, i, S, S_new, srec, hid, prev):
        norm = cx["prob"].norm
        enorm = lambda v: float(jnp.linalg.norm(jnp.ravel(v)))      # noqa: E731
        h = float(cx["dt"])
        un, tn = S["u"], float(S["t"])
        uref, refinfo = C.reference(cx, un, tn, h, norm)
        refs = {}

        def ref_at(t_end):                               # the reference from u_n to a piece end (c3d.reference rule)
            seg = float(t_end) - tn
            if abs(seg - h) <= 1e-12 * h:
                return uref, refinfo["e_ref_own"]
            k = round(seg / h, 12)
            if k not in refs:
                refs[k] = C.reference(cx, un, tn, seg, norm)
            return refs[k][0], refs[k][1]["e_ref_own"]
        oi = _load_old(a.old, a.cell, i)
        verdicts = []
        for arm in arms:
            p = c_item_path(a.out, arm, a.cell, i)
            if os.path.exists(p):
                continue
            sp = table[arm]
            t1 = time.time()
            own = (srec, S_new) if arm == "nn2_ramp" else (None, None)    # the arm the march ran: replay = record
            if custom and sp["net"] and arm not in arm_nets:     # review 2 Nov: never the march net under another name
                raise Refused("arm %s needs its own net (arm_nets)" % arm)
            anet, ainfo = arm_nets.get(arm, (net, ninfo))
            keep_opts = dict(C._SCHEME_OPTS)
            C._SCHEME_OPTS.clear()                       # the arm's own extra options, its replays only (restored below)
            C._SCHEME_OPTS.update(sp.get("scheme_opts") or {})
            try:
                comp = C.completed_step(cx, anet if sp["net"] else None, S, h, hid, None, uref, norm, enorm, own[0],
                                        own[1], substep_net=sp["substep_net"], detail=True,
                                        fallback_schedule=sp["schedule"], pieces=True,
                                        piece_start=sp.get("piece_start", "auto"), keep_iterates=bool(sp.get("diag")))
            finally:
                C._SCHEME_OPTS.clear()
                C._SCHEME_OPTS.update(keep_opts)
            pcs = comp.get("pieces") or []
            for j, pc in enumerate(pcs):
                if sp.get("diag"):
                    pc["diag"] = piece_diag(cx, S, h, pc, norm, enorm)
                u_end = pc.pop("u_end", None)
                for k_ in ("u_start", "iterates", "parent_uP"):
                    pc.pop(k_, None)
                pc["index"] = j
                pc["h_over_dt"] = pc["h"] / h
                pc["t_end"] = pc["t0"] + pc["h"]
                pc["rule_words"] = R3.PIECE_RULE_WORDS.get(pc.get("rule")) if pc.get("rule") else None
                if u_end is not None and pc.get("ok"):
                    ur, own_err = ref_at(pc["t_end"])
                    pc["e_ref"] = float(norm(u_end - ur))
                    pc["e_ref_raw"] = float(enorm(u_end - ur))
                    pc["e_ref_reference_own_error"] = own_err
                else:
                    pc["e_ref"] = pc["e_ref_raw"] = pc["e_ref_reference_own_error"] = None
                pc["e_ref_step_end"] = comp.get("e_ref")
                pc["e_ref_raw_step_end"] = comp.get("e_ref_raw")
            pair = fbs.pair_item(PAIR_WITH[arm], comp, refinfo, oi) if arm in PAIR_WITH else None
            if arm in PAIR_WITH:
                verdicts.append(None if pair is None else bool(pair["paired"]))
            it = dict(cell=a.cell, case=cx["case"], arm=arm, arm_words=words[arm], step=int(i), dt=h, t=tn,
                      words=cx["words"], h_rk3=cx["h_rk3"], dt_over_h_rk3=h / float(cx["h_rk3"]),
                      acoustic_cfl_u0=cx.get("acfl_u0"), N=cx["N"], net=ainfo if sp["net"] else None,
                      substep_net=sp["substep_net"], fallback_schedule=sp["schedule"],
                      piece_start=sp.get("piece_start", "auto"),
                      piece_reject=(pcs[0].get("rule_set") if pcs else R3.OPTIONS["piece_reject"]), device=C.device(),
                      march_step_kind=srec.get("kind"), prev_step_kind=prev,
                      after_fallback=bool(prev == "three_step_substep_fallback"),
                      points=int(un.size // un.shape[0]), n_vec=int(un.size), reference=refinfo, completed=comp,
                      pairing=pair, wall_measure_s=time.time() - t1, utc=C.utc(), code_commit=code_commit())
            if custom:                                   # the retrain's arms only (part C's items unchanged)
                it.update(scheme_opts=sp.get("scheme_opts") or None, march_net=ninfo)
            wjson(p, it)
            say("  step %d %s: %s, e_ref %s, pieces %s (%d rejected)%s (%.0f s)" % (
                i, arm, comp.get("kind"), comp.get("e_ref"), [round(x["h_over_dt"], 6) for x in pcs if x.get("ok")],
                sum(1 for x in pcs if not x.get("ok")),
                "" if pair is None else (", paired" if pair["paired"] else ", NOT PAIRED %s" % pair),
                time.time() - t1))
        return verdicts
    want = lambda i: any(not os.path.exists(c_item_path(a.out, arm, a.cell, i)) for arm in arms)   # noqa: E731
    if _done(a, "halves", want):
        say("halves %s: SKIP (done)" % a.cell)
        rc = 0
    else:
        rc = _march(a, "halves", net, od, want, do_step)
    # the pre-registered kill rule of the S arms (design section 4): guard fallback on > S_KILL_FRAC of their pieces
    for arm in S_ARMS:
        if arm not in arms:
            continue
        n_app = n_fb = 0
        for p in glob.glob(os.path.join(a.out, "json", CAMPAIGN, "halves", arm, "items",
                                        "%s__step*.json" % C.cell_tag(a.cell))):
            for pc in (C.load(p).get("completed") or {}).get("pieces") or []:
                st = pc.get("start") or {}
                if "guard_fallback" in st:
                    n_app += 1
                    n_fb += 1 if st["guard_fallback"] else 0
        if n_app and n_fb > S_KILL_FRAC * n_app:
            wjson(kill_path(a.out, arm), dict(arm=arm, cell=a.cell, guard_fallbacks=n_fb, pieces_applicable=n_app,
                                              rule="guard fell back on more than %g of the pieces" % S_KILL_FRAC,
                                              utc=C.utc()))
            say("halves %s: arm %s KILLED (guard fell back on %d of %d pieces)" % (a.cell, arm, n_fb, n_app))
    return rc


# ------------------------------------------------------------------------------------------------ parts A / B: the
# conduction-sweep cells (Sanaa 1 Nov, late): ARK3 and RK3 on TGV kappa0 x 4, x 16 and KH kappa0 x 16 from the sweep's
# stored u(t0), against its stored reference (job 27590366 part 2, run_20261101; READ only; code be4a87c1 cond3d.py)
COND_CELLS = ("TGV:4", "TGV:16", "KH:16")
COND_RK3_MULTS = (0.5, 0.6, 0.75, 0.9, 1.0)       # x the sweep's OWN stored h_RK3 (cond3d definition; = x ~1.96 fullT)
COND_ARK3_MULTS = (1, 2, 4, 8, 16, 32, 64, 128, 256)   # x the sweep's h_RK3, kept while <= the largest Picard dt
COND_EXT = 1.5                                    # extension factor beyond the largest Picard dt


def cond_item_path(out, method, cell, dt):
    return os.path.join(out, "json", CAMPAIGN, "cond", method, "%s_dt%s.json" % (cell.replace(":", "_F"), tag(dt)))


def cond_picard(cond_root, cell):
    """the sweep's Picard / Picard + NN2 rows of the cell (complete, status ok), READ only"""
    import cond3d as CD
    rows = []
    for arm in ("picard", "nn2"):
        for p in sorted(glob.glob(os.path.join(cond_root, "json", CD.CAMPAIGN, CD.tag(cell), arm, "r*.json"))):
            r = json.load(open(p))
            if r.get("complete") and str(r.get("status", "")).startswith("ok"):
                rows.append(r)
    if not rows:
        raise Refused("%s: no complete Picard row under %s" % (cell, cond_root))
    return rows


def cond(a):
    """one conduction-sweep cell: the context rebuilt at the stored u(t0) exactly as cond3d.cell_context (sha-checked
    state; its setup files written under THIS job's out, never into the sweep's folder), the stored reference
    (cond3d.load_ref, sha-checked), then ARK3 (a.method 'ark3': s5_run's ARK3 march, A3.march with its per-step guard)
    or RK3 (a.method 'rk3': cond3d.rk3_march with its admissibility guard) over the sweep's window, errors by
    cond3d.errors (scheme norm, raw l2 -- the sweep's own norms, so its Picard errors are bracketed in the same units)"""
    import numpy as np
    import cond3d as CD
    import a3c_hunits as HU
    if a.method == "ark3":
        ark3_gate(a)
    if not a.cond_root:
        raise Refused("--cond-root (the conduction sweep's output, read only) is required")
    case, F = CD.parse_cell(a.cell)
    if a.cell not in COND_CELLS and not a.cond_test:
        raise Refused("%s is not one of %s" % (a.cell, COND_CELLS))
    ratio, rdet = HU.ratio_cond3d_over_fullT(a.h_ratio_root or a.cond_root)
    prep = CD.load(CD.jpath(a.cond_root, a.cell, "prep.json"))
    if not CD.done(CD.jpath(a.cond_root, a.cell, "prep.json")):
        raise Refused("%s: the sweep's prep record is not complete" % a.cell)
    pic = cond_picard(a.cond_root, a.cell)
    pmax = dict(err=max(float(r["err"]) for r in pic if _fin(r.get("err"))),
                err_raw=max(float(r["err_raw"]) for r in pic if _fin(r.get("err_raw"))))
    dt_pic = sorted({float(r["dt"]) for r in pic})
    acfl_per_dt = float(pic[0]["acfl"]) / float(pic[0]["dt"])       # the sweep's acoustic CFL at u(t0), per unit dt
    z = np.load(CD.wpath(a.cond_root, a.cell, "u_t0.npz"))
    if CD.sha_bytes(np.asarray(z["u"])) != prep["u_t0_sha256"]:
        raise Refused("%s: stored u(t0) differs from the prep record" % a.cell)
    CD.need64(z["u"], "%s: stored u(t0)" % a.cell)
    jax = CD.jax64()
    import jax.numpy as jnp
    u = CD.need64(jnp.asarray(z["u"]), "%s: u(t0) on the device" % a.cell)
    cx0, _pid, _p, _c = CD.build_ctx0(case, F, os.path.join(a.out, "work", CAMPAIGN, "cond_setup"), int(prep["N"]))
    cx1 = CD.ctx_at(cx0, u, prep["t0"], prep["h_rk3"], int(prep["N"]))
    cxd = CD.cxd_of(case, F, cx1, u, prep)
    uref, refrec = CD.load_ref(a.cond_root, a.cell)
    prob, h, tw = cxd["prob"], float(cxd["h_rk3"]), float(cxd["twin"])
    rc = 0
    base = dict(cell=a.cell, case=case, F=F, h_rk3_cond3d=h, h_definition="cond3d (power iteration at u(t0))",
                h_ratio_cond3d_over_fullT=ratio, h_ratio_detail=rdet, twin=tw, t0=float(prep["t0"]),
                reference_own_error=refrec.get("e_ref_own"), picard_max=pmax, campaign=CAMPAIGN,
                code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID"), device=C.device(), x64=True,
                dtype=str(u.dtype), cond_root=os.path.abspath(a.cond_root))

    def row_common(dt, n):
        return dict(base, dt=dt, n=n, dt_over_h_cond3d=dt / h,
                    dt_over_h_rk3=HU.dt_over_h_fullT(dt, h, "cond3d", ratio), acoustic_cfl_u0=acfl_per_dt * dt)

    if a.method == "rk3":
        from integrators.baseline import rk3 as RK
        from integrators.tools import ledger3d as LG
        adm = CD.admissible_fn(float(cxd["fields"].g))
        step = RK.make_rk3(prob._f, jit=jax.jit)
        jax.block_until_ready(step(u, 0.5 * h))
        jax.block_until_ready(adm(u))
        for m in COND_RK3_MULTS:
            n = max(1, int(math.ceil(tw / (m * h) - 1e-12)))
            dt = tw / n
            p = cond_item_path(a.out, "rk3", a.cell, dt)
            if os.path.exists(p):
                continue
            walls, res = [], None
            for rep in range(max(1, int(a.repeats))):
                led = LG.Ledger()
                tw0 = time.perf_counter()
                r_ = CD.rk3_march(step, u, n, dt, adm, led=led, count=RK.count_step)
                walls.append(time.perf_counter() - tw0)
                res = res or (r_, led)
            (ue, k, ok, bad, _), led = res
            e, er = CD.errors(prob, ue, uref) if ok else (float("inf"), float("inf"))
            wjson(p, dict(row_common(dt, n), method="rk3", mult_cond3d=m, stable=bool(ok), unstable_at_step=bad,
                          blowup=None if ok else "inadmissible / non-finite at step %s (t = %.6g)" % (
                              bad, float(prep["t0"]) + (bad or 0) * dt), steps_done=k, err=e, err_raw=er,
                          counts=C.ck({("main", kk): v for kk, v in led.totals_by_key().items()}),
                          wall=sorted(walls)[len(walls) // 2], walls=walls, utc=C.utc()))
            say("%s rk3 %.2f h: %s, error %.3g" % (a.cell, m, "stable" if ok else "UNSTABLE at step %s" % bad, e))
        return rc
    from integrators.baseline import ark3 as A3

    def ark3_rung(dt_target):
        n = max(1, int(math.ceil(tw / dt_target - 1e-12)))
        dt = tw / n
        p = cond_item_path(a.out, "ark3", a.cell, dt)
        if os.path.exists(p):
            return C.load(p)
        att = p.replace(".json", ".attempts.json")
        n_try = int(C.load(att)["n"]) if os.path.exists(att) else 0
        if n_try >= MAX_TRIES:
            return None
        wjson(att, dict(n=n_try + 1, utc=C.utc()))
        try:
            walls, first = [], None
            for rep in range(1 + max(1, int(a.repeats))):          # 1 cold (compile) + repeats timed
                sch = A3.ARK3(prob)
                t1 = time.perf_counter()
                r_ = A3.march(sch, u, float(prep["t0"]), dt, n,
                              on_step=lambda k, t, uu: prob.take() if hasattr(prob, "take") else None)
                from integrators.tools import ledger3d as LG
                LG.block(r_["u"])
                w = time.perf_counter() - t1
                if rep == 0:
                    first, cold = (r_, sch), w
                else:
                    walls.append(w)
            r_, sch = first
            ok = r_["status"] == "ok"
            e, er = CD.errors(prob, r_["u"], uref) if ok else (float("inf"), float("inf"))
            row = dict(row_common(dt, n), method="ark3", status=r_["status"], stable=bool(ok and _fin(e) and e <= 10.0),
                       steps_done=r_["steps"], t_end=r_["t"],
                       blowup=None if ok else "run status %s, stopped at t = %.6g (step %d)" % (
                           r_["status"], r_["t"], r_["steps"]), err=e, err_raw=er,
                       counts=C.ck({("main", kk): v for kk, v in sch.led.totals_by_key().items()}),
                       counters=dict(sch.c), wall=sorted(walls)[len(walls) // 2] if walls else None, walls=walls,
                       wall_cold=cold, attempt=n_try + 1, utc=C.utc())
        except Exception as ex:                          # noqa: BLE001  a rung's failure is a row (retried, capped)
            row = dict(row_common(dt, n), method="ark3", status="error:%s" % type(ex).__name__, error=str(ex)[:2000],
                       traceback=traceback.format_exc()[-4000:])
        bad_ = str(row.get("status", "")).startswith("error")
        wjson(p.replace(".json", ".error.json") if bad_ else p, row)
        say("%s ark3 dt %.4g (%.3g h_RK3 fullT): %s, error %s / raw %s" % (a.cell, dt, row["dt_over_h_rk3"],
                                                                        row.get("status"), row.get("err"),
                                                                        row.get("err_raw")))
        return None if bad_ else row
    fixed = sorted({m * h for m in COND_ARK3_MULTS if m * h <= max(dt_pic) * (1 + 1e-12)} | set(dt_pic))
    if a.cond_test:
        fixed = fixed[:3]
    rows = [ark3_rung(d) for d in fixed]
    stop, dt_next = "extension list exhausted", max(dt_pic) * COND_EXT
    last = rows[-1]
    while True:
        if last is None or not last.get("stable"):
            stop = "ARK3 failed or no row at the last rung"
            break
        if float(last["err"]) > pmax["err"] and float(last["err_raw"]) > pmax["err_raw"]:
            stop = "ARK3 error exceeds the largest Picard error in both norms"
            break
        if dt_next > tw or (a.cond_test and len(rows) > 4):
            stop = "dt beyond the window"
            break
        last = ark3_rung(dt_next)
        rows.append(last)
        dt_next *= COND_EXT
    es = [r for r in rows if r and r.get("stable")]
    wjson(os.path.join(a.out, "json", CAMPAIGN, "cond", "ladders", "%s.json" % a.cell.replace(":", "_F")),
          dict(base, fixed_dt=fixed, picard_dt=dt_pic, stop=stop, complete=all(r is not None for r in rows),
               bracketed={k: dict(ark3_max=max((float(r[k]) for r in es), default=None), picard_max=pmax[k],
                                  bracketed=bool(es and max(float(r[k]) for r in es) >= pmax[k]))
                          for k in ("err", "err_raw")}, utc=C.utc()))
    say("%s ARK3 ladder: %d rungs; stop: %s" % (a.cell, len(rows), stop))
    return 1 if any(r is None for r in rows) else rc


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "cells", "cases", "condcells", "fullt", "perstep", "halves", "cond",
                                    "report"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--method", choices=("ark3", "rk3probe", "rk3"), default="ark3")
    ap.add_argument("--cond-root", default=None, help="the conduction sweep's output root (run_20261101), read only")
    ap.add_argument("--cond-test", action="store_true", help=argparse.SUPPRESS)     # tests only
    ap.add_argument("--h-ratio-root", default=None, help=argparse.SUPPRESS)  # tests only: the sweep run holding the F 1 preps
    ap.add_argument("--cell", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--old", default=None, help="job 27483236's output root (run_highq), read only")
    ap.add_argument("--old-fullt", default=None, help="job 27564772's output root (run_fullT3d), read only")
    ap.add_argument("--fb", default=None, help="the fallback study's output root (run_fb), read only")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--allow-ark3", action="store_true", help="ARK3 runs (Sanaa lifted the gate on 1 Nov)")
    ap.add_argument("--Ms", default=None, help=argparse.SUPPRESS)       # tests only
    ap.add_argument("--ext", default=None, help=argparse.SUPPRESS)      # tests only
    ap.add_argument("--cend", default=None, help=argparse.SUPPRESS)     # tests only
    ap.add_argument("--pic-max", default=None, help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plan":
            for x in plan():
                print("%s %s %s: %s" % x)
            return 0
        if a.cmd == "cells":
            print("\n".join(B_CELLS))
            return 0
        if a.cmd == "cases":
            print("\n".join(A_CASES))
            return 0
        if a.cmd == "condcells":
            print("\n".join(COND_CELLS))
            return 0
        if not a.out:
            raise Refused("--out required")
        if a.cmd == "report":
            import a3c_report as RP
            return RP.report(a.out, a.old_fullt, a.old, a.fb, cond_root=a.cond_root)
        if a.cmd == "cond":
            if not a.cell:
                raise Refused("--cell required (%s)" % ", ".join(COND_CELLS))
            return cond(a)
        if a.cmd == "fullt":
            if not a.case:
                raise Refused("--case required")
            return fullt(a)
        if not (a.cell and a.net):
            raise Refused("%s needs --cell and --net" % a.cmd)
        return perstep(a) if a.cmd == "perstep" else halves(a)
    except (Refused, C.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
