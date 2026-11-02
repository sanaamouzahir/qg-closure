"""c3d.py -- 3-D cost measured the 1-D way: plain Picard vs Picard + NN2 (net in the loop) vs Newton, and the competitors
of the 3-D reference-schemes folder (integrators/baseline/), per (case, dt, step).  Spec (binding):
experiments/S5_3d/spec/COST_3D_like_1D_spec.md v1 (30 Oct 2026).  Decisions and deviations: ../LOG.md.

The 1-D original (reused, never re-derived; L004 / L009 / L011), HighOrderIntegration_18oct_v2/HighOrderIntegration:
  ml/nn2_1d_cost_breakeven/breakeven_core.py   COPIED VERBATIM here (breakeven_core.py; sha256 pinned in
                                               ../REUSED_1D.sha256 and checked by the test): cumulative, k_conv,
                                               cost_to_converge, cost_at_error, extend, breakeven, k_pn_star,
                                               mean_min_max, same_ranking, identity_ok
  ml/nn2_1d_cost_breakeven/breakeven_job.py    the protocol of this file: select rule (q_values / select_rule,
                                               lines 144-160), steps_of (162-164), the measure recipe (328-443),
                                               root_starts / same_start / root_detail (278-326), price_item /
                                               analyse (470-515); constants Q_SELECT 0.9, STEPS_PER_CELL 4,
                                               PICARD_PASSES 60, WALL_WARM 1, WALL_REPS 5, NEWTON_REPS 3, NET_MATCH
                                               1e-8, ROOT_UNIQUE 1e-8, MIN_ROOTS 3 (lines 54-60)
  benchmark/group.py:104-262, ledger.py:254-279  the cost convention nofeat_nobk_arith_v1 (now in
                                               integrators/tools/cost3d.py: cost_fields)
  benchmark/cost.py:108-125                    cost_at (the competitor ladder rule) -> cost_at_ladder below
3-D code reused: integrators/scheme/rhem3.py (the g7 scheme, hist_ops = the step map, pass_map_full /
fixed_point_full_nk = the full-Jacobian Newton-Krylov of the data lane, _nn2_corr = the net pass), march3.march,
integrators/baseline/rk3.py + ark3.py, integrators/tools/ledger3d.py (counts), prices3d.py (prices), cost3d.py
(cost_fields), ml3d/g7/models.py (nets), ml3d/g7/data.py (make_case, NK_TOL / NK_MAXIT / NEWTON_GMRES_MAX),
experiments/S5_3d/code/s5_run.py (E31 test-case contexts, rung), cam.py's LADDER (the 3-D test-case dt rungs).

METHODS, per (case, dt) cell and measured step (all three solve the SAME step map from the SAME start u_0 = the step's
predictor; the history of every step is the Picard + NN2 arm's own, as 1-D):
  picard       u_{k+1} = u_k + d_k, d_k = Phi_{L(u_k)}(u_k) - u_k (hist_ops: L formed at the iterate, the g7 rule),
               PICARD_PASSES passes, no stop / reject rule applied
  picard_nn2   the production iterates of attempt 0 of the g7 scheme with the net in the loop (gate q_Phi > 0.2,
               Phi-first, stop on D_k; rhem3 _passes_g7), then its accepted state
  newton       rhem3.fixed_point_full_nk from u_0: Newton-Krylov with the FULL Jacobian of G(u) = u - Phi_{L(u)}(u)
               (L(u) differentiated: forward-mode dual arithmetic, rhem3.pass_map_full), GMRES rtol 1e-8, <= 400
               Krylov vectors (data.NEWTON_GMRES_MAX), stop |Phi(u) - u| <= 1e-12 (1 + |u|), <= 12 iterations, no line
               search.  No Jacobian is assembled, nothing is factorised, nothing is frozen or reused between
               iterations; inside one iteration every Krylov vector costs one A(v) (2 jv + 1 hv + L / dL applications +
               one real and one complex shifted solve).
  competitors  from u_n over [t_n, t_n + dt]: RK3 (n_sub sub-steps of h_RK3 multiples RK3_M) and ARK3 (n_sub in ARK3_SUB;
               NOT RUN on ORCD unless --allow-ark3: the earlier ruling "no ARK3 on ORCD", awaiting Sanaa)
ARMS: the net in the loop = the Picard-target net (arm picard_net) or the Newton-target net (arm newton_net); each arm is
its own recorded run, so each arm's steps carry their own Picard and Newton (same map, same start).
ERRORS: e_k = |u_k - u*| (true error vs the step's root u*, the only true quantity; scheme norm = prob.norm, the 3-D
field-weighted norm, and raw l2 over all 5 N^3 entries); e_ref_k = |u_k - u_ref| vs the reference u_ref = RK3 from u_n
at the case's reference rule h_RK3 / 4 (its own error |u_ref(h/4) - u_ref(h/8)| is reported); plus the secant stop
quantities (D_k, q_k, F(q_k) D_k vs theta e_prev).
COSTS (both units always): counted on the ledger of a private scheme, per pass / per iteration / per competitor step;
priced by the case's price table of THIS GPU model (prices3d, measured in this job) under cost3d.cost_fields: Cmeas in
f-equivalents (feature builds excluded, bookkeeping excluded, net forward at the arithmetic price) + f_count (raw f
evaluations) + plain wall (device-synchronised; WALL_WARM warm-up + median of WALL_REPS per pass; Newton per iteration
the median of NEWTON_REPS clock-only runs; compile = the first (cold) call minus the median, apart).

  python -B c3d.py cells    [--set default|scope|val|train|all|smoke]           (no jax)
  python -B c3d.py select   --out OUT --cell CELL                               (plain Picard run: q_map, reject counts)
  python -B c3d.py measure  --out OUT --cell CELL --arm picard_net|newton_net --net DIR [--expect-sha SHA]
                            [--force] [--allow-ark3]                            (recorded run + measured steps)
  python -B c3d.py report   --out OUT                                           (price, tables, plots; no jax)
CELL = e31:<case>:<i> (i = index into LADDER[case]) | fam:<point>:<rung r0|r1|r2> | toy:<name>:<i> (laptop tests).
Exit: 0 ok; 1 a check / item failed (written, flagged); 2 refused."""
import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
import traceback

DETFLAG = "--xla_gpu_deterministic_ops=true"
if "jax" not in sys.modules and DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
os.environ.setdefault("S5_SOLVE_TOL", "1e-12")       # the g7 data lane's shifted-solve tolerance (ml3d/g7/data.py asserts it)

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402

import breakeven_core as BC  # noqa: E402
import s5_run as S5R  # noqa: E402  (NOW, before any jax import: s5_run asserts jax is not yet imported, as cam.py / wle.py)

CAMPAIGN = "cost_breakeven_3d_like_1d"
Q_SELECT = 0.9
STEPS_PER_CELL = 4
PICARD_PASSES = 60
WALL_WARM, WALL_REPS, NEWTON_REPS = 1, 5, 3
NET_MATCH = 1e-8
MAP_TOL = 1e-10
ROOT_UNIQUE, MIN_ROOTS = 1e-8, 3
NEWTON_SERIES_MATCH = 1e-12
ITER_MATCH = 1e-12                     # u_k + (d_k + c_k) vs the recorded u_(k+1), relative to 1 + |u_(k+1)|
REF_SUB, REF_CHECK_SUB = 4, 8          # the reference: RK3 at h_RK3 / 4 (the case reference rule), checked against / 8
RK3_M = (0.5, 1.0, 1.25, 1.5, 2.0)     # the RK3 ladder of the 3-D lane (cam.py RK3_LADDER), sub-step = M h_RK3
ARK3_SUB = (1, 2, 4, 8)                # ARK3 sub-steps per dt
ARMS = ("picard_net", "newton_net", "picard_loop1", "picard_rtA", "picard_rtB", "picard_rtC", "picard_anderson")
ARM_VARIANT = {"picard_net": "picard", "newton_net": "newton", "picard_loop1": "picard", "picard_rtA": "picard",
               "picard_rtB": "picard", "picard_rtC": "picard", "picard_anderson": "picard"}
ARM_WORDS = {"picard_net": "Picard + NN2 (Picard-target net in the loop)",
             "newton_net": "Picard + NN2 (Newton-target net in the loop)",
             "picard_loop1": "Picard + NN2 (in-loop retrained Picard-target net, no slab, in the loop)",
             "picard_rtA": "Picard + NN2 retrained on new data (same inputs, loss and size)",
             "picard_rtB": "Picard + NN2 retrained on new data with new inputs",
             "picard_rtC": "Picard + NN2 retrained on new data with new inputs and a loss weighted toward pass 0 and high q",
             "picard_anderson": "Picard + classical Anderson acceleration (no net; depth 3, mixing 1)"}
# 3-D NN2 retrain (spec experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1, items 8 and 10): the new arms are LIGHT arms only
# (their own march, the completed step as paid, as the old picard_net arm of job 27483236); the Anderson arm runs the g7
# scheme with no net and rhem3 pass_accel 'anderson' (--net none).  Every other arm: scheme options exactly as before.
LIGHT_ONLY_ARMS = ("picard_rtA", "picard_rtB", "picard_rtC", "picard_anderson")
ARM_OPTS = {"picard_anderson": dict(pass_accel="anderson", aa_depth=3, aa_mix=1.0)}
NO_NET_ARMS = ("picard_anderson",)
_SCHEME_OPTS = {}                       # the measured arm's extra scheme options (set by measure; {} = as before)
# ---- the high-q measurement (spec experiments/S5_3d/spec/COST_3D_highq_measure_spec.md v1, 31 Oct)
# The 3-D NN1 cell rule (Sanaa 30 Oct; ml3d/g7/nn1u_data.py:5-16, 66-67, 96-138 on branch nn1u-3d-20261030, commit 0b61de15):
#   q > 1 : the fraction of the cell's formula steps with an attempt rejected for rate > 1 (rate > 1, non-finite rate,
#           learned-start rate fallback; rate_reject below) is >= HQ_Q_FRAC;
#   CFL > 1: the DESIGN CFL > 1.  A test case has no design rung value (families.CFL_RUNGS are the family points'), so the
#           test cases use the HOT rule of nn1u_data.cfl_gt1: the acoustic CFL at t = 0, dt max(|v| + c) / min dx
#           (s5_run.py:458, nnj.acfl) > HQ_CFL_TOL.
HQ_Q_FRAC, HQ_CFL_TOL = 0.10, 1.01
HQ_SOURCE = ("plain g7 runs of nn12_job/run_20261026 json/cells/base/<case>_M<M>.json (nnj eval path: rules g7 + warm start "
             "on, the nnj EVAL_M rungs and EVAL_CEND windows), steps_log; the hot bump from cost_like_1d/run_reuse "
             "json/cells/base (c3d_gaps g7eval base, cam LADDER, s5_run window)")
# PRE-REGISTERED (31 Oct, before any measurement): every (case, dt) of the scope WITHOUT slab (H1, Q1a, HOT, TGVL, KHr at
# 64^3, UPWIND5) that the rule selects on the measured plain g7 runs.  n_rate = steps with a rate > 1 rejection, n = formula
# steps, acfl = acoustic CFL at u_0.  Not selected (all q 0 %, CFL <= 0.77): H1 7 rungs, Q1a 6, HOT 4, KHr M 2.5 / 5 / 10 /
# 15 (M 15: 0 of 24, one sub-step fallback for another reason), TGVL M 2.5 / 5 / 10 / 20.
HQ_CELLS = (
    dict(cell="hq:KHr_64:20", n_rate=17, n=17, acfl=0.978),
    dict(cell="hq:KHr_64:25", n_rate=13, n=13, acfl=1.223),
    dict(cell="hq:KHr_64:30", n_rate=10, n=10, acfl=1.505),
    dict(cell="hq:KHr_64:40", n_rate=7, n=7, acfl=1.957),
    dict(cell="hq:TGVL_64:25", n_rate=13, n=13, acfl=0.882),
    dict(cell="hq:TGVL_64:30", n_rate=10, n=10, acfl=1.086),
    dict(cell="hq:TGVL_64:40", n_rate=7, n=7, acfl=1.412),
    dict(cell="hq:TGVL_64:50", n_rate=5, n=5, acfl=1.765),
)
REPLAY_WARM, REPLAY_REPS = 1, 3        # the completed-step wall: 1 warm-up + median of 3 replays of the production step
REPLAY_MATCH = 1e-12                   # the counted replay's end state vs the recorded one, relative to 1 + |u|
NNJ = os.path.join(S5, "nn12_job", "code", "nnj.py")
# the 3-D test-case dt rungs (cam.py LADDER, multiples of h_RK3; reported as ABSOLUTE dt) and windows (s5_run CASES cend)
LADDER = {"TGVL_64": [2.5, 5, 10, 20], "KHr_64": [2.5, 5, 10, 20], "SLABprm_64": [2.5, 5, 10, 20],
          "H1_64": [28.25, 56.5, 113, 226], "Q1a_64": [16.75, 33.5, 67, 134], "HOT_64": [50, 100, 200, 400],
          "TGV16": [4, 2]}
SCOPE = ("H1_64", "Q1a_64", "HOT_64", "TGVL_64", "KHr_64", "SLABprm_64")
COMPETITORS = {
    "rk3": dict(words="RK3 (explicit SSP Runge-Kutta 3, Shu-Osher form)", file="integrators/baseline/rk3.py",
                step="3 f, 5 axpy, 2 scale per step (rk3.count_step); one jitted step", run=True),
    "ark3": dict(words="ARK3 (ARS(3,4,3) IMEX, heat term linearly implicit at L(u_n))", file="integrators/baseline/ark3.py",
                 step="4 f, 1 L form, 8 L applications, 3 real shifted solves (+ their GMRES iterations) per step",
                 run=False, note="NOT TO RUN on ORCD until Sanaa rules (earlier ruling: no ARK3 on ORCD)"),
    "strang": dict(words="corrected Strang split (conduction SDIRK2 dt/2, flow RK3 on f - f_heat, conduction dt/2)",
                   file="integrators/baseline/strang.py + integrators/rhs/jaxfluids_split.py",
                   step="per acoustic sub-step: 3 (f - f_heat) + 2 x 2 SDIRK2 stages (<= pic_max Picard updates, "
                        "Jacobi-CG each)", run=False,
                   note="no costing path: its adapter runs E31-only uncounted kernels (cx.ops RC / RG, e8_scheme); needs "
                        "a ruling and a ledger port"),
    "sbdf2": dict(words="SBDF2 (2nd-order semi-implicit BDF)", file="integrators/baseline/sbdf2.py",
                  step="1 real shifted solve + 2 L applications per step", run=False,
                  note="not a comparator: the RETIRED E-form predictor (its docstring: not part of the W-form scheme)"),
    "enright2": dict(words="Enright k = 2 second-derivative multistep, dense Newton", file="integrators/baseline/enright2.py",
                     step="per Newton iteration: assembled dense Jacobian + Hessian columns + dense solve", run=False,
                     note="1-D laptop check only: dense Newton on 5 N^3 unknowns is not feasible in 3-D"),
}


class Refused(Exception):
    pass


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(msg):
    print("[c3d %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _worst(a, b):
    """the running maximum of a check's error with NaN safety (L016): a non-finite value makes the result inf (the check
    fails), never a silent max(0.0, nan) = 0.0"""
    if not _fin(b) or not _fin(a):
        return float("inf")
    return max(float(a), float(b))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)                       # 'nan' / 'inf': json.dump would write NaN (not JSON); read back by unfloat
    return o


def unfloat(o):
    if isinstance(o, dict):
        return {k: unfloat(v) for k, v in o.items()}
    if isinstance(o, list):
        return [unfloat(v) for v in o]
    if o in ("nan", "inf", "-inf"):
        return float(o)
    return o


def dump(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(jsonable(obj), fh, indent=1)
    os.replace(tmp, p)


def load(p):
    with open(p) as fh:
        return unfloat(json.load(fh))


def ck(counts):
    """{(comp, key): n} -> json-safe {'comp|key': n} (1-D breakeven_job.ck)"""
    return {"%s|%s" % (c, k): int(n) for (c, k), n in counts.items() if n}


def unck(d):
    return {tuple(k.split("|", 1)): int(n) for k, n in d.items()}


def add(a, b):
    out = dict(a)
    for k, n in b.items():
        out[k] = out.get(k, 0) + n
    return out


def relabel_key(counts, key, comp):
    """every charge of `key` moved to component `comp` (same totals)"""
    out = {}
    for (c, k), n in counts.items():
        kk = (comp, k) if k == key else (c, k)
        out[kk] = out.get(kk, 0) + n
    return out


def relabel_comp_key(counts, src_comp, prefix, comp):
    """the charges of component src_comp whose key starts with prefix moved to component comp"""
    out = {}
    for (c, k), n in counts.items():
        kk = (comp, k) if (c == src_comp and str(k).startswith(prefix)) else (c, k)
        out[kk] = out.get(kk, 0) + n
    return out


def steps_of(n_steps):
    """1-D breakeven_job.steps_of: STEPS_PER_CELL steps at linspace(0, S - 1), unique"""
    if n_steps <= 0:
        return []
    return sorted({int(round(x)) for x in np.linspace(0, n_steps - 1, min(STEPS_PER_CELL, n_steps))})


def same_start(starts):
    """1-D breakeven_job.same_start: per start the index of the first earlier bit-identical start, else None"""
    out = []
    for i, (_, v) in enumerate(starts):
        out.append(next((j for j in range(i) if np.array_equal(np.asarray(starts[j][1]), np.asarray(v))), None))
    return out


def cost_at_ladder(rows, target):
    """the 1-D production cost_at (benchmark/cost.py:108-125) on a competitor ladder [dict(err, cost, stable, dt)]: the
    cheapest stable run meeting the target, capped by the log-log interpolation at the first crossing; returns
    (cost or nan, how)"""
    st = sorted([r for r in rows if r.get("stable") and _fin(r.get("err")) and r["err"] > 0], key=lambda r: r["dt"],
                reverse=True)
    if not st:
        return float("nan"), "unstable"
    if not all(_fin(r.get("cost")) and r["cost"] > 0 for r in st):
        return float("nan"), "invalid"
    met = [r["cost"] for r in st if r["err"] <= target]
    if st[0]["err"] <= target:
        v = min(met)
        return v, ("stability-limited" if v == st[0]["cost"] else "interp")
    for a, b in zip(st[:-1], st[1:]):
        if a["err"] > target >= b["err"]:
            la, lb = math.log(a["err"]), math.log(b["err"])
            w = (la - math.log(target)) / (la - lb)
            v = math.exp((1 - w) * math.log(a["cost"]) + w * math.log(b["cost"]))
            return (min(v, min(met)) if met else v), "interp"
    return float("nan"), "not reached"


def q_map_of(attempts):
    """1-D breakeven_job.q_values on the 3-D pass logs: q_map = median over main-step attempts of the median over passes
    k >= 1 of rho_d = |d_k| / |d_{k-1}| (plain Picard: D = d); finite values only (L016)"""
    meds, allr = [], []
    for d in attempts:
        r = [d[k] / d[k - 1] for k in range(1, len(d)) if _fin(d[k]) and _fin(d[k - 1]) and d[k - 1] > 0]
        r = [x for x in r if _fin(x)]
        if r:
            meds.append(float(np.median(r)))
            allr += r
    return (float(np.median(meds)) if meds else float("nan"), max(allr) if allr else float("nan"), len(attempts))


def select_rule(cnt, qmap):
    """1-D breakeven_job.select_rule on the 3-D counters (n_reject_rate_gt1, n_reject_cap = the 60-pass cap)"""
    why = []
    if cnt.get("n_reject_rate_gt1", 0) > 0:
        why.append("pass rate > 1 rejected %d attempt(s)" % cnt["n_reject_rate_gt1"])
    if cnt.get("n_reject_cap", 0) > 0:
        why.append("60-pass cap rejected %d attempt(s)" % cnt["n_reject_cap"])
    if _fin(qmap) and qmap >= Q_SELECT:
        why.append("q_map %.3f >= %s" % (qmap, Q_SELECT))
    return why


# the ruled reject kinds of the NN1 rule, exact (nn1u_data.py:71-72, branch nn1u-3d-20261030 0b61de15)
REJ_PASS = ("rate_gt1", "rate_nonfinite", "rate_fallback_to_rational")
REJ_FB = ("(rate_gt1", "rate_gt1 at pass", "(_PredFallback)", "(rate_nonfinite", "rate_nonfinite at pass")


def rate_reject(r):
    """True when the formula step had an attempt rejected for rate > 1: nn1u_data._rate_reject (nn1u_data.py:96-109,
    copied; the rhem3 step record: rec['g7']['attempts'][..]['passes'][..]['reject'], or for a sub-step fallback the
    last attempt's reason / pass rates, rhem3.py:1476-1478, :1516-1517)"""
    if r.get("kind") == "three_step_substep_fallback":
        if any(k in str(r.get("attempt_reason")) for k in REJ_FB):
            return True
        rr = [x for x in (r.get("attempt_rates") or [])[1:] if x is not None]
        return any((not math.isfinite(float(x))) or float(x) > 1.0 for x in rr)
    return any((p or {}).get("reject") in REJ_PASS for a in ((r.get("g7") or {}).get("attempts") or [])
               for p in ((a or {}).get("passes") or []))


def nn1_rule(kind, n_rate, n_steps, acfl, rung_value=None, family=None):
    """the 3-D NN1 cell rule (nn1u_data.q_gt1 / cfl_gt1): dict(q_frac, q_sel, cfl_sel, high_q, why); acfl = the acoustic
    CFL at t = 0; family points other than HOT use the design rung value"""
    qf = (n_rate / n_steps) if n_steps else float("nan")
    q_sel = bool(_fin(qf) and qf >= HQ_Q_FRAC)
    if kind == "fam" and family != "HOT":
        cfl_sel = bool(rung_value is not None and float(rung_value) > 1.0)
    else:
        cfl_sel = bool(acfl is not None and _fin(acfl) and float(acfl) > HQ_CFL_TOL)
    why = (["rate > 1 rejections in %d of %d steps (%.0f %% >= %.0f %%)" % (n_rate, n_steps, 100 * qf, 100 * HQ_Q_FRAC)]
           if q_sel else []) + (["design CFL %.3f > %s" % (float(acfl) if acfl is not None else float("nan"), HQ_CFL_TOL)]
                                if cfl_sel else [])
    return dict(q_frac=qf, n_rate_reject=int(n_rate), n_steps=int(n_steps), q_sel=q_sel, cfl_sel=cfl_sel,
                high_q=bool(q_sel or cfl_sel), why=why)


def nnj_literal(name):
    """a module-level literal of nn12_job/code/nnj.py (EVAL_M, EVAL_CEND) read WITHOUT importing it (nnj asserts jax is
    not imported yet): the nnj eval rungs / windows are reused, never re-typed.  nnj's laptop-only NNJ_WIRING overrides
    (never set on ORCD) are not applied here"""
    import ast
    with open(NNJ, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError("%s not in %s" % (name, NNJ))


def hq_listed(cell):
    return next((c for c in HQ_CELLS if c["cell"] == cell), None)


# ------------------------------------------------------------------------------------------------ cells
def parse_cell(cell):
    kind, case, rung = cell.split(":")
    if kind not in ("e31", "hq", "fam", "toy"):
        raise ValueError("cell %r: kind e31 | hq | fam | toy" % cell)
    return kind, case, rung


def cell_tag(cell):
    return cell.replace(":", "__")


def cells(which="default"):
    """the cell list.  scope = the six 64^3 test cases x their LADDER rungs; val / train = the g7 family points of the
    in-loop jobs x r0..r2 (the val points are out of sample for every net; the train points are the nets' own); default
    = scope + val; smoke = the 16^3 laptop-wiring Taylor-Green (CPU smoke on ORCD)"""
    out = []
    if which in ("scope", "default", "all"):
        out += ["e31:%s:%d" % (c, i) for c in SCOPE for i in range(len(LADDER[c]))]
    if which in ("val", "default", "all", "train"):
        from ml3d.g7 import families as Fm
        sps = {"val": ("val",), "default": ("val",), "all": ("val", "train"), "train": ("train",)}[which]
        for sp in sps:
            for pid, _fam, _p in Fm.points(sp):
                out += ["fam:%s:%s" % (pid, r) for r in ("r0", "r1", "r2")]
    if which == "smoke":
        out = ["e31:TGV16:0"]
    if which == "highq":                                 # the pre-registered high-q cells (HQ_CELLS)
        out = [c["cell"] for c in HQ_CELLS]
    return out


# ------------------------------------------------------------------------------------------------ contexts
def context(cell, root):
    """dict(kind, case, prob, fields, u0, t0, dt, Nt, T, h_rk3, N, words, info) of one cell (one per process)"""
    kind, case, rung = parse_cell(cell)
    if kind in ("e31", "hq"):
        # e31: the cam LADDER rung, the s5_run window; hq: M = dt / h_RK3 of the nnj eval rung (nnj EVAL_M) on the nnj
        # eval window (EVAL_CEND, as nnj.case_of sets it), i.e. exactly the plain g7 runs the high-q rule was read from
        from ml3d.fields3d import Fields
        C = S5R.Case(case, refs=False)
        if kind == "hq":
            cend = nnj_literal("EVAL_CEND").get(case)
            if cend is not None:
                C.spec = dict(C.spec, cend=float(cend))
            M = float(rung.replace("p", "."))
        else:
            M = float(LADDER[case][int(rung)])
        Nt, dt, Meff = S5R.rung(C, M, 3)
        fields = Fields.from_context(C.cx, C.prob.w)
        acfl = float(C.smax(C.u0)) * float(dt) / min(C.dx)   # s5_run.py:458 (nnj.acfl at u_0)
        return dict(kind=kind, case=case, prob=C.prob, fields=fields, u0=C.u0, t0=float(C.t0), dt=float(dt), Nt=int(Nt),
                    T=float(C.t0 + Nt * dt), h_rk3=float(C.h), N=int(C.u0.shape[-1]), words=S5R.CASES[case]["name"],
                    acfl_u0=acfl, rung_value=None, family=None,
                    info=dict(C.info, M_design=M, M_eff=Meff, cend=float(C.spec["cend"]), acoustic_cfl_u0=acfl,
                              context="s5_run.Case (refs off: own per-step reference)%s" % (
                                  "; window = nnj EVAL_CEND" if kind == "hq" else "")))
    if kind == "fam":
        from ml3d.g7 import data as D
        X = D.make_case(case, root)
        R = X["plan"]["rungs"][int(rung[1:])]
        Nt, dt = int(R["Nt"]), float(R["dt"])
        return dict(kind=kind, case=case, prob=X["prob"], fields=X["fields"], u0=X["u0"], t0=float(X["t0"]), dt=dt,
                    Nt=Nt, T=float(X["t0"] + Nt * dt), h_rk3=float(X["h_rk3"]), N=int(X["u0"].shape[-1]),
                    words="%s point %s" % (X["family"], case), acfl_u0=R.get("acoustic_cfl"),
                    rung_value=R.get("rung_value"), family=X["family"], info=dict(X["info"], rung=R))
    from ml3d.toy3d import ToyProb3D
    tw = json.loads(os.environ.get("C3D_TOY", "{}"))
    P = ToyProb3D(N=int(tw.get("N", 4)), kappa0=float(tw.get("kappa0", 0.05)))
    h = float(P.h_explicit())
    mult = float(tw.get("M", [3.0])[int(rung)])
    Nt = int(tw.get("Nt", 7))
    return dict(kind=kind, case=case, prob=P, fields=P.fields(), u0=P.u0, t0=0.0, dt=mult * h, Nt=Nt, T=Nt * mult * h,
                h_rk3=h, N=int(P.N), words="toy %s" % case, acfl_u0=None, rung_value=None, family=None,
                info=dict(source="ml3d/toy3d.py", M=mult))


def make_scheme(cx, net, recorder=None, fields=True, substep_net="off", fallback_schedule="ramp", piece_start="auto"):
    """the g7 scheme (rhem3 rules 'g7', the adopted 1-D scheme; = ml3d/g7/data.scheme(..., 'g7')); substep_net 'on' = the
    fallback study's switch A (rhem3 OPTIONS['substep_net']; 'off' builds the scheme exactly as before)"""
    from integrators.scheme import rhem3 as R3
    kw = dict(_SCHEME_OPTS)                              # the measured arm's extra options (n2rt arms; {} = as before)
    if substep_net != "off":
        kw["substep_net"] = substep_net
    if fallback_schedule != "ramp":                      # ARK3 comparator spec v2 1b: 'halves' (default 'ramp' = as before)
        kw["fallback_schedule"] = fallback_schedule
    if piece_start != "auto":                            # S1 / S2 starts of the halves (default 'auto' = as before)
        kw["piece_start"] = piece_start
    sch = R3.RHEM3(cx["prob"], fields=cx["fields"] if fields else None, pass_net=net, rules="g7", **kw)
    sch.data_recorder = recorder
    return sch


def is_x_net(net):
    """a pass net with the arm-B inputs of the 3-D NN2 retrain (ml3d/g7/features.pass_channels_x)"""
    from ml3d.g7 import features as g7f
    return net is not None and (net.meta or {}).get("features_version") == g7f.FEATURES_VERSION_X


def feat_build(net, d, u, un, kap, fl, h, xp):
    """the run-time channel build of this net (rhem3._nn2_corr's builder, the same arguments), its channels only: the g7
    23-channel build, or for an arm-B net the 35-channel build (pass 1, previous update = d)"""
    from ml3d.g7 import features as g7f
    if is_x_net(net):
        return g7f.pass_channels_x(d, d, u, un, kap, fl.g, h, fl.dx, consts=net.meta.get("consts"), rate=0.5, D_prev=d,
                                   D_known=True, k=1, aux=net.meta.get("aux_consts"), xp=xp)[0]
    return g7f.pass_channels(d, d, u, un, kap, fl.g, h, fl.dx, consts=net.meta.get("consts"), rate=0.5, xp=xp)[0]


def load_net(d, expect_sha=None):
    """(net, info) from a g7 model folder: manifest complete, the weights' sha256 (prefix match with expect_sha)"""
    from ml3d.g7 import models as Mo
    m = Mo.load_manifest(d)
    if m.get("complete") is not True:
        raise Refused("%s: not a complete trained model" % d)
    with open(os.path.join(d, "weights.pkl"), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    if expect_sha and not sha.startswith(expect_sha):
        raise Refused("%s: weights sha256 %s, expected %s" % (d, sha, expect_sha))
    net = Mo.load_net(d)
    tanh = int(sum(c for (_a, c, _x) in net.spec[:-1]))
    return net, dict(dir=os.path.abspath(d), name=m.get("name"), variant=m.get("variant"), sha256=sha,
                     macs_per_point=int(m["macs_per_point"]), tanh_per_point=tanh, loop=m.get("loop"),
                     features_version=m.get("features_version"))


# ------------------------------------------------------------------------------------------------ the step grab
class Grab:
    """the scheme's data sink (record only; the numerics never read it).  Keeps, on the formula steps in `sel`, every
    pass row of every attempt (iterate u_k, d_k, the pass log entry); with scalars_only, the |d_k| of every attempt
    of every formula step (the select stage's q_map).  Protocol of ml3d/g7/data.Recorder (begin / row / end, rejected,
    sub_*); cur = the formula step in progress (set by the march callbacks)."""

    def __init__(self, sel=(), scalars_only=False):
        self.sel, self.scalars_only = set(sel), bool(scalars_only)
        self.cur = -1
        self.att = None
        self.attempts = []
        self.d_logs = []

    def keep(self):
        return self.cur >= 0 and (self.scalars_only or self.cur in self.sel)

    def begin(self, attempt, u0=None):
        if self.att is not None:
            self.att.update(accepted=False, reason=self.att.get("reason") or "attempt cut (exception)")
            self._close()
        if self.keep():
            self.att = dict(attempt=attempt, u0=u0, rows=[], accepted=None, reason=None)

    def row(self, r):
        if self.att is None:
            return
        ent = r.get("ent") or {}
        if self.scalars_only:
            self.att["rows"].append(dict(k=int(r["k"]), ent=ent))
        else:
            self.att["rows"].append(dict(k=int(r["k"]), u=r["u"], dup=r["dup"], q_in=r.get("q_in"), ent=ent,
                                         net_on=int(r.get("net_on", 0)), Lfresh=int(r.get("Lfresh", 1))))

    def end(self, accepted, reason):
        if self.att is not None:
            self.att.update(accepted=bool(accepted), reason=str(reason))
            self._close()

    def _close(self):
        a, self.att = self.att, None
        if self.scalars_only:
            self.d_logs.append([float(e["ent"].get("d", float("nan"))) for e in a["rows"]])
        self.attempts.append(a)

    def rejected(self, rows, reason):
        pass

    def sub_begin(self, *a):
        pass

    def sub_row(self, r):
        pass

    def sub_end(self, *a):
        pass

    def take_step(self):
        if self.att is not None:
            self.att.update(accepted=False, reason="attempt cut")
            self._close()
        a, self.attempts = self.attempts, []
        return a


def march_with(cx, sch, grab, on_formula):
    """the g7 run of the cell (march3, start 'ramp1d', the data lane's start) with the grab; on_formula(i, S_hist, S_new,
    srec, attempts) after every formula step i"""
    from integrators.scheme import march3 as M3
    prob = cx["prob"]
    box = {"S": None}

    def on_start(S, recs):
        box["S"] = S
        grab.cur = 0
        if hasattr(prob, "take"):
            prob.take()

    def on_step(S, srec, u_prev):
        att = grab.take_step()
        on_formula(grab.cur, box["S"], S, srec, att)
        box["S"] = S
        grab.cur += 1
        if hasattr(prob, "take"):
            prob.take()

    return M3.march(sch, cx["u0"], cx["t0"], cx["dt"], cx["T"], start="ramp1d", on_start=on_start, on_step=on_step)


# ------------------------------------------------------------------------------------------------ select
def select(a):
    p = os.path.join(a.out, "json", CAMPAIGN, "select", cell_tag(a.cell) + ".json")
    if os.path.exists(p):
        say("select %s: SKIP (done)" % a.cell)
        return 0
    t0 = time.time()
    cx = context(a.cell, setup_root(a.out))
    grab = Grab(scalars_only=True)
    sch = make_scheme(cx, None, grab, fields=False)
    steps = []                                           # per formula step: (kind, rate > 1 rejection) for the NN1 rule

    def on_formula(i, S_hist, S_new, srec, att):
        steps.append(dict(i=int(i), t=float(S_new["t"]), kind=srec.get("kind"), rate_reject=bool(rate_reject(srec))))
    res = march_with(cx, sch, grab, on_formula)
    qm, rmax, natt = q_map_of(grab.d_logs)
    cnt = {k: int(v) for k, v in sch.cnt.d.items() if isinstance(v, (int, float))}
    why = select_rule(cnt, qm)
    st3 = [x for x in steps if x["kind"] in ("three_step", "three_step_substep_fallback")]
    nn1 = nn1_rule(cx["kind"], sum(1 for x in st3 if x["rate_reject"]), len(st3), cx.get("acfl_u0"),
                   cx.get("rung_value"), cx.get("family"))
    listed = hq_listed(a.cell)
    if cx["kind"] == "hq":                               # the high-q study: the NN1 rule (spec section 2); 1-D rule kept apart
        high_q, why_used, rule_used = nn1["high_q"], nn1["why"], "nn1"
    else:
        high_q, why_used, rule_used = bool(why), why, "1d"
    out = dict(cell=a.cell, case=cx["case"], dt=cx["dt"], Nt=cx["Nt"], T=cx["T"], h_rk3=cx["h_rk3"], words=cx["words"],
               status=res["status"], fail_reason=res.get("fail_reason"), q_map=qm, rho_max=rmax, n_attempts=natt,
               high_q=bool(high_q), why=why_used, rule_used=rule_used, high_q_1d_rule=bool(why), why_1d_rule=why,
               nn1_rule=nn1, acoustic_cfl_u0=cx.get("acfl_u0"), per_step=steps,
               n_fallback=sum(1 for x in st3 if x["kind"] == "three_step_substep_fallback"),
               pre_registered=listed, pre_registered_confirmed=(None if listed is None else bool(
                   nn1["high_q"] and nn1["n_steps"] == listed["n"])),
               nn1_rule_text="q > 1: rate > 1 rejections in >= %g of the formula steps (nn1u_data._rate_reject kinds); CFL "
                             "> 1: design CFL > 1 (test cases and HOT: acoustic CFL at u_0 > %g; other family points: "
                             "rung value > 1)" % (HQ_Q_FRAC, HQ_CFL_TOL),
               counters={k: cnt.get(k, 0) for k in (
                   "n_reject_rate_gt1", "n_reject_cap", "n_reject_slow", "n_subfb", "n_pass", "n_retry",
                   "n_first_step_reject", "n_reject_nonfinite_rate")},
               rule="HIGH-q iff n_reject_rate_gt1 > 0 or n_reject_cap > 0 or q_map >= %s (1-D select rule, pre-registered "
                    "29 Oct); q_map = median over formula attempts of the median over passes k >= 1 of |d_k| / |d_(k-1)| "
                    "(plain Picard, rules g7)" % Q_SELECT,
               host=socket.gethostname(), utc=utc(), wall_s=time.time() - t0, info=cx["info"])
    dump(p, out)
    say("select %s: q_map %.3f, rule %s high-q %s (%s); NN1 rule: rate > 1 in %d / %d steps, acoustic CFL u_0 %s; "
        "pre-registered %s, confirmed %s; %.0f s" % (
            a.cell, qm, rule_used, bool(high_q), "; ".join(why_used) or "-", nn1["n_rate_reject"], nn1["n_steps"],
            ("%.3f" % cx["acfl_u0"]) if _fin(cx.get("acfl_u0")) else "n/a", listed is not None,
            out["pre_registered_confirmed"], time.time() - t0))
    return 0


def setup_root(out):
    return os.path.join(out, "work", "setup")


# ------------------------------------------------------------------------------------------------ timing
def _block(x):
    from integrators.tools import ledger3d as LG
    return LG.block(x)


def wall_median(fn, warm=None, reps=None):
    """(median s, all timings, cold s): the first call timed apart (cold: compile when it is the first of its shapes),
    warm - 1 further warm-up calls, then reps device-synchronised timings (defaults WALL_WARM, WALL_REPS, read at call)"""
    warm = WALL_WARM if warm is None else warm
    reps = WALL_REPS if reps is None else reps
    t0 = time.perf_counter()
    _block(fn())
    cold = time.perf_counter() - t0
    for _ in range(max(0, warm - 1)):
        _block(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _block(fn())
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), ts, cold


def device():
    try:
        import jax
        d = jax.devices()[0]
        return "%s:%s" % (d.platform, getattr(d, "device_kind", "?"))
    except Exception:                                    # noqa: BLE001
        return "?"


# ------------------------------------------------------------------------------------------------ the counted passes
class Counter:
    """per-pass / per-iteration counts on the private scheme's ledger, the cost convention's components:
    'pass' / 'netpass' / 'newton' / 'gmres' / 'einv' kept, 'feat' excluded (feature builds, incl. the kappa field the
    net's channels need: 1-D evaluates it inside the builder), 'bk' excluded (stop / rate-test norms and secants)"""

    def __init__(self, sch):
        self.sch, self.led = sch, sch.led
        from integrators.tools import ledger3d as LG
        self.LG = LG

    def diff(self, fn, comp):
        s0 = self.led.snapshot()
        with self.led.component(comp):
            out = fn()
        return out, self.led.diff(s0)


def picard_pass(msch, CT, setup, G, u, n, count=True):
    """one plain Picard pass u -> u + d, d = Phi_{L(u)}(u) - u, with the production charges of a pass with no net
    (rhem3 _passes_g7 + _step_body G): setup(u) [L form + Horner r] + G(u) [f, jv, E^-1 action] + G's 3 axpy (the
    production G charges them, hist_ops' G does not) + scale (d = -g) + axpy + vop (the update); bookkeeping |d|.
    Returns (u_next, d, counts)."""
    def body():
        dd = setup(u)
        g, fu = G(u, dd)
        return g
    if not count:
        g = body()
        d = -1.0 * g
        return u + d, d, {}
    g, c = CT.diff(body, "pass")
    d = -1.0 * g
    # the charges the production pass makes outside hist_ops (added to the count set, not to the ledger)
    c = add(c, {("pass", CT.LG.vkey("axpy", n)): 4, ("pass", CT.LG.vkey("scale", n)): 1,
                ("pass", CT.LG.vkey("vop", n)): 1, ("bk", CT.LG.vkey("norm", n)): 1})
    return u + d, d, c


def net_extra(msch, CT, d, d_prev, u, un, h, q_in, n):
    """the production net pass on top of a plain pass (rhem3 _passes_g7 net branch + _nn2_corr): kappa(u) + the feature
    build (both EXCLUDED: 'feat'), the net forward + scale (kept), D = d + c (axpy, kept); bookkeeping |c|, |D|.
    Returns (correction, counts)."""
    corr, c = CT.diff(lambda: msch._nn2_corr(d, d_prev, u, un, h, q_in), "netpass")
    c = relabel_key(c, "kappa", "feat")
    c = add(c, {("netpass", CT.LG.vkey("axpy", n)): 1, ("bk", CT.LG.vkey("norm", n)): 2})
    return corr, c


def gate_secant(n):
    """bookkeeping of a pass that follows a net pass: the gate secant |d_k - d_(k-1) + D_(k-1)| / |D_(k-1)| (rhem3
    _passes_g7: 2 axpy, 2 norms), computed whether or not this pass calls the net"""
    from integrators.tools import ledger3d as LG
    return {("bk", LG.vkey("axpy", n)): 2, ("bk", LG.vkey("norm", n)): 2}


def newton_instrumented(msch, S, h, u0, light=False):
    """rhem3.fixed_point_full_nk(S, h, u0) (data-lane settings: tol data.NK_TOL, maxit data.NK_MAXIT, GMRES rtol 1e-8,
    gmres_max data.NEWTON_GMRES_MAX) run ONCE with listeners on pass_map_full, its operator A and gmres: the arithmetic
    is untouched (the wrappers call the originals).  Marks = the END of every pass_map_full call (device-synced): c_N0 =
    start .. end of the first (the residual at u_0); iteration j = end of pass_map_full(u_j) .. end of pass_map_full(u_(j+1))
    = GMRES (every Krylov vector one A(v)) + the update + the residual at u_(j+1) (the convergence test of the next
    iterate: the step's own work, as 1-D's line-search evaluations).  Charges ADDED for the vector algebra of
    pass_map_full / A that the code does not charge (as 1-D added nk_root's numpy ops; per call, from the code lines):
      pass_map_full: (K_r + K_H) axpy (the two uncharged Horner stage loops `h L out + c`), 1 axpy (y = r + H),
                     polecomb (scale + vop + axpy, as einv charges it), 1 axpy (d = Phi - u)
      A(v):          1 axpy (Jf_dot = hv + jv), 2 K_H axpy (dual stages of H: Lo + dL, h Lo + c), K_r axpy + K_r scale
                     (dual stages of r: Lo + dL, h Lo), 1 axpy (y_dot + ..), 2 axpy (the two solve right sides), polecomb
                     (scale + vop + axpy), 1 axpy (v - ..); and one more dL_apply for the complex w2 (_dLv evaluates its
                     real and imaginary parts: two real evaluations, the atomic key charges one)
      the update u + x: 1 axpy per iteration (fixed_point_full_nk adds it uncharged)
    the stop norms |d|, |u| of fixed_point_full_nk are booked as bookkeeping ('bk').
    light=True (the wall repeats): clock only, no ledger snapshots.  Returns dict(u, info, iterates, c0, per, trail, t0,
    tper, res)."""
    from ml3d.g7 import data as D
    from integrators.scheme.rhem3 import HEM3
    from integrators.tools import ledger3d as LG
    led = msch.led
    n = int(u0.size)
    xp = msch.p.xp
    K_r = max(len(HEM3["P"]), len(HEM3["EW0"]) + 1, len(HEM3["EWm1"]) + 1, len(HEM3["EWm2"]) + 1) - 1
    K_H = max(len(HEM3["EW1"]) + 1, len(HEM3["EWd"]) + 1) - 1
    marks, iters, res = [], [], []
    o_pm, o_gm, o_dl = msch.pass_map_full, msch.gmres, msch._dLv

    def V(kind, k=1):
        if not light and k:
            led.charge(LG.vkey(kind, n), int(k))

    def dl(u, v, w):
        out = o_dl(u, v, w)
        if not light and bool(xp.iscomplexobj(w)):
            led.charge("dL_apply", 1)
        return out

    def pm(S_, h_, u):
        Phi, d, A = o_pm(S_, h_, u)
        V("axpy", K_r + K_H + 2)
        V("scale")
        V("vop")
        V("axpy")
        _block(d)
        iters.append(u)
        res.append(float(msch.prob_raw.norm(d)) / (1.0 + float(msch.prob_raw.norm(u))))
        marks.append((time.perf_counter(), None if light else led.snapshot()))

        def Aw(v, dl_=True):
            out = A(v, dl_)
            V("axpy", 1 + 2 * K_H + K_r + 1 + 2 + 1 + 1)
            V("scale", K_r + 1)
            V("vop")
            return out
        return Phi, d, Aw

    def gm(Aop, b, rtol):
        x, gi = o_gm(Aop, b, rtol)
        V("axpy")                                        # the update u + x of fixed_point_full_nk
        return x, gi

    keep = msch.gmres_max
    msch.gmres_max = D.NEWTON_GMRES_MAX
    msch.pass_map_full, msch.gmres, msch._dLv = pm, gm, dl
    s_start = None if light else led.snapshot()
    t_start = time.perf_counter()
    try:
        with led.component("newton"):
            u, info = msch.fixed_point_full_nk(S, h, u0, tol=D.NK_TOL, maxit=D.NK_MAXIT)
        _block(u)
    finally:
        del msch.pass_map_full, msch.gmres, msch._dLv     # the instance attributes go; the class methods are back
        msch.gmres_max = keep
    t_end = time.perf_counter()
    s_end = None if light else led.snapshot()
    pts = [(t_start, s_start)] + marks
    fix = (lambda c: relabel_comp_key(c, "newton", "norm[", "bk")) if not light else (lambda c: c)
    dif = (lambda a, b: {}) if light else (lambda a, b: fix({k: v - a.get(k, 0) for k, v in b.items() if v - a.get(k, 0)}))
    c0 = dif(pts[0][1], pts[1][1]) if len(pts) > 1 else {}
    per = [dif(pts[j][1], pts[j + 1][1]) for j in range(1, len(pts) - 1)]
    tper = [pts[j + 1][0] - pts[j][0] for j in range(1, len(pts) - 1)]
    trail = dif(pts[-1][1], s_end) if not light else {}
    return dict(u=u, info=info, iterates=iters, c0=c0, per=per, trail=trail, t0=(pts[1][0] - pts[0][0]) if len(pts) > 1
                else float("nan"), tper=tper, t_trail=t_end - pts[-1][0], res=res)


# ------------------------------------------------------------------------------------------------ competitors
def rk3_ladder(cx, un, tn, h, uref, norm, enorm):
    """RK3 from u_n over [t_n, t_n + h] for each sub-step multiple M of h_RK3: n_sub = ceil(h / (M h_RK3)); counts
    rk3.count_step per sub-step; wall = the median jitted sub-step x n_sub (compile apart)"""
    import jax
    from integrators.baseline import rk3 as RK
    from integrators.tools import ledger3d as LG
    prob = cx["prob"]
    fz = getattr(prob, "_f", None) or (lambda u: prob.f(u, tn))
    step = RK.make_rk3(fz, jit=jax.jit)
    t0 = time.perf_counter()
    _block(step(un, h / max(1, int(math.ceil(h / (RK3_M[0] * cx["h_rk3"]) - 1e-12)))))
    cold0 = time.perf_counter() - t0                     # the first call of the jitted step: compile + one step
    rows = []
    for M in RK3_M:
        ns = max(1, int(math.ceil(h / (M * cx["h_rk3"]) - 1e-12)))
        hs = h / ns
        led = LG.Ledger()
        u = un
        ok = True
        for _ in range(ns):
            u = step(u, hs)
            RK.count_step(led, int(un.size))
        _block(u)
        ok = bool(np.all(np.isfinite(np.asarray(u))))
        w1, ws, cold = wall_median(lambda: step(un, hs))
        rows.append(dict(method="rk3", M=M, n_sub=ns, dt_sub=hs, dt=hs, stable=ok,
                         err=float(norm(u - uref)) if ok else float("inf"), err_raw=float(enorm(u - uref)) if ok else
                         float("inf"), counts=ck(led.counts), counts_per_step=ck(_per_step(led.counts, ns)),
                         wall_per_step=w1, wall_per_step_all=ws, wall=w1 * ns,
                         compile_s=(max(0.0, cold0 - w1) if M == RK3_M[0] else 0.0)))
    return rows


def _per_step(counts, ns):
    return {k: v // ns for k, v in counts.items()}


def ark3_ladder(cx, un, tn, h, uref, norm, enorm, subs=None):
    """ARK3 (integrators/baseline/ark3.ARK3) from u_n over [t_n, t_n + h] with n_sub in ARK3_SUB (or `subs`: the ARK3
    comparator job's longer ladder); counts = its own ledger; wall = 1 warm-up + median of 3 whole-rung runs (solves are
    data dependent: no per-step wall)"""
    from integrators.baseline import ark3 as A3
    prob = cx["prob"]
    rows = []
    for ns in (ARK3_SUB if subs is None else tuple(int(x) for x in subs)):
        hs = h / ns
        sch = A3.ARK3(prob)
        r = A3.march(sch, un, tn, hs, ns, on_step=lambda k, t, u: prob.take() if hasattr(prob, "take") else None)
        ok = r["status"] == "ok"
        counts = dict(sch.led.counts)

        def again():
            s2 = A3.ARK3(prob)
            return A3.march(s2, un, tn, hs, ns)["u"]
        w1, ws, cold = wall_median(again, reps=3)
        rows.append(dict(method="ark3", n_sub=ns, dt_sub=hs, dt=hs, stable=ok,
                         err=float(norm(r["u"] - uref)) if ok else float("inf"),
                         err_raw=float(enorm(r["u"] - uref)) if ok else float("inf"),
                         counts=ck(counts), wall=w1, wall_all=ws, compile_s=max(0.0, cold - w1), counters=dict(sch.c)))
    return rows


def reference(cx, un, tn, h, norm):
    """u_ref = RK3 from u_n at h_RK3 / REF_SUB (the case's reference rule), and its own error |u_ref - u_ref(h_RK3 /
    REF_CHECK_SUB)|"""
    import jax
    from integrators.baseline import rk3 as RK
    prob = cx["prob"]
    fz = getattr(prob, "_f", None) or (lambda u: prob.f(u, tn))
    step = RK.make_rk3(fz, jit=jax.jit)
    out = {}
    for sub in (REF_SUB, REF_CHECK_SUB):
        ns = max(1, int(math.ceil(sub * h / cx["h_rk3"] - 1e-12)))
        u = un
        for _ in range(ns):
            u = step(u, h / ns)
        out[sub] = (_block(u), ns)
    u4, u8 = out[REF_SUB][0], out[REF_CHECK_SUB][0]
    return u4, dict(rule="RK3 from u_n at h_RK3/%d (%d sub-steps); its own error = |u(h_RK3/%d) - u(h_RK3/%d)| (scheme "
                         "norm)" % (REF_SUB, out[REF_SUB][1], REF_SUB, REF_CHECK_SUB), n_sub=out[REF_SUB][1],
                    n_sub_check=out[REF_CHECK_SUB][1], e_ref_own=float(norm(u4 - u8)))


def step_total(srec):
    """the WHOLE macro step as the recorded run paid it (every attempt, retries, rejected passes and sub-step fallbacks:
    they are paid): the production step ledger (rhem3 rec['ledger'], 'comp|key'), with every kappa charge booked as a
    feature build (the recorder evaluates kappa(u) per pass row, the net pass for its channels: neither is solution work)
    and every norm as bookkeeping (stop / rate tests, guards, the estimate's norm)"""
    led = unck(srec.get("ledger") or {})
    out = {}
    for (c, k), v in led.items():
        cc = "feat" if k == "kappa" else ("bk" if str(k).startswith("norm[") else c)
        out[(cc, k)] = out.get((cc, k), 0) + v
    return ck(out)


# ------------------------------------------------------------------------------------------------ the completed step
# The scheme state a g7 step reads besides S (rhem3.py: _q_meas = the carried pass rate m (1587-1600), _crate_measured (450,
# 1646), the warm-start store _ws (462, used only with warm_start 'on'), the current L / its point, the denominator tag).
HIDDEN = ("_q_meas", "_crate_measured", "_ws", "L", "Lpoint", "_den")


def hidden_of(sch):
    return {k: (dict(getattr(sch, k)) if isinstance(getattr(sch, k, None), dict) else getattr(sch, k, None))
            for k in HIDDEN if hasattr(sch, k)}


def restore_hidden(sch, hid):
    for k, v in (hid or {}).items():
        setattr(sch, k, dict(v) if isinstance(v, dict) else v)


def replay_step(cx, sch, S, h, hid):
    """one production macro step of `sch` from the state S with the recorded scheme state `hid` restored: (S_new, rec) or
    (None, reason) when the step never completes (rhem3 StepFail out of step(): the sub-steps failed too, the run fails;
    march3 rules g7: no halving).  The problem's solve log is drained (march3's on_step does the same)."""
    from integrators.scheme import rhem2 as R2
    prob = cx["prob"]
    restore_hidden(sch, hid)
    try:
        S2, rec = sch.step(S, h)
        _block(S2["u"])
        return S2, rec
    except R2.StepFail as ex:
        return None, "StepFail: %s" % ex
    finally:
        if hasattr(prob, "take"):
            prob.take()


DETAIL_COUNTERS = ("n_subfb", "n_first_step_reject", "n_reject_rate_gt1", "n_reject_slow", "n_reject_cap",
                   "n_reject_diverged", "n_reject_nonfinite_rate", "n_retry", "n_retry_ok", "n_predfb", "n_starthalve",
                   "n_Lrefresh_sub", "n_net_pass", "n_pass", "n_rampsteps")


def step_detail(rec, sch):
    """fallback study: what a completed step did, from its rhem3 record (record only): kind, the formula attempts and why
    they were rejected (sub-step fallback: attempt_* fields, rhem3 _step_1d; else rec['g7']['attempts']), the counters of
    DETAIL_COUNTERS, the switch-A counts (rec['substep_net'], 'on' only) and the per-sub-step pass log (sch.sub_log)"""
    g7 = rec.get("g7") or {}
    atts = [dict(attempt=a.get("attempt"), reason=a.get("reason"), npass=len(a.get("passes") or []))
            for a in (g7.get("attempts") or [])]
    return dict(kind=rec.get("kind"), npass=rec.get("npass"), fallback_reason=rec.get("fallback_reason"),
                attempt_npass=rec.get("attempt_npass"), attempt_rates=rec.get("attempt_rates"),
                attempt_reason=rec.get("attempt_reason"), attempt_first=rec.get("attempt_first"), attempts=atts,
                counters={k: rec.get(k) for k in DETAIL_COUNTERS if k in rec}, substep_net=rec.get("substep_net"),
                sub_log=[dict(x) for x in (sch.sub_log or [])],
                # the full-step attempts' pass series (ARK3 comparator spec v2 1b; record only, additive)
                attempt_du=rec.get("attempt_du"), attempt_modes=rec.get("attempt_modes"),
                attempt_Lrefresh_at=rec.get("attempt_Lrefresh_at"),
                attempt_passes=[[{k: ps.get(k) for k in ("k", "d", "D", "c", "q_phi", "q_phi_uncapped", "q_D", "bound",
                                                         "stop", "reject", "net_on")} for ps in (a.get("passes") or [])]
                                for a in (g7.get("attempts") or [])])


def completed_kind(rec):
    """accepted (attempt 0 accepted) | retry (a later attempt of the formula accepted) | fallback (sub-steps)"""
    if rec is None:
        return "never_completed"
    if rec.get("kind") == "three_step_substep_fallback":
        return "fallback"
    att = (rec.get("g7") or {}).get("attempts") or []
    return "accepted" if len(att) <= 1 else "retry"


def completed_step(cx, net, S, h, hid, ustar, uref, norm, enorm, srec=None, S_new=None, substep_net="off", detail=False,
                   fallback_schedule="ramp", pieces=False, piece_start="auto", keep_iterates=False):
    """the step AS PAID, completed (spec section 3): the production g7 step (net = None: plain Picard) replayed from the
    recorded state, once COUNTED on a fresh ledger (its rec['ledger'] = the whole step: every attempt, retry, rejected
    pass and sub-step) and timed REPLAY_WARM + median of REPLAY_REPS (device-synced; the first call's excess = compile,
    apart); no data recorder (production wall).  With srec / S_new (the recorded step of this arm) the counted replay is
    checked against the record: end state to REPLAY_MATCH, ledger key by key except 'kappa' (the recorder evaluates kappa
    per pass row; production does not).  Returns dict(kind, counts, wall, wall_all, compile_s, e, e_raw, e_ref, ...).
    Fallback study (spec FALLBACK_STUDY_3D_spec.md v1): substep_net = rhem3's switch A for both the counted and the timed
    replays; detail=True adds out['detail'] (the step record's attempt / rejection fields and counters, the per-sub-step
    pass log rhem3 sub_log); the defaults give exactly the earlier output.
    ARK3 comparator spec v2 1b: fallback_schedule = rhem3's option ('ramp' default | 'halves') for both replays;
    pieces=True adds out['pieces'] = rhem3 piece_log of the counted replay (one entry per sub-step fallback piece: size,
    depth, passes, rates, net passes, ledger 'comp|key', end state u_end -- the caller strips u_end) with each piece's
    wall = the median over REPLAY_REPS EXTRA replays with the piece log on (the step wall is timed with it OFF, so it
    stays like-for-like with job 27483236's), feature builds excluded as for the step (n_net x the per-call feature-build
    wall, in its own field).  piece_start = rhem3's option ('auto' default); keep_iterates = the counted replay's piece log
    also keeps every pass iterate (diagnostics; the caller pops them)."""
    sch = make_scheme(cx, net, substep_net=substep_net, fallback_schedule=fallback_schedule, piece_start=piece_start)
    if detail:
        sch.sub_log = []                                 # the per-sub-step log (record only), this replay's solves
    if pieces:
        sch.piece_log = []                               # the per-piece log (record only), this replay's pieces
        sch.piece_keep_iterates = bool(keep_iterates)
    S2, rec = replay_step(cx, sch, S, h, hid)
    if S2 is None:
        out0 = dict(kind="never_completed", why=rec, counts={}, wall=float("nan"), e=float("nan"), e_ref=float("nan"),
                    e_raw=float("nan"))
        if detail:
            out0["detail"] = dict(sub_log=list(sch.sub_log), substep_net=dict(sch.subnet))
        if pieces:
            out0["pieces"] = list(sch.piece_log)
        return out0
    u = S2["u"]
    out = dict(kind=completed_kind(rec), step_kind=rec.get("kind"), counts=step_total(rec), npass=rec.get("npass"),
               n_retry=rec.get("n_retry"), reason=rec.get("fallback_reason") or rec.get("attempt_reason"),
               rate_reject=bool(rate_reject(rec)), finite=bool(np.all(np.isfinite(np.asarray(u)))),
               e=float(norm(u - ustar)) if ustar is not None else float("nan"),
               e_raw=float(enorm(u - ustar)) if ustar is not None else float("nan"),
               e_ref=float(norm(u - uref)) if uref is not None else float("nan"),
               e_ref_raw=float(enorm(u - uref)) if uref is not None else float("nan"))
    if srec is not None and S_new is not None:
        nk = lambda d: {k: v for k, v in (d or {}).items() if not k.endswith("|kappa")}   # noqa: E731
        du = float(norm(u - S_new["u"])) / (1.0 + float(norm(S_new["u"])))
        out["replay_state_relerr"] = du
        out["replay_equals_recorded"] = bool(_fin(du) and du <= REPLAY_MATCH and nk(rec.get("ledger")) ==
                                             nk(srec.get("ledger")) and rec.get("kind") == srec.get("kind"))
        out["recorded_counts"] = step_total(srec)
    if detail:
        out["detail"] = step_detail(rec, sch)
    if pieces:
        out["pieces"] = list(sch.piece_log)
    sch_t = make_scheme(cx, net, substep_net=substep_net, fallback_schedule=fallback_schedule, piece_start=piece_start)
    plogs = []

    def timed():
        S3, why = replay_step(cx, sch_t, S, h, hid)
        if S3 is None:                                   # deterministic replay: cannot differ from the counted one
            raise RuntimeError("timing replay did not complete (%s)" % why)
        return S3["u"]
    try:
        m_, ts, cold = wall_median(timed, warm=REPLAY_WARM, reps=REPLAY_REPS)
    except RuntimeError as ex:
        out.update(wall=float("nan"), wall_all=[], compile_s=float("nan"), wall_error=str(ex))
        return out
    # the feature builds are EXCLUDED from the wall (spec section 5): per net call one kappa(u) + one g7 channel build
    # (rhem3._nn2_corr), timed here on this step's state (1 warm-up + median of WALL_REPS), x the replay's net calls
    n_net = sum(v for k, v in out["counts"].items() if "|nn[" in k)
    feat1 = 0.0
    if net is not None and n_net:
        fl, u_ = cx["fields"], S["u"]
        dd = u_ - S["um"]
        feat1 = wall_median(lambda: feat_build(net, dd, u_, S["um"], fl.kappa(u_), fl, h, cx["prob"].xp))[0]
    fx = n_net * feat1
    if pieces:                                           # per-piece wall: REPLAY_REPS extra replays, piece log on
        sch_p = make_scheme(cx, net, substep_net=substep_net, fallback_schedule=fallback_schedule, piece_start=piece_start)
        for _ in range(REPLAY_REPS):
            sch_p.piece_log = []
            replay_step(cx, sch_p, S, h, hid)
            plogs.append([float(x["wall_s"]) for x in sch_p.piece_log])
        tw = [x for x in plogs if len(x) == len(out["pieces"])]
        for j, pc in enumerate(out["pieces"]):
            ws = [x[j] for x in tw]
            raw = float(np.median(ws)) if ws else float("nan")
            fxp = int(pc.get("n_net", 0)) * feat1
            pc.update(wall_counted_replay_s=pc.pop("wall_s", None), wall_s=raw - fxp, wall_with_features_s=raw,
                      wall_feat_excluded_s=fxp, wall_all_s=ws, wall_n=len(ws))
    out.update(wall=m_ - fx, wall_with_features=m_, wall_feat_excluded=fx, feat_build_wall_each=feat1, n_net_calls=n_net,
               wall_all=[t - fx for t in ts], wall_mean_min_max=[float(np.mean(ts)) - fx, min(ts) - fx, max(ts) - fx],
               compile_s=max(0.0, cold - m_),
               wall_protocol="production step replayed from the recorded state (no recorder), device-synchronised "
                             "time.perf_counter, %d warm-up + median of %d (mean, min, max kept); first call's excess "
                             "over the median = compile, apart; feature builds excluded: n_net_calls x one kappa + "
                             "channel build timed on this state, in its own column" % (REPLAY_WARM, REPLAY_REPS))
    return out


# ------------------------------------------------------------------------------------------------ measure one step
def newton_completed(r0, rN, ustar, uref, norm, enorm):
    """Newton as a completed step: converged within data.NK_MAXIT (else never completes); its paid work = c_N0 + every
    iteration (the report prices r0's counts; wall = the median clock-only repeats)"""
    ok = bool(r0["info"].get("converged"))
    u = r0["u"]
    return dict(kind="accepted" if ok else "never_completed", iterations=int(r0["info"].get("its", 0)),
                e=float(norm(u - ustar)) if (ok and ustar is not None) else float("nan"),
                e_raw=float(enorm(u - ustar)) if (ok and ustar is not None) else float("nan"),
                e_ref=float(norm(u - uref)) if ok else float("nan"), e_ref_raw=float(enorm(u - uref)) if ok else float("nan"))


def completed_only(out, cx, net, S, h, hid, srec, S_new, u0, norm, enorm, light):
    """the completed-step part alone (light arm; or a full-arm step whose attempt 0 has no pass row, so no series): the
    root u* (full-Jacobian NK from u0, data-lane settings), u_ref, and every method's completed step as paid; full arms
    also count and time Newton from u0"""
    from ml3d.g7 import data as D
    msch = make_scheme(cx, net)
    keep = msch.gmres_max
    msch.gmres_max = D.NEWTON_GMRES_MAX
    root_err = None
    try:
        if light:
            us, inf = msch.fixed_point_full_nk(S, h, u0, tol=D.NK_TOL, maxit=D.NK_MAXIT)
            r0 = dict(u=us, info=inf)
        else:
            r0 = newton_instrumented(msch, S, h, u0)
    except Exception as ex:                              # noqa: BLE001  e.g. LinAlgError (ZLASCL): Newton never completes
        root_err = "%s: %s" % (type(ex).__name__, ex)
        r0 = None
    finally:
        msch.gmres_max = keep
    if r0 is None:
        r0 = dict(u=S["u"], info=dict(converged=False, its=0, error=root_err), c0={}, per=[], tper=[])
    out["root_error"] = root_err
    ok = bool(r0["info"].get("converged")) and bool(np.all(np.isfinite(np.asarray(r0["u"]))))
    ustar = r0["u"] if ok else None
    uref, refinfo = reference(cx, S["u"], float(S["t"]), h, norm)
    out["reference"] = refinfo
    out["root_ok"] = ok
    out["ustar_norm"] = float(norm(ustar)) if ok else float("nan")
    comp = dict(picard_nn2=completed_step(cx, net, S, h, hid, ustar, uref, norm, enorm, srec, S_new))
    if not light:
        comp["picard"] = completed_step(cx, None, S, h, hid, ustar, uref, norm, enorm)
        try:
            rN = [newton_instrumented(msch, S, h, u0, light=True) for _ in range(NEWTON_REPS)] if ok else []
        except Exception:                                # noqa: BLE001
            rN = []
        comp["newton"] = newton_completed(r0, rN, ustar, uref, norm, enorm)
        if not ok:
            comp["newton"]["why"] = root_err or "not converged in %d iterations" % int(r0["info"].get("its", 0))
        rN = rN or [dict(t0=float("nan"), tper=list(r0["tper"]))]
        out["counts_newton_only"] = dict(c_N0=ck(r0["c0"]), c_N=[ck(c) for c in r0["per"]])
        out["wall_newton_only"] = dict(c_N0=float(np.median([x["t0"] for x in rN])), c_N=[
            float(np.median([x["tper"][j] for x in rN])) for j in range(len(r0["tper"]))]
            if all(len(x["tper"]) == len(r0["tper"]) for x in rN) else list(r0["tper"]))
    out["completed"] = comp
    return out


def measure_step(cx, net, ninfo, arm, i, S, S_new, srec, attempts, allow_ark3=False, hidden=None, prev_kind=None,
                 light=False):
    """one (cell, arm, formula step i) -> item dict: series, counted per-pass costs, walls, checks (1-D measure_step),
    plus the COMPLETED step as paid for every method (spec COST_3D_highq_measure_spec.md section 3).  light: the
    completed step of this arm only (second net arm), no series"""
    import jax.numpy as jnp
    prob = cx["prob"]
    xp = prob.xp
    h = float(cx["dt"])
    norm = prob.norm
    enorm = lambda v: float(jnp.linalg.norm(jnp.ravel(v)))      # noqa: E731  raw l2 over all 5 N^3 entries
    out = dict(cell=cx.get("cell"), case=cx["case"], arm=arm, step=int(i), dt=h, t=float(S["t"]), words=cx["words"],
               h_rk3=cx["h_rk3"], N=cx["N"], net=ninfo, device=device(), host=socket.gethostname(), utc=utc(), checks={},
               step_kind=srec.get("kind"), e_prev=S.get("e_prev"), prev_step_kind=prev_kind,
               after_fallback=bool(prev_kind == "three_step_substep_fallback"), light=bool(light),
               completed_kind_recorded=completed_kind(srec), rate_reject=bool(rate_reject(srec)),
               points=int(np.prod(S["u"].shape[1:])), n_vec=int(S["u"].size))
    a0 = attempts[0] if attempts else None
    rows = (a0 or {}).get("rows") or []
    if light or not rows:
        if not light:
            out["skip"] = "no formula attempt on this step" if not attempts else "attempt 0 has no pass rows"
        return completed_only(out, cx, net, S, h, hidden, srec, S_new, rows[0]["u"] if rows else S["u"], norm, enorm,
                              light)
    acc = bool(a0["accepted"]) and srec.get("kind") == "three_step" and a0["attempt"] == "main"
    out.update(attempt0=dict(attempt=a0["attempt"], accepted=acc, reason=a0.get("reason"), n_rows=len(rows)),
               attempts=[dict(attempt=x["attempt"], accepted=x["accepted"], reason=x.get("reason"), n=len(x["rows"]))
                         for x in attempts])
    U = [r["u"] for r in rows]
    dd = [r["dup"] for r in rows]
    u_acc = S_new["u"] if acc else None
    un = S["u"]
    n = int(un.size)
    msch = make_scheme(cx, net)
    theta = float(msch.theta)
    CT = Counter(msch)
    setup, G = msch.hist_ops(S, h)
    # ---- map check: the step map at the recorded iterates gives the recorded d_k
    mm = 0.0
    t0 = time.perf_counter()
    _block(picard_pass(msch, CT, setup, G, U[0], n, count=False)[0])
    cold_map = time.perf_counter() - t0                  # first call on this scheme: compile + one pass, apart
    for u, d in zip(U, dd):
        _, d2, _ = picard_pass(msch, CT, setup, G, u, n, count=False)
        mm = _worst(mm, float(norm(d2 - d)) / max(float(norm(d)), 1e-300))
    out["map_relerr_max"] = mm
    out["checks"]["map_check"] = bool(_fin(mm) and mm <= MAP_TOL)
    # ---- the shared root u*
    starts = [("predictor u_0", U[0]), ("u_n", un), ("2 u_n - u_(n-1)", 2.0 * un - S["um"]),
              ("last Picard + NN2 iterate", U[-1])] + ([("Picard + NN2 accepted state", u_acc)] if u_acc is not None else [])
    same = same_start(starts)
    r0 = newton_instrumented(msch, S, h, U[0])               # the Newton series (start 0 of the root search)
    r1 = newton_instrumented(msch, S, h, U[0])
    keep_g = msch.gmres_max
    msch.gmres_max = __import__("ml3d.g7.data", fromlist=["x"]).NEWTON_GMRES_MAX
    try:
        u_plain, _inf_plain = msch.fixed_point_full_nk(S, h, U[0], tol=__import__("ml3d.g7.data", fromlist=["x"]).NK_TOL,
                                                       maxit=__import__("ml3d.g7.data", fromlist=["x"]).NK_MAXIT)
    finally:
        msch.gmres_max = keep_g
    roots = [dict(start=starts[0][0], ok=bool(r0["info"].get("converged")), iters=int(r0["info"].get("its", 0)),
                  res=float(r0["info"].get("res", float("nan"))), u=r0["u"], same_as=same[0])]
    from ml3d.g7 import data as D
    for (name, us), sa in zip(starts[1:], same[1:]):
        if not (bool(xp.all(xp.isfinite(us))) and prob.admissible(us)):
            roots.append(dict(start=name, ok=False, why="inadmissible", same_as=sa))
            continue
        if sa is not None:
            roots.append(dict(roots[sa], start=name, same_as=sa))
            continue
        keep = msch.gmres_max
        msch.gmres_max = D.NEWTON_GMRES_MAX
        try:
            u_s, inf_s = msch.fixed_point_full_nk(S, h, us, tol=D.NK_TOL, maxit=D.NK_MAXIT)
        finally:
            msch.gmres_max = keep
        roots.append(dict(start=name, ok=bool(inf_s.get("converged")), iters=int(inf_s.get("its", 0)),
                          res=float(inf_s.get("res", float("nan"))), u=u_s, same_as=sa))
    conv = [r for r in roots if r["ok"]]
    n_distinct = sum(1 for r in conv if r["same_as"] is None)
    out["roots"] = [{k: v for k, v in r.items() if k != "u"} for r in roots]
    if not conv:
        out["skip"] = "no Newton-Krylov root from any start"
        return completed_only(out, cx, net, S, h, hidden, srec, S_new, U[0], norm, enorm, False)
    ustar = conv[0]["u"]
    spread, spread_abs = (float("nan") if len(conv) < 2 else 0.0), 0.0
    for r in conv[1:]:
        spread = _worst(spread, float(norm(r["u"] - ustar)) / (1.0 + float(norm(ustar))))
        spread_abs = _worst(spread_abs, float(norm(r["u"] - ustar)))
    out["checks"]["root_unique"] = bool(n_distinct >= MIN_ROOTS and _fin(spread) and spread <= ROOT_UNIQUE)
    out.update(root_spread=spread, root_n_distinct_converged=n_distinct, ustar_norm=float(norm(ustar)),
               e_floor=max(10.0 * D.NK_TOL * (1.0 + float(norm(ustar))), 10.0 * spread_abs))
    E = lambda us: [float(norm(u - ustar)) for u in us]           # noqa: E731
    Er = lambda us: [enorm(u - ustar) for u in us]                # noqa: E731
    # ---- plain Picard: PICARD_PASSES passes from u_0, each pass counted
    Uc, cP_list, stop = [U[0]], [], "%d passes" % PICARD_PASSES
    for _ in range(PICARD_PASSES):
        try:
            v, _d, c = picard_pass(msch, CT, setup, G, Uc[-1], n)
        except Exception as ex:                          # noqa: BLE001  (a failing pass ends the series, recorded)
            # e.g. the LAPACK ZLASCL 'parameter 4' message + LinAlgError: a diverged iterate (q > 1) puts NaN in the
            # shifted-solve Hessenberg (jaxfluids_heat._gmres_right lstsq); this pass is NOT counted, its iterate NOT kept
            stop = "map failed after %d passes (%s)" % (len(Uc) - 1, type(ex).__name__)
            break
        if not bool(xp.all(xp.isfinite(v))):
            stop = "non-finite after %d passes" % (len(Uc) - 1)
            break
        Uc.append(v)
        cP_list.append(c)
    out["checks"]["picard_first_pass_equals_recorded_map"] = bool(len(Uc) > 1 and float(norm(Uc[1] - (U[0] + dd[0])))
                                                                  <= 1e-10 * (1.0 + float(norm(Uc[1]))))
    nonit = lambda c: {k: v for k, v in c.items() if not str(k[1]).startswith(("gmres_it_", "vcycle_", "warm_resid_"))}  # noqa: E731
    out["checks"]["picard_pass_counts_equal_but_solve_iterations"] = bool(cP_list and all(nonit(c) == nonit(cP_list[0])
                                                                                          for c in cP_list))
    # ---- Picard + NN2: production iterates + accepted state; per pass: the map at u_k (counted) + the net when called
    Un = list(U) + ([u_acc] if u_acc is not None else [])
    called = [bool(r["net_on"]) and r["ent"].get("stop") != "phi_first" for r in rows]
    cPN_list, net_rel, net_it, n_called, pn_trail = [], 0.0, 0.0, 0, {}
    walls_PN, walls_feat, walls_nn = [], [], []
    for k, r in enumerate(rows):
        _, d_k, c = picard_pass(msch, CT, setup, G, U[k], n)
        if k > 0 and called[k - 1]:
            c = add(c, gate_secant(n))
        if called[k]:
            corr, cn = net_extra(msch, CT, d_k, dd[k - 1] if k > 0 else None, U[k], un, h, r["q_in"], n)
            c = add(c, cn)
            if k + 1 < len(Un):
                # the recomputed correction = the production one: its norm = the pass log's |c_k| (NET_MATCH, the 1-D
                # tolerance), and u_k + (d_k + c_k) = the next recorded iterate to rounding of the STATE (a difference
                # u_(k+1) - u_k - d_k cancels: |c_k| is often 1e-14 |u|)
                c_rec = float(r["ent"].get("c", float("nan")))
                net_rel = _worst(net_rel, abs(float(norm(corr)) - c_rec) / max(c_rec, 1e-300))
                net_it = _worst(net_it, float(norm(U[k] + (dd[k] + corr) - Un[k + 1])) / (1.0 + float(norm(Un[k + 1]))))
                n_called += 1
        if k + 1 >= len(Un):
            pn_trail = add(c, {("pass", CT.LG.vkey("axpy", n)): -1, ("pass", CT.LG.vkey("vop", n)): -1})
            pn_trail = {k_: v_ for k_, v_ in pn_trail.items() if v_ > 0}   # rejected last pass: paid, no update, no iterate
            break
        if r["ent"].get("stop") == "phi_first":           # production's Phi-first exit: u + d, one axpy, no vop
            c = add(c, {("pass", CT.LG.vkey("vop", n)): -1})
            c = {k_: v_ for k_, v_ in c.items() if v_ > 0}
        cPN_list.append(c)
    out["checks"]["net_correction_equals_recorded"] = bool(n_called == 0 or (_fin(net_rel) and net_rel <= NET_MATCH and
                                                                             _fin(net_it) and net_it <= ITER_MATCH))
    out["net_correction_relerr_max"] = net_rel
    out["net_iterate_relerr_max"] = net_it
    # ---- walls (device-synced): every counted pass timed (WALL_WARM + median of WALL_REPS), no bookkeeping inside
    wP, wP_all, coldP = [], [], None
    for u in Uc[:-1]:
        m_, ts, cold = wall_median(lambda: picard_pass(msch, CT, setup, G, u, n, count=False)[0])
        coldP = cold if coldP is None else coldP
        wP.append(m_)
        wP_all.append(ts)
    from ml3d.g7 import features as g7f
    fl = cx["fields"]
    for k, r in enumerate(rows[:len(cPN_list)]):
        m_, _ts, _c = wall_median(lambda: picard_pass(msch, CT, setup, G, U[k], n, count=False)[0])
        walls_PN.append(m_)
        if called[k]:
            dp = dd[k - 1] if k > 0 else None
            fb = lambda: g7f.pass_channels(dd[k], dp, U[k], un, fl.kappa(U[k]), fl.g, h, fl.dx,  # noqa: E731
                                          consts=net.meta.get("consts"), rate=r["q_in"], xp=xp)[0]
            mf, _tf, cf = wall_median(fb)
            x = fb()
            mn, _tn, cn_ = wall_median(lambda: net.infer(x))
            walls_feat.append(mf)
            walls_nn.append(mn)
            walls_PN[-1] += mn
        else:
            walls_feat.append(0.0)
            walls_nn.append(0.0)
    rN = [newton_instrumented(msch, S, h, U[0], light=True) for _ in range(NEWTON_REPS)]
    ok_rep = (r1["per"] == r0["per"] and r1["c0"] == r0["c0"] and all(len(x["tper"]) == len(r0["tper"]) for x in rN))
    out["checks"]["newton_counts_repeatable"] = bool(ok_rep)
    out["checks"]["newton_instrumented_equals_root0"] = bool(float(norm(r0["u"] - u_plain)) <= NEWTON_SERIES_MATCH *
                                                             (1.0 + float(norm(u_plain))))
    out["checks"]["newton_converged"] = bool(r0["info"].get("converged"))
    tN0 = float(np.median([x["t0"] for x in rN]))
    tNj = [float(np.median([x["tper"][j] for x in rN])) for j in range(len(r0["tper"]))] if ok_rep else list(r0["tper"])
    # ---- reference and competitors from u_n over [t_n, t_n + h]
    uref, refinfo = reference(cx, un, float(S["t"]), h, norm)
    out["completed"] = dict(picard_nn2=completed_step(cx, net, S, h, hidden, ustar, uref, norm, enorm, srec, S_new),
                            picard=completed_step(cx, None, S, h, hidden, ustar, uref, norm, enorm),
                            newton=newton_completed(r0, rN, ustar, uref, norm, enorm))
    out["checks"]["replay_equals_recorded"] = bool(out["completed"]["picard_nn2"].get("replay_equals_recorded"))
    comp = rk3_ladder(cx, un, float(S["t"]), h, uref, norm, enorm)
    if allow_ark3:
        comp += ark3_ladder(cx, un, float(S["t"]), h, uref, norm, enorm)
    Eref = lambda us: [float(norm(u - uref)) for u in us]         # noqa: E731
    Dn = lambda us: [float(norm(us[k + 1] - us[k])) for k in range(len(us) - 1)]   # noqa: E731
    Uw = r0["iterates"]
    out["series"] = dict(
        picard=dict(e=E(Uc), e_raw=Er(Uc), e_ref=Eref(Uc), D=Dn(Uc), stop=stop),
        picard_nn2=dict(e=E(Un), e_raw=Er(Un), e_ref=Eref(Un), D=Dn(Un), net_called=called[:len(cPN_list)],
                        accepted_state_appended=u_acc is not None,
                        log=[{kk: r["ent"].get(kk) for kk in ("d", "D", "c", "q_phi", "q_phi_uncapped", "q_D", "bound",
                                                               "stop", "reject", "net_on")} for r in rows],
                        q_in=[r["q_in"] for r in rows]),
        newton=dict(e=E(Uw), e_raw=Er(Uw), e_ref=Eref(Uw), D=Dn(Uw), res=r0["res"], converged=bool(r0["info"].get(
            "converged")), iterations=int(r0["info"].get("its", 0)), gmres=r0["info"].get("gmres")))
    out["stop_rule"] = dict(theta=theta, e_prev=S.get("e_prev"), thr=(theta * float(S["e_prev"]) if _fin(S.get("e_prev"))
                                                                     else float("nan")),
                            rule="g7: F(q) D_k <= theta e_prev, F(q) = q / (1 - q), q = min(0.98, D_k / D_(k-1)); Newton: "
                                 "|Phi(u) - u| <= 1e-12 (1 + |u|)")
    out["reference"] = refinfo
    out["competitors"] = comp
    out["counts"] = dict(c_P=[ck(c) for c in cP_list], c_PN=[ck(c) for c in cPN_list], c_N0=ck(r0["c0"]),
                         c_N=[ck(c) for c in r0["per"]], newton_trailing=ck(r0["trail"]),
                         picard_nn2_rejected_last_pass=ck(pn_trail), step_total_production=step_total(srec))
    out["wall"] = dict(c_P=wP, c_P_all=wP_all, c_PN=walls_PN, feat=walls_feat, nn_forward=walls_nn, c_N0=tN0, c_N=tNj,
                       compile_s_first_pass=(max(0.0, cold_map - wP[0]) if wP else float("nan")),
                       cold_first_pass_s=cold_map,
                       protocol="device-synchronised (jax.block_until_ready) time.perf_counter on %s; per counted pass "
                                "%d warm-up + median of %d (Picard pass, feature build, net forward), the first call's "
                                "excess over the median = compile, apart; Newton: per iteration the median of %d "
                                "clock-only runs" % (device(), WALL_WARM, WALL_REPS, NEWTON_REPS))
    out["n_vec"] = n
    out["n_net_called"] = n_called
    out["points"] = int(np.prod(un.shape[1:]))
    return out


# ------------------------------------------------------------------------------------------------ measure (one cell, arm)
def item_path(out, arm, cell, i):
    return os.path.join(out, "json", CAMPAIGN, arm, "items", "%s__step%d.json" % (cell_tag(cell), int(i)))


def measure(a):
    sp = os.path.join(a.out, "json", CAMPAIGN, "select", cell_tag(a.cell) + ".json")
    if not os.path.exists(sp):
        raise Refused("%s: no select record (run select first)" % a.cell)
    sel = load(sp)
    listed = hq_listed(a.cell)
    if not sel["high_q"] and not a.force and listed is None:
        say("measure %s %s: SKIP (not high-q: %s; --force to measure)" % (a.cell, a.arm, sel["q_map"]))
        return 0
    if listed is not None and not sel["high_q"]:          # pre-registered: measured anyway, the disagreement is recorded
        say("measure %s %s: WARNING pre-registered high-q cell, the in-job plain run does not confirm it (%s)" % (
            a.cell, a.arm, sel.get("nn1_rule")))
    done = os.path.join(a.out, "json", CAMPAIGN, a.arm, "done", cell_tag(a.cell) + ".json")
    if os.path.exists(done):
        say("measure %s %s: SKIP (done)" % (a.cell, a.arm))
        return 0
    if a.arm in LIGHT_ONLY_ARMS and not getattr(a, "light", False):
        raise Refused("arm %s is measured light only (--light)" % a.arm)
    if a.arm in NO_NET_ARMS:
        if str(a.net).lower() != "none":
            raise Refused("arm %s runs without a net (--net none)" % a.arm)
        net, ninfo = None, dict(dir=None, name=None, variant="picard", sha256="none (no net)", macs_per_point=0,
                                tanh_per_point=0, loop=None, features_version=None, scheme_opts=ARM_OPTS[a.arm])
    else:
        net, ninfo = load_net(a.net, a.expect_sha)
    _SCHEME_OPTS.clear()
    _SCHEME_OPTS.update(ARM_OPTS.get(a.arm, {}))
    if ninfo["variant"] != ARM_VARIANT[a.arm]:
        raise Refused("arm %s needs a %s net, %s is %s" % (a.arm, ARM_VARIANT[a.arm], a.net, ninfo["variant"]))
    cx = context(a.cell, setup_root(a.out))
    cx["cell"] = a.cell
    nform = cx["Nt"] - 3
    want = list(range(nform)) if getattr(a, "all_steps", False) else steps_of(nform)
    if a.steps is not None:                              # the CPU smoke only: fewer measured steps (recorded)
        want = want[:max(1, int(a.steps))]
    todo = [i for i in want if not os.path.exists(item_path(a.out, a.arm, a.cell, i))]
    say("measure %s %s: dt %.4g, %d formula steps, measured %s (to do %s), net %s %s" % (
        a.cell, a.arm, cx["dt"], nform, want, todo, ninfo["name"], ninfo["sha256"][:12]))
    grab = Grab(sel=todo)
    sch = make_scheme(cx, net, grab)
    errs = []
    box = {"hid": None, "prev": None, "kinds": []}
    step0 = sch.step

    def step_hook(S, dt, tight=False):                   # the scheme state the step reads, kept for the replays
        box["hid"] = hidden_of(sch)
        return step0(S, dt, tight=tight)
    sch.step = step_hook

    def on_formula(i, S_hist, S_new, srec, att):
        prev = box["prev"]
        box["prev"] = srec.get("kind")
        box["kinds"].append(dict(i=int(i), kind=srec.get("kind"), completed=completed_kind(srec),
                                 rate_reject=bool(rate_reject(srec)), after_fallback=prev == "three_step_substep_fallback",
                                 counts=step_total(srec)))
        if i not in grab.sel:
            return
        t0 = time.time()
        try:
            try:
                it = measure_step(cx, net, ninfo, a.arm, i, S_hist, S_new, srec, att, allow_ark3=a.allow_ark3,
                                  hidden=box["hid"], prev_kind=prev, light=bool(getattr(a, "light", False)))
            except Exception as e1:                      # noqa: BLE001  the series failed (e.g. LinAlgError in a root
                # solve): the completed steps are still measured, the series is marked skipped (spec section 3)
                import jax.numpy as jnp
                it = dict(cell=cx.get("cell"), case=cx["case"], arm=a.arm, step=int(i), dt=float(cx["dt"]),
                          t=float(S_hist["t"]), words=cx["words"], h_rk3=cx["h_rk3"], N=cx["N"], net=ninfo,
                          device=device(), host=socket.gethostname(), utc=utc(), checks={}, step_kind=srec.get("kind"),
                          prev_step_kind=prev, after_fallback=bool(prev == "three_step_substep_fallback"),
                          light=bool(getattr(a, "light", False)), completed_kind_recorded=completed_kind(srec),
                          rate_reject=bool(rate_reject(srec)), points=int(np.prod(S_hist["u"].shape[1:])),
                          n_vec=int(S_hist["u"].size), skip="series failed: %s: %s" % (type(e1).__name__, e1))
                rows_ = ((att or [{}])[0] or {}).get("rows") or []
                it = completed_only(it, cx, net, S_hist, float(cx["dt"]), box["hid"], srec, S_new,
                                    rows_[0]["u"] if rows_ else S_hist["u"], cx["prob"].norm,
                                    lambda v: float(jnp.linalg.norm(jnp.ravel(v))), bool(getattr(a, "light", False)))
            it["wall_measure_s"] = time.time() - t0
            dump(item_path(a.out, a.arm, a.cell, i), it)
            bad = [k for k, v in it.get("checks", {}).items() if not v]
            say("  step %d: %s%s (%.0f s)" % (i, it.get("skip") or "measured", (" FAILED checks " + ", ".join(bad)) if bad
                                            else "", time.time() - t0))
        except Exception as e:                           # noqa: BLE001  (a failed item is recorded, the run goes on)
            errs.append((i, "%s: %s" % (type(e).__name__, e)))
            dump(item_path(a.out, a.arm, a.cell, i) + ".failed.json", dict(error=traceback.format_exc()[-3000:]))
            say("  step %d: MEASURE FAILED %s" % (i, errs[-1][1]))
    t0 = time.time()
    res = march_with(cx, sch, grab, on_formula)
    del sch.step
    ncomp = len(box["kinds"])
    dump(done, dict(cell=a.cell, arm=a.arm, status=res["status"], fail_reason=res.get("fail_reason"), steps=want,
                    steps_option=a.steps, light=bool(getattr(a, "light", False)), n_formula_planned=nform,
                    n_formula_completed=ncomp, n_never_completed=(1 if (res["status"] != "ok" and ncomp < nform) else 0),
                    n_not_attempted_after_run_failure=max(0, nform - ncomp - (1 if res["status"] != "ok" else 0)),
                    per_step=box["kinds"],
                    dt=cx["dt"], case=cx["case"], words=cx["words"], acoustic_cfl_u0=cx.get("acfl_u0"),
                    errors=errs, counters={k: int(v) for k, v in sch.cnt.d.items() if isinstance(v, (int, float))},
                    net=ninfo, wall_run_s=time.time() - t0, utc=utc()))
    return 1 if errs else 0


# ------------------------------------------------------------------------------------------------ prices
def price_extras(cx, nets, models3d=()):
    """{key: callable} of the keys this study counts beyond prices3d.price_keys: dL_apply (the derivative of the heat
    Jacobian applied, forward mode as rhem3._dLv), axpy at n / 2, n / 4, n / 8 (the slope for the arithmetic net price),
    the g7 feature build (kappa included, as it is booked) and each net's forward on real channels"""
    import jax
    from integrators.tools import ledger3d as LG
    from ml3d.g7 import features as g7f
    prob, u0, fl = cx["prob"], cx["u0"], cx["fields"]
    f0 = prob.f(u0, 0.0)
    flat = u0.reshape(-1)
    n = int(u0.size)
    extra = {}
    jG = getattr(prob, "_jG", None) or getattr(prob, "_jH", None)
    if jG is not None:
        extra["dL_apply"] = lambda: jax.jvp(lambda uu: jG(uu, f0), (u0,), (f0,))[1]
    for div in (2, 4, 8):
        m = n // div
        a_, b_ = flat[:m], f0.reshape(-1)[:m]
        extra[LG.vkey("axpy", m)] = (lambda a_=a_, b_=b_: a_ + 0.3 * b_)
    kap0 = fl.kappa(u0)                                   # priced apart (key 'kappa'); not inside the build's price
    for d_ in nets:
        net, _ni = load_net(d_)
        build = (lambda net=net: feat_build(net, f0, u0, u0, kap0, fl, cx["dt"], prob.xp))
        x = build()
        extra[LG.net_key(net)] = (lambda net=net, x=x: net.infer(x))
        extra["feat[pass_channels_g7x]" if is_x_net(net) else "feat[pass_channels_g7]"] = build
    if models3d:                                          # the older ml3d nets of the 25-26 Oct campaigns whose forward
        from ml3d import nnprice                          # no table holds (e.g. nn[learned_estimate]): nnprice's own
        nts = nnprice.load_trained(list(models3d))        # inputs per net kind, keyed by the manifest name
        extra.update(nnprice.net_price_calls(prob, u0, nts, h=cx["h_rk3"], fields=fl))
    return extra


def price_table(a):
    """measure (or complete) the price table of the cell's case on this GPU model (prices3d protocol: one warm call, 3
    rounds of 11 synchronised calls; solves fitted a + b k), at the state u0 of the cell context (the 128^3 rule of
    PRICING.md: no developed state is stored by this study).  Priced: every prices3d key, plus dL_apply, the g7 feature
    build, the forward of each net in --nets (timed: C_nn_timed), and axpy at n / 2, n / 4, n / 8 (the arithmetic net
    price needs the slope of axpy[n] in n, 1-D group.axpy_slope).  A table that exists (same GPU model) gets the missing
    keys appended (prices3d.append_rows refuses another GPU model)."""
    from integrators.tools import prices3d as PZ, ledger3d as LG
    cx = context(a.cell, setup_root(a.out))
    prob, u0, fl = cx["prob"], cx["u0"], cx["fields"]
    root = os.path.join(a.out, "prices", CAMPAIGN)
    gpu = PZ.gpu_model()
    path = LG.price_table_path(root, cx["case"], cx["N"], gpu)
    extra = price_extras(cx, a.nets or [], getattr(a, "models3d", None) or [])
    seed = getattr(a, "seed_table", None)
    if not os.path.exists(path) and seed:
        # REUSE (Sanaa 30 Oct): an existing table of this case (step_profile_20261022, same GPU model) is COPIED here
        # (csv + its json twin, bytes unchanged) and only the keys it lacks are measured and appended to the copy
        import shutil
        if not os.path.isfile(seed):
            raise Refused("seed price table %s missing" % seed)
        rows = LG.load_prices(seed)
        import csv as _csv
        with open(seed, newline="") as fh:
            g_ = {r.get("gpu", "") for r in _csv.DictReader(fh)}
        if g_ != {gpu}:
            raise Refused("seed table %s was measured on %s, this node is %s" % (seed, sorted(g_), gpu))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copyfile(seed, path)
        js = LG.price_json_path(seed)
        if os.path.isfile(js):
            os.makedirs(os.path.dirname(LG.price_json_path(path)), exist_ok=True)
            shutil.copyfile(js, LG.price_json_path(path))
        say("prices %s: seeded from %s (%d keys)" % (cx["case"], seed, len(rows)))
    if os.path.exists(path):
        have = set(LG.load_prices(path))
        miss = {k: v for k, v in extra.items() if k not in have}
        if miss:
            PZ.append_rows(path, miss, cx["case"], cx["N"], cx["dt"], note="%s: keys of the cost study" % CAMPAIGN)
        say("prices %s: table %s (appended %s)" % (cx["case"], path, sorted(miss)))
        return 0
    p, _ = PZ.build_price_table(prob, u0, cx["dt"], cx["case"], cx["N"], root, fields=fl, extra=extra,
                                note="%s: cell %s, state u0 of the cell context" % (CAMPAIGN, a.cell),
                                state=dict(t=cx["t0"], cell=a.cell))
    say("prices %s: table %s" % (cx["case"], p))
    return 0


def order(out, cl, all_=False):
    """the HIGH-q cells by q_map descending (non-finite q_map last): the measure stage's work list (Sanaa only cares
    about high-q cells).  all_=True (the smoke, --force): every cell with a select record, high-q first, then the cells
    without one"""
    rec, rest = [], []
    for c in cl:
        p = os.path.join(out, "json", CAMPAIGN, "select", cell_tag(c) + ".json")
        if os.path.exists(p):
            s = load(p)
            q = s.get("q_map")
            rec.append((0 if s.get("high_q") else 1, -(float(q) if _fin(q) else -1e300), c))
        else:
            rest.append(c)
    if not all_:
        return [c for hq, _, c in sorted(rec) if hq == 0]
    return [c for _, _, c in sorted(rec)] + rest


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("cells", "order", "select", "measure", "prices", "report"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cell", default=None)
    ap.add_argument("--set", default="default")
    ap.add_argument("--arm", choices=ARMS, default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--nets", nargs="*", default=None, help="prices: the net folders whose forward keys are priced")
    ap.add_argument("--models3d", nargs="*", default=None, help="prices: ml3d (models3d) net folders to price too")
    ap.add_argument("--seed-table", default=None, help="prices: an existing table of the case to copy and complete")
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--force", action="store_true", help="measure a cell that is not high-q")
    ap.add_argument("--all", action="store_true", help="order: every cell, not only the high-q ones (smoke)")
    ap.add_argument("--steps", type=int, default=None, help="measure only the first N of the STEPS_PER_CELL steps (smoke)")
    ap.add_argument("--allow-ark3", action="store_true", help="also run the ARK3 ladder (NOT on ORCD until Sanaa rules)")
    ap.add_argument("--all-steps", action="store_true", help="measure: every formula step of the cell (the high-q study)")
    ap.add_argument("--light", action="store_true", help="measure: the completed step of this arm only (second net arm)")
    a = ap.parse_args(argv)
    if a.cmd == "cells":
        for c in cells(a.set):
            print(c)
        return 0
    if not a.out:
        print("--out required", file=sys.stderr)
        return 2
    if a.cmd == "order":
        for c in order(a.out, cells(a.set), all_=a.all):
            print(c)
        return 0
    try:
        if a.cmd == "report":
            import c3d_report as RP
            return RP.report(a.out)
        if not a.cell:
            raise Refused("--cell required")
        if a.cmd == "select":
            return select(a)
        if a.cmd == "prices":
            return price_table(a)
        if not (a.arm and a.net):
            raise Refused("measure needs --arm and --net")
        if a.allow_ark3 and os.environ.get("SLURM_JOB_ID") and os.environ.get("C3D_ARK3_RULED") != "1":
            raise Refused("ARK3 is NOT TO RUN on ORCD until Sanaa rules (set C3D_ARK3_RULED=1 only after her ruling)")
        return measure(a)
    except Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
