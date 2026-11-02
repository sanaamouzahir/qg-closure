"""ft3d.py -- the 3-D full-T runs of the group-meeting plot set (spec experiments/S5_3d/spec/
FULLT_3D_group_meeting_plots_spec.md v1 + v2; plan ../PLAN.md; supervisor rulings 31 Oct in ../LOG.md).

Thin driver: NOTHING numerical is written here (L004 / L009 / L011).  Every run goes through the existing 3-D full-T
evaluation path, cell for cell the path of nn12_job/code/nnj.py stage_eval and cost_like_1d/code/c3d_gaps.py g7eval:
  three-step arms   nnj.run_arm (the g7 scheme rhem3 RULES_G7 + its NaN guard, march3.march, start 'ramp1d') inside
                    s5_run.cell (1 cold run + `repeats` timed runs, wall = median, compile apart, error at every
                    reference point the cold march passes)
  RK3               s5_run.run_rk3 inside s5_run.cell
  net               cost_like_1d/code/c3d.py load_net (manifest complete, weights sha256 checked -> refused)
  references        the case's E31 RK3 h_RK3/4 reference files (s5_run.Case.ref_state / err)
What this file adds (records only, never a different number path):
  * warm start OFF in both Picard arms (ruling 12: the net's training records ran with it off); every rhem3 row is
    checked to carry warm_start 'off' in its scheme options (else the row is an error row);
  * the error in BOTH norms at every reference point of the cold run: the scheme norm (s5_run.Case.err, = every 3-D
    campaign) and the 1-D relative l2 over all 5 N^3 entries, ||u - u_ref||_2 / ||u_ref||_2 (ruling 3: the plotted one);
  * the time of the first non-finite state of the cold run (runtime finiteness check of every observed state, L018);
  * ref8: the KH / TGV reference error -- RK3 at h_RK3/4 and h_RK3/8 from the case's start state over the window,
    |h/4 - h/8| in both norms, and the h/4 run against the stored h/4 file at T (consistency, L003) (ruling 9);
  * table: every row costed by the 1-D convention (cost3d.cost_fields through c3d_recost.recost: Cmeas in
    f-equivalents with feature builds and bookkeeping excluded and the net forward at the arithmetic price, f count,
    plain wall), q statistics from the recorded passes, the full per-(case, arm, dt) table (never pooled, rule 18).

    python -B ft3d.py plan                                                        (no jax) the cell list
    python -B ft3d.py run   --out OUT --case C --arms plain_picard,picard_inloop_nn2,rk3 --net DIR --expect-sha SHA
                            [--repeats 2] [--Ms a,b]
    python -B ft3d.py ref8  --out OUT --case C
    python -B ft3d.py table --out OUT --price-root DIR                           (no jax)
Exit 0 ok; 1 an item failed (written as an .error.json row, the next item runs); 2 refused."""
import argparse
import csv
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
           CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("S5_SOLVE_TOL", "1e-12")      # the g7 data lane's shifted-solve tolerance (as c3d / c3d_gaps)

CAMPAIGN = "fullT_3d_group_meeting_20261031"
CASES = ("KHr_64", "TGVL_64", "H1_64", "Q1a_64", "HOT_64")
ARMS = ("plain_picard", "picard_inloop_nn2", "rk3")
ARM_WORDS = {"plain_picard": "plain Picard (g7 rules, no net)", "picard_inloop_nn2": "Picard + in-loop NN2",
             "rk3": "RK3 (SSP, three stages)"}
NET_ARM = {"plain_picard": None, "picard_inloop_nn2": "picard", "rk3": None}
NET_SHA = "66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab"
# the Delta t ladders, in units of h_RK3 (M = dt / h_RK3; only file names / tables, canvases show the absolute dt):
# the existing 3-D full-T evaluation ladders and windows (nnj EVAL_M / EVAL_CEND / RK3_M, ruling 1 + 2); the hot bump
# (not in nnj): the long-window conduction campaign's window 6200 h_RK3 (cost_at_matched_accuracy, references every
# 50 h_RK3) with the cam / nnj HOT rungs extended at both ends
HOT_M = [16, 50, 100, 200, 400, 800, 1550]
HOT_CEND = 6200
HOT_RK3_M = [1, 2]
REF8_CASES = ("KHr_64", "TGVL_64")
FEAT_KEYS_RECLASS = ("kappa", "speed")              # = c3d_recost.FEAT_KEYS (asserted at import of table)


def say(msg):
    print("[ft3d %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


class Refused(Exception):
    pass


def tag(x):
    return ("%g" % float(x)).replace(".", "p").replace("-", "m")


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=_jsonable, allow_nan=True)
    os.replace(tmp, path)


def _jsonable(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    return str(x)


def _fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def ladder(case):
    """(three-step rungs, RK3 rungs, c_end) of a case; the 16^3 wiring case TGV16 only through --Ms / --cend (tests)"""
    import nnj as NJ
    if case == "HOT_64":
        return list(HOT_M), list(HOT_RK3_M), HOT_CEND
    if case in NJ.EVAL_M:
        return [float(m) for m in NJ.EVAL_M[case]], [float(m) for m in NJ.RK3_M[case]], int(NJ.EVAL_CEND[case])
    raise Refused("case %s: no ladder (scope %s)" % (case, ", ".join(CASES)))


def plan(_a=None):
    """the cell list: (case, arm, M) for every case of the scope; jax-free"""
    out = []
    for c in CASES:
        Ms, Rs, cend = ladder(c)
        for arm in ARMS:
            for M in (Rs if arm == "rk3" else Ms):
                out.append((c, arm, float(M), cend))
    return out


def rel_l2(u, ur):
    """||u - u_ref||_2 / ||u_ref||_2 over every entry (the 1-D error, ruling 3); nan when not finite"""
    import numpy as np
    a = np.asarray(u, dtype=np.float64).ravel()
    b = np.asarray(ur, dtype=np.float64).ravel()
    nb = float(np.linalg.norm(b))
    if not (nb > 0.0) or not np.all(np.isfinite(a)):
        return float("nan")
    return float(np.linalg.norm(a - b)) / nb


def _finite(u):
    import numpy as np
    return bool(np.all(np.isfinite(np.asarray(u))))


def blowup_of(row, t_first):
    """the blow-up record of a run: 'none' for a finished run with a finite end; else what stopped it -- the first
    non-finite observed state (cold run), or the run's own status / fail reason and the time it reached (the three-step
    scheme hands only guarded, finite accepted states to the observer: a non-finite iterate ends the run as a failure)"""
    st = str(row.get("status", ""))
    if t_first is None and row.get("finite_end", True) and st.startswith("ok"):
        return "none"
    parts = []
    if t_first is not None:
        parts.append("first non-finite observed state at t = %.6g (cold run)" % t_first)
    if not row.get("finite_end", True):
        parts.append("non-finite end state")
    if not st.startswith("ok"):
        parts.append("run status %s (%s), stopped at t = %s" % (st, row.get("fail_reason"), row.get("t_end")))
    return "; ".join(parts) or "status %s" % st


# ------------------------------------------------------------------------------------------------ warm start off
_WS = {"wrapped": False}


def warm_start_off():
    """nnj.scheme sets warm_start 'on' and then applies the caller's opts: every rhem3 scheme of this process is built
    with opts warm_start 'off' on top (the same option in both Picard arms; ruling 12)"""
    import nnj as NJ
    if _WS["wrapped"]:
        return
    orig = NJ.scheme

    def scheme_ws_off(case, **kw):
        opts = dict(kw.pop("opts", None) or {})
        opts["warm_start"] = "off"
        return orig(case, opts=opts, **kw)

    NJ.scheme = scheme_ws_off
    _WS["wrapped"] = True


# ------------------------------------------------------------------------------------------------ one case, its arms
def run(a):
    import nnj as NJ
    import c3d as C
    S5R = NJ.S5R
    if a.case not in CASES and not a.Ms:
        raise Refused("case %s is not in the scope %s" % (a.case, CASES))
    arms = [x for x in a.arms.split(",") if x]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        raise Refused("unknown arm(s) %s (offered %s)" % (bad, ARMS))
    if a.Ms:
        Ms = [float(x) for x in a.Ms.split(",")]
        Rs, cend = list(Ms), int(a.cend)
    else:
        Ms, Rs, cend = ladder(a.case)
    net, ninfo = None, None
    if "picard_inloop_nn2" in arms:
        if not a.net:
            raise Refused("arm picard_inloop_nn2 needs --net")
        want = a.expect_sha or NET_SHA                    # the ruled weights unless a test names its own (prefix)
        net, ninfo = C.load_net(a.net, want)              # refuses (c3d.Refused) on a sha mismatch
        if not ninfo["sha256"].startswith(want) or (not a.expect_sha and ninfo["sha256"] != NET_SHA):
            raise Refused("net %s: sha256 %s, expected %s" % (a.net, ninfo["sha256"], want))
        if ninfo["variant"] != "picard":
            raise Refused("net %s is a %s net, the arm needs the Picard-target net" % (a.net, ninfo["variant"]))
    warm_start_off()
    case = NJ.case_of(a.case, cend)
    cend = int(round(float(case.spec["cend"])))
    if case.ref_state(cend) is None:
        raise Refused("no reference at T = t0 + %d h_RK3 for %s" % (cend, a.case))
    rel, first = {}, [None]
    err_scheme = case.err

    def err_both(c, u):                                    # scheme norm returned (s5_run's err_T), rel l2 kept beside
        e = err_scheme(c, u)
        if e is not None:
            ur = case.ref_state(c)
            if ur is not None:
                rel[int(round(c))] = rel_l2(u, ur)
        return e

    case.err = err_both

    def watched(base):
        def run_(c_, M_, obs=None):
            if obs is None:
                return base(c_, M_)

            def obs2(t, u):                                # cold run only: host check of every observed state
                if first[0] is None and not _finite(u):
                    first[0] = float(t)
                obs(t, u)
            return base(c_, M_, obs=obs2)
        return run_

    nets = {}
    for arm in arms:
        if arm == "rk3":
            continue
        key = "ft3d_" + arm
        name = ("g7_" + arm) if NET_ARM[arm] else None
        NJ.ARM_NETS[key] = (None, name)
        NJ.ARM_WORDS[key] = ARM_WORDS[arm]
        if name:
            nets[name] = net
        S5R.RUNNERS["rhem3_" + key] = watched((lambda key_: (lambda c_, M_, obs=None: NJ.run_arm(
            c_, M_, key_, nets, obs=obs)))(key))
    S5R.RUNNERS["rk3_ft3d"] = watched(S5R.RUNNERS["rk3"])
    code_commit = None
    p = os.path.join(SI, "DEPLOY_COMMIT.txt")
    if os.path.isfile(p):
        code_commit = open(p).read().split()[0]
    rc = 0
    for arm in arms:
        for M in (Rs if arm == "rk3" else Ms):
            final = os.path.join(a.out, "json", "cells", arm, "%s_M%s.json" % (a.case, tag(M)))
            if os.path.exists(final):
                continue
            rel.clear()
            first[0] = None
            t0 = time.time()
            sname = "rk3_ft3d" if arm == "rk3" else "rhem3_ft3d_" + arm
            try:
                row = S5R.cell(case, sname, M, int(a.repeats))
                if arm != "rk3":
                    cold = NJ._DIAG.pop(("ft3d_" + arm, case.name, float(M)), None)
                    if cold and row.get("steps_log"):
                        for c_, k_ in zip(row["steps_log"], cold):
                            c_["acoustic_cfl"], c_["diffusion_number"] = k_.get("acoustic_cfl"), k_.get("diffusion_number")
                    ws = (row.get("scheme_options") or {}).get("warm_start")
                    if ws != "off":
                        raise Refused("row scheme option warm_start = %r, not 'off'" % ws)
                cT = row.get("c_T")
                cT = int(round(cT)) if _fin(cT) and abs(cT - round(cT)) < 1e-6 else None
                row.update(errors_rel_l2={str(k): v for k, v in sorted(rel.items())},
                           err_T_rel_l2=rel.get(cT) if cT is not None else None, err_T_scheme_norm=row.get("err_T"),
                           t_first_nonfinite=first[0], blowup=blowup_of(row, first[0]))
            except Exception as ex:                           # noqa: BLE001
                row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
                       "traceback": traceback.format_exc()[-5000:]}
                rc = 1
            row.update(case=a.case, arm=arm, arm_words=ARM_WORDS[arm], M=M, campaign=CAMPAIGN, net=ninfo if NET_ARM[arm]
                       else None, warm_start=("off" if arm != "rk3" else None), code_commit=code_commit,
                       job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), device=C.device(),
                       solve_tol=os.environ.get("S5_SOLVE_TOL"), path="nnj.run_arm / s5_run.run_rk3 inside s5_run.cell")
            badrow = str(row.get("status", "")).startswith("error")
            wjson(final.replace(".json", ".error.json") if badrow else final, row)
            say("%s %s dt %.4g: %s  rel l2 at T %s  scheme norm %s  wall %s s  sub-step fallbacks %s  (%.0f s)" % (
                a.case, arm, M * case.h, row.get("status"), row.get("err_T_rel_l2"), row.get("err_T"),
                row.get("wall_s"), row.get("nsubfb"), time.time() - t0))
    return rc


# ------------------------------------------------------------------------------------------------ reference error
def ref8(a):
    """RK3 at h_RK3/4 and h_RK3/8 from the case's start state over its window (the reference rule of the E31 files):
    the h/4 - h/8 difference = the reference's own error at T (both norms); the h/4 run against the stored h/4 file"""
    import nnj as NJ                                   # FIRST: nnj -> s5_run asserts jax is not imported yet
    import jax
    from integrators.baseline import rk3 as RK
    if a.case not in REF8_CASES and not a.cend:
        raise Refused("ref8 is for %s (the other cases carry an h/8 check already)" % (REF8_CASES,))
    final = os.path.join(a.out, "json", "reference", "%s_h4_vs_h8.json" % a.case)
    if os.path.exists(final):
        say("ref8 %s: done" % a.case)
        return 0
    cend = int(a.cend) if a.cend else ladder(a.case)[2]
    case = NJ.case_of(a.case, cend)
    cend = int(round(float(case.spec["cend"])))
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    out = {"case": a.case, "cend": cend, "T": case.t0 + cend * case.h, "h_rk3": case.h, "start": "the case's start state u0 at t0"}
    us = {}
    for sub in (4, 8):
        t1 = time.perf_counter()
        u = case.u0
        hs = case.h / sub
        for _ in range(sub * cend):
            u = step(u, hs)
        jax.block_until_ready(u)
        us[sub] = u
        out["wall_h%d_s" % sub] = time.perf_counter() - t1
        out["steps_h%d" % sub] = sub * cend
    u4, u8 = us[4], us[8]
    out["e_h4_vs_h8_rel_l2"] = rel_l2(u4, u8)
    try:
        out["e_h4_vs_h8_scheme_norm"] = float(case.R31.Z.S6.Norm(u8)(u4 - u8))      # = s5_run.Case.err_ref's formula
    except AttributeError:
        out["e_h4_vs_h8_scheme_norm"] = None
    st = case.ref_state(cend)
    out["own_h4_vs_stored_h4_rel_l2"] = rel_l2(u4, st) if st is not None else None
    out["stored_reference_reproduced"] = bool(out["own_h4_vs_stored_h4_rel_l2"] is not None and
                                              out["own_h4_vs_stored_h4_rel_l2"] <= 1e-10)
    out["note"] = ("stored h/4 file reproduced from u0: the h/4 - h/8 difference is the stored reference's own error" if
                   out["stored_reference_reproduced"] else
                   "stored h/4 file NOT reproduced from u0 (difference %s): the h/4 - h/8 difference is the error of the "
                   "own h/4 run only; the stored reference error stays unknown" % out["own_h4_vs_stored_h4_rel_l2"])
    wjson(final, out)
    say("ref8 %s: |h4 - h8| rel l2 %s, scheme norm %s; own h4 vs stored %s" % (
        a.case, out["e_h4_vs_h8_rel_l2"], out["e_h4_vs_h8_scheme_norm"], out["own_h4_vs_stored_h4_rel_l2"]))
    return 0


# ------------------------------------------------------------------------------------------------ table
def read_rows(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "json", "cells", "*", "*.json"))):
        if p.endswith(".error.json"):
            continue
        with open(p, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def q_stats(row):
    """the secant pass rates of the recorded passes (k >= 1, every attempt of every step): q_D = |D_k| / |D_{k-1}| (the
    applied-update secant) and q_phi (the gate secant, uncapped); median / p90 / max; the measured q of the rung = the
    median q_D (stored values only; secants, never the true contraction)"""
    qd, qp, mx_step = [], [], []
    for s in row.get("steps_log") or []:
        m = None
        for at in s.get("attempts") or []:
            for ps in at.get("passes") or []:
                if int(ps.get("k", 0)) < 1:
                    continue
                v = ps.get("q_D")
                if _fin(v):
                    qd.append(float(v))
                    m = float(v) if m is None else max(m, float(v))
                w = ps.get("q_phi_uncapped", ps.get("q_phi"))
                if _fin(w):
                    qp.append(float(w))
        mx_step.append(m)
    out = {}
    for nm, v in (("q_D", qd), ("q_phi", qp)):
        v = sorted(v)
        out[nm + "_n"] = len(v)
        out[nm + "_median"] = v[len(v) // 2] if v else None
        out[nm + "_p90"] = v[min(len(v) - 1, int(0.9 * len(v)))] if v else None
        out[nm + "_max"] = v[-1] if v else None
    # the measured q of the rung = the cost lane's rule (c3d.q_map_of = 1-D breakeven_job.q_values): median over the
    # formula-step attempts of the per-attempt median of |d_k| / |d_{k-1}| (k >= 1); the pooled secants above are extra
    import c3d as C
    atts = [[float(ps["d"]) if _fin(ps.get("d")) else float("nan") for ps in at.get("passes") or []]
            for s in row.get("steps_log") or [] for at in s.get("attempts") or []]
    qm, qx, na = C.q_map_of(atts)
    out["q_measured"] = qm if _fin(qm) else None
    out["q_map_max"] = qx if _fin(qx) else None
    out["step_max_q_D"] = mx_step
    return out


def reclass(counts):
    """the c3d.step_total / c3d_recost.recost booking rule, verbatim: kappa / speed -> component 'feat', norm[...] ->
    'bk' (bookkeeping), the rest kept under its own component.  The net forward is priced at the ARITHMETIC price from
    the row's own manifest MAC/pt (the c3d_report convention; c3d_recost.recost uses it only for the nets in its
    G7_SPECS table).  test_ft3d checks this booking's Cmeas equals c3d_recost.recost's on the same rows once recost is
    given the same net spec (L003)"""
    cnt = {}
    for (c_, k_), n in counts.items():
        if n:
            comp = "feat" if k_ in FEAT_KEYS_RECLASS else ("bk" if str(k_).startswith("norm[") else c_)
            cnt[(comp, k_)] = cnt.get((comp, k_), 0) + int(n)
    return cnt


def nn_specs(row, cnt):
    """{nn key: macs_per_point, tanh_per_point, points} from the row's own net manifest info (c3d.load_net)"""
    ni = row.get("net") or {}
    keys = sorted({k for (_c, k), n in cnt.items() if n and str(k).startswith("nn[")})
    if not keys:
        return None
    from integrators.tools import cost3d as CO
    N = CO.grid_of(row["case"])
    if not ni.get("macs_per_point"):
        return {}
    return {k: dict(macs_per_point=int(ni["macs_per_point"]), tanh_per_point=int(ni.get("tanh_per_point") or 0),
                    points=N ** 3) for k in keys}


def cost_of(row, price_root):
    """the 1-D cost columns of one row (cost3d.cost_fields on the c3d booking) + the per-part breakdown of the kept charges
    (sum check against T_model, L003), feature build and bookkeeping apart"""
    from integrators.tools import cost3d as CO
    import c3d_recost as RC
    assert tuple(RC.FEAT_KEYS) == FEAT_KEYS_RECLASS, RC.FEAT_KEYS
    try:
        tab = CO.find_table(price_root, row["case"], CO.grid_of(row["case"]), row.get("device"))
    except (FileNotFoundError, ValueError) as e:
        return {"cost_status": "no price table: %s" % str(e)[:200]}
    prices = CO.load_prices(tab)
    cnt = reclass(CO.counts_of(row))
    specs = nn_specs(row, cnt)
    try:
        cf = CO.cost_fields(cnt, prices, wall=row.get("wall_s"), nn_specs=specs)
    except (ValueError, CO.PricingError) as e:
        return {"cost_status": "refused: %s" % str(e)[:300], "price_table": tab}
    kept, fx, bk = CO.split_cost(cnt)
    ov, _p = CO.nn_arith_overrides(kept, prices, specs) if specs is not None else ({}, {})
    pz = dict(prices)
    pz.update(ov)
    parts = {}
    for (_c, k), n in kept.items():
        if k in RC.LG.INFO_KEYS:
            continue
        nm = RC.part_of(k)
        parts[nm] = parts.get(nm, 0.0) + float(n) * float(pz[k])
    tot = sum(parts.values())
    ok = abs(tot - cf["T_model"]) <= 1e-9 * max(1.0, abs(cf["T_model"]))
    unp = (cf.get("C_feat_excluded_unpriced") or "") + " " + (cf.get("C_bookkeeping_excluded_unpriced") or "")
    pf = float(prices["f"])
    status = "ok" if ok else "breakdown sum check FAILED (%r vs %r)" % (tot, cf["T_model"])
    if unp.strip():
        status = "excluded charges unpriced (their amount is not 0): %s" % unp.strip()
    return dict(cost_status=status, C_feat_excluded_unpriced=cf.get("C_feat_excluded_unpriced"),
                C_bookkeeping_excluded_unpriced=cf.get("C_bookkeeping_excluded_unpriced"),
                Cmeas=cf["Cmeas"], T_model_s=cf["T_model"], f_count=cf["f_count"], C_feat_excluded=cf["C_feat_excluded"],
                C_bookkeeping_excluded=cf["C_bookkeeping_excluded"], C_nn_arith=cf["C_nn_arith"],
                C_nn_timed=cf["C_nn_timed"], coverage=cf["coverage"], cost_convention=cf["cost_convention"],
                breakdown_f={k: v / pf for k, v in sorted(parts.items())}, price_table=tab)


def row_fields(row, price_root):
    cnt = row.get("counters") or {}
    n3 = int(row.get("n_three_step") or 0)
    q = q_stats(row)
    c = cost_of(row, price_root)
    att = sum(len(s.get("attempts") or []) for s in row.get("steps_log") or [])
    first_ok = sum(1 for s in row.get("steps_log") or [] if len(s.get("attempts") or []) == 1 and not s.get("substep_fallback"))
    out = dict(case=row["case"], arm=row["arm"], M=row["M"], dt=row.get("dt"), Nt=row.get("Nt"), T=row.get("T"),
               h_rk3=row.get("h_rk3"), status=row.get("status"), stable=row.get("stable"),
               rejected_regime=row.get("rejected_regime"), err_T_rel_l2=row.get("err_T_rel_l2"),
               err_T_scheme_norm=row.get("err_T_scheme_norm"), wall_s=row.get("wall_s"), wall_cold_s=row.get("wall_cold_s"),
               compile_s=row.get("compile_s"), n_three_step=n3,
               passes_per_step=(float(cnt.get("n_pass", 0)) / n3) if n3 else None,
               net_calls_per_step=(float(cnt.get("n_NN", 0)) / n3) if n3 else None, n_NN=cnt.get("n_NN"),
               nsubfb=row.get("nsubfb"), n_retry=cnt.get("n_retry"), n_reject_rate_gt1=cnt.get("n_reject_rate_gt1"),
               n_reject_slow=cnt.get("n_reject_slow"), n_reject_cap=cnt.get("n_reject_cap"),
               n_reject_diverged=cnt.get("n_reject_diverged"), n_reject_nonfinite_rate=cnt.get("n_reject_nonfinite_rate"),
               attempts=att, steps_first_attempt=first_ok, t_first_nonfinite=row.get("t_first_nonfinite"),
               acoustic_cfl_u0=row.get("acoustic_cfl_u0"), warm_start=row.get("warm_start"),
               halvings=row.get("halvings"), blowup=row.get("blowup"))
    out.update({k: v for k, v in q.items() if k != "step_max_q_D"})
    out.update({k: v for k, v in c.items() if k != "breakdown_f"})
    out["breakdown_f"] = json.dumps(c.get("breakdown_f") or {})
    return out


FIELDS = ("case", "arm", "M", "dt", "Nt", "T", "h_rk3", "status", "stable", "rejected_regime", "err_T_rel_l2",
          "err_T_scheme_norm", "Cmeas", "f_count", "T_model_s", "wall_s", "wall_cold_s", "compile_s", "C_feat_excluded",
          "C_bookkeeping_excluded", "C_nn_arith", "C_nn_timed", "coverage", "n_three_step", "passes_per_step", "attempts",
          "steps_first_attempt", "n_reject_rate_gt1", "n_reject_slow", "n_reject_cap", "n_reject_diverged",
          "n_reject_nonfinite_rate", "n_retry", "nsubfb", "n_NN", "net_calls_per_step", "q_measured", "q_map_max",
          "q_D_median", "q_D_p90", "q_D_max", "q_D_n", "q_phi_median", "q_phi_p90", "q_phi_max", "q_phi_n",
          "t_first_nonfinite", "blowup", "halvings", "acoustic_cfl_u0", "warm_start", "cost_status",
          "C_feat_excluded_unpriced", "C_bookkeeping_excluded_unpriced", "cost_convention", "price_table", "breakdown_f")


def table(a):
    rows = read_rows(a.out)
    if not rows:
        raise Refused("no rows under %s/json/cells" % a.out)
    flat = [row_fields(r, a.price_root) for r in rows]
    # L003: within one (case, M) every arm ran the same dt and N_t (s5_run.rung, one rule)
    by = {}
    for r in flat:
        if r["arm"] != "rk3":
            by.setdefault((r["case"], float(r["M"])), set()).add((r["dt"], r["Nt"]))
    clash = {k: v for k, v in by.items() if len(v) > 1}
    if clash:
        raise Refused("arms of one (case, M) ran different dt / N_t: %s" % clash)
    cd = os.path.join(a.out, "csv")
    os.makedirs(cd, exist_ok=True)
    with open(os.path.join(cd, "ft3d_rows.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(flat, key=lambda r: (r["case"], r["arm"], float(r["dt"] or 0))):
            w.writerow(r)
    md = os.path.join(a.out, "md", "FULLT_3D_TABLE.md")
    os.makedirs(os.path.dirname(md), exist_ok=True)
    g = lambda x, f="%.3g": (f % float(x)) if _fin(x) else "-"   # noqa: E731
    L = ["# 3-D full-T table: every (case, arm, dt), never pooled", "",
         "Error at T: relative l2 over all 5 N^3 entries (plotted) and the scheme's field-weighted norm, against the "
         "case's RK3 h_RK3/4 reference. C_meas in f-equivalents (feature builds and bookkeeping excluded, net forward at "
         "the arithmetic price); wall = median of the 3 timed runs after the cold run (s). passes/step = the g7 pass "
         "counter (every pass of every three-step attempt, rejected attempts included; the one-step solves of the start and "
         "of sub-step fallbacks are not passes) / the formula steps. q = the cost lane's q_map (median over attempts of "
         "the per-attempt median |d_k| / |d_{k-1}|, k >= 1) and the largest single pass rate.", "",
         "| case | arm | dt | N_t | status | error at T (rel l2) | error at T (scheme norm) | C_meas | f count | wall (s) | "
         "feature build excluded | passes/step | rejects rate>1 / slow / cap / non-finite | retries | fallbacks | "
         "net calls/step | q_map / largest pass rate | blow-up |",
         "|" + "---|" * 18]
    for r in sorted(flat, key=lambda r: (CASES.index(r["case"]) if r["case"] in CASES else 99, r["arm"],
                                         float(r["dt"] or 0))):
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s / %s | %s | %s | %s | %s / %s | %s |" % (
            r["case"], ARM_WORDS.get(r["arm"], r["arm"]), g(r["dt"], "%.4g"), r["Nt"], r["status"], g(r["err_T_rel_l2"]),
            g(r["err_T_scheme_norm"]), g(r.get("Cmeas"), "%.4g"), r.get("f_count", "-"), g(r["wall_s"], "%.3g"),
            g(r.get("C_feat_excluded")), g(r["passes_per_step"]), r["n_reject_rate_gt1"], r["n_reject_slow"],
            r["n_reject_cap"], r["n_reject_nonfinite_rate"], r["n_retry"], r["nsubfb"], g(r["net_calls_per_step"]),
            g(r["q_measured"]), g(r["q_map_max"]), r["blowup"] or "-"))
    with open(md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    bad = [r for r in flat if r.get("cost_status") != "ok"]
    say("table: %d rows -> %s, %s; %d rows without an ok cost" % (len(flat), cd, md, len(bad)))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "run", "ref8", "table"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--Ms", default=None, help="rungs (M = dt / h_RK3); default the case's ladder")
    ap.add_argument("--cend", default=None, help=argparse.SUPPRESS)      # tests only (with --Ms): the window
    ap.add_argument("--price-root", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plan":
            for c, arm, M, cend in plan():
                print("%s %s M %g (window %d h_RK3)" % (c, arm, M, cend))
            return 0
        if not a.out:
            raise Refused("--out required")
        if a.cmd == "table":
            if not a.price_root:
                raise Refused("--price-root required")
            return table(a)
        if not a.case:
            raise Refused("--case required")
        return run(a) if a.cmd == "run" else ref8(a)
    except Exception as e:                                # noqa: BLE001  Refused here or c3d.Refused (load_net)
        if type(e).__name__ != "Refused":
            raise
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
