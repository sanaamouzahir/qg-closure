#!/usr/bin/env python3
"""postrun_diag.py -- post-run analysis of the piece-stop / floor / net diagnostic job (diagjob SPEC, 11 Nov 2026).
Read-only on the job's output folders.  numpy + stdlib only (no pandas, no jax): runs on the laptop or as the job's
last stage.  Never changes a result: it only reads the per-pass / per-solve / per-step logs of each arm.

INPUT  every folder under --run that holds passes.csv + solves.csv + steps.csv (+ errors.csv, summary.json, row.json)
       is one (arm, flow) run.  Arm label: --alias maps the logged arm name OR the folder name to a label
       (e.g. --alias plain=A --alias net=C1).  Flows (case) are NEVER pooled: every table is per flow.

(1) WOULD-FIRE flags (computed here, never in the solver), per arm x flow x candidate x scope (full / piece, all depths
    and per depth):
      floor 1e-9 / 1.5e-9 / 3e-9 on |D_k|/nu (first pass with D/nu <= f; floor is tested before the reject, so a
        rejected solve is saved when the floor holds at or before its reject pass);
      reject at the applied rate > 1.05 / 1.1 (rejections the looser threshold would spare; what follows is NOT
        DETERMINED: the log ends at the reject);
      reject on the plain rate (first k >= 2 with q_plain > 1);
      gate upper limit (net passes with gate rate > 1: the net would not be called);
      cap on the correction (net passes with |c| > |d|);
      relative piece test F(q_k)*D_k <= theta*e  (first k >= 2, q capped 0.98 inside F; fired = k_fire < k_end),
        F in {q/(1-q), max(1, q/(1-q)), 1} x theta in {0.1, 0.3, 1} x e in {lagged, law, hermite[, hermite_noEinv]}.
    Firing at pass k accepts u_(k+1).  Leftover E_(k+1) = |u* - u_(k+1)|/nu by the NEXT-UPDATE estimator
      NXT = rho * D_(k+1)/nu   (k + 1 = last pass: tail rho*min(q_last, 0.98)*D_last/nu),
      rho = median E_(k+1)/D_(k+1) on converged data-run records (check 9: KH 0.840, TGV 0.977; recomputed from the
      data-run files with --calib when given, same code path as check9.calib(pre=True)).
    Leftover is reported in units of each estimate e; unsafe = leftover/e > 1.  Rejected solves the candidate would
    accept: counted, own passes saved, and the halving subtree avoided (top-most only, as check78); their leftover is
    NOT DETERMINED unless --truth gives the exact error at that pass (EXACT column).
    Estimates (all e/nu, the solver's scheme norm):
      law     C(flow, c0)*(h/h_RK3)^5/nu, C = median of the Richardson pairs within +-300 h_RK3 of the piece start
              (>= 3, else the flow median); pairs of piece_pass_validity_20261111 embedded below (same as valid.py,
              check 9, check 7/8), or --rich CSV.
      lagged  (pieces only, SPEC 'lagged previous piece') the previous ACCEPTED PIECE's e of the same run (its
              logged per-piece estimate if the log has one, else its law e), rescaled by (h/h_prev)^5; full attempts
              never feed it and get none; the source piece is recorded per row (e_src).
      hermite the reconstructed Hermite estimate on the saved steps (--hermite = the reference task's
              saved_<arm>_pieces.csv), with E^-1 ('hermite') and without ('hermite_noEinv'); the same file's
              e_prod (the piece's error against the RK3 reference) is used as a fourth unit, 'ref_measured'.
(2) ARM COMPARISON per flow (one table): raw counts (passes, f, J.f, L applies, L forms, inner solves, Krylov, net
    calls) and the priced cost (locked L40S table, from summary.json); structure (full steps accepted, pieces per
    depth accepted / rejected); share of rejections that follow a net call and their distance from the floor;
    inner-solve iterations / achieved tolerance per pass and per-field mean drift where the recorder logs them.
(3) ACCURACY RULE (check 12/13 fade method): every checkpoint over the last ~1000 h_RK3 within +-15% of arm A; no
    up-jump above 1.5x between marks after c = 600 (jitter_events convention); the whole curve vs A (ratio at every
    checkpoint and every step, time integral, and the fade-weighted integral with the measured fade rate
    lam = 0.0018 (KH) / 0.0013 (TGV) per h_RK3, so the reader sees how much of an early change the end still holds).

(4) JOB 2 (diagjob2 SPEC): every arm is compared with ITS baseline = the recorder's arm table (nof_core.baseline_of,
    imported from this folder: G1 G2 G3 -> C2, every other arm -> A; --baseline X overrides it for every arm).  Several
    --run roots (run_3 + run_2) are joined by (flow, N, arm); the same (flow, N, arm) in two folders is an ERROR.
    WORK-PRECISION per flow: today's scheme (A) against floor 1e-9 (B1) at every step count found, cost (cost_head,
    the one locked price table) against the error at T (scheme norm); the cost ratio B1 / A at EQUAL error, read at
    each arm's points on the other arm's curve by linear interpolation of log(cost) in log(error) between the two
    step counts whose errors bracket it (no extrapolation: outside the other curve's error range = NOT DETERMINED).
    The recorder's per-run fields are read by an explicit typed list (ROW_FIELDS, SUMMARY_FIELDS).

OUTPUT --out/<flow>/{wouldfire.csv, wouldfire_solves.csv, arms.csv, accuracy_points.csv, accuracy_steps.csv,
       accuracy_verdict.csv, runs.csv}, --out/work_precision/{work_precision.csv, work_precision_points.csv,
       <case>.png}, --out/REPORT.md (plain English, no LaTeX), --out/anomalies.txt.

usage  python postrun_diag.py --run ROOT [--run ROOT2] --out OUT [--alias plain=A] [--baseline X (all arms)]
                              [--hermite CSV] [--truth CSV] [--rich CSV] [--calib PER_RECORD PER_PASS]
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

QCAP, KMIN = 0.98, 2
FLOOR_DEFAULT = 3e-10
# nu of a solve from the LOG (floor_thr / floor of that solve) against nu recomputed by the reference task from the SAVED
# state (1 + |u^P| in the solver norm): the same float up to rounding, so any real difference is a wrong join or state
NU_RTOL = 1e-12


class NuMismatch(AssertionError):
    """nu from the log != nu recomputed from the saved state (never silent: postrun stops)"""


class DuplicateRun(AssertionError):
    """the same (flow, N, arm) found in two run folders (several --run roots): which one is meant is undecidable"""


# job 2: the recorder's per-run fields (nof.py plan_fields / finite_outputs), explicit list with each one's dtype
ROW_FIELDS = (("h_rk3", "float"), ("dt", "float"), ("Nt_planned", "int"), ("T", "float"))
SUMMARY_FIELDS = (("finite_guard_ok", "bool"), ("finite_guard_fired", "bool"), ("n_nonfinite_outputs", "int"),
                  ("err_T_finite", "bool"), ("err_T_scheme_norm", "float"), ("err_T_rel_l2", "float"), ("t0", "float"),
                  ("priced", "bool"), ("rc", "int"))


def typed_field(v, dtype):
    """(value, ok) of one JSON value by its declared dtype; None = absent (ok); a wrong type -> (None, False)"""
    if v is None:
        return None, True
    if dtype == "bool":
        return (v, True) if isinstance(v, bool) else (None, False)
    if dtype == "int":
        if isinstance(v, bool):
            return None, False
        if isinstance(v, int):
            return v, True
        if isinstance(v, float) and math.isfinite(v) and v == int(v):
            return int(v), True
        return None, False
    if dtype == "float":
        if isinstance(v, bool):
            return None, False
        if isinstance(v, (int, float)):
            return float(v), True
        if isinstance(v, str) and v.strip().lower() in ("nan", "inf", "-inf", "infinity", "-infinity"):
            return float(v), True
        return None, False
    raise ValueError("unknown dtype %r" % dtype)


def read_typed(src, fields, where, anom):
    out = {}
    for k, dt in fields:
        v, ok = typed_field(src.get(k), dt)
        if not ok:
            anom.append("%s: %s = %r is not a %s" % (where, k, src.get(k), dt))
        out[k] = v
    return out


def baseline_source():
    """(fn(arm) -> baseline arm, description): the recorder's arm table nof_core.baseline_of, imported from THIS folder
    (nof_core is backend-free: no jax, no file access at import).  A job-1 recorder has no baseline_of: its arm table
    has no baseline key, which baseline_of reads as A for every arm -- said so in the report."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import nof_core as K
    fn = getattr(K, "baseline_of", None)
    if fn is None:
        return (lambda arm: "A"), "nof_core without baseline_of (job-1 arm table: no baseline key = A for every arm)"
    return fn, "the recorder's arm table (nof_core.baseline_of: %s)" % ", ".join(
        "%s -> %s" % (a, fn(a)) for a in sorted(getattr(K, "DIAG_ARMS", {})))


def check_duplicates(runs):
    seen = {}
    for r in runs:
        k = (r.case, r.N, r.arm)
        if k in seen:
            raise DuplicateRun("STOP: flow %s N %d arm %s found twice: %s and %s (one (flow, N, arm) per analysis; "
                               "drop a --run root or relabel with --alias)" % (r.case, r.N, r.arm, seen[k], r.dir))
        seen[k] = r.dir


# work-precision (job 2 group W): today's scheme against floor 1e-9, cost against the error at T
WP_ARMS = ("A", "B1")
WP_INTERP = ("log(cost) linear in log(error at T) between the two step counts (adjacent in N) whose errors bracket the "
             "point's error; no extrapolation")
FLOW_WORDS = {"KHr_64": "Kelvin-Helmholtz", "TGVL_64": "Taylor-Green"}


def wp_curve(runs, case, arm):
    """[(N, cost_head, err_T, run)] of (case, arm), sorted by N; points without a priced cost or a finite error at T
    are left out and returned as (N, why)"""
    pts, out = [], []
    for r in runs:
        if r.case != case or r.arm != arm:
            continue
        cost = fnum((r.summary.get("cost") or {}).get("cost_head"))
        err = r.sf.get("err_T_scheme_norm")
        why = []
        if r.sf.get("priced") is False or not math.isfinite(cost):
            why.append("cost not priced")
        if r.sf.get("err_T_finite") is False or err is None or not (math.isfinite(err) and err > 0):
            why.append("no finite error at T")
        if r.sf.get("finite_guard_ok") is False:
            why.append("finite_guard_ok False")
        if why:
            out.append((r.N, "; ".join(why)))
        else:
            pts.append((r.N, cost, err, r))
    return sorted(pts, key=lambda x: x[0]), out


def loglog_at(curve, e):
    """cost on the curve at error e: [(cost, (N_lo, N_hi))] for every N-adjacent segment whose errors bracket e"""
    hits = []
    le = math.log(e)
    for (n0, c0, e0, _), (n1, c1, e1, _) in zip(curve[:-1], curve[1:]):
        a, b = math.log(e0), math.log(e1)
        if min(a, b) <= le <= max(a, b):
            w = 0.0 if a == b else (le - a) / (b - a)
            hits.append((math.exp(math.log(c0) + w * (math.log(c1) - math.log(c0))), (n0, n1)))
    return hits


def work_precision(runs, out):
    """per flow: the points table and the equal-error cost ratio B1 / A (both directions); figure per flow"""
    rows, prow, made = [], [], []
    for case in sorted({r.case for r in runs}):
        cur, skip = {}, {}
        for arm in WP_ARMS:
            cur[arm], skip[arm] = wp_curve(runs, case, arm)
            for n, c, e, r in cur[arm]:
                prow.append(dict(flow=case, arm=arm, N=n, cost_head=c, err_T_scheme_norm=e,
                                 err_T_rel_l2=r.sf.get("err_T_rel_l2"), dt=r.rf.get("dt"), h_rk3=r.rf.get("h_rk3"),
                                 T=r.rf.get("T"), Nt_planned=r.rf.get("Nt_planned"), dir=r.dir, used=True, why=""))
            for n, why in skip[arm]:
                prow.append(dict(flow=case, arm=arm, N=n, used=False, why=why))
        if not (cur["A"] and cur["B1"]):
            continue
        for at, other in (("B1", "A"), ("A", "B1")):
            for n, c, e, _r in cur[at]:
                hits = loglog_at(cur[other], e)
                row = dict(flow=case, point_arm=at, N=n, err_T_scheme_norm=e, cost_point=c, curve_arm=other,
                           interpolation=WP_INTERP)
                if not hits:
                    lo = min(x[2] for x in cur[other])
                    hi = max(x[2] for x in cur[other])
                    row.update(cost_curve=None, segment=None, cost_ratio_B1_over_A=None,
                               note="NOT DETERMINED: error %.3g outside the %s curve's range [%.3g, %.3g]" % (e, other, lo, hi))
                else:
                    cc, seg = hits[0]
                    ratio = (c / cc) if at == "B1" else (cc / c)
                    row.update(cost_curve=cc, segment="N%d-N%d" % seg, cost_ratio_B1_over_A=ratio,
                               note=("" if len(hits) == 1 else "error not monotone in N on the %s curve: %d segments "
                                     "bracket it, the first (lowest N) is used" % (other, len(hits))))
                rows.append(row)
        made.append(wp_figure(out, case, cur))
    d = os.path.join(out, "work_precision")
    write_csv(os.path.join(d, "work_precision.csv"), rows,
              ["flow", "point_arm", "N", "err_T_scheme_norm", "cost_point", "curve_arm", "cost_curve", "segment",
               "cost_ratio_B1_over_A", "note", "interpolation"])
    write_csv(os.path.join(d, "work_precision_points.csv"), prow,
              ["flow", "arm", "N", "cost_head", "err_T_scheme_norm", "err_T_rel_l2", "dt", "h_rk3", "T", "Nt_planned",
               "used", "why", "dir"])
    return rows, prow, [m for m in made if m]


def wp_figure(out, case, cur):
    """cost against the error at T, log-log, both arms (markers at the step counts); PNG; no text on the canvas"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    for arm, lab, mk in (("A", "today's scheme (floor 3e-10)", "o"), ("B1", "floor 1e-9", "s")):
        if cur.get(arm):
            ax.loglog([x[2] for x in cur[arm]], [x[1] for x in cur[arm]], marker=mk, label=lab)
    ax.set_xlabel("error at T (scheme norm)")
    ax.set_ylabel("cost (f-equivalents, locked L40S price table)")
    ax.set_title("Work-precision: %s" % FLOW_WORDS.get(case, case))
    ax.legend()
    fig.tight_layout()
    p = os.path.join(out, "work_precision", "%s.png" % case)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


class PriceTableMismatch(AssertionError):
    """the arms were not priced with ONE locked price table (SPEC pricing contract): postrun stops"""


def price_table_check(runs):
    """summary.json 'price_table_fingerprint' ({root, files, sha256}, nof.price_fingerprint) of EVERY run must carry the
    same sha256.  Missing on some runs while others have it = a mismatch (identity unknown).  Missing on all runs (logs
    older than the diag recorder) -> NOT RECORDED, returned for the report.  Returns the one-line verdict."""
    fp = {}
    for r in runs:
        v = r.summary.get("price_table_fingerprint")
        fp[r.dir] = (v.get("sha256") if isinstance(v, dict) else (v if isinstance(v, str) and v else None))
    have = {k: v for k, v in fp.items() if v}
    if not have:
        return "price table fingerprint NOT RECORDED in any run (older logs): the one-table contract is not checked"
    shas = sorted(set(have.values()))
    miss = sorted(k for k, v in fp.items() if not v)
    if len(shas) > 1 or miss:
        raise PriceTableMismatch("STOP: the arms were not priced with one locked price table: %s%s" % (
            "; ".join("%s -> %s" % (k, v) for k, v in sorted(have.items())),
            ("; no fingerprint: %s" % ", ".join(miss)) if miss else ""))
    return "price table: one fingerprint for all %d runs (sha256 %s)" % (len(fp), shas[0])
FLOOR_CANDS = (1e-9, 1.5e-9, 3e-9)
REJ_THR = (1.05, 1.1)
THETAS = (0.1, 0.3, 1.0)
LATE_WINDOW, ACC_TOL, JUMP, JUMP_FROM_C = 1000.0, 0.15, 1.5, 600.0
# rho = median E_(k+1)/D_(k+1), converged data-run solves  [measured, check 9 run_log.txt]
RHO_MEASURED = {"KHr_64": 0.8403917062696963, "TGVL_64": 0.9766772279082734}
# fade rate per h_RK3 (check 12: run_c2 KH N80 g 0.955 at dt = 25 h_RK3, TGV N65 g 0.96)  [inferred]
# the check 7/8/9 sources this file re-implements (not importable: module-level analysis) and the published table the
# equivalence test reproduces
CHECK9_SHA256 = "f085484030e12170dd945a7ed5a3c2982396227663c7ba681ca739e3b94f0fe4"        # pstop_check9_theta_sweep_20261111/code/check9.py
CHECK78_SHA256 = "f05ed1c2053b364ae2b6b8768e79a7957d9973e521d65440113e4150b6d9eb1c"       # pstop_check7_8_coarse_20261111/code/check78.py
CHECK9_TABLE_SHA256 = "5027fd5d4963fa5b7851dd823036ec77f215b51c3509c7574195c51753d18759"  # .../table_flow_depth_theta.csv
LAM_FADE = {"KHr_64": 0.0018, "TGVL_64": 0.0013}

# column aliases: first match wins (new recorder names first, then the run_c2 / nof_core names)
ALIASES = {
    "D_nu": ("D_over_nu",),
    "q_applied": ("q_applied", "q_D", "q_stop"),
    "q_plain": ("q_plain", "q_d"),
    "q_gate": ("q_gate", "q_phi"),
    "net_on": ("net_on",),
    "c_over_d": ("c_over_d",),
    "inner_it": ("solve_its", "inner_it", "n_krylov"),
    "inner_tol": ("solve_rel_true_max", "inner_tol"),
    "inner_tol_target": ("solve_tol_max", "inner_tol_target"),
    "e_logged": ("e_piece_list", "e_est", "e_piece"),
}

# Richardson pairs (case -> "c_start:C ..."), piece_pass_validity_20261111/richardson_pairs.csv, status == ok
RICH_EMBED = {
    "KHr_64": ("500.0:3.691637304195462e-15 500.0:3.526939825368621e-15 700.0:2.8019152429990555e-15 "
        "900.0:2.3519042762444733e-15 1100.0:1.90179086736275e-15 1300.0:2.1703290589191273e-15 "
        "1300.0:2.1585607068513295e-15 1300.0:2.308362023100427e-15 1500.0:2.267885100807321e-15 "
        "1500.0:1.7422155839414892e-15 1500.0:2.3560013029370303e-15 1700.0:2.156295763346929e-15 "
        "1900.0:2.388112386260167e-15 240.0:9.179850961033899e-15 400.0:5.5782926088912376e-15 "
        "400.0:6.0107253790023235e-15 560.0:5.085778955581022e-15 560.0:4.8031899871579265e-15 "
        "720.0:2.9638103211756614e-15 720.0:2.8479531200337986e-15 720.0:2.9457315053496073e-15 "
        "880.0:2.3285107196872142e-15 880.0:2.1749383614093975e-15 1040.0:1.995428598014912e-15 "
        "1040.0:1.9423817319521305e-15 1200.0:1.7880117179217753e-15 1200.0:1.793939462158725e-15 "
        "1360.0:2.361338598834582e-15 1360.0:1.900764476591074e-15 1520.0:2.4675432594427893e-15 "
        "1520.0:2.1154861728360053e-15 1520.0:2.4593623858827947e-15 1680.0:2.1710940047534033e-15 "
        "1840.0:2.3874685871639724e-15 1840.0:2.4178622169172813e-15 181.818182:1.0569777605138067e-14 "
        "181.818182:1.2358686271958695e-14 303.030303:7.015664349234731e-15 303.030303:7.297085363468907e-15 "
        "424.242424:5.319892740276521e-15 424.242424:5.7598080475082515e-15 545.454545:4.801626496583547e-15 "
        "666.666667:2.4790472940587552e-15 787.878788:3.038794683452018e-15 787.878788:2.865235637711127e-15 "
        "909.090909:2.1853730604218817e-15 1030.30303:2.0458616964680806e-15 1030.30303:2.0015004354525973e-15 "
        "1151.515152:1.889360404256703e-15 1151.515152:1.8452602366954833e-15 1272.727273:1.8887771435042223e-15 "
        "1272.727273:2.0877324395052194e-15 1515.151515:2.2588890843612207e-15 250.0:8.67700882103278e-15 "
        "250.0:8.999195890126272e-15 350.0:6.002694997871244e-15 550.0:4.65707692209036e-15 650.0:2.634171768395956e-15 "
        "750.0:2.980671663243557e-15 850.0:2.6702050569182953e-15 950.0:2.183490776099331e-15 "
        "950.0:2.1394756362777825e-15 1050.0:2.0301512935484855e-15 1150.0:1.8450237859507902e-15 "
        "1250.0:1.7537551930830779e-15 1350.0:2.3083590654167628e-15 1350.0:2.315779511279801e-15 "
        "1400.0:2.0995053644805814e-15 1400.0:1.6569350800887168e-15 1500.0:1.7422155839414892e-15 "
        "1500.0:2.3560013029370303e-15 1600.0:2.3179181220250797e-15 1700.0:2.156295763346929e-15 "
        "1750.0:2.2403765794022625e-15 1750.0:2.337190684345058e-15 1850.0:2.3506669659714938e-15 "
        "1950.0:2.396064520990009e-15 200.0:1.0684390608361066e-14 280.0:7.418963170666957e-15 "
        "360.0:5.994912621446274e-15 440.0:5.084864578876562e-15 440.0:4.543736794005842e-15 520.0:3.602128272401014e-15 "
        "600.0:4.640904637115687e-15 680.0:2.501270165716766e-15 680.0:2.688102734757401e-15 760.0:2.9942268831984917e-15 "
        "760.0:3.0971353237196028e-15 1000.0:2.046357569967631e-15 153.846154:1.5122972562256042e-14 "
        "215.384615:1.0011240654067997e-14 276.923077:7.843303995233293e-15 338.461538:6.7845631083586946e-15 "
        "400.0:6.086873068153054e-15 461.538462:4.672517811150977e-15 523.076923:3.678277630964152e-15 "
        "584.615385:5.094562699939708e-15 584.615385:4.865410873759291e-15 707.692308:2.798626138809807e-15 "
        "225.0:1.016134738903742e-14 "),
    "TGVL_64": ("300.0:4.1243715718919775e-16 700.0:1.0910039639594397e-16 700.0:1.3182585093656224e-16 "
        "900.0:6.938163827588811e-17 900.0:8.078594434083965e-17 1100.0:4.7603617707166763e-17 "
        "1300.0:3.70787137168969e-17 1500.0:2.7107882845813085e-17 1700.0:2.3926275394663093e-17 "
        "240.0:5.775504928430133e-16 400.0:2.9493009465361943e-16 560.0:1.7233961826525996e-16 "
        "560.0:1.820370954806191e-16 720.0:1.0739996256040476e-16 720.0:1.1826674940844819e-16 "
        "880.0:7.479669654997246e-17 880.0:8.106005275138909e-17 1040.0:5.314593807139657e-17 "
        "1040.0:5.122719752423086e-17 1200.0:4.149526573937319e-17 1200.0:4.3262030687549685e-17 "
        "1200.0:4.230604420674154e-17 1360.0:3.378823992573267e-17 1360.0:3.282336946127216e-17 "
        "1520.0:2.62713469316728e-17 1680.0:2.3369830832084154e-17 1840.0:2.4488346559143252e-17 "
        "787.878788:1.009239892501732e-16 550.0:2.086415634629748e-16 650.0:1.5662710788906693e-16 "
        "650.0:1.4127323889027188e-16 750.0:1.1614032981823475e-16 750.0:1.0529800635749754e-16 "
        "850.0:8.679877265974681e-17 1150.0:4.8088507679692037e-17 1250.0:4.180623097334727e-17 "
        "360.0:3.850793172113043e-16 520.0:2.0811703085981641e-16 600.0:1.6061070431473582e-16 "
        "680.0:1.3407804531266964e-16 760.0:1.1166624272957813e-16 840.0:8.488370097563843e-17 "
        "920.0:7.212143102191362e-17 1160.0:4.586197434570089e-17 1240.0:4.131761010203631e-17 "
        "1320.0:7.274259366544142e-17 1400.0:3.156679455163126e-17 "),
}


# ----------------------------------------------------------------------------------------------- small helpers
def fnum(x):
    if x is None:
        return math.nan
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() in ("none", "nan", "null"):
        return math.nan
    if s in ("True", "true"):
        return 1.0
    if s in ("False", "false"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return math.nan


def jlist(x):
    """a recorder JSON list of floats (None = non-finite) -> np.array; '' / None -> empty"""
    if x is None or (isinstance(x, str) and x.strip() in ("", "None", "null")):
        return np.array([])
    if isinstance(x, (int, float)):
        return np.array([float(x)])
    try:
        v = json.loads(x)
    except ValueError:
        return np.array([fnum(x)])
    if not isinstance(v, list):
        v = [v]
    return np.array([fnum(y) for y in v], float)


def first_finite(x):
    v = jlist(x)
    v = v[np.isfinite(v)]
    return float(v[0]) if len(v) else math.nan


def fbool(x):
    return str(x).strip() in ("True", "true", "1", "1.0")


def read_csv(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in cols})


def fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else repr(v)
    if v is None:
        return ""
    return v


def finite(v):
    v = np.asarray([x for x in v if x is not None], float)
    return v[np.isfinite(v)]


def med(v):
    v = finite(v)
    return float(np.median(v)) if len(v) else math.nan


def qnt(v, q):
    v = finite(v)
    return float(np.quantile(v, q)) if len(v) else math.nan


def frac_gt(v, t):
    v = finite(v)
    return float((v > t).mean()) if len(v) else math.nan


def pick(cols, key):
    for c in ALIASES[key]:
        if c in cols:
            return c
    return None


def geo(q):
    q = min(q, QCAP)
    return q / (1.0 - q)


FS = {"q/(1-q)": geo, "max(1,q/(1-q))": lambda q: max(1.0, geo(q)), "1": lambda q: 1.0}


# ----------------------------------------------------------------------------------------------- estimates
class Richardson:
    """C(flow, c): median of the pairs within +-300 h_RK3 of c (>= 3), else the flow median (valid.py / check 9)."""

    def __init__(self, path=None):
        self.p = {}
        if path:
            for r in read_csv(path):
                if r.get("status", "ok") != "ok":
                    continue
                self.p.setdefault(r["case"], []).append((fnum(r["c_start"]), fnum(r["C"])))
            self.src = path
        else:
            for case, s in RICH_EMBED.items():
                self.p[case] = [tuple(float(x) for x in t.split(":")) for t in s.split()]
            self.src = "embedded piece_pass_validity_20261111 richardson_pairs (status ok)"
        self.p = {k: np.asarray(v, float) for k, v in self.p.items()}

    def C(self, case, c):
        g = self.p.get(case)
        if g is None or not math.isfinite(c):
            return math.nan
        near = g[np.abs(g[:, 0] - c) <= 300.0, 1]
        return float(np.median(near)) if len(near) >= 3 else float(np.median(g[:, 1]))


def calib_rho(rec_path, pass_path):
    """check9.calib(pre=True): rho = median E_(k+1)/D_(k+1) over converged data-run records (per flow).
    rec_path = per_record.csv (nn2_highq_failure_investigation_20261111), pass_path = per_pass.csv (piece_pass_validity)."""
    rec = [r for r in read_csv(rec_path) if r["kind_v3"] == "piece"]
    seq = {}
    for r in read_csv(pass_path):
        seq.setdefault((r["step"], int(float(r["solve"]))), []).append(r)
    out = {}
    for r in rec:
        m = re.search(r"/solve(\d+)", r["solve_id"])
        g = seq.get((r["sample"], int(m.group(1)))) if m else None
        if not g:
            continue
        g = sorted(g, key=lambda x: int(float(x["k"])))
        D = np.array([fnum(x["D_over_nu"]) for x in g])
        k = int(float(r["k"]))
        if k >= len(D) or not np.isclose(D[k], fnum(r["Dnu_k_log"]), rtol=1e-6):
            continue
        if g[0]["status"] != "converged" or k + 1 >= len(D):
            continue
        e1 = fnum(r["e1_over_nu"])
        if math.isfinite(e1):
            out.setdefault(r["case"], []).append(e1 / D[k + 1])
    return {c: float(np.median(v)) for c, v in out.items()}


# ----------------------------------------------------------------------------------------------- one run
class Run:
    def __init__(self, d, alias):
        self.dir = d
        self.anom = []
        self.nu_checks = []                           # rel |nu_state - nu_log| / nu_log per joined saved solve
        self.nu_checks_thr = 0                        # ... of which nu_log came from the logged floor threshold
        self.nu_unchecked = 0                         # joined saved solves without a finite nu on one side
        P = read_csv(os.path.join(d, "passes.csv"))
        S = read_csv(os.path.join(d, "solves.csv"))
        self.steps = read_csv(os.path.join(d, "steps.csv"))
        self.errors = read_csv(os.path.join(d, "errors.csv")) if os.path.isfile(os.path.join(d, "errors.csv")) else []
        self.summary = self._json("summary.json")
        self.row = self._json("row.json")
        self.rf = read_typed(self.row, ROW_FIELDS, "%s row.json" % d, self.anom)
        self.sf = read_typed(self.summary, SUMMARY_FIELDS, "%s summary.json" % d, self.anom)
        if self.sf["finite_guard_ok"] is False:
            self.anom.append("%s: finite_guard_ok False (%s non-finite outputs; guard fired %s)" % (
                d, self.sf["n_nonfinite_outputs"], self.sf["finite_guard_fired"]))
        dt_, nt_, T_, t0_ = self.rf["dt"], self.rf["Nt_planned"], self.rf["T"], self.sf["t0"]
        if None not in (dt_, nt_, T_, t0_) and not abs(dt_ * nt_ - (T_ - t0_)) <= 1e-9 * abs(T_ - t0_):
            self.anom.append("%s: dt %r x Nt_planned %r != T %r - t0 %r" % (d, dt_, nt_, T_, t0_))
        first = (P or S or self.steps or [{}])[0]
        logged = str(first.get("arm") or self.summary.get("arm") or os.path.basename(d))
        leaf = os.path.basename(os.path.normpath(d))
        self.arm_logged = logged
        self.arm = alias.get(leaf, alias.get(logged, logged if logged == leaf else "%s:%s" % (logged, leaf)))
        self.case = str(first.get("case") or self.summary.get("case") or self.row.get("case"))
        self.N = int(fnum(first.get("N") or self.summary.get("N") or self.row.get("N") or 0))
        self.flow = "%s_N%d" % (self.case, self.N)
        self.hr = fnum(self.row.get("h_rk3") or self.summary.get("h_rk3"))
        fk = self.row.get("floor_knobs") or {}
        self.floor = fnum(fk.get("piece_floor")) if math.isfinite(fnum(fk.get("piece_floor"))) else FLOOR_DEFAULT
        if self.errors and math.isfinite(self.hr):
            self.tc0 = float(np.median([fnum(e["t"]) - fnum(e["c"]) * self.hr for e in self.errors]))
        else:
            self.tc0 = fnum(self.summary.get("t0") or self.row.get("t0"))
        self.cols = list(P[0].keys()) if P else []
        if "floor" in self.cols:                      # the live floor logged per pass (recorder 11 Nov) wins
            fv = finite([fnum(r.get("floor")) for r in P])
            if len(fv):
                self.floor = float(np.median(fv))
        self.scols = list(S[0].keys()) if S else []
        self.stcols = list(self.steps[0].keys()) if self.steps else []
        self.col = {k: pick(self.cols, k) for k in ALIASES}
        self.e_logged_col = pick(self.scols, "e_logged")
        t_from = {int(fnum(s["step"])): fnum(s["t_from"]) for s in self.steps}
        by = {}
        for r in P:
            by.setdefault((int(fnum(r["step"])), int(fnum(r["solve"]))), []).append(r)
        self.solves = []
        for s in S:
            key = (int(fnum(s["step"])), int(fnum(s["solve"])))
            rows = sorted(by.get(key, []), key=lambda r: int(fnum(r["k"])))
            if not rows:
                self.anom.append("%s %s: solve %s has no pass rows" % (self.arm, self.flow, key))
                continue
            self.solves.append(self._solve(s, rows, key, t_from))
        self.solves.sort(key=lambda x: (x["step"], x["solve"]))

    def _json(self, name):
        p = os.path.join(self.dir, name)
        if not os.path.isfile(p):
            return {}
        with open(p, encoding="utf8") as f:
            return json.load(f)

    def _nu(self, s, rows, key):
        """nu of ONE solve, from what the job logs: the logged floor threshold of that same solve, nu = floor_thr / floor
        (recorder: floor_thr = floor * nu, nu = the scheme's own pass_hook nu; rhem3: piece nu = 1 + |u^P|, full attempt
        nu = 1 + |predictor|, floor test |D_k| <= floor nu; arm A floor = 3e-10 = g10p's newton_tol = piece_floor).
        Every pass of the solve must give the same nu and solves.csv 'nu' must agree (anomaly otherwise).  Logs without
        floor_thr (older recorder): solves.csv 'nu'."""
        nu_s = fnum(s.get("nu"))
        v = []
        for r in rows:
            t, f = fnum(r.get("floor_thr")), fnum(r.get("floor"))
            if math.isfinite(t) and math.isfinite(f) and f > 0:
                v.append(t / f)
        if not v:
            return nu_s, "solves.csv nu"
        nu = v[0]
        if any(abs(x - nu) > NU_RTOL * nu for x in v):
            self.anom.append("%s %s solve %s: floor_thr / floor differs between passes %s" % (self.arm, self.flow, key, v))
        if math.isfinite(nu_s) and abs(nu_s - nu) > NU_RTOL * nu:
            self.anom.append("%s %s solve %s: floor_thr / floor %r != solves.csv nu %r" % (self.arm, self.flow, key, nu,
                                                                                          nu_s))
        return nu, "floor_thr / floor"

    def _seq(self, rows, key):
        c = self.col[key]
        return np.array([fnum(r[c]) for r in rows]) if c else np.full(len(rows), math.nan)

    def _solve(self, s, rows, key, t_from):
        kind = s["kind"]
        t0 = fnum(s.get("t0"))
        if not math.isfinite(t0):
            t0 = t_from.get(key[0], math.nan)
        h = fnum(s["h"])
        nu, nu_src = self._nu(s, rows, key)
        D = self._seq(rows, "D_nu")
        qa = self._seq(rows, "q_applied")
        acc = fbool(s["ok"])
        n = len(rows)
        last = rows[-1]
        reason = s.get("reason", "")
        # the logged production end: accepted at the floor, rejected at the rate test (else 'other' and counted)
        if acc and str(last.get("test")) == "floor" and not (D[-1] <= self.floor * (1 + 1e-9)):
            self.anom.append("%s %s solve %s accepted with D/nu %.3g > floor %.3g (stop %s)" % (
                self.arm, self.flow, key, D[-1], self.floor, last.get("test")))
        rej_rate = (not acc) and (last.get("test") == "rate_gt1" or "rate" in str(reason))
        sv = dict(step=key[0], solve=key[1], kind=kind, depth=int(fnum(s.get("depth")) or 0), h=h, nu=nu, nu_src=nu_src,
                  t0=t0,
                  c0=(t0 - self.tc0) / self.hr if math.isfinite(self.hr) else math.nan, Hh=h / self.hr,
                  acc=acc, n=n, k_end=n - 1, D=D, qa=qa, qp=self._seq(rows, "q_plain"), qg=self._seq(rows, "q_gate"),
                  net=self._seq(rows, "net_on"), cod=self._seq(rows, "c_over_d"), it=self._seq(rows, "inner_it"),
                  tol=self._seq(rows, "inner_tol"), tolt=self._seq(rows, "inner_tol_target"), reason=reason, rej_rate=rej_rate, stop_test=last.get("test"),
                  # the recorder's e_piece is ABSOLUTE (recorder READY, flag 1: C fitted on the absolute norm) -> / nu
                  e_logged=(first_finite(s.get(self.e_logged_col)) / nu) if self.e_logged_col else math.nan,
                  stop_kind=s.get("stop_kind") or (last.get("test") if acc else None),
                  extra={k: v for k, v in rows[-1].items()})
        if not np.isfinite(D).all():
            self.anom.append("%s %s solve %s: non-finite D/nu in the log" % (self.arm, self.flow, key))
        return sv


# ----------------------------------------------------------------------------------------------- estimates per solve
def attach_estimates(run, rich, herm, rho):
    prev = None  # (e_abs, h, (step, solve)) of the previous accepted PIECE (SPEC: lagged previous piece)
    nlag = 0
    for s in run.solves:
        Cv = rich.C(run.case, s["c0"])
        s["e_law"] = Cv * s["Hh"] ** 5 / s["nu"] if math.isfinite(Cv) else math.nan
        base = s["e_logged"] if math.isfinite(s["e_logged"]) else s["e_law"]
        is_piece = s["kind"] == "piece"
        s["e_lagged"] = (prev[0] * (s["h"] / prev[1]) ** 5 / s["nu"]) if (prev and is_piece) else math.nan
        s["e_lagged_src"] = ("piece step %d solve %d" % prev[2]) if (prev and is_piece) else None
        hrow = herm.get((run.arm, run.arm_logged, run.case, run.N, s["step"], s["solve"]))
        if hrow:
            check_nu(run, s, hrow)
            for hk, (hv, rel) in hrow["vals"].items():
                s["e_" + hk] = hv if rel else hv / s["nu"]          # absolute -> divided by the LOG's nu of this solve
        if is_piece and s["acc"] and math.isfinite(base):
            prev = (base * s["nu"], s["h"], (s["step"], s["solve"]))
            nlag += 1
        r = rho.get(run.case, 1.0)
        D, qa, n = s["D"], s["qa"], s["n"]
        s["tail"] = r * min(qa[-1], QCAP) * D[-1] if math.isfinite(qa[-1]) else r * QCAP * D[-1]
        s["rho"] = r
    run.e_lag_src = ("logged per-piece estimate" if run.e_logged_col else "law e") + " of the previous accepted piece"


def check_nu(run, s, hrow):
    """the assert: nu recomputed from the saved state (reference task, 1 + |u^P| through the solver's norm) == nu from
    the log (floor_thr / floor of the same solve), on every joined saved solve where both exist"""
    ns, nl = hrow.get("nu_state", math.nan), s["nu"]
    if not (math.isfinite(ns) and math.isfinite(nl)):
        run.nu_unchecked += 1
        return
    rel = abs(ns - nl) / abs(nl)
    run.nu_checks.append(rel)
    run.nu_checks_thr += int(s.get("nu_src") == "floor_thr / floor")
    if not rel <= NU_RTOL:
        raise NuMismatch("STOP (reconcile before any verdict): run %s (arm %s, flow %s) step %s solve id %s: nu "
                         "recomputed from the saved state = %r, nu from the log (%s) = %r, rel diff %.3g > %g"
                         % (run.dir, run.arm, run.flow, s["step"], s["solve"], ns, s.get("nu_src"), nl, rel, NU_RTOL))


def nxt(s, kk):
    """next-update leftover E_(kk+1) (contracting solves only)"""
    return s["rho"] * s["D"][kk + 1] if kk + 1 < s["n"] else s["tail"]


def _n_of(x):
    """'N0080' / '80' / 80 -> 80; '' / None -> None"""
    t = "" if x is None else str(x).strip().lstrip("Nn")
    return int(float(t)) if t not in ("", "None", "nan") else None


def load_hermite(path):
    """The reference task's saved-steps table (ref_pieces.py report/saved_<arm>_pieces.csv): arm, case, N, step,
    solve (= the recorder's solve id, the join key with passes.csv / solves.csv), nu_state (1 + |u^P| recomputed from
    the saved state), e_herm_E (Hermite with E^-1), e_herm_noE (without), e_prod (|u1 - u_ref|, the piece's measured
    error against the RK3 h_RK3/4 reference).  Values are ABSOLUTE: attach_estimates divides them by the LOG's nu of
    the joined solve (never by the file's), after check_nu.  Also accepted (already / nu): e_herm_over_nu,
    e_herm_noEinv_over_nu.  Key: (case, N, step, solve); arm tried as label, logged name, any."""
    out = {}
    if not path:
        return out
    rows = read_csv(path)
    if rows and "solve" not in rows[0]:
        raise ValueError("%s: no 'solve' column (the recorder's solve id); an older reference-task table cannot be "
                         "joined" % path)
    for r in rows:
        vals = {}
        for name, cands in (("hermite", ("e_herm_E", "e_herm_over_nu", "e_herm")),
                            ("hermite_noEinv", ("e_herm_noE", "e_herm_noEinv_over_nu", "e_herm_noEinv")),
                            ("ref_measured", ("e_prod",))):
            for c in cands:
                if c in r and math.isfinite(fnum(r[c])):
                    vals[name] = (fnum(r[c]), c.endswith("_over_nu"))
                    break
        key = (r.get("case"), _n_of(r.get("N")), int(fnum(r["step"])), int(fnum(r["solve"])))
        out.setdefault(key, {})[r.get("arm") or "*"] = dict(vals=vals, nu_state=fnum(r.get("nu_state")))
    return out


class HermLookup(dict):
    def __init__(self, raw):
        super().__init__()
        self.raw = raw

    def get(self, key, default=None):
        arm, logged, case, N, step, solve = key
        d = self.raw.get((case, N, step, solve)) or self.raw.get((case, None, step, solve))
        if not d:
            return default
        for a in (arm, logged, "*"):
            if a in d:
                return d[a]
        return default


def load_truth(path):
    """CSV: case, step, solve, k, E_over_nu (= |u* - u_k|/nu, exact root from the reference task), optional arm."""
    out = {}
    if not path:
        return out
    for r in read_csv(path):
        out.setdefault((r.get("arm", "*"), r["case"], int(fnum(r["step"])), int(fnum(r["solve"]))), {})[
            int(fnum(r["k"]))] = fnum(r["E_over_nu"])
    return out


# ----------------------------------------------------------------------------------------------- subtree / ancestry
def tree(run):
    """for each rejected solve: subtree passes (solves it would make unnecessary) and its rejected ancestors (check78)"""
    by_step = {}
    for s in run.solves:
        by_step.setdefault(s["step"], []).append(s)
    for st, ss in by_step.items():
        pcs = [x for x in ss if x["kind"] == "piece"]
        for s in ss:
            s["sub"], s["anc"] = 0, []
            if s["acc"]:
                continue
            if s["kind"] != "piece":                  # a rejected full attempt: every piece of the step follows it
                s["sub"] = sum(x["n"] for x in pcs)
                continue
            H, t0 = s["h"], s["t0"]
            s["anc"] = [x["solve"] for x in ss if x["solve"] < s["solve"] and not x["acc"] and
                        (x["kind"] != "piece" or (x["h"] > H * (1 + 1e-9) and x["t0"] - 1e-12 <= t0 < x["t0"] + x["h"] * (1 - 1e-9)))]
            s["sub"] = sum(x["n"] for x in pcs if x["solve"] > s["solve"] and x["h"] < H * (1 - 1e-9) and
                           t0 - 1e-12 <= x["t0"] < t0 + H * (1 - 1e-9))


# ----------------------------------------------------------------------------------------------- (1) would-fire
def est_names(runs):
    names = ["lagged", "law"]
    for r in runs:
        for s in r.solves:
            for k in ("hermite", "hermite_noEinv", "ref_measured"):
                if ("e_" + k) in s and k not in names:
                    names.append(k)
    if "hermite" not in names:
        names.append("hermite")
    return names


def fire_floor(s, f):
    k = next((k for k in range(s["n"]) if s["D"][k] <= f), None)
    if k is None:
        return None
    return k if (k < s["k_end"] or (not s["acc"] and k <= s["k_end"])) else None


def fire_rel(s, Ff, th, e):
    if s["kind"] != "piece" or not math.isfinite(e):
        return None
    k = next((k for k in range(KMIN, s["n"]) if math.isfinite(s["qa"][k]) and Ff(s["qa"][k]) * s["D"][k] <= th * e), None)
    return k if (k is not None and k < s["k_end"]) else None


def evaluate(run, ests, truth):
    """returns (cell rows, per-solve fired rows) for one run"""
    cand = []
    for f in FLOOR_CANDS:
        cand.append(("floor", "floor %.3g" % f, ("full", "piece"), lambda s, e, f=f: fire_floor(s, f), "accept", ests))
    for fn, Ff in FS.items():
        for th in THETAS:
            for en in ests:
                cand.append(("relative", "F=%s theta=%g" % (fn, th), ("piece",),
                             lambda s, e, Ff=Ff, th=th: fire_rel(s, Ff, th, e), "accept", (en,)))
    cells, fired_rows = [], []
    tkey = lambda s: truth.get((run.arm, run.case, s["step"], s["solve"])) or truth.get(("*", run.case, s["step"], s["solve"])) or {}
    for fam, name, scopes, fn, eff, enames in cand:
        for en in enames:
            res = {}
            for s in run.solves:
                if s["kind"] not in scopes:
                    continue
                e = s.get("e_" + en, math.nan)
                k = fn(s, e)
                res[(s["step"], s["solve"])] = k
            firing = {key for key, k in res.items() if k is not None}
            for s in run.solves:
                key = (s["step"], s["solve"])
                if key not in res:
                    continue
                k = res[key]
                e = s.get("e_" + en, math.nan)
                kk = k if k is not None else s["k_end"]
                s["_k"] = k
                s["_kk"] = kk
                s["_e"] = e
                s["_left"] = nxt(s, kk) if s["acc"] else math.nan
                ex = tkey(s).get(kk + 1, math.nan) if (s["acc"] or k is not None) else math.nan
                s["_exact"] = ex
                s["_top"] = (not s["acc"]) and k is not None and not any((s["step"], a) in firing for a in s.get("anc", []))
                if k is not None:
                    fired_rows.append(dict(arm=run.arm, flow=run.flow, family=fam, candidate=name, estimate=en,
                                           step=s["step"], solve=s["solve"], kind=s["kind"], depth=s["depth"],
                                           h_over_hRK3=s["Hh"], c0=s["c0"], accepted_logged=s["acc"], npass=s["n"],
                                           k_end=s["k_end"], k_fire=k, saved_own=s["k_end"] - k,
                                           subtree_passes=(s["sub"] if not s["acc"] else 0), top_most=s["_top"],
                                           D_fire_over_nu=s["D"][k], q_fire=s["qa"][k], e_over_nu=e,
                                           left_NXT_over_nu=s["_left"], left_NXT_over_e=s["_left"] / e if s["acc"] else math.nan,
                                           left_EXACT_over_e=ex / e,
                                           e_src=(s.get("e_lagged_src") if en == "lagged" else en)))
            for scope in scopes:
                sel = [s for s in run.solves if s["kind"] == scope and (s["step"], s["solve"]) in res]
                depths = sorted({s["depth"] for s in sel}) if scope == "piece" else []
                for dep in ["all"] + depths:
                    g = sel if dep == "all" else [s for s in sel if s["depth"] == dep]
                    if not g:
                        continue
                    cells.append(cell(run, fam, name, en, scope, dep, g))
    # rate / gate / cap families (no estimate)
    cells += other_families(run)
    return cells, fired_rows


def cell(run, fam, name, en, scope, dep, g):
    a = [s for s in g if s["acc"]]
    r = [s for s in g if not s["acc"]]
    af = [s for s in a if s["_k"] is not None]
    rf = [s for s in r if s["_k"] is not None]
    rt = [s for s in rf if s["_top"]]
    lo = [s["_left"] / s["_e"] for s in a if math.isfinite(s["_e"])]
    lof = [s["_left"] / s["_e"] for s in af if math.isfinite(s["_e"])]
    exf = [s["_exact"] / s["_e"] for s in af if math.isfinite(s["_e"])]
    exr = [s["_exact"] / s["_e"] for s in rf if math.isfinite(s["_e"])]
    return dict(arm=run.arm, flow=run.flow, family=fam, candidate=name, estimate=en, scope=scope, depth=dep,
                h_over_hRK3=med([s["Hh"] for s in g]), n_acc=len(a), passes_acc=sum(s["n"] for s in a),
                n_rej=len(r), passes_rej=sum(s["n"] for s in r),
                e_missing=sum(1 for s in g if not math.isfinite(s["_e"])),
                acc_fired=len(af), passes_saved_acc=sum(s["k_end"] - s["_k"] for s in af),
                saved_share_acc=(sum(s["k_end"] - s["_k"] for s in af) / max(1, sum(s["n"] for s in a))),
                rej_would_accept=len(rf), rej_would_accept_top=len(rt),
                rej_own_passes_saved=sum(s["k_end"] - s["_k"] for s in rf),
                rej_subtree_passes_top=sum(s["sub"] for s in rt),
                passes_saved_total=sum(s["k_end"] - s["_k"] for s in af) + sum(s["k_end"] - s["_k"] for s in rt) + sum(s["sub"] for s in rt),
                left_over_e_median=med(lo), left_over_e_p95=qnt(lo, 0.95), unsafe_frac=frac_gt(lo, 1.0),
                fired_left_over_e_median=med(lof), fired_unsafe_frac=frac_gt(lof, 1.0), fired_unsafe_n=int(sum(1 for x in finite(lof) if x > 1)),
                fired_exact_n=len(finite(exf)), fired_exact_median=med(exf), fired_exact_unsafe_frac=frac_gt(exf, 1.0),
                rej_exact_n=len(finite(exr)), rej_exact_median=med(exr), rej_exact_unsafe_frac=frac_gt(exr, 1.0),
                floor_over_e_median=med([run.floor / s["_e"] for s in a if math.isfinite(s["_e"])]),
                note=("rejected-then-accepted leftover NOT DETERMINED without --truth" if rf and not len(finite(exr)) else ""))


def other_families(run):
    out = []
    for scope in ("full", "piece"):
        g = [s for s in run.solves if s["kind"] == scope]
        if not g:
            continue
        rej = [s for s in g if not s["acc"]]
        base = dict(arm=run.arm, flow=run.flow, estimate="-", scope=scope, depth="all",
                    n_acc=len(g) - len(rej), passes_acc=sum(s["n"] for s in g if s["acc"]),
                    n_rej=len(rej), passes_rej=sum(s["n"] for s in rej))
        for thr in REJ_THR:
            sp = [s for s in rej if s["rej_rate"] and math.isfinite(s["qa"][-1]) and s["qa"][-1] <= thr]
            top = [s for s in sp if not any(a in {x["solve"] for x in sp if x["step"] == s["step"]} for a in s.get("anc", []))]
            out.append(dict(base, family="reject_threshold", candidate="reject at applied rate > %g" % thr,
                            rej_spared=len(sp), rej_spared_top=len(top), rej_spared_q_median=med([s["qa"][-1] for s in sp]),
                            passes_at_stake_top=sum(s["sub"] for s in top),
                            rej_spared_D_over_floor_median=med([s["D"][-1] / run.floor for s in sp]),
                            note="outcome after the spared pass NOT DETERMINED (log ends at the reject)"))
        # reject on the plain rate
        a2r, r_earlier, r_saved, r_none = 0, 0, 0, 0
        for s in g:
            k = next((k for k in range(KMIN, s["n"]) if math.isfinite(s["qp"][k]) and s["qp"][k] > 1), None)
            if s["acc"]:
                if k is not None and k < s["k_end"]:
                    a2r += 1
            else:
                if k is not None and k < s["k_end"]:
                    r_earlier += 1
                    r_saved += s["k_end"] - k
                elif s["rej_rate"] and (k is None or k > s["k_end"]):
                    r_none += 1
        out.append(dict(base, family="reject_plain_rate", candidate="reject on the plain rate > 1",
                        acc_would_reject=a2r, rej_earlier=r_earlier, rej_own_passes_saved=r_saved,
                        rej_not_rejected_at_logged_pass=r_none,
                        q_plain_logged=("yes" if run.col["q_plain"] else "NOT RECORDED"),
                        note="accepted->rejected: the halving subtree it would add is NOT DETERMINED"))
        for fam, cname, test in (("gate_upper", "gate rate > 1: net not called", lambda s, k: s["qg"][k] > 1),
                                 ("cap_c", "|c| > |d|: correction capped", lambda s, k: s["cod"][k] > 1)):
            hits, solv, rejs, atrej = 0, 0, 0, 0
            for s in g:
                ks = [k for k in range(s["n"]) if s["net"][k] == 1 and math.isfinite(s["qg"][k] if fam == "gate_upper" else s["cod"][k]) and test(s, k)]
                if ks:
                    hits += len(ks)
                    solv += 1
                    rejs += int(not s["acc"])
                    atrej += int((not s["acc"]) and s["k_end"] in ks)
            out.append(dict(base, family=fam, candidate=cname, net_passes_hit=hits, solves_hit=solv,
                            solves_hit_rejected=rejs, hit_at_reject_pass=atrej,
                            net_calls=int(sum(np.nansum(s["net"]) for s in g)),
                            note="effect on the iteration NOT DETERMINED (counts of where it would act)"))
    return out


# ----------------------------------------------------------------------------------------------- (2) arm table
def L_counts(run):
    la = lf = 0
    for name in ("solves.csv",):
        for r in read_csv(os.path.join(run.dir, name)):
            try:
                led = json.loads(r.get("ledger") or "{}")
            except ValueError:
                continue
            for k, v in led.items():
                key = k.split("|", 1)[-1]
                if key == "L_apply":
                    la += int(v)
                elif key.startswith("L_form"):
                    lf += int(v)
    return la, lf


def drift_cols(cols):
    return [c for c in cols if re.match(r"^(mean_|field_mean_|mean\[)", c)]


def arm_row(run):
    sm, cost = run.summary, (run.summary.get("cost") or {})
    cnt = cost.get("counts") or {}
    full = [s for s in run.solves if s["kind"] == "full"]
    pcs = [s for s in run.solves if s["kind"] == "piece"]
    rej = [s for s in run.solves if not s["acc"]]
    r_net = [s for s in rej if s["net"][-1] == 1]
    r_net2 = [s for s in rej if s["net"][-1] == 1 or (s["n"] >= 2 and s["net"][-2] == 1)]
    la, lf = L_counts(run)
    row = dict(arm=run.arm, arm_logged=run.arm_logged, flow=run.flow, steps=len(run.steps),
               completed=sm.get("completed"), status=sm.get("status"),
               full_attempts=len(full), full_accepted=sum(s["acc"] for s in full), full_rejected=sum(not s["acc"] for s in full),
               steps_fell_back=sum(1 for s in run.steps if fbool(s.get("fell_back"))),
               pieces=len(pcs), pieces_accepted=sum(s["acc"] for s in pcs), pieces_rejected=sum(not s["acc"] for s in pcs))
    for d in sorted({s["depth"] for s in pcs}):
        row["pieces_d%d_acc" % d] = sum(1 for s in pcs if s["depth"] == d and s["acc"])
        row["pieces_d%d_rej" % d] = sum(1 for s in pcs if s["depth"] == d and not s["acc"])
    row.update(passes_total=sum(s["n"] for s in run.solves), passes_full=sum(s["n"] for s in full),
               passes_pieces=sum(s["n"] for s in pcs),
               passes_per_step=sum(s["n"] for s in run.solves) / max(1, len(run.steps)),
               passes_rejected_solves=sum(s["n"] for s in rej),
               net_calls=int(sum(np.nansum(s["net"]) for s in run.solves)),
               n_f=cnt.get("n_f"), n_f_fd=cnt.get("n_f_fd"), n_Jf=cnt.get("n_Jf"), n_Jf_fd=cnt.get("n_Jf_fd"),
               L_apply=la, L_form=lf, n_Lform=cnt.get("n_Lform"), n_Lrefresh=cnt.get("n_Lrefresh"),
               inner_solves=(cnt.get("n_solve_real", 0) or 0) + (cnt.get("n_solve_complex", 0) or 0) if cnt else None,
               n_krylov=cnt.get("n_krylov"), n_net_calls_ledger=cnt.get("n_net_calls"), net_MACs=cnt.get("net_MACs"),
               cost_head=cost.get("cost_head"), cost_total=cost.get("cost_total"), cost_start=cost.get("cost_start"),
               cost_status=cost.get("cost_status"), priced=sm.get("priced"),
               price_table=os.path.basename(str(cost.get("price_table") or "")))
    for k, v in cost.items():
        if "record" in k and not isinstance(v, dict):
            row["record_only_" + k] = v
    if isinstance(cost.get("record_only"), dict):
        for k, v in cost["record_only"].items():
            row["record_only_" + k] = v
    row.update(rejections=len(rej), rej_after_net_at_reject_pass=len(r_net),
               rej_after_net_share=len(r_net) / len(rej) if rej else math.nan,
               rej_after_net_this_or_prev_pass=len(r_net2),
               rej_after_net_this_or_prev_share=len(r_net2) / len(rej) if rej else math.nan,
               rej_D_over_floor_median=med([s["D"][-1] / run.floor for s in rej]),
               rej_D_over_floor_p10=qnt([s["D"][-1] / run.floor for s in rej], 0.1),
               rej_D_over_floor_p90=qnt([s["D"][-1] / run.floor for s in rej], 0.9),
               rej_after_net_D_over_floor_median=med([s["D"][-1] / run.floor for s in r_net]),
               rej_no_net_D_over_floor_median=med([s["D"][-1] / run.floor for s in rej if s not in r_net]),
               floor=run.floor)
    its = np.concatenate([s["it"] for s in run.solves]) if run.solves else np.array([])
    tols = np.concatenate([s["tol"] for s in run.solves]) if run.solves else np.array([])
    row["inner_it_per_pass_mean"] = float(np.nanmean(its)) if np.isfinite(its).any() else "not recorded"
    row["inner_it_per_pass_max"] = float(np.nanmax(its)) if np.isfinite(its).any() else "not recorded"
    row["inner_it_source"] = run.col["inner_it"] or "not recorded"
    row["inner_tol_achieved_median"] = med(tols) if np.isfinite(tols).any() else "not recorded"
    row["inner_tol_achieved_max"] = float(np.nanmax(tols)) if np.isfinite(tols).any() else "not recorded"
    if "field_mean" in run.stcols:
        M = [jlist(st.get("field_mean")) for st in run.steps]
        M = [m for m in M if len(m)]
        if M:
            nf = max(len(m) for m in M)
            M = np.array([np.pad(m, (0, nf - len(m)), constant_values=np.nan) for m in M])
            for i in range(nf):
                v = M[:, i]
                ok = np.isfinite(v)
                if ok.any():
                    v0 = v[ok][0]
                    row["field%d_mean_first" % i] = float(v0)
                    row["field%d_drift_final" % i] = float(v[ok][-1] - v0)
                    row["field%d_drift_maxabs" % i] = float(np.max(np.abs(v[ok] - v0)))
        else:
            row["field_mean_drift"] = "not recorded"
    else:
        dc = drift_cols(run.stcols)
        for c in dc:
            v = np.array([fnum(st[c]) for st in run.steps])
            ok = np.isfinite(v)
            if ok.any():
                row["drift_final_" + c] = float(v[ok][-1] - v[ok][0])
                row["drift_maxabs_" + c] = float(np.max(np.abs(v[ok] - v[ok][0])))
        if not dc:
            row["field_mean_drift"] = "not recorded"
    # per-field mean of the net correction c (net passes) and per-field share of the update (all passes)
    rows = read_csv(os.path.join(run.dir, "passes.csv")) if ("c_mean" in run.cols or "D_share" in run.cols) else []
    ncol = run.col["net_on"] or "net_on"
    for col, tag, only_net in (("c_mean", "c_mean", True), ("c_mean_raw", "c_mean_raw", True), ("D_share", "D_share", False)):
        if col not in run.cols:
            continue
        V = [jlist(r.get(col)) for r in rows if (not only_net or fnum(r.get(ncol)) == 1)]
        V = [v for v in V if len(v)]
        if not V:
            continue
        nf = max(len(v) for v in V)
        V = np.array([np.pad(v, (0, nf - len(v)), constant_values=np.nan) for v in V])
        for i in range(nf):
            x = V[:, i][np.isfinite(V[:, i])]
            if len(x):
                row["%s_field%d_mean" % (tag, i)] = float(np.mean(x))
                if tag != "D_share":
                    row["%s_field%d_maxabs" % (tag, i)] = float(np.max(np.abs(x)))
    tt = np.concatenate([s["tolt"] for s in run.solves]) if run.solves else np.array([])
    if np.isfinite(tt).any():
        row["inner_tol_target_max"] = float(np.nanmax(tt))
    rs = run.summary.get("record_only") or run.summary.get("record") or {}
    if isinstance(rs, dict):
        for k, v in rs.items():
            if isinstance(v, (int, float)):
                row["record_only_" + k] = v
    sk = {}
    for s_ in run.solves:
        if s_["acc"]:
            key = "%s_%s" % (s_["kind"], s_.get("stop_kind") or "?")
            sk[key] = sk.get(key, 0) + 1
    row["stop_kinds_accepted"] = " ".join("%s:%d" % kv for kv in sorted(sk.items()))
    return row


# ----------------------------------------------------------------------------------------------- (3) accuracy
def direction(bad):
    bad = list(bad)
    if not bad:
        return ""
    hi, lo = any(r > 1 for r in bad), any(r < 1 for r in bad)
    return "mixed" if (hi and lo) else ("worse" if hi else "better")


def verdict(late, jump, dirn):
    if late == "PASS" and jump == "PASS":
        return "PASS (unchanged)"
    why = []
    if late != "PASS":
        why.append("late error %s than A by more than 15%%" % ({"worse": "higher", "better": "lower"}.get(dirn, "both higher and lower")))
    if jump != "PASS":
        why.append("up-jump above 1.5x")
    return "FAIL: " + "; ".join(why)


def err_points(run):
    pts = {}
    for e in run.errors:
        v = fnum(e.get("scheme_norm"))
        if math.isfinite(v):
            pts[int(round(fnum(e["c"])))] = v
    return pts


def err_steps(run):
    out = []
    for s in run.steps:
        v = fnum(s.get("eps_scheme"))
        t = fnum(s.get("t"))
        if math.isfinite(v) and math.isfinite(t):
            out.append(((t - run.tc0) / run.hr, v))
    return out


def accuracy(base, run):
    pb, pa = err_points(base), err_points(run)
    cs = sorted(set(pb) & set(pa))
    pts = []
    for i, c in enumerate(cs):
        r = pa[c] / pb[c]
        jump_arm = pa[c] / pa[cs[i - 1]] if i else math.nan
        jump_A = pb[c] / pb[cs[i - 1]] if i else math.nan
        pts.append(dict(flow=run.flow, arm=run.arm, baseline=base.arm, c=c, err_A=pb[c], err_arm=pa[c], ratio=r,
                        upjump_arm=jump_arm, upjump_A=jump_A))
    v = dict(flow=run.flow, arm=run.arm, baseline=base.arm, n_points=len(cs))
    if not cs:
        v.update(verdict="NOT DETERMINED (no common checkpoints)")
        return pts, [], v
    cmax = cs[-1]
    late = [p for p in pts if p["c"] >= cmax - LATE_WINDOW]
    bad_late = [p for p in late if abs(p["ratio"] - 1) > ACC_TOL]
    jumps = [p for p in pts if p["c"] >= JUMP_FROM_C and math.isfinite(p["upjump_arm"]) and p["upjump_arm"] > JUMP]
    jumpsA = [p for p in pts if p["c"] >= JUMP_FROM_C and math.isfinite(p["upjump_A"]) and p["upjump_A"] > JUMP]
    ratios = np.array([p["ratio"] for p in pts])
    cc = np.array(cs, float)
    ea, eb = np.array([pa[c] for c in cs]), np.array([pb[c] for c in cs])
    lam = LAM_FADE.get(run.case, math.nan)
    w = np.exp(-lam * (cmax - cc)) if math.isfinite(lam) else np.full(len(cc), math.nan)
    trap = lambda y: float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(cc))) if len(cc) > 1 else float(y[0])
    early = [p for p in pts if p["c"] < cmax - LATE_WINDOW]
    v.update(c_first=cs[0], c_last=cmax, late_points=len(late), late_min_ratio=float(min(p["ratio"] for p in late)),
             late_max_ratio=float(max(p["ratio"] for p in late)), late_outside_15pct=len(bad_late),
             late_rule="PASS" if not bad_late else "FAIL",
             upjumps_arm_over_1p5=" ".join("c%d:x%.2f" % (p["c"], p["upjump_arm"]) for p in jumps),
             upjumps_A_over_1p5=" ".join("c%d:x%.2f" % (p["c"], p["upjump_A"]) for p in jumpsA),
             jump_rule="PASS" if not jumps else "FAIL",
             whole_min_ratio=float(ratios.min()), whole_max_ratio=float(ratios.max()), whole_median_ratio=float(np.median(ratios)),
             early_max_abs_dev=float(max(abs(p["ratio"] - 1) for p in early)) if early else math.nan,
             early_damping_at_end=float(math.exp(-lam * LATE_WINDOW)) if math.isfinite(lam) else math.nan,
             integral_ratio=trap(ea) / trap(eb), fade_weighted_integral_ratio=(trap(ea * w) / trap(eb * w)) if math.isfinite(lam) else math.nan,
             final_ratio=float(ratios[-1]))
    v["late_direction"] = direction([p["ratio"] for p in bad_late])
    v["verdict"] = verdict(v["late_rule"], v["jump_rule"], v["late_direction"])
    if jumps and jumpsA and {p["c"] for p in jumps} <= {p["c"] for p in jumpsA}:
        v["note"] = "every arm up-jump is also in arm A at the same mark"
    # per-step curve (every step vs the reference)
    sb, sa = err_steps(base), err_steps(run)
    db = {round(c, 3): e for c, e in sb}
    st = []
    for c, e in sa:
        eb_ = db.get(round(c, 3))
        if eb_ is not None:
            st.append(dict(flow=run.flow, arm=run.arm, c=c, err_A=eb_, err_arm=e, ratio=e / eb_))
    if st:
        rs = np.array([x["ratio"] for x in st])
        cst = np.array([x["c"] for x in st])
        lm = cst >= cst.max() - LATE_WINDOW
        bad = rs[lm][np.abs(rs[lm] - 1) > ACC_TOL]
        sj = [st[i]["c"] for i in range(1, len(st)) if st[i]["c"] >= JUMP_FROM_C and st[i]["err_arm"] / st[i - 1]["err_arm"] > JUMP]
        v.update(steps_matched=len(st), steps_ratio_min=float(rs.min()), steps_ratio_max=float(rs.max()),
                 steps_ratio_median=float(np.median(rs)), steps_late_n=int(lm.sum()),
                 steps_late_min_ratio=float(rs[lm].min()), steps_late_max_ratio=float(rs[lm].max()),
                 steps_late_outside_15pct=int(len(bad)), steps_late_rule="PASS" if not len(bad) else "FAIL",
                 steps_late_direction=direction(bad), steps_upjumps_arm_over_1p5=" ".join("c%.0f" % c for c in sj),
                 steps_jump_rule="PASS" if not sj else "FAIL")
        v["steps_verdict"] = verdict(v["steps_late_rule"], v["steps_jump_rule"], v["steps_late_direction"])
    else:
        v.update(steps_matched=0)
    return pts, st, v


# ----------------------------------------------------------------------------------------------- report
def g3(x):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return "{:,}".format(int(x))
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e12:
        return "{:,}".format(int(x))
    return "%.3g" % x


def md_table(rows, cols, heads=None):
    if not rows:
        return "(none)\n"
    heads = heads or cols
    out = "| " + " | ".join(heads) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(g3(r.get(c)) for c in cols) + " |\n"
    return out


def report(out, flows, runs_info, rho_src, rich, herm_path, truth_path, baseline, anomalies, nu_line=None,
           price_line=None, wp=None):
    L = []
    w = L.append
    w("# Diagnostic job: post-run report\n")
    w("Read-only analysis of the arms' per-pass logs. Every flow is reported on its own; nothing is pooled across flows.\n")
    w("Norms are the solver's scheme norm divided by nu = 1 + |u|. Floor in each arm = the logged piece floor.\n")
    w("How to read the leftover: when a candidate stops a solve at pass k, the iterate left behind is u(k+1). Its "
      "remaining iteration error is estimated as rho times the next logged update D(k+1) (the next-update estimator, "
      "calibrated as in checks 7, 8 and 9; rho per flow: %s). The leftover is then divided by the piece's error estimate "
      "e. A value above 1 means the stop leaves more iteration error than the step's own error budget: that piece is "
      "counted as unsafe.\n" % rho_src)
    w("Error estimates e: 'law' = fitted law C times (h / h_RK3) to the fifth (C from %s); 'lagged' = the previous "
      "accepted piece's estimate rescaled by (h / h_prev) to the fifth (pieces only); 'hermite' = Hermite reconstruction on the "
      "saved steps (%s).\n" % (rich.src, herm_path or "no file given: NOT DETERMINED"))
    if price_line:
        w("%s.\n" % price_line)
    w("Check 7/8/9 logic (rho calibration, rejected-piece subtree, next-update leftover) is re-implemented here, not "
      "imported: check9.py (sha256 %s) and check78.py (sha256 %s) run their whole analysis at import (file reads, "
      "outputs, pandas). Equivalence is tested: test_postrun_diag test_check9_table reproduces every overlapping cell "
      "of check 9's published table_flow_depth_theta.csv (sha256 %s) on the real run_c2 logs.\n" % (
          CHECK9_SHA256, CHECK78_SHA256, CHECK9_TABLE_SHA256))
    if nu_line:
        w("Per-solve nu = the logged floor threshold divided by the logged floor; the Hermite / measured errors are "
          "divided by it. %s.\n" % nu_line)
    w("Exact leftover from the reference solves: %s.\n" % (truth_path or "no file given: rejected pieces that a candidate "
      "would accept have NO determined leftover"))
    for flow, d in flows.items():
        w("\n## %s\n" % flow)
        w("Arms found: %s. Each arm is compared with its baseline (%s): %s.\n" % (
            ", ".join(r["arm"] for r in d["arms"]), baseline,
            ", ".join("%s vs %s" % (r["arm"], r.get("baseline")) for r in d["arms"] if r.get("baseline") != r["arm"])))
        w("\n### Cost and structure (raw counts and priced cost, one table)\n")
        cols = ["arm", "steps", "cost_head", "cost_total", "passes_total", "passes_per_step", "n_f", "n_Jf", "L_apply",
                "inner_solves", "n_krylov", "net_calls", "full_accepted", "full_rejected", "pieces_accepted", "pieces_rejected"]
        w("Cost = f-equivalents from the scheme's ledger times the locked L40S price table, start ramp excluded "
          "(cost_head) and included (cost_total). Record-only work is not in it.\n\n")
        w(md_table(d["arms"], cols))
        dk = sorted({c for r in d["arms"] for c in r if re.match(r"pieces_d\d+_(acc|rej)", c)})
        if dk:
            w("\nPieces by depth (depth 0 = half step; accepted / rejected):\n\n")
            w(md_table(d["arms"], ["arm"] + dk))
        w("\nRejections and the net: share of rejected solves where the net acted on the rejecting pass (and on that "
          "pass or the one before), and how far the rejecting update was from the floor (D/nu divided by the floor):\n\n")
        w(md_table(d["arms"], ["arm", "rejections", "rej_after_net_share", "rej_after_net_this_or_prev_share",
                               "rej_D_over_floor_median", "rej_D_over_floor_p10", "rej_D_over_floor_p90",
                               "rej_after_net_D_over_floor_median", "rej_no_net_D_over_floor_median"]))
        w("\nInner solves per pass and per-field mean drift:\n\n")
        dcols = sorted({c for r in d["arms"] for c in r if c.startswith("drift_") or re.match(r"field\d+_drift", c) or
                        c == "field_mean_drift"})
        ccols = sorted({c for r in d["arms"] for c in r if c.startswith("c_mean") or c.startswith("D_share")})
        w(md_table(d["arms"], ["arm", "inner_it_source", "inner_it_per_pass_mean", "inner_it_per_pass_max",
                               "inner_tol_achieved_median", "inner_tol_achieved_max", "inner_tol_target_max"]))
        w("\nPer-field mean drift over the run (field i = the state's i-th field; drift = last step's mean minus the "
          "first step's):\n\n")
        w(md_table(d["arms"], ["arm"] + dcols))
        if ccols:
            w("\nNet correction per field (mean of c over net passes) and each field's share of the update:\n\n")
            w(md_table(d["arms"], ["arm"] + ccols))
        w("\nAccepted solves by stop kind: " + "; ".join("%s: %s" % (r["arm"], r.get("stop_kinds_accepted") or "-")
                                                           for r in d["arms"]) + "\n")
        w("\n### Accuracy rule (each arm versus its baseline)\n")
        w("Rule: every checkpoint in the last %d h_RK3 within plus or minus %d%% of the arm's baseline (%s), and no up-jump above %.1f "
          "times between consecutive checkpoints after c = %d. The whole curve is shown too: an early change fades "
          "(only about %s of it is left 1000 h_RK3 later, from the measured fade rate), so the end value alone cannot "
          "show it.\n\n" % (LATE_WINDOW, ACC_TOL * 100, baseline, JUMP, JUMP_FROM_C,
                            g3(d["acc"][0].get("early_damping_at_end")) if d["acc"] else "-"))
        w("At the reference checkpoints (every 100 h_RK3 where a step ends on one):\n\n")
        w(md_table(d["acc"], ["arm", "baseline", "verdict", "n_points", "late_points", "late_min_ratio", "late_max_ratio",
                              "upjumps_arm_over_1p5", "upjumps_A_over_1p5", "whole_min_ratio", "whole_max_ratio",
                              "integral_ratio", "fade_weighted_integral_ratio", "final_ratio"]))
        w("\nSame rule on the error at every step (every step is compared with the reference):\n\n")
        w(md_table(d["acc"], ["arm", "baseline", "steps_verdict", "steps_matched", "steps_late_n", "steps_late_min_ratio",
                              "steps_late_max_ratio", "steps_upjumps_arm_over_1p5", "steps_ratio_min", "steps_ratio_max"]))
        w("\n### Would-fire flags (all depths; per-depth rows in wouldfire.csv)\n")
        wf = d["wf"]
        has_e = lambda r: int(r["e_missing"]) < r["n_acc"] + r["n_rej"]
        fl = [r for r in wf if r["family"] == "floor" and r["depth"] == "all" and has_e(r)]
        w("\nLooser floor. 'saved' = passes saved on accepted solves; 'rej->acc' = rejected solves the floor would have "
          "accepted (top-most), with their own passes and the halving subtree they would avoid. Leftover over e "
          "(median, 95th percentile, unsafe share) is over all accepted solves at the stop actually used.\n\n")
        w(md_table(fl, ["arm", "scope", "candidate", "estimate", "n_acc", "acc_fired", "passes_saved_acc",
                        "saved_share_acc", "rej_would_accept_top", "rej_subtree_passes_top", "passes_saved_total",
                        "left_over_e_median", "left_over_e_p95", "unsafe_frac", "fired_unsafe_frac", "e_missing"]))
        rl = [r for r in wf if r["family"] == "relative" and r["depth"] == "all" and has_e(r) and (r["acc_fired"] or r["rej_would_accept"])]
        nd = sorted({r["estimate"] for r in wf if r["family"] == "relative" and not has_e(r)})
        if nd:
            w("\nEstimates with no value on any solve (NOT DETERMINED here): %s.\n" % ", ".join(nd))
        w("\nRelative piece test (only the cells where it fires at least once; all cells in wouldfire.csv):\n\n")
        w(md_table(rl, ["arm", "candidate", "estimate", "n_acc", "acc_fired", "passes_saved_acc", "saved_share_acc",
                        "rej_would_accept_top", "passes_saved_total", "left_over_e_median", "left_over_e_p95",
                        "unsafe_frac", "fired_unsafe_frac", "e_missing"]))
        ot = [r for r in wf if r["family"] in ("reject_threshold",)]
        w("\nLooser reject threshold (rejections it would spare; what happens next is not determined):\n\n")
        w(md_table(ot, ["arm", "scope", "candidate", "n_rej", "rej_spared", "rej_spared_top", "rej_spared_q_median",
                        "passes_at_stake_top", "rej_spared_D_over_floor_median"]))
        ot = [r for r in wf if r["family"] == "reject_plain_rate"]
        w("\nReject on the plain rate instead of the applied rate:\n\n")
        w(md_table(ot, ["arm", "scope", "q_plain_logged", "acc_would_reject", "rej_earlier", "rej_own_passes_saved",
                        "rej_not_rejected_at_logged_pass"]))
        ot = [r for r in wf if r["family"] in ("gate_upper", "cap_c")]
        w("\nGate upper limit and correction cap (net passes where they would act):\n\n")
        w(md_table(ot, ["arm", "scope", "candidate", "net_calls", "net_passes_hit", "solves_hit", "solves_hit_rejected",
                        "hit_at_reject_pass"]))
    if wp is not None:
        wrows, wpts, wfigs = wp
        w("\n## Work-precision: today's scheme (A) against floor 1e-9 (B1)\n")
        w("Cost = cost_head (the one locked price table, start ramp excluded); error = the error at T in the scheme "
          "norm. Cost ratio B1 / A at EQUAL error: each arm's point is read on the other arm's curve, %s. A ratio below "
          "1 means floor 1e-9 is cheaper at the same error. Figures: %s.\n\n" % (
              WP_INTERP, ", ".join(os.path.relpath(f, out) for f in wfigs) or "none (matplotlib missing or no curve)"))
        w(md_table(wpts, ["flow", "arm", "N", "cost_head", "err_T_scheme_norm", "err_T_rel_l2", "used", "why"]))
        w("\n")
        w(md_table(wrows, ["flow", "point_arm", "N", "err_T_scheme_norm", "cost_point", "curve_arm", "cost_curve",
                           "segment", "cost_ratio_B1_over_A", "note"]) if wrows else
          "NOT DETERMINED: no flow has both arms with priced, finite points.\n")
    w("\n## Files\n")
    w("Per flow folder: arms.csv (cost and structure), accuracy_points.csv (every checkpoint), accuracy_steps.csv "
      "(every step), accuracy_verdict.csv, wouldfire.csv (every candidate x estimate x scope x depth), "
      "wouldfire_solves.csv (one row per solve where a candidate fires), runs.csv (inputs found).\n")
    w("\n## Anomalies\n")
    w(("\n".join("- " + a for a in anomalies[:200]) + ("\n- ... %d more (anomalies.txt)" % (len(anomalies) - 200) if len(anomalies) > 200 else "")) if anomalies else "None.")
    w("\n")
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf8") as f:
        f.write("\n".join(L))


# ----------------------------------------------------------------------------------------------- main
def discover(roots, smoke=False):
    found = []
    for root in roots:
        for p in glob.glob(os.path.join(root, "**", "passes.csv"), recursive=True):
            d = os.path.dirname(p)
            if os.path.basename(os.path.normpath(d)).endswith("_smoke") and not smoke:
                continue                              # 2-step smoke runs are not arms
            if all(os.path.isfile(os.path.join(d, f)) for f in ("solves.csv", "steps.csv")):
                found.append(d)
    return sorted(set(found))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, help="root folder(s) holding the arms' run folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alias", action="append", default=[], help="logged-arm-or-folder=LABEL")
    ap.add_argument("--baseline", default=None, help="one baseline arm for EVERY arm (default: each arm's baseline from "
                                                         "the recorder's arm table, nof_core.baseline_of)")
    ap.add_argument("--include-smoke", action="store_true", help="also read <arm>_smoke folders")
    ap.add_argument("--hermite", default=None)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--rich", default=None)
    ap.add_argument("--calib", nargs=2, default=None, metavar=("PER_RECORD", "PER_PASS"),
                    help="rho recalibration: the data run's per_record.csv and piece_pass_validity per_pass.csv")
    a = ap.parse_args(argv)
    alias = dict(x.split("=", 1) for x in a.alias)
    os.makedirs(a.out, exist_ok=True)
    rich = Richardson(a.rich)
    rho = dict(RHO_MEASURED)
    rho_src = "KH %.3f, TGV %.3f, measured in check 9" % (rho["KHr_64"], rho["TGVL_64"])
    if a.calib:
        rr = calib_rho(*a.calib)
        rho.update(rr)
        rho_src = "recomputed from %s: %s" % (os.path.basename(a.calib[0]), ", ".join("%s %.3f" % kv for kv in sorted(rr.items())))
    herm = HermLookup(load_hermite(a.hermite))
    truth = load_truth(a.truth)
    dirs = discover(a.run, a.include_smoke)
    if not dirs:
        print("no run folders under %s" % a.run, file=sys.stderr)
        return 2
    runs = [Run(d, alias) for d in dirs]
    check_duplicates(runs)
    price_line = price_table_check(runs)
    if a.baseline:
        base_of, base_src = (lambda arm, b=a.baseline: b), "--baseline %s for every arm" % a.baseline
    else:
        base_of, base_src = baseline_source()
    anomalies = []
    for r in runs:
        attach_estimates(r, rich, herm, rho)
        tree(r)
        if r.case not in rho:
            anomalies.append("%s %s: no rho for this flow; rho = 1 used (uncalibrated)" % (r.arm, r.flow))
    ests = est_names(runs)
    flows = {}
    for r in runs:
        flows.setdefault(r.flow, []).append(r)
    out_flows = {}
    for flow, rs in sorted(flows.items()):
        rs.sort(key=lambda r: (r.arm != "A", r.arm))
        fd = os.path.join(a.out, flow)
        cells, fired, arms, accs, apts, asteps = [], [], [], [], [], []
        for r in rs:
            c, f = evaluate(r, ests, truth)
            cells += c
            fired += f
            arms.append(arm_row(r))
            anomalies += r.anom
        byarm = {r.arm: r for r in rs}
        for r in rs:
            b = base_of(r.arm)
            if b == r.arm:
                continue
            base = byarm.get(b)
            if base is None:
                anomalies.append("%s: arm %s's baseline %s not found under any --run root; its accuracy NOT DETERMINED"
                                 % (flow, r.arm, b))
                continue
            p, s, v = accuracy(base, r)
            apts += p
            asteps += s
            accs.append(v)
        rowof = {x["arm"]: x for x in arms}
        for x in arms:
            b = base_of(x["arm"])
            x["baseline"] = b
            for k in ("cost_head", "cost_total", "passes_total", "net_calls"):
                for tag, ref in (("_vs_A", rowof.get("A")), ("_vs_baseline", rowof.get(b))):
                    bv, xv = fnum(ref.get(k)) if ref else math.nan, fnum(x.get(k))
                    x[k + tag] = xv / bv if (math.isfinite(bv) and bv) else math.nan
        write_csv(os.path.join(fd, "wouldfire.csv"), cells)
        write_csv(os.path.join(fd, "wouldfire_solves.csv"), fired)
        write_csv(os.path.join(fd, "arms.csv"), arms)
        write_csv(os.path.join(fd, "accuracy_points.csv"), apts)
        write_csv(os.path.join(fd, "accuracy_steps.csv"), asteps)
        write_csv(os.path.join(fd, "accuracy_verdict.csv"), accs)
        write_csv(os.path.join(fd, "runs.csv"), [dict(arm=r.arm, arm_logged=r.arm_logged, dir=r.dir, solves=len(r.solves),
                                                      floor=r.floor, h_rk3=r.hr, lagged_source=r.e_lag_src,
                                                      q_plain_col=r.col["q_plain"], q_gate_col=r.col["q_gate"],
                                                      q_applied_col=r.col["q_applied"],
                                                      nu_checked=len(r.nu_checks), nu_checked_from_floor_thr=r.nu_checks_thr,
                                                      nu_max_rel_diff=(max(r.nu_checks) if r.nu_checks else None),
                                                      nu_unchecked=r.nu_unchecked, baseline=base_of(r.arm),
                                                      **dict({"row_" + k: v for k, v in r.rf.items()},
                                                             **{"summary_" + k: v for k, v in r.sf.items()}))
                                       for r in rs])
        out_flows[flow] = dict(arms=arms, acc=accs, wf=cells)
    wp_rows, wp_pts, wp_figs = work_precision(runs, a.out)
    with open(os.path.join(a.out, "anomalies.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(anomalies) + ("\n" if anomalies else ""))
    nuc = [x for r in runs for x in r.nu_checks]
    nu_line = ("nu check (log floor_thr / floor vs the saved state's 1 + |u^P|): %d saved solves, %d from the floor "
               "threshold, max rel diff %s, %d without a value on one side" % (
                   len(nuc), sum(r.nu_checks_thr for r in runs), ("%.3g" % max(nuc)) if nuc else "-",
                   sum(r.nu_unchecked for r in runs)))
    report(a.out, out_flows, None, rho_src, rich, a.hermite, a.truth, base_src, anomalies, nu_line, price_line,
           (wp_rows, wp_pts, wp_figs))
    print("postrun_diag: %d runs, %d flows -> %s (anomalies %d); %s" % (len(runs), len(out_flows), a.out, len(anomalies),
                                                                       nu_line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
