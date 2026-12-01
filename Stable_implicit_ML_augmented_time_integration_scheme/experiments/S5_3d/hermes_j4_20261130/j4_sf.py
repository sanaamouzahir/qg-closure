"""j4_sf.py -- S-fit (TO_LANE_057 section 3, changed by TO_LANE_058 sections 3-4): the refit R-1 of A-L1's form with
the two D1 cases, and the solver test of R-1, C-1 and C-2.  New file; no existing file is edited (j4_cf / j4_data /
j4_common / j4_af / j4_sc / j4_sc5 / j4_ss / d1_score / hn_inloop and every solver file are imported as they are).
Exit rule ON on every run.  Pre-code note: FROM_LANE_074.

ORDER INSIDE THE JOB (FROM_LANE_074 "Where R-1 is fitted"; TO_LANE_058 section 3):
 1 fit (CPU subprocess, numpy): the universe = CF2's own sources (NIGHT/af/cf2/report/cf2_info.json, the records A-L1
   and CF2 were fitted on) + D1's prepared records of KHk0p048_64 and TGVk0p4_64 (first and later; D1_PREP_RUN), the
   two D1 cases read as FIT cases in this process only (d1_score.with_roles); the point draw j4_data.seed_index of D1's
   merged index (D1_MERGED_INDEX: the old rows keep their index, D1's merge check).
   (a) HELD-OUT GUARD (gating, exit 5): every record of R-1's fit list (and of the reproduction's) is a fit step
       (n % 5 != 0, prep split 'fit', set 'fit') of one of the seven fit cases; no record of TGVk0p252_64 or
       KHk0p0336_64; the held-out cases ARE in the universe (so the guard is not vacuous).  The record count per case and
       iteration equals EXPECTED (2,505 of A-L1 + 181 + 126 + 193 + 127 = 3,132), else exit 5.
   (b) REPRODUCTION (gating, exit 5, before R-1 is fitted): j4_cf.fit_all with A-L1's own record list (j4_cf._fit():
       FIT5, first and later, the fit steps) and A-L1's task (70 columns, offsets 0, +-1, 'max' scaling, weight
       1/|e|_S^2) -> max|W1 - W1(J4a)| / max|W1(J4a)| <= 1e-12 (W1 = W sigma, CF2's own measure; CF2 got 5.2e-13), and
       the record count equal to J4a's fit_info.json['A-L1'].
   (c) R-1: the same code, the same task, fit list = A-L1's rule on the seven cases (first AND later).  ONE file:
       NIGHT/sfit/W/R-1.npz (j4_cf.save_fits' format), its sha256 -> done/r1_fit.json (the children check it).
 2 offline (CPU subprocess, numpy; RECORD ONLY, decides nothing; a failure is logged and the job goes on):
   (a) CF2's scoring (j4_cf.score_all: full-field Gram, quadratic form; channels 10-14 skipped as in CF2) of A-L1
       (J4a's file), R-1, C-1, C-2, C-3, C-5 (CF2's files) on every V and H record of the universe; r per field
       (fields 0-4) added to each record (j4_cf._out extended in this process); the A10 rows of j4_common.cell_rows
       with rho against A-L1 (per held-out case, k-bin, band, intervals; and the V steps of every fit case);
       per-field medians per stencil, set, case, iteration.  Cross-checks (recorded): A-L1 here == J4a's
       cf/rec/A-L1.csv r, C-x here == CF2's rec/C-x.csv r (1e-8).
   (b) the S-X3 marched records (S-record's sx3, j4_af's reader and gating check, read in place): r and r per field
       of the six stencils per rung and pass label; C-5's weight set = the tercile of the rung's stored records when
       they share one (else not computed, said).  Cross-check (recorded): A-L1 == S-after's af_records.csv AF-0_A-L1.
 3 check 1 (CPU subprocess, jax x64; gating, exit 5): the children's maps == j4_cf.apply_direct on 9 stored records
   (3 fit, 3 V, 3 H; sorted by rid) for R-1 and C-2 (j4_taskp.roll_fn, S-cheap's form) and C-1 (j4_sc5.map_fn), 1e-12.
 4 smoke (S-c5's identity: S-cheap's two identity pairs; then R-1, C-1, C-2 three steps each on KHr_64 N 203; C-1's
   fires: nd and w checks of S-c5's check 2), timing on this card (R-1, C-2 roll form; C-1 S-scaled map; N2), the
   price of one fire of each (exit 5 on any failure), then the 88 runs, then the tables.  TO_LANE_061: the smoke also
   runs F1T3 three steps on KHk0p0336_64 N 192 with --check (S-stop's child asserts; sstop_variant.json: variant T3,
   violations 0, theta_added 0, no gate after a fire, >= 1 pass after a fire logged, cross-check ok; else exit 5).
SOLVER ARMS (ALT, gate 0.4, exit rule ON, the present stop test):
  F1    R-1  S-cheap's child (j4_sc.run_child)      the 28 rungs of the ladder
  F1T3  R-1  S-stop's child, variant T3 (j4_ss.run_child: its wrappers unchanged, around S-cheap's child; through
             j4_sf_entry.py ss)                    the 28 rungs (TO_LANE_061 section 1)
  F2    C-1  S-c5's child (j4_sc5.run_child)        16 rungs: the 14 Kelvin-Helmholtz rungs + TGVk0p252_64 N 156, 165
  F3    C-2  S-cheap's child                        the same 16 rungs                                -> 28+28+16+16 = 88
References, READ, never rerun: HERM and AA1 of j2r2; C2 of sc (table row + run folder); K2 and K1 of sc5 (table rows +
run folders); A3 of sstop (S-stop's A-L1 under T3: table row + run folder), the reference of F1T3.  Tables (report/): sf_table.csv per rung (C / HERM, C / AA1, C / C2 with the final-time error ratio
beside each; steps redone in pieces; rejected after a fire by number of fires; fires per step; the median of the
largest rate after a fire; the stop columns of j4_ss.stop_stats), sf_fire_counts.csv, sf_status.json.
Writes only NIGHT/sfit: scalars, json and csv, plus the one weight file W/R-1.npz.
ORCD CONSTANTS (TO_LANE_058 section 4), filled in / confirmed on ORCD 1 Dec 2026: j4_sf_entry.C2_SHA and C1_SHA;
D1_PREP_RUN / D1_MERGED_INDEX; REF_PATHS.  'all' refuses to run (exit 2) while any of them is open (orcd_open()).
    python j4_sf.py fit|offline|check1|time --night NIGHT [--cf CF] [--cf2 CF2] [--workers n]      (steps, subprocesses)
    python j4_sf.py all    --night NIGHT [--smoke-only]                                              (driver)
    python j4_sf.py tables --night NIGHT
    python j4_sf.py plan   --night NIGHT                                                (prints the runs, writes nothing)"""
import argparse
import csv
import math
import os
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sf_entry as E  # noqa: E402  (j4_sc, j4_sc5: no jax at import)
import j4_ss as JSS  # noqa: E402  (no jax at import: stop_stats, add_stops, vs)
import j4_cf as CF  # noqa: E402  (numpy only)
import j4_data as JD  # noqa: E402

SC, SC5 = E.SC, E.SC5
SX, HI, J, J8, TP = SC.SX, SC.HI, SC.J, SC.J8, SC.TP
JC = SX.JC
THIS = os.path.abspath(__file__)
ENTRY = os.path.join(CODE, "j4_sf_entry.py")
D1_DIR = os.path.join(os.path.dirname(CODE), "hermes_d1_20261130")

SUB, LABEL, RULE = "sfit", "S-fit", "exit rule ON"
HN_ARM = "LIN_ALT_g0.4"
R1, C1, C2N = E.R1, E.C1, E.C2

# ================================================================================================ ORCD constants
# ORCD FACT 2 (confirmed on ORCD 1 Dec 2026): the layout of D1's prepared records.  NIGHT-relative; each is a j4_data source RUN=<it> holding
# prep/<case>.csv and x19_fit.npy, x19_held.npy, t_fit.npy, t_held.npy (j4_prep8 + t2_prep, Test 2's layout).
D1_PREP_RUN = os.path.join("d1", "prep", "{it}", "{case}")
D1_MERGED_INDEX = os.path.join("d1", "index", "merged")  # record_index.csv inside (d1_job.py merge: a copy of
#                                                          index/record_index_merged.csv, sha256 3b55555b... in merge.json)
D1_LAYOUT_SOURCE = ("listed on ORCD 1 Dec 2026: NIGHT/d1/prep/{first,later}/{KHk0p048_64,TGVk0p4_64}/ holds "
                    "prep/<case>.csv + .json, x19_fit.npy, x19_held.npy, t_fit.npy, t_held.npy (written 08:47-08:49 by "
                    "31170994; done/prep_<it>_<case>.json ok true, size_ok true, fit 181/126/193/127 = the csv's split "
                    "counts); NIGHT/d1/index/merged/record_index.csv sha256 3b55555b... (= index/record_index_merged.csv)")
D1_LAYOUT_CONFIRMED_ON_ORCD = True
# ORCD FACT 3 (confirmed on ORCD 1 Dec 2026): the reference tables and run folders (NIGHT-relative).  Listed: j2r2/runs/
# {HERM,AA1}_exiton; sc/runs/C2_AL1_ALT_g0p4_exiton, sc/done/DONE, sc/report/sc_table_A.csv; sc5/runs/{K1_C5,K2_C3}_ALT_
# g0p4_exiton, sc5/report/sc5_table_A.csv; af/cf2/report/cf2_info.json; af/report/af_records.csv; sx/sx3/<case>_N<NNNN>.
REF_PATHS = dict(j2="j2r2", sc="sc", sc_table=os.path.join("sc", "report", "sc_table_A.csv"), sc5="sc5",
                 sc5_table=os.path.join("sc5", "report", "sc5_table_A.csv"),
                 cf2_info=os.path.join("af", "cf2", "report", "cf2_info.json"),
                 af_records=os.path.join("af", "report", "af_records.csv"), sx3=os.path.join("sx", "sx3"),
                 sstop="sstop", ss_table=os.path.join("sstop", "report", "ss_table.csv"))
# sstop (TO_LANE_061; S-stop 31186380 COMPLETED 10:51): report/ss_table.csv (sha256 bd1006fe... on ORCD and on the
# laptop copy solver_job_results_20261130/Sstop_31186380/report), runs/A3_AL1_ALT_g0p4_exiton_T3, done/DONE.
REF_PATHS_CONFIRMED_ON_ORCD = True


def orcd_open():
    """the ORCD constants not filled in / not confirmed yet (TO_LANE_058 section 4)"""
    out = []
    if not E.C2_SHA:
        out.append("j4_sf_entry.C2_SHA (sha256 of NIGHT/af/cf2/W/C-2.npz)")
    if not E.C1_SHA_CONFIRMED_ON_ORCD:
        out.append("j4_sf_entry.C1_SHA (laptop copy, to confirm on ORCD)")
    if not D1_LAYOUT_CONFIRMED_ON_ORCD:
        out.append("j4_sf.D1_PREP_RUN / D1_MERGED_INDEX (layout of d1/prep/first|later/<case>, d1/index/merged)")
    if not REF_PATHS_CONFIRMED_ON_ORCD:
        out.append("j4_sf.REF_PATHS (j2r2, sc, sc5 tables and run folders, cf2_info, af_records, sx3)")
    return out


# ================================================================================================ fit constants
D1_CASES = ("KHk0p048_64", "TGVk0p4_64")
FIT7 = tuple(JC.FIT5) + D1_CASES
ITS = ("first", "later")
EXPECTED_AL1 = {("KHr_64", "first"): 358, ("KHr_64", "later"): 209, ("TGVL_64", "first"): 326, ("TGVL_64", "later"): 210,
                ("TGVk0p1_64", "first"): 344, ("TGVk0p1_64", "later"): 223, ("TGVk0p2_64", "first"): 154,
                ("TGVk0p2_64", "later"): 150, ("TGVk0p8_64", "first"): 342, ("TGVk0p8_64", "later"): 189}
EXPECTED_D1 = {("KHk0p048_64", "first"): 181, ("KHk0p048_64", "later"): 126, ("TGVk0p4_64", "first"): 193,
               ("TGVk0p4_64", "later"): 127}
EXPECTED = dict(list(EXPECTED_AL1.items()) + list(EXPECTED_D1.items()))
EXPECTED_SOURCE = ("A-L1's 2,505: the laptop copies of J4a's prep csvs (sha256 = ORCD's, HERMES_Sc5_facts_20261201), "
                   "steps n % 5 != 0 per case and iteration; D1: done/prep_first|later_<case>.json 'fit' (181, 126, 193, "
                   "127; D1_results_20261201)")
R1_TOTAL, AL1_TOTAL = 3132, 2505
assert sum(EXPECTED.values()) == R1_TOTAL and sum(EXPECTED_AL1.values()) == AL1_TOTAL
REPRO_TOL = 1e-12
OFF7 = CF.offs_of((1,))
AL1_COLS = CF.cols(range(10), OFF7)
DROP = set(CF.DU_CH)                                     # u - u_s: used by no stencil here (as CF2)
CROSS_TOL = 1e-8
CHECK1_TOL, CHECK1_N = 1e-12, 3
OFFLINE_STENCILS = ("A-L1", R1, C1, C2N, "C-3", "C-5")
NB = {"A-L1": 1, R1: 1, C1: 1, C2N: 1, "C-3": 1, "C-5": 3}
SCALING = {"A-L1": "max", R1: "max", C2N: "max", C1: "S", "C-3": "S", "C-5": "S"}

# ================================================================================================ arms
KH = ("KHr_64", "KHk0p0336_64")
RUNGS28 = list(SC.RUNGS28)
RUNGS16 = [(c, N) for c, N in RUNGS28 if c in KH] + [("TGVk0p252_64", 156), ("TGVk0p252_64", 165)]
# id, stencil, mode, gate, exit rule, rungs (j4_sc's arm format); the order = the order of the runs on the card
ARMS_SF = (("F1", R1, "ALT", "0.4", "on", RUNGS28), ("F1T3", R1, "ALT", "0.4", "on", RUNGS28),
           ("F2", C1, "ALT", "0.4", "on", RUNGS16), ("F3", C2N, "ALT", "0.4", "on", RUNGS16))
ARM_F = {x[0]: x for x in ARMS_SF}
VARIANT = {"F1T3": "T3"}                                 # S-stop's stop variant of an arm (none: the present test)
ARM_KIND = {"F1T3": "ss"}                                # the child of an arm when not E.CHILD[stencil]
SMOKE_RUNG = ("KHr_64", 203)
SMOKE_RUNG_T3 = JSS.SMOKE_RUNG                           # KHk0p0336_64 N 192 (S-stop's smoke rung)
SMOKE_RUNS_SF = [list(SC.SMOKE_RUNS_SG[0]),              # S-cheap's two identity pairs, the very entries (as S-c5)
                 [("F1", dict(aid="F1"), SMOKE_RUNG), ("F2", dict(aid="F2"), SMOKE_RUNG), ("F3", dict(aid="F3"), SMOKE_RUNG),
                  ("F1T3", dict(aid="F1T3"), SMOKE_RUNG_T3)]]
REFS_READ = ("HERM", "AA1", "C2", "K1", "K2", "A3")
A3_TAG = "A3_AL1_ALT_g0p4_exiton_T3"                                         # j4_ss's run folder of A3 (tag_ss)
K_TAG = {"K1": "K1_C5_ALT_g0p4_exiton", "K2": "K2_C3_ALT_g0p4_exiton"}      # j4_sc5's run folders (tag_of)
C2_TAG = "C2_AL1_ALT_g0p4_exiton"                                           # j4_sc's run folder of C2


def say(m):
    print("[j4_sf %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def tag_sf(aid):
    """= j4_sc.tag_of under this job's arm lookup"""
    _, st, mode, gate, ex, _ = ARM_F[aid]
    return "%s_%s_%s_g%s_exit%s" % (aid, st.replace("-", ""), mode, gate.replace(".", "p"), ex)


def label_sf(aid):
    _, st, mode, gate, ex, _ = ARM_F[aid]
    return "%s %s %s gate %s" % (aid, st, mode, gate) + (" %s" % VARIANT[aid] if aid in VARIANT else "")


# ================================================================================================ paths
def job_dir(a):
    return os.path.join(a.night, SUB)


def cf_dir(a):
    return getattr(a, "cf", None) or os.path.join(a.night, "j4a", "cf")


def cf2_dir(a):
    return getattr(a, "cf2", None) or os.path.join(a.night, "af", "cf2")


def ref(a, key):
    return os.path.join(a.night, REF_PATHS[key])


def stencil_dir(a, st):
    """the folder whose W/<st>.npz the child reads: R-1 this job's, C-1 / C-2 CF2's"""
    return job_dir(a) if st == R1 else cf2_dir(a)


def d1_specs(a):
    return [os.path.join(a.night, D1_PREP_RUN.format(it=it, case=c)) + "=" + it for c in D1_CASES for it in ITS]


def merged_index(a):
    return os.path.join(a.night, D1_MERGED_INDEX)


def cf2_sources(a):
    """CF2's own sources (the records A-L1 / CF2 were fitted and scored on): -> (specs or None, cf2_info path)"""
    p = ref(a, "cf2_info")
    info = J.rjson(p)
    if not info or not info.get("sources"):
        return None, p
    return list(info["sources"]), p


def reads(a):
    n = a.night
    return [n, cf_dir(a), cf2_dir(a), os.path.join(n, "af"), os.path.join(n, "j4a"), os.path.join(n, "lin"),
            os.path.join(n, "d1"), ref(a, "j2"), ref(a, "sc"), ref(a, "sc5"), os.path.join(n, "sx"),
            os.path.join(n, "sstop"), os.path.join(n, "sg"), os.path.join(n, "cap")]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    if h != os.path.realpath(os.path.join(a.night, SUB)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, SUB))
        raise SystemExit(2)


# ================================================================================================ step 1: fit
def with_roles():
    """d1_score.with_roles (imported): the D1 cases are read as FIT cases in this process only"""
    if D1_DIR not in sys.path:
        sys.path.insert(0, D1_DIR)
    import d1_score
    d1_score.with_roles(D1_CASES)
    assert JC.role_of(D1_CASES[0]) == "FIT" and JC.set_of(D1_CASES[1], 5) == "V"


def universe(a):
    """(records, specs) of CF2's sources + D1's four sources, sealed cases never opened (j4_data.load).  STOP, exit 2,
    when a source or a (case, iteration) of the seven fit cases and the two held-out cases is missing"""
    old, p = cf2_sources(a)
    if old is None:
        say("STOP: CF2's record %s is missing or names no source" % p)
        raise SystemExit(2)
    specs = old + d1_specs(a)
    with_roles()
    src = JD.parse_sources(specs)
    miss = [s.run for s in src if not os.path.isdir(os.path.join(s.run, "prep"))]
    if miss:
        say("STOP: source folders missing: %s" % miss)
        raise SystemExit(2)
    hv = JD.have(src)
    miss = [(c, it) for c in FIT7 + tuple(JC.HSET) for it in ITS if (c, it) not in hv]
    if miss:
        say("STOP: records missing: %s" % miss)
        raise SystemExit(2)
    return JD.load(src), specs


def fit_of_r1(r):
    """A-L1's rule (j4_cf._fit) on the seven cases: set 'fit' (n % 5 != 0), first and later"""
    return r["set"] == "fit" and r["case"] in FIT7 and r["iteration"] in ITS


def task_of(name, fit, note):
    """A-L1's task entry (j4_cf.tasks: add('A-L1', 'A', 'A-L3', cols(range(10), offs_of((1,))), offs=...))"""
    return dict(name=name, block="F", ref="A-L1", cols=AL1_COLS, a_in="max", s_out="max", wt="e", fit=fit, nb=1, binf=None,
                report=None, alias_of=None, note=note, feats=len(AL1_COLS), offs=OFF7)


def held_out_guard(recs, fit):
    """-> (problems, n): every record of the fit list must be a fit step of a fit case, no held-out case, no V step"""
    bad, n = [], 0
    for r in recs:
        if not fit(r):
            continue
        n += 1
        why = []
        if r["case"] in JC.HSET:
            why.append("held-out case")
        if r["case"] not in FIT7:
            why.append("not one of the seven fit cases")
        if r["set"] != "fit":
            why.append("set %s" % r["set"])
        if int(r["step"]) % 5 == 0:
            why.append("validation step (n % 5 == 0)")
        if r.get("sp") != "fit":
            why.append("prep split %s" % r.get("sp"))
        if why:
            bad.append(dict(rid=r["rid"], case=r["case"], step=r["step"], iteration=r["iteration"], why="; ".join(why)))
    return bad, n


def counts(recs, fit):
    out = {}
    for r in recs:
        if fit(r):
            out[(r["case"], r["iteration"])] = out.get((r["case"], r["iteration"]), 0) + 1
    return out


def w1_of(fit):
    W, s = fit["W"][0]
    return W * s[:, None]


def rel_dev(W, Wref):
    return float(np.max(np.abs(W - Wref)) / np.max(np.abs(Wref)))


def fit_step(a, expected=None):
    """step 1.  -> rc (0 ok; 2 inputs missing; 5 a gate failed).  done/r1_fit.json (ok true only when every gate held)"""
    H = job_dir(a)
    for s in ("done", "W", "log"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    mark = os.path.join(H, E.R1_FIT_RECORD)
    wp = os.path.join(H, "W", "%s.npz" % R1)
    old = J.rjson(mark) or {}
    if old.get("ok") is True:
        if os.path.exists(wp) and SC.sha256(wp) == old.get("r1_sha256"):
            say("fit: done already (R-1 sha256 %s)" % old["r1_sha256"][:12])
            return 0
        say("STOP: %s says ok but %s is missing or changed" % (mark, wp))
        return 2
    expected = EXPECTED if expected is None else expected
    rec = dict(ok=False, rules=dict(
        held_out_guard="every record of R-1's and of the reproduction's fit list: a fit step (n %% 5 != 0, prep split "
                       "'fit', set 'fit') of one of %s; no record of %s" % (list(FIT7), list(JC.HSET)),
        counts="records per (case, iteration) == EXPECTED (%s)" % EXPECTED_SOURCE,
        reproduction="max|W1 - W1(J4a A-L1)| / max|W1(J4a A-L1)| <= %g, W1 = W sigma (CF2's measure); n == J4a's "
                     "fit_info.json['A-L1'] n_records" % REPRO_TOL), tree_commit=J.tree())

    def stop(why, rc=5):
        rec["why"] = why
        J.wjson(mark, rec)
        J.wjson(os.path.join(H, "done", "r1_fit_FAILED.json"), rec)
        say("FIT STEP STOPPED: %s" % why)
        return rc
    al1 = os.path.join(cf_dir(a), "W", "A-L1.npz")
    finfo = J.rjson(os.path.join(cf_dir(a), "fit_info.json")) or {}
    if not os.path.exists(al1) or not finfo.get("A-L1"):
        return stop("J4a's A-L1 (%s) or its fit_info.json missing" % al1, 2)
    try:
        recs, specs = universe(a)
    except SystemExit as ex:
        return stop("universe: %s" % ex, 2)
    a.src, a.data, a.shm = specs, merged_index(a), None
    if not os.path.exists(os.path.join(a.data, "record_index.csv")):
        return stop("D1's merged record index %s/record_index.csv missing" % a.data, 2)
    rec.update(sources=specs, seed_index=os.path.join(a.data, "record_index.csv"),
               seed_index_sha256=SC.sha256(os.path.join(a.data, "record_index.csv")),
               universe=dict(n=len(recs), by_set={s: sum(1 for r in recs if r["set"] == s) for s in ("fit", "V", "H")},
                             held_out_records=sum(1 for r in recs if r["case"] in JC.HSET)))
    rep = task_of("A-L1-rep", CF._fit(), "A-L1 refitted with its own record list (the reproduction check)")
    r1 = task_of(R1, fit_of_r1, "A-L1's form and rule on the seven fit cases (FIT5 + KHk0p048_64, TGVk0p4_64), first "
                                "and later fit-split records")
    # ---- (a) held-out guard and counts
    g = {}
    for t in (rep, r1):
        bad, n = held_out_guard(recs, t["fit"])
        g[t["name"]] = dict(n=n, problems=bad[:20], n_problems=len(bad))
    rec["held_out_guard"] = g
    nh = rec["universe"]["held_out_records"]
    if any(v["n_problems"] for v in g.values()) or not nh:
        return stop("held-out guard: %s" % ({k: v["n_problems"] for k, v in g.items()} if nh else
                                            "no record of the held-out cases in the universe (the guard would be vacuous)"))
    cr = counts(recs, r1["fit"])
    ca = counts(recs, rep["fit"])
    want_a = {k: v for k, v in expected.items() if k[0] in JC.FIT5}
    rec["counts"] = dict(r1={"%s|%s" % k: v for k, v in sorted(cr.items())}, r1_total=sum(cr.values()),
                         al1={"%s|%s" % k: v for k, v in sorted(ca.items())}, al1_total=sum(ca.values()),
                         expected={"%s|%s" % k: v for k, v in sorted(expected.items())}, expected_total=sum(expected.values()))
    if cr != expected or ca != want_a:
        diff = {"%s|%s" % k: (cr.get(k), expected.get(k)) for k in sorted(set(cr) | set(expected)) if cr.get(k) != expected.get(k)}
        return stop("record counts differ from EXPECTED (here, expected): %s" % diff)
    say("held-out guard held; records: R-1 %d (%s), A-L1 %d" % (sum(cr.values()), rec["counts"]["r1"], sum(ca.values())))
    # ---- (b) the reproduction, before R-1 is fitted
    t0 = time.time()
    fits, _, fitr = CF.fit_all(a, recs, {}, [rep], only=(rep["name"],))
    z = np.load(al1)
    Wj = np.asarray(z["W"][0], np.float64) * np.asarray(z["sigma"][0], np.float64)[:, None]
    dev = rel_dev(w1_of(fits[rep["name"]]), Wj)
    nj = int(((finfo["A-L1"].get("bins") or [{}])[0]).get("n_records") or -1)
    nr = int(fits[rep["name"]]["info"]["bins"][0]["n_records"])
    rec["reproduction"] = dict(max_rel_dev=dev, tol=REPRO_TOL, n_records=nr, n_records_j4a=nj, j4a_file=al1,
                               j4a_sha256=SC.sha256(al1), wall_s=time.time() - t0,
                               note="the sha256 cannot match (np.savez stamps the zip); CF2's C-0 refit was 5.2e-13")
    say("reproduction: max relative difference %.3e (limit %g), records %d (J4a %d)" % (dev, REPRO_TOL, nr, nj))
    if not (dev <= REPRO_TOL and nr == nj == len(fitr)):
        return stop("reproduction not held: max relative difference %.3e, records %d vs J4a %d" % (dev, nr, nj))
    # ---- (c) R-1
    t0 = time.time()
    fits, extras, fitr = CF.fit_all(a, recs, {}, [r1], only=(R1,))
    nr1 = int(fits[R1]["info"]["bins"][0]["n_records"])
    if nr1 != sum(expected.values()) or len(fitr) != nr1:
        return stop("R-1 was fitted on %d records (expected %d)" % (nr1, sum(expected.values())))
    if os.path.exists(wp):
        os.replace(wp, wp + ".interrupted_%d" % int(time.time()))           # a file of an interrupted segment: kept
    CF.save_fits(H, [r1], fits, extras, recs, fitr)
    W1 = w1_of(fits[R1])
    rec.update(ok=True, r1_file=wp, r1_sha256=SC.sha256(wp), r1_n_records=nr1, r1_fit_info=fits[R1]["info"],
               r1_vs_al1_max_rel_diff=rel_dev(W1, Wj), r1_wall_s=time.time() - t0,
               r1_format="j4_cf.save_fits: W (1, 5, 70) = W1 / sigma, sigma (1, 5), offs = offsets 0, +-1, a_in = s_out = 'max'")
    J.wjson(mark, rec)
    say("R-1: %d records -> %s (sha256 %s); max|W1 - W1(A-L1)| / max|W1(A-L1)| = %.3g (record only)" % (
        nr1, wp, rec["r1_sha256"][:12], rec["r1_vs_al1_max_rel_diff"]))
    return 0


# ================================================================================================ step 2: offline
def offline_task(name):
    """the j4_cf task of a stencil file (columns of A-L1; its scaling; C-5: I-G4's terciles on c4[2])"""
    t = dict(name=name, cols=AL1_COLS, cols_f=None, a_in=SCALING[name], s_out=SCALING[name], nb=NB[name], binf=None,
             alias_of=None, prod=False, feats=len(AL1_COLS))
    if NB[name] > 1:
        t["binf"] = CF._tercile(np.asarray(SC5.EDGES), 2)
    return t


def offline_dirs(a):
    return {"A-L1": cf_dir(a), R1: job_dir(a), C1: cf2_dir(a), C2N: cf2_dir(a), "C-3": cf2_dir(a), "C-5": cf2_dir(a)}


def _out_fields(out0):
    def _out(res, reshs, e2f, w2):
        o = out0(res, reshs, e2f, w2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return o + np.sqrt(np.asarray(res, np.float64) / np.asarray(e2f, np.float64)).tolist()
    return _out


NREC_OUT = 13                                            # j4_cf._out's length (r + 2 x (total + 5 fields))
REC_F_COLS = JC.REC_COLS + ["r_f%d" % i for i in range(5)]


def _med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None


def field_rows(by, ref_r, groups, keys):
    """per stencil and group: n, median r, share r >= 1, median r per field, median rho against A-L1"""
    out = []
    for nm, rs in by.items():
        for key in sorted({tuple(r[k] for k in keys) for r in rs}):
            g = [r for r in rs if tuple(r[k] for k in keys) == key and r.get("r") is not None and math.isfinite(r["r"])]
            row = dict(zip(keys, key), stencil=nm, scaling=SCALING.get(nm), n=len(g), r_median=_med([r["r"] for r in g]),
                       share_r_ge1=(float(np.mean([r["r"] >= 1.0 for r in g])) if g else None))
            for i in range(5):
                row["r_f%d_median" % i] = _med([r.get("r_f%d" % i) for r in g])
                row["share_r_f%d_ge1" % i] = (float(np.mean([(r.get("r_f%d" % i) or 0.0) >= 1.0 for r in g])) if g else None)
            rho = [r["r"] / ref_r[r[groups]] for r in g if ref_r.get(r[groups])]
            row["rho_vs_AL1_median"] = _med(rho)
            for i in range(5):
                rf = [r.get("r_f%d" % i) / ref_r[r[groups] + "#f%d" % i] for r in g
                      if ref_r.get(r[groups] + "#f%d" % i) and r.get("r_f%d" % i) is not None]
                row["rho_f%d_vs_AL1_median" % i] = _med(rf)
            out.append(row)
    return out


def ref_map(rows):
    """{rid: r, rid#f<i>: r_f<i>} of A-L1's rows"""
    out = {}
    for r in rows:
        out[r["rid"]] = r["r"]
        for i in range(5):
            out["%s#f%d" % (r["rid"], i)] = r.get("r_f%d" % i)
    return out


def cross(rows, p, key="rid", col="r"):
    """max |r here - r there| over the records in both (None when the file is absent)"""
    if not p or not os.path.exists(p):
        return dict(file=p, n=0, max_abs_dev=None, note="file absent")
    there = {}
    for r in JC.read_csv(p):
        v = JC.fnum(r.get(col))
        if v is not None:
            there[r[key]] = v
    d = [abs(r["r"] - there[r["rid"]]) for r in rows if r["rid"] in there and r.get("r") is not None]
    return dict(file=p, n=len(d), n_here=len(rows), n_there=len(there), max_abs_dev=(max(d) if d else None),
                ok=(bool(d) and max(d) <= CROSS_TOL), tol=CROSS_TOL)


def offline_prep(a, O, info):
    """(a): the prepared V / H records.  -> {stencil: per-record rows}"""
    recs, specs = universe(a)
    a.src, a.shm = specs, None
    dirs = offline_dirs(a)
    T = [offline_task(nm) for nm in OFFLINE_STENCILS]
    Wd = {}
    for t in T:
        Wd.update(CF.load_fits(dirs[t["name"]], [t]))
    info["files"] = {nm: dict(file=os.path.join(dirs[nm], "W", "%s.npz" % nm),
                              sha256=SC.sha256(os.path.join(dirs[nm], "W", "%s.npz" % nm))) for nm in OFFLINE_STENCILS}
    og, oo = CF._groups, CF._out
    CF._groups = lambda ncol: {g: v for g, v in og(ncol).items() if g not in DROP}
    CF._out = _out_fields(oo)
    try:
        a.out = O
        sr, res = CF.score_all(a, recs, {}, T, Wd, "sfit")
    finally:
        CF._groups, CF._out = og, oo
    by = {}
    for t in T:
        rows = CF.rec_rows(sr, res, t["name"])
        for row in rows:
            v = res[row["rid"]]["tasks"][t["name"]]
            for i in range(5):
                row["r_f%d" % i] = v[NREC_OUT + i] if len(v) > NREC_OUT + i else None
        JC.write_csv(os.path.join(O, "rec", "%s.csv" % t["name"]), rows or [dict.fromkeys(REC_F_COLS, "")], REC_F_COLS)
        by[t["name"]] = rows
    info["prep_records"] = dict(n_scored=len(sr), by_set={s: sum(1 for r in sr if r["set"] == s) for s in ("V", "H")},
                                by_case={c: sum(1 for r in sr if r["case"] == c) for c in sorted({r["case"] for r in sr})})
    info["cross_checks"] = dict(A_L1_vs_j4a_rec=cross(by["A-L1"], os.path.join(cf_dir(a), "rec", "A-L1.csv")),
                                **{"%s_vs_cf2_rec" % nm: cross(by[nm], os.path.join(cf2_dir(a), "rec", "%s.csv" % nm))
                                   for nm in (C1, C2N, "C-3", "C-5")})
    # A10 rows (CF2's form): rho against A-L1 re-scored here
    ref_r = {r["rid"]: r["r"] for r in by["A-L1"]}
    a10 = []
    for nm in OFFLINE_STENCILS:
        if nm == "A-L1" or not by.get(nm):
            continue
        JC.write_csv(os.path.join(O, "rec", "_tmp_%s.csv" % nm), by[nm], JC.REC_COLS)
        rs = JC.read_recs(os.path.join(O, "rec", "_tmp_%s.csv" % nm))
        os.remove(os.path.join(O, "rec", "_tmp_%s.csv" % nm))
        meta = dict(block="F", task=nm, kind="closed form", tier="", features_or_parameters=70, price_per_fire="",
                    reference="A-L1", note="record only (S-fit offline table); rho = r / r of J4a's A-L1 re-scored here")
        a10 += JC.cell_rows(meta, rs, ref_r)
    JC.write_csv(os.path.join(O, "sf_offline_a10.csv"), a10 or [dict.fromkeys(JC.RESULT_COLS, "")], JC.RESULT_COLS)
    fr = field_rows(by, ref_map(by["A-L1"]), "rid", ("set", "case", "iteration"))
    HI._wcsv(os.path.join(O, "sf_offline_fields.csv"), fr or [dict(empty=1)])
    return by


def sx3_tercile(a, case, N):
    """C-5's weight set on an S-X3 rung: the one tercile of the rung's stored records (prep csvs of CF2's sources)"""
    old, _ = cf2_sources(a)
    dirs = [os.path.join(s.rpartition("=")[0], "prep") for s in (old or [])]
    r = SC5.rung_records(dirs, case, N)
    return r["tercile"], r["n_per_tercile"]


def offline_sx3(a, O, info):
    """(b): the S-X3 marched records (j4_af's reader, its gating check recorded), r and r per field of every stencil"""
    import j4_af as JAF
    sx3 = ref(a, "sx3")
    lin = os.path.join(a.night, "lin", "lin_W.npz")
    files, rows = JAF.list_files(sx3), JAF.csv_rows(sx3)
    af0, sha, Wl, sl = JAF.load_af0(cf_dir(a), lin)
    recs = JAF.load_records(a, files, Wl, sl)
    chk, summ = JAF.check(recs, rows)
    info["sx3"] = dict(folder=sx3, files=len(files), records=len(recs), check=summ, stencils_read=sha)
    dirs = offline_dirs(a)
    W = {nm: CF.load_fits(dirs[nm], [offline_task(nm)])[nm] for nm in OFFLINE_STENCILS}
    terc = {}
    out = []
    for r in recs:
        w = np.sqrt(r["w2"])
        # j4_cf.scales of the record (nd = |d_tight|_S, as j4_af formed r); rms and q_k feed only the modes 'rms' and
        # 'max_g', which no stencil here uses
        sc = CF.scales(dict(sd=r["sd"], w=w, nd=r["norm_d_tight"], q_k=1.0), np.ones(5))
        for nm in OFFLINE_STENCILS:
            t = offline_task(nm)
            row = dict(stencil=nm, rid=r["rid"], case=r["case"], N=r["N"], step=r["step"], k=r["k"], label=r["label"],
                       qhat=r["qhat"], weight_set=0, note="")
            b = 0
            if NB[nm] > 1:
                key = (r["case"], r["N"])
                if key not in terc:
                    terc[key] = sx3_tercile(a, *key)
                b = terc[key][0]
                row.update(weight_set=b, note="weight set = the tercile of the rung's stored records %s" % (terc[key][1],))
                if b is None:
                    row.update(r=None, note="not computed: the rung's stored records are in more than one tercile %s" % (
                        terc[key][1],))
                    out.append(row)
                    continue
            res = CF.quad_res(t, W[nm][b], sc, r["S"], r["Xe"], r["e2f"])
            row["r"] = math.sqrt(float(np.sum(r["w2"] * res)) / r["E2"])
            with np.errstate(invalid="ignore", divide="ignore"):
                for i in range(5):
                    row["r_f%d" % i] = float(math.sqrt(res[i] / r["e2f"][i])) if r["e2f"][i] > 0 else None
            out.append(row)
    HI._wcsv(os.path.join(O, "sx3_records.csv"), out or [dict(empty=1)])
    by = {}
    for x in out:
        by.setdefault(x["stencil"], []).append(x)
    HI._wcsv(os.path.join(O, "sx3_fields.csv"), field_rows(by, ref_map(by.get("A-L1", [])), "rid", ("case", "N", "label"))
             or [dict(empty=1)])
    af = [x for x in by.get("A-L1", []) if x.get("r") is not None]
    p = ref(a, "af_records")
    there = {}
    if os.path.exists(p):
        for x in JC.read_csv(p):
            if x.get("fit") == "AF-0_A-L1":
                there[x["rid"]] = JC.fnum(x.get("r"))
    d = [abs(x["r"] - there[x["rid"]]) for x in af if there.get(x["rid"]) is not None]
    info["sx3"]["A_L1_vs_safter_af_records"] = dict(file=p, n=len(d), max_abs_dev=(max(d) if d else None),
                                                   note=None if os.path.exists(p) else "file absent")
    return out


def offline_step(a):
    """step 2, record only.  -> rc 0 (written) / 4 (a part failed: said in done/offline.json)"""
    H = job_dir(a)
    O = os.path.join(H, "offline")
    os.makedirs(os.path.join(O, "rec"), exist_ok=True)
    mark = os.path.join(H, "done", "offline.json")
    if (J.rjson(mark) or {}).get("written"):
        say("offline: done already")
        return 0
    if not (J.rjson(os.path.join(H, E.R1_FIT_RECORD)) or {}).get("ok"):
        say("offline: R-1 is not fitted (done/r1_fit.json): nothing done")
        return 4
    info, t0, errs = dict(rule="RECORD ONLY: decides nothing (TO_LANE_057 section 3, TO_LANE_058 fact 3c)",
                          stencils=list(OFFLINE_STENCILS), scaling=SCALING), time.time(), []
    for nm, fn in (("prep", offline_prep), ("sx3", offline_sx3)):
        try:
            fn(a, O, info)
        except (Exception, SystemExit) as ex:            # noqa: BLE001  record only: named, the job goes on
            errs.append("%s: %s: %s" % (nm, type(ex).__name__, str(ex)[:300]))
            say("offline part %s failed: %s" % (nm, errs[-1]))
    info.update(written=True, errors=errs, wall_s=time.time() - t0, tree_commit=J.tree(),
                columns=dict(r="|e - c|_S / |e|_S of the record", r_f="per field f: |e_f - c_f| / |e_f| (sums over the "
                             "cells; the S-norm weight cancels within a field)",
                             rho_vs_AL1_median="median over the group's records of r / r(A-L1) on the same record",
                             sx3_weight_set="C-5 only: the tercile of the rung's stored records"))
    J.wjson(mark, info)
    say("offline: %s (%.0f s)" % ("written" if not errs else "written with errors %s" % errs, time.time() - t0))
    return 0 if not errs else 4


# ================================================================================================ step 3: check 1
def check1_step(a):
    """the children's maps on stored records against j4_cf.apply_direct (jax CPU, x64).  -> rc 0 / 5"""
    H = job_dir(a)
    E.extend()
    E.guard_sc(R1, job_dir(a))
    E.guard_sc(C2N, cf2_dir(a))
    sts = {R1: SC.load_stencil(R1, job_dir(a)), C2N: SC.load_stencil(C2N, cf2_dir(a)), C1: SC5.load_stencil5(C1, cf2_dir(a))}
    old, p = cf2_sources(a)
    if old is None:
        say("STOP: %s names no source" % p)
        return 5
    src = JD.parse_sources(old)
    recs = JD.load(src)
    CF.G.update(store=JD.open_store(src, None), part={})
    pick = []
    for s in ("fit", "V", "H"):
        pick += sorted((r for r in recs if r["set"] == s), key=lambda r: r["rid"])[:CHECK1_N]
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    fmax = {nm: TP.roll_fn(sts[nm]["offs"]) for nm in (R1, C2N)}
    f1 = SC5.map_fn(sts[C1]["offs"])
    rows, ok = [], len(pick) == 3 * CHECK1_N
    for r in pick:
        F, _e, _x, rms, _hp = CF._fields(r)
        sd = np.asarray(r["sd"], np.float64)[:, None, None, None]
        d, dp = F[0:5] * sd, F[5:10] * sd
        sc = CF.scales(r, rms)
        row = dict(rid=r["rid"], case=r["case"], set=r["set"])
        for nm in (R1, C2N, C1):
            st = sts[nm]
            if nm == C1:
                c = np.asarray(f1(jnp.asarray(st["Weff"]), jnp.asarray(np.asarray(r["w"], np.float64)), jnp.asarray(d),
                                  jnp.asarray(dp), float(r["nd"]), 0))
                Weff = st["Weff"][0]
            else:
                c = np.asarray(fmax[nm](jnp.asarray(st["W"]), jnp.asarray(st["sigma"]), jnp.asarray(d), jnp.asarray(dp)))
                Weff = st["W"] * st["sigma"][:, None]
            direct = CF.apply_direct(offline_task(nm), Weff, sc, F)
            dv = float(np.max(np.abs(c - direct)) / np.max(np.abs(direct)))
            l2 = float(np.linalg.norm(c - direct) / np.linalg.norm(direct))
            row["max_dev_%s" % nm], row["l2_dev_%s" % nm] = dv, l2
            ok = ok and dv <= CHECK1_TOL and l2 <= CHECK1_TOL
        rows.append(row)
    J.wjson(os.path.join(H, "done", "sf_check1.json"), dict(
        ok=bool(ok), tol=CHECK1_TOL, n_records=len(rows), records=rows, sources=old, device=str(jax.devices()[0]),
        files={nm: dict(file=st["path"], sha256=st["sha256"]) for nm, st in sts.items()},
        rule="per record: max|c - direct| / max|direct| and the L2 ratio <= 1e-12; c = the child's map (R-1, C-2: "
             "j4_taskp.roll_fn on W, sigma of j4_sc.load_stencil; C-1: j4_sc5.map_fn on Weff of j4_sc5.load_stencil5, "
             "the record's w and nd), direct = j4_cf.apply_direct with the same file; records: 3 fit, 3 V, 3 H "
             "(CF2's sources, sorted by rid, the first 3)"))
    say("check 1: %s (%d records)" % ("OK" if ok else "NOT HELD: STOP", len(rows)))
    return 0 if ok else 5


# ================================================================================================ timing (card)
def time_step(a):
    """R-1 and C-2 (S-cheap's roll form), C-1 (S-c5's S-scaled map), A-L1 (reference) and N2 (the network call of
    j4_sc.timing), alone on the card, j4_taskp.med.  -> done/sc_timing.json and done/sc5_timing.json (the same
    content: the files j4_sc.fire_price and j4_sc5.fire_price5 read)"""
    H = job_dir(a)
    E.extend()
    E.guard_sc(R1, job_dir(a))
    E.guard_sc(C2N, cf2_dir(a))
    sts = {R1: SC.load_stencil(R1, job_dir(a)), C2N: SC.load_stencil(C2N, cf2_dir(a))}
    s1 = SC5.load_stencil5(C1, cf2_dir(a))
    al1 = SC.load_stencil(SC.AL1, cf_dir(a))
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    rng = np.random.default_rng(0)
    sig = jnp.asarray(rng.uniform(size=5))
    d, dp = (jnp.asarray(rng.normal(size=(5, 64, 64, 64))) for _ in range(2))
    w = jnp.asarray(rng.uniform(0.5, 2.0, size=5))
    nd = float(jnp.sqrt(jnp.sum((w * w)[:, None, None, None] * d * d)))
    T, info = {}, {}
    for nm, st in list(sts.items()) + [(SC.AL1, al1)]:
        Wj, fl = jnp.asarray(st["W"], jnp.float64), TP.roll_fn(st["offs"])
        T[nm] = TP.med(lambda fl=fl, Wj=Wj: fl(Wj, sig, d, dp))
        info[nm] = dict(n_off=len(st["offs"]), sha256=st["sha256"], charge_per_fire=SC.charge_of(len(st["offs"])))
    W1 = jnp.asarray(s1["Weff"])
    f1 = SC5.plain_fn(s1["offs"])
    T[C1] = TP.med(lambda: f1(W1, w, d, dp, nd))
    info[C1] = dict(n_off=len(s1["offs"]), sha256=s1["sha256"], charge_per_fire=SC5.charge5(len(s1["offs"]), False))
    spec = Mo.layer_spec("dil2t_w8", 26, 5)
    P = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
    x = jnp.asarray(rng.normal(size=(1, 26, 64, 64, 64)), jnp.float32)
    fn = jax.jit(lambda P_, x_: Mo.forward(P_, x_, spec, 3, "sep"))
    T["N2"] = TP.med(lambda: fn(P, x))
    out = dict(seconds=T, ratio_to_N2={k: v / T["N2"] for k, v in T.items()}, stencils=info, device=str(jax.devices()[0]),
               rule="median of 30 blocked calls after 5 warm-ups, alone on the card (j4_taskp.med); R-1, C-2, A-L1: "
                    "j4_taskp.roll_fn (S-cheap's form); C-1: j4_sc5.plain_fn (S-c5's K2 form); N2: j4_sc.timing's call")
    J.wjson(os.path.join(H, "done", "sc_timing.json"), out)
    J.wjson(os.path.join(H, "done", "sc5_timing.json"), out)
    say("timing: %s" % {k: "%.3f ms" % (1e3 * v) for k, v in T.items()})
    return 0


# ================================================================================================ the run path
_SC_CMD_OF = SC.cmd_of                                   # S-cheap's own (identity pairs of the smoke)
_SC_FIRE = SC.fire_price                                 # S-cheap's own price of a fire


def cmd_of_sf(a, H, case, N, aid=None, max_steps=None, plain=None, ladder=None):
    """F1 / F2 / F3: hn_inloop's child command with the entry file as the script and the child named; anything else:
    S-cheap's cmd_of, unchanged"""
    if aid not in ARM_F:
        return _SC_CMD_OF(a, H, case, N, aid=aid, max_steps=max_steps, plain=plain, ladder=ladder)
    _, st, mode, gate, ex, _ = ARM_F[aid]
    base = SX.base_of(H, tag_sf(aid), bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, SC.hn_arm(mode, gate), ex, HI.attempt_root(base), max_steps)
    kind = ARM_KIND.get(aid, E.CHILD[st])
    cmd = cmd[:2] + [ENTRY, kind] + cmd[3:]
    if kind == "sc":
        cmd += ["--stencil", st, "--cf", stencil_dir(a, st)]
    elif kind == "ss":                                   # S-stop's child: its own arguments (j4_ss.cmd_ss)
        cmd += ["--stencil", st, "--cf", stencil_dir(a, st), "--child", "sc", "--variant", VARIANT[aid]]
        cmd += ["--check"] if max_steps else []
    else:
        cmd += ["--stencil", st, "--cf2", cf2_dir(a)] + (["--check-fires"] if max_steps else [])
    return cmd, env, base


def fire_price_sf(row, H, case, N, d, stencil):
    """C-1: S-c5's pricer (sc5_variant.json, done/sc5_timing.json); R-1, C-2: S-cheap's (sc_variant.json, sc_timing)"""
    if stencil in E.SC5_NEW:
        return SC5.fire_price5(row, H, case, N, d, stencil)
    return _SC_FIRE(row, H, case, N, d, stencil)


def arm_sf():
    d = {k: v for k, v in SC.ARM.items() if k not in SC.ARM_SG}
    d.update(ARM_F)
    return d


def sf():
    """S-cheap's module names bound to this job's values for the length of one call of S-cheap's own function"""
    return SC._swapped(ARMS=ARMS_SF, ARM=arm_sf(), cmd_of=cmd_of_sf, STENCILS=(R1, C1, C2N), SMOKE_RUNS=SMOKE_RUNS_SF,
                       fire_price=fire_price_sf)


def plan(a, H):
    with sf():
        return SC.plan(a, H)                             # F1 on the 28 rungs, then F2, then F3 on the 16


def prep_dirs(a):
    old, _ = cf2_sources(a)
    return [os.path.join(s.rpartition("=")[0], "prep") for s in (old or [])]


def smoke(a, H):
    """S-cheap's smoke with this job's run list (its pass rules, its two identity pairs), then the nd / w checks of
    S-c5's check 2 on C-1's smoke fires (no tercile: C-1 has one weight set)"""
    with sf():
        sm = SC.smoke(a, H)
    rec = SC5.rung_records(prep_dirs(a), *SMOKE_RUNG)
    c1, ok = [], bool(sm.get("ok")) and bool(rec.get("n_records"))
    for r in sm.get("runs", []):
        sv = r.get("sc") or {}
        if sv.get("stencil") != C1:
            continue
        x = SC5.check2_run(False, SC5.read_fires(os.path.join(r["dir"], "sc5_fires.csv")), rec)
        cnt = (r.get("lin_cnt") or {}).get("fires")
        if x["fires"] is not None and cnt is not None and int(cnt) != x["fires"]:
            x["ok"] = False
            x["problems"].append("fire log holds %d rows, hn_inloop's counter says %s" % (x["fires"], cnt))
        c1.append(dict(run=r["run"], **x))
        ok = ok and x["ok"]
    ok = ok and len(c1) == 1
    t3 = [dict(run=r["run"], **t3_check(r["dir"])) for r in sm.get("runs", []) if r.get("run") in VARIANT]
    ok = ok and len(t3) == len(VARIANT) and all(x["ok"] for x in t3)
    out = dict(sm, sf_ok=bool(ok), c1_checks=c1, t3_checks=t3, smoke_rung_records=rec.get("n_records"),
               fires={r["run"]: (r.get("lin_cnt") or {}).get("fires") for r in sm.get("runs", [])})
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), out)
    if not ok:
        J.wjson(os.path.join(H, "done", "smoke_FAILED.json"), out)
    say("smoke: %s; C-1 checks %s; F1T3 %s" % ("OK" if ok else "STOP", [(x["run"], x["fires"], x["verdict"]) for x in c1],
                                             [(x["run"], x["ok"], x["after_fire_logged"]) for x in t3]))
    return out


def t3_check(d):
    """F1T3's smoke run (S-stop's child with --check): sstop_variant.json says T3, 0 violations, theta_added 0, no gate
    open after a fire, >= 1 pass after a fire logged, the cross-check against passes.csv held (S-stop's smoke 2)"""
    ss = (J.rjson(os.path.join(d, "sstop_variant.json"), {}) if d else {}) or {}
    cnt, xc = ss.get("counts") or {}, ss.get("cross_check") or {}
    ok = bool(ss) and ss.get("variant") == "T3" and ss.get("check") is True and ss.get("violations") == 0 \
        and cnt.get("theta_added") == 0 and ss.get("gate_open_after_fire") == 0 \
        and int(ss.get("after_fire_logged") or 0) >= 1 and xc.get("ok") is True and ss.get("schemes", 0) >= 1
    return dict(ok=bool(ok), variant=ss.get("variant"), violations=ss.get("violations"),
                theta_added=cnt.get("theta_added"), theta_removed=cnt.get("theta_removed"), changed=cnt.get("changed"),
                gate_open_after_fire=ss.get("gate_open_after_fire"), after_fire_logged=ss.get("after_fire_logged"),
                cross_check=xc.get("ok"), problems=(xc.get("problems") or [])[:5])


def price_check(a, H, sm):
    with sf():                                           # S-cheap's price_check: R-1, C-1 and C-2 must all price
        return SC.price_check(a, H, sm)


def runs(a, H, sm):
    say("S-fit: %d runs through S-cheap's runs() (its packing, caps, resume; its log label reads 'S-cheap')" % (
        sum(len(x[5]) for x in ARMS_SF)))
    with sf():
        return SC.runs(a, H, sm)


# ================================================================================================ tables
def k_rows(a):
    """S-c5's table (read only): {(K1 | K2, case, N): its row}; None when absent"""
    p = ref(a, "sc5_table")
    if not os.path.exists(p):
        return None, p
    out = {}
    for r in HI._rcsv(p):
        if r.get("arm_id") in ("K1", "K2") and r.get("label") == "S-c5":
            out[(r["arm_id"], r["case"], int(float(r["N"])))] = {k: SC._num(v) for k, v in r.items()}
    return out, p


def k_row(tab, src, aid, case, N):
    st = "C-5" if aid == "K1" else "C-3"
    base = dict(label="S-c5", case=case, N=N, arm="%s %s ALT gate 0.4" % (aid, st), arm_id=aid, stencil=st, mode="ALT",
                gate="0.4", exit="on", rule=RULE)
    if tab is None:
        return dict(base, ok=False, status="S-c5's table is missing: %s" % src)
    r = tab.get((aid, case, N))
    if r is None:
        return dict(base, ok=False, status="no row of %s in %s" % (aid, src))
    r = dict(r, label="S-c5", N=N, gate="0.4")
    r["note"] = "READ from S-c5's table (%s), not rerun: priced there at S-c5's card timing" % src
    return r


def a3_rows(a):
    """S-stop's table (read only): {(case, N): A3's row}; None when absent"""
    p = ref(a, "ss_table")
    if not os.path.exists(p):
        return None, p
    out = {}
    for r in HI._rcsv(p):
        if r.get("arm_id") == "A3" and r.get("label") == JSS.LABEL:
            out[(r["case"], int(float(r["N"])))] = {k: SC._num(v) for k, v in r.items()}
    return out, p


def a3_row(tab, src, case, N):
    base = dict(label=JSS.LABEL, case=case, N=N, arm="A3 A-L1 ALT gate 0.4 T3", arm_id="A3", stencil="A-L1", mode="ALT",
                gate="0.4", exit="on", rule=RULE, variant="T3")
    if tab is None:
        return dict(base, ok=False, status="S-stop's table is missing: %s" % src)
    r = tab.get((case, N))
    if r is None:
        return dict(base, ok=False, status="no row of A3 in %s" % src)
    r = dict(r, label=JSS.LABEL, N=N, gate="0.4")
    r["note"] = "READ from S-stop's table (%s), not rerun: priced there at S-stop's card timing" % src
    return r


def ref_dirs(a, c, N):
    return dict(HERM=SX.j2_run(a, "HERM", c, N), AA1=SX.j2_run(a, "AA1", c, N),
                C2=HI.run_dir(SX.base_of(ref(a, "sc"), C2_TAG), c, N),
                K1=HI.run_dir(SX.base_of(ref(a, "sc5"), K_TAG["K1"]), c, N),
                K2=HI.run_dir(SX.base_of(ref(a, "sc5"), K_TAG["K2"]), c, N),
                A3=HI.run_dir(SX.base_of(ref(a, "sstop"), A3_TAG), c, N))


FIRST = ("label", "case", "N", "arm", "arm_id", "stencil", "exit", "rule", "ok", "status", "C", "C_without_fire", "C_ops",
         "r_C", "r_eps", "r_C_vs_AA1", "r_eps_vs_AA1", "r_C_vs_C2", "r_eps_vs_C2", "eps", "full_steps_accepted",
         "steps_fell_back", "redone_in_pieces_steps", "fires_per_step", "max_rate_after_fire_median", "rejected_after_fire",
         "rejected_f0", "rejected_f1", "rejected_f2", "rejected_f3", "rejected_f4", "rejected_f5plus", "ppafs",
         "ppafs_after_first_fire", "stop_theta", "stop_floor", "stop_phi_pre_floor", "stop_phi_pre_theta", "stop_other",
         "theta_after_fire", "theta_after_accel", "med_last_d_over_eref", "med_last_d_over_eref_after_fire",
         "med_q_stop_after_fire", "med_q_g_after_fire", "accepted_full_fired", "med_d0", "share_rate1_gt1", "n_rate1",
         "steps_seen", "full_accepted_rows")
LEGEND = dict(
    C="cost with the fire at its measured price (S-cheap's rule; F1 / F3 at this job's card timing of R-1 / C-2, F2 at "
      "this job's timing of C-1 with S-c5's pricer)",
    r_C="C / C of the ladder's HERM (exit rule on), same rung; r_eps = eps / HERM's eps",
    r_C_vs_AA1="C / C of the ladder's Anderson depth 1; r_eps_vs_AA1 the error ratio beside it",
    r_C_vs_C2="C / C of S-cheap's C2 (A-L1 ALT 0.4); r_eps_vs_C2 the error ratio beside it",
    r_C_vs_A3="F1T3 only: C / C of S-stop's A3 (A-L1 ALT 0.4, T3); r_eps_vs_A3 the error ratio beside it",
    sstop_theta_removed="F1T3 only: S-stop's counters from the run's sstop_variant.json (theta_added must be 0, "
                        "the cross-check true, for the row to be ok)",
    steps_fell_back="steps redone in pieces (the pricer's count); redone_in_pieces_steps: the same from passes.csv",
    rejected_after_fire="attempts rejected after a fire (rate trajectories); rejected_f0 .. f5plus: attempts rejected by "
                        "number of fires (j4_sc.fire_counts on passes.csv)",
    fires_per_step="fires / counted steps", max_rate_after_fire_median="median over the fired attempts of the largest "
                                                                      "rate after the fire (j4_sx.fire_stats)",
    stop_theta="accepted full steps by stop kind and the other columns from stop_theta on: j4_ss.stop_stats on the run's "
               "passes.csv (FROM_LANE_069 fact 5's definitions)")


def own_row(a, H, aid, c, N, herm):
    with sf():
        r = SC.own_row(a, H, aid, c, N, herm, None)
    r.update(label=LABEL, stencil=ARM_F[aid][1], arm=label_sf(aid), exit="on", rule=RULE,
             note="this job's run; the fire priced at this job's card timing (done/sc_timing.json, done/sc5_timing.json)")
    if aid in VARIANT:                                   # F1T3: S-stop's counters and its row rule (j4_ss.own_row)
        r["variant"] = VARIANT[aid]
        if r.get("status") != "no records":
            d = HI.run_dir(SX.base_of(H, tag_sf(aid)), c, N)
            ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
            cnt = ss.get("counts") or {}
            r.update(sstop_after_fire=ss.get("after_fire_logged"), sstop_changed=cnt.get("changed"),
                     sstop_theta_removed=cnt.get("theta_removed"), sstop_theta_added=cnt.get("theta_added"),
                     sstop_violations=ss.get("violations"), sstop_cross_check=(ss.get("cross_check") or {}).get("ok"))
            r["ok"] = bool(r.get("ok") and ss.get("variant") == VARIANT[aid] and ss.get("violations") == 0
                           and cnt.get("theta_added") == 0 and (ss.get("cross_check") or {}).get("ok") is True)
    return r


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    sc, sc_src = SC.sc_rows(a)
    kt, k_src = k_rows(a)
    at, a_src = a3_rows(a)
    rows, bad, miss = [], [], []
    for c, N in RUNGS28:
        rd = ref_dirs(a, c, N)
        herm, aa1 = (SC.ladder_row(a, H, arm, "on", c, N) for arm in ("HERM", "AA1"))
        SX.ratios(aa1, herm)
        c2 = SC.sc_row(sc, sc_src, "C2", c, N)
        k1, k2 = k_row(kt, k_src, "K1", c, N), k_row(kt, k_src, "K2", c, N)
        a3 = a3_row(at, a_src, c, N)
        for name, r in (("HERM", herm), ("AA1", aa1), ("C2", c2), ("K1", k1), ("K2", k2), ("A3", a3)):
            r.update(exit="on", rule=RULE, arm_id=r.get("arm_id") or name)
            if name in ("C2", "K1", "K2", "A3"):
                JSS.vs(r, aa1, "AA1")
                if r.get("status") and not r.get("ok"):
                    miss.append("%s %s N %s: %s" % (name, c, N, r["status"]))
            if name in ("K1", "K2", "A3"):
                JSS.vs(r, c2, "C2")
            JSS.add_stops(r, rd.get(name))
            rows.append(r)
        for aid, st, mode, gate, ex, rungs in ARMS_SF:
            if (c, N) not in rungs:
                continue
            r = own_row(a, H, aid, c, N, herm)
            JSS.vs(r, aa1, "AA1")
            JSS.vs(r, c2, "C2")
            if aid in VARIANT:
                JSS.vs(r, a3, "A3")
            JSS.add_stops(r, HI.run_dir(SX.base_of(H, tag_sf(aid)), c, N))
            if not r.get("ok"):
                bad.append("%s %s N %s" % (aid, c, N))
            rows.append(r)
    rows = [dict([(k, r.get(k)) for k in FIRST] + [(k, v) for k, v in r.items() if k not in FIRST]) for r in rows]
    HI._wcsv(os.path.join(rep, "sf_table.csv"), rows)
    fcols = ("case", "N", "arm_id", "attempts_total", "rejected_total", "rejected_f0", "rejected_f1", "rejected_f2",
             "rejected_f3", "rejected_f4", "rejected_f5plus", "rejected_pass_budget", "rejected_rate_gt1", "stops_status")
    HI._wcsv(os.path.join(rep, "sf_fire_counts.csv"), [{k: r.get(k) for k in fcols} for r in rows])
    shas = lambda p: dict(file=p, sha256=(SC.sha256(p) if p and os.path.exists(p) else None))       # noqa: E731
    J.wjson(os.path.join(rep, "sf_status.json"), dict(
        label=LABEL, rule="exit rule ON on every row", failed=bad, runs=sum(len(x[5]) for x in ARMS_SF),
        arms={x[0]: label_sf(x[0]) for x in ARMS_SF}, references_read=list(REFS_READ), read_rows_missing=miss,
        columns=LEGEND, tree_commit=J.tree(), s_cheap_table=shas(sc_src), s_c5_table=shas(k_src),
        s_stop_table=shas(a_src),
        ladder=ref(a, "j2"), r1_fit=J.rjson(os.path.join(H, E.R1_FIT_RECORD)),
        timing=J.rjson(os.path.join(H, "done", "sc_timing.json")),
        note="HERM / AA1: the ladder's priced records; C2: S-cheap's table row; K1 / K2: S-c5's table rows (each priced at "
             "its own job's card timing); A3: S-stop's table row (priced there); the stop columns of every row from that run's "
             "own passes.csv"))
    say("tables: %d rows; failed %s; read rows missing %d" % (len(rows), bad, len(miss)))
    return bad


# ================================================================================================ driver
def guards(a, H):
    """the files this job reads, with their sha256 (done/sf_reads.json).  STOP, exit 2: J4a's A-L1 not 084780b8..., a
    C-1 / C-2 file that is not the pinned one, a reference or an input missing, a file changed between segments"""
    miss = []
    al1 = os.path.join(cf_dir(a), "W", "A-L1.npz")
    out = {}
    for nm, p, want in (("A-L1", al1, None), (C1, os.path.join(cf2_dir(a), "W", "C-1.npz"), E.C1_SHA),
                        (C2N, os.path.join(cf2_dir(a), "W", "C-2.npz"), E.C2_SHA)):
        sha = SC.sha256(p) if os.path.exists(p) else None
        out[nm] = dict(file=p, sha256=sha)
        if nm == "A-L1" and not (sha or "").startswith(SC.AL1_SHA_PREFIX):
            miss.append("%s is not J4a's A-L1 (sha256 %s)" % (p, sha))
        if nm != "A-L1" and (not want or sha != want):
            miss.append("%s has sha256 %s; pinned %s" % (p, sha, want))
    for p in (os.path.join(a.night, "lin", "DONE"), os.path.join(a.night, "lin", "lin_W.npz"), ref(a, "sc_table"),
              os.path.join(ref(a, "sc"), "done", "DONE"), ref(a, "sc5_table"), ref(a, "cf2_info"), ref(a, "ss_table"),
              os.path.join(ref(a, "sstop"), "done", "DONE"),
              os.path.join(cf_dir(a), "fit_info.json"), os.path.join(merged_index(a), "record_index.csv")):
        if not os.path.exists(p):
            miss.append("%s missing" % p)
    if not os.path.isdir(os.path.join(ref(a, "j2"), "runs")):
        miss.append("%s/runs missing" % ref(a, "j2"))
    for s in d1_specs(a):
        if not os.path.isdir(os.path.join(s.rpartition("=")[0], "prep")):
            miss.append("D1 source %s missing" % s)
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)
    for k in ("sc_table", "sc5_table", "cf2_info", "ss_table"):
        out[k] = dict(file=ref(a, k), sha256=SC.sha256(ref(a, k)))
    out["merged_index"] = dict(file=os.path.join(merged_index(a), "record_index.csv"),
                               sha256=SC.sha256(os.path.join(merged_index(a), "record_index.csv")))
    out["ladder_lin_W"] = dict(file=os.path.join(a.night, "lin", "lin_W.npz"),
                               sha256=SC.sha256(os.path.join(a.night, "lin", "lin_W.npz")))
    p = os.path.join(H, "done", "sf_reads.json")
    old = J.rjson(p)
    if old and {k: v["sha256"] for k, v in old.items()} != {k: v["sha256"] for k, v in out.items()}:
        say("STOP: a file this job reads changed since its first segment (%s)" % p)
        raise SystemExit(2)
    J.wjson(p, out)
    return out


def sub_step(a, H, name, env_extra):
    env = dict(os.environ, **env_extra)
    cmd = [J.PY, "-B", THIS, name, "--night", a.night, "--cf", cf_dir(a), "--cf2", cf2_dir(a), "--workers", str(a.workers)]
    with open(os.path.join(H, "log", "sf_%s.log" % name), "a") as lg:
        return subprocess.call(cmd, cwd=J.SI, env=env, stdout=lg, stderr=subprocess.STDOUT)


CPU_ENV = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def all_(a, H):
    op = orcd_open()
    if op:
        for x in op:
            say("REFUSED: ORCD constant still open: %s" % x)
        return 2
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    guards(a, H)
    rc = sub_step(a, H, "fit", CPU_ENV)
    if rc != 0:
        say("STOP: the fit step (log/sf_fit.log, done/r1_fit.json) returned %d" % rc)
        return rc
    rc = sub_step(a, H, "offline", CPU_ENV)
    if rc != 0:
        say("NOTE: the offline table (record only) returned %d (done/offline.json): the job goes on" % rc)
    if sub_step(a, H, "check1", dict(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")) != 0:
        say("STOP: check 1 not held (done/sf_check1.json): no run")
        return 5
    sm = smoke(a, H)
    if not sm.get("sf_ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    tm = J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}
    if not all((tm.get("ratio_to_N2") or {}).get(k) is not None for k in (R1, C1, C2N, "N2")):
        sub_step(a, H, "time", {})
        tm = J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}
    if not all((tm.get("ratio_to_N2") or {}).get(k) is not None for k in (R1, C1, C2N, "N2")):
        say("STOP: the timing (done/sc_timing.json) is missing: no price of the fire (log/sf_time.log)")
        return 5
    if not price_check(a, H, sm):
        say("STOP: the price of a fire could not be formed on the smoke runs (done/sc_price_check.json)")
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "offline", "check1", "time", "all", "tables", "plan"))
    ap.add_argument("--night", required=True)
    ap.add_argument("--cf")
    ap.add_argument("--cf2")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--workers", type=int, default=max(1, min(14, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--max-records", type=int, default=0)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.sub, a.j2, a.sc, a.sq, a.sg, a.only = SUB, REF_PATHS["j2"], REF_PATHS["sc"], "sq", "sg", None
    H = job_dir(a)
    if a.cmd == "plan":
        for x in plan(a, H):
            print(x[0], " ".join(x[4]))
        return 0
    out_guard(a, H)
    for s in ("log", "done", "report", "smoke", "smoke/results", "W", "offline"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    os.environ["HN_SUB"] = SUB
    if a.cmd == "fit":
        return fit_step(a)
    if a.cmd == "offline":
        return offline_step(a)
    if a.cmd == "check1":
        return check1_step(a)
    if a.cmd == "time":
        return time_step(a)
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    return all_(a, H)


if __name__ == "__main__":
    sys.exit(main())
