"""j4_sl.py -- S-large (TO_LANE_047 section 4): what HERMES does at the steps ABOVE the ladder, where HERM itself almost
never accepts a full step.  New file; no existing file is edited (j4_sc / j4_sc5 / j4_sx / hn_inloop / eq_passes and
every solver file are imported as they are).  Exit rule ON on every run.

  rungs (14)   TGVk0p2_64, TGVk0p252_64: N 123, 130, 138        KHr_64, KHk0p0336_64: N 151, 160, 170, 181
  arms (4)     HERM  plain HERM lock6            hn_inloop's own child, arm HERM, as the ladder j2r2 ran it
               AA1   Anderson depth 1            hn_inloop's own child, arm AA1
               C2    A-L1 ALT gate 0.4           S-cheap's child (j4_sc.py run --stencil A-L1 --cf ...), J4a's A-L1.npz
               K1    C-5  ALT gate 0.4           S-c5's child (j4_sc5.py run --stencil C-5 --cf2 ...), CF2's C-5.npz
  56 runs, in the order HERM, AA1, C2, K1 on the card.  The children are UNCHANGED: this file only builds their commands
  (j4_sc.cmd_of, j4_sc5.cmd_of5) and reads their folders.
S-cheap's own functions (smoke, price_check, runs, own_row, fire_count_row) and S-c5's (check2, tercile_row) are called
with this job's values put in place of S-cheap's module names for the length of the call (j4_sc._swapped, the way S-gate
and S-c5 do it: sl()); everything is restored after, also on an exception.
Pricing = the ladder's rule.  HERM / AA1: j4_sx.price_row (hn_inloop.price's row: hl_job8.checks_of -> WPPriceCS bound to
the run folder -> C_v2 per solve when the run's solves_k_check.json is ok, else C_v2_kbar).  C2 / K1: j4_sc.own_row, the
fire at its measured price (C2: done/sc_timing.json, S-cheap's rule; K1: done/sc5_timing.json, S-c5's rule).  Recorded
per row (record only): cost_rule, solve_record_passes, fit_rule.
Order of the driver: guards and the files' sha256 -> the stored records of the K1 smoke rungs -> smoke (S-cheap's two
identity pairs; HERM, AA1, C2, K1 on TGVk0p2_64 N 130 and K1 on KHr_64 N 160, three steps) + S-c5's gating check 2 ->
the two timings alone on the card -> the price check -> the 56 runs -> the tables.
Writes only NIGHT/<sub> (sl / sl_smoke): scalars, csv, json.  No field is stored.
    python j4_sl.py all    --night NIGHT [--sub sl] [--sc sc] [--sc5 sc5] [--j2 j2r2] [--cf CF] [--cf2 CF2]
                           [--sweep10 PATH] [--smoke-only] [--cpus 16]                                  (driver)
    python j4_sl.py tables --night NIGHT [--sub sl] [--sweep10 PATH]                                    (no card)
    python j4_sl.py plan   --night NIGHT [--sub sl]                               (prints the 56 runs, writes nothing)"""
import argparse
import inspect
import json
import math
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sc as SC  # noqa: E402  (no jax: j4_sx -> hn_inloop; the tree root and the solver folders on sys.path)
import j4_sc5 as SC5  # noqa: E402  (no jax at import)
from j4_sc5 import Sc5Corr  # noqa: E402  (the class of the K1 child's correction object; k1_guard)

SX, HI, J, J8 = SC.SX, SC.HI, SC.J, SC.J8
LABEL = "S-large"
RULE = "exit rule ON"
RUNGS14 = [(c, N) for c, Ns in (("TGVk0p2_64", (123, 130, 138)), ("TGVk0p252_64", (123, 130, 138)),
                                ("KHr_64", (151, 160, 170, 181)), ("KHk0p0336_64", (151, 160, 170, 181))) for N in Ns]
PLAIN = ("HERM", "AA1")                                  # hn_inloop's own child (the ladder path)
OWN = ("C2", "K1")                                       # S-cheap's child, S-c5's child
ARM_ORDER = PLAIN + OWN                                  # the order of the runs on the card and of the rows per rung
# j4_sc's arm format (id, stencil, mode, gate, exit rule, rungs): the settings are S-cheap's C2 and S-c5's K1, read
ARMS_SL = (SC.ARM["C2"][:5] + (RUNGS14,), SC5.ARM_K["K1"][:5] + (RUNGS14,))
STENCILS_SL = ("A-L1", "C-5")
ARM_WORDS = dict(HERM="HERM (plain, lock6)", AA1="AA1 (Anderson depth 1)")
SMOKE_T, SMOKE_K = ("TGVk0p2_64", 130), ("KHr_64", 160)
SMOKE_RUNS_SL = [list(SC.SMOKE_RUNS_SG[0]),              # S-cheap's two identity pairs, the very entries
                 [("HERM", dict(plain="HERM"), SMOKE_T), ("AA1", dict(plain="AA1"), SMOKE_T), ("C2", dict(aid="C2"), SMOKE_T),
                  ("K1", dict(aid="K1"), SMOKE_T), ("K1_KHr", dict(aid="K1"), SMOKE_K)]]
COST_PER_SOLVE = "wp C_v2 per solve"                     # the exact strings of hermlocked/hl_price10kb.py
COST_KBAR = "wp C_v2_kbar (fallback: record failed)"
SWEEP10 = "/orcd/scratch/orcd/010/sanaamz/hermlocked3d/sweep10/price10_fallback_kbar/runs10_fallback_kbar.csv"
SWEEP10_EXPECT = {("TGVk0p2_64", 130): 25735.529700986976, ("TGVk0p252_64", 130): 28043.144972998794,
                  ("KHk0p0336_64", 160): 45593.759836869795}        # all "wp C_v2 per solve" (SPEC_Slarge, FROM_LANE_057)
SWEEP10_TOL = 1e-9
# stage A', plain HERM lock6, exit rule ON (FROM_LANE_053 section 6): (steps, accepted full steps, rejected = redone)
CENSUS = {("TGVk0p2_64", 123): (120, 1, 119), ("TGVk0p2_64", 130): (127, 1, 126), ("TGVk0p2_64", 138): (135, 8, 127),
          ("TGVk0p252_64", 123): (120, 1, 119), ("TGVk0p252_64", 130): (127, 1, 126), ("TGVk0p252_64", 138): (135, 3, 132),
          ("KHr_64", 151): (148, 0, 148), ("KHr_64", 160): (157, 0, 157), ("KHr_64", 170): (167, 0, 167),
          ("KHr_64", 181): (178, 1, 177), ("KHk0p0336_64", 151): (148, 0, 148), ("KHk0p0336_64", 160): (157, 0, 157),
          ("KHk0p0336_64", 170): (167, 7, 160), ("KHk0p0336_64", 181): (178, 15, 163)}
CENSUS_SRC = dict(
    orcd="/orcd/scratch/orcd/010/sanaamz/inloop1/benign_v1/aprime_1/census/steps.csv",
    laptop_copy=r"C:\Users\mouza\Downloads\HERMES_Sc5_facts_20261201\census_large_steps_HERM.csv",
    laptop_copy_sha256="04b7f0c8471867fa506e7acf5f146c9503e5a3704475ebb0d083f14576f288f7",
    note="the constants CENSUS of j4_sl.py were typed from the laptop copy (columns steps, accepted_full, rejected); the "
         "sha256 is that copy's; the job does not open either file")
NOTE_TERCILE = ("the stored records of all 14 rungs are in tercile 2 of the acoustic CFL (FROM_LANE_052, table "
                "b_record_c42_by_case_N): this job measures C-5's third weight set.  TGVk0p2_64 and KHr_64 are fit cases "
                "of C-5; TGVk0p252_64 and KHk0p0336_64 are held out of the fit")
FIRST_COLS = ("label", "case", "N", "arm", "arm_id", "stencil", "mode", "gate", "exit", "rule", "ok", "status", "C",
              "C_without_fire", "C_ops", "C_HERM", "r_C", "C_AA1", "r_C_vs_AA1", "r_C_without_fire_vs_AA1",
              "full_steps_accepted", "steps_fell_back", "steps", "ppafs", "pps_with_start", "passes_total", "passes_pieces",
              "C_pieces", "C_rejected_attempts", "fires", "fires_per_step", "rejected_after_fire", "eps", "r_eps", "eps_AA1",
              "r_eps_vs_AA1", "cost_rule", "solve_record_passes", "fit_rule", "price_fire_measured", "price_fire_ops",
              "n2_price", "t_map_ms", "ratio_map_over_N2")
COLUMNS = dict(
    SC.COLUMNS,
    rule="exit rule ON on every row of this job",
    r_C="C / C of this job's HERM run on the same rung (rows AA1, C2, K1)",
    r_C_vs_AA1="C / C of this job's AA1 run on the same rung (rows C2, K1); r_C_without_fire_vs_AA1 likewise",
    full_steps_accepted="accepted full steps", steps_fell_back="steps redone in pieces", steps="counted steps",
    ppafs="passes per accepted full step; empty when no full step was accepted (status: no accepted full step)",
    C_pieces="cost of the pieces, C_rejected_attempts: cost of the rejected full attempts; both from the run's own priced "
             "record (hl_records_v2/runs.csv), the fire at its arithmetic price there",
    r_eps="error ratio: err_rel_l2 / this job's HERM", r_eps_vs_AA1="err_rel_l2 / this job's AA1 (eps_AA1)",
    cost_rule="'%s' when <run>/solves_k_check.json has ok true and solves_k.csv exists, else '%s' (hl_v2price.WPPrice.bind's "
              "rule; the strings of hl_price10kb.py); solve_record_passes 1 / 0" % (COST_PER_SOLVE, COST_KBAR),
    fit_rule="the rule wp_report.choose_fit applies at this N for the two solve families of the case's table (per-rung "
             "fit or nearest measured dt, with N_fit); record only: a failure is written in the cell")
CONS_COLS = ("check", "case", "N", "arm_id", "rule", "quantity", "this_job", "reference", "rel_dev", "ok", "status", "source")
_SC_CMD_OF, _SC_FIRE_PRICE = SC.cmd_of, SC.fire_price    # S-cheap's own, captured at import


def say(m):
    print("[j4_sl %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ================================================================================================ the swap
def plain_tag(arm):
    """the folder of a HERM / AA1 run under runs/ (j4_sc.cmd_of's own tag for a plain hn_inloop child)"""
    return HI.tag_of(arm, "on") + "_hn_inloop"


def cmd_of_sl(a, H, case, N, aid=None, max_steps=None, plain=None, ladder=None):
    """K1: S-c5's cmd_of5 (its child j4_sc5.py, --check-fires on smoke runs); everything else: S-cheap's own cmd_of
    (plain = hn_inloop's own child; aid C2 = j4_sc.py; ladder = the smoke's identity child)"""
    if aid == "K1":
        return SC5.cmd_of5(a, H, case, N, aid=aid, max_steps=max_steps)
    return _SC_CMD_OF(a, H, case, N, aid=aid, max_steps=max_steps, plain=plain, ladder=ladder)


def fire_price_sl(row, H, case, N, d, stencil):
    """the price of a fire by stencil: A-L1 -> S-cheap's fire_price (done/sc_timing.json), C-5 -> S-c5's fire_price5
    (done/sc5_timing.json, the CFL keys in the charge)"""
    if stencil == "A-L1":
        return _SC_FIRE_PRICE(row, H, case, N, d, stencil)
    if stencil == "C-5":
        return SC5.fire_price5(row, H, case, N, d, stencil)
    row["C"] = None
    row["nof"] = "%s; no fire price for stencil %r in S-large" % (row.get("nof"), stencil)
    return row


def root_sl(a, H, aid):
    """the folder that holds an arm's runs: every arm of this job runs here"""
    return H


def plan_sl(a, H):
    """this job's plan in j4_sc.plan's format (id, arm id, case, N, cmd, env, base).  Call inside sl()"""
    out = []
    for arm in ARM_ORDER:
        for c, N in RUNGS14:
            if arm in PLAIN:
                cmd, env, base = cmd_of_sl(a, H, c, N, plain=arm)
                tag = plain_tag(arm)
            else:
                cmd, env, base = cmd_of_sl(a, H, c, N, aid=arm)
                tag = SC.tag_of(arm)
            out.append(("%s_%s_N%04d" % (tag, c, N), arm, c, N, cmd, env, base))
    return out


def sl():
    """S-cheap's module names bound to this job's values for the length of one call of S-cheap's own function"""
    return SC._swapped(ARMS=ARMS_SL, ARM=SC5.arm5(), cmd_of=cmd_of_sl, plan=plan_sl, STENCILS=STENCILS_SL,
                       SMOKE_RUNS=SMOKE_RUNS_SL, fire_price=fire_price_sl, sg_root=root_sl)


def plan14(a, H):
    with sl():
        return SC.plan(a, H)                             # = plan_sl: HERM, AA1, C2, K1 over the 14 rungs


def run_dir_of(H, arm, case, N):
    """the run folder of one run of this job (call inside sl() for C2 / K1: the tag is S-cheap's tag_of)"""
    tag = plain_tag(arm) if arm in PLAIN else SC.tag_of(arm)
    return HI.run_dir(SX.base_of(H, tag), case, N)


# ================================================================================================ guards, files
def out_guard(a, H):
    """the output folder may not be a folder this job reads: STOP, exit 2"""
    n = a.night
    reads = [n, os.path.join(n, "af"), SC5.cf2_dir(a), os.path.join(n, "j4a"), SC.cf_dir(a), os.path.join(n, "lin"),
             os.path.join(n, a.sc), os.path.join(n, a.sc5), os.path.join(n, "sg"), os.path.join(n, a.j2)]
    h = os.path.realpath(H)
    for r in reads:
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads" % H)
            raise SystemExit(2)


def k1_guard():
    """the K1 child's correction object is S-c5's Sc5Corr (imported, not rewritten): STOP, exit 2 otherwise"""
    try:
        src = inspect.getsource(SC5.run_child)
    except (OSError, TypeError):
        src = ""
    ok = (Sc5Corr is SC5.Sc5Corr and issubclass(Sc5Corr, SC.StencilCorr) and issubclass(Sc5Corr, HI.LazyLinCorr)
          and "Sc5Corr.from_lin" in src and _SC_CMD_OF is SC5._SC_CMD_OF)
    if not ok:
        say("STOP: the K1 child (j4_sc5.run_child) does not build j4_sc5.Sc5Corr, or S-cheap's cmd_of was not its own at import")
        raise SystemExit(2)
    return True


def _sha(p):
    return SC.sha256(p) if p and os.path.exists(p) else None


def stencils_sl(a, H):
    """the files this job reads, with their sha256 (done/sl_stencils.json).  STOP, exit 2: an A-L1 that is not J4a's
    (084780b8...), a C-5 that is not CF2's (70fe1fe3...) or other tercile edges, a C-3 that is not CF2's (b3d4e58a...:
    S-c5's timing loads it), a missing LIN5 / lin_W.npz, a file changed between two segments.  A-L1 and LIN5 are also recorded by S-cheap's own stencils() (done/sc_stencils.json)"""
    al1 = SC.al1_guard(a)                                # exit 2
    cf2, cf = SC5.cf2_dir(a), SC.cf_dir(a)
    st5 = SC5.load_stencil5("C-5", cf2)                  # sha256 and edges: exit 2
    st3 = SC5.load_stencil5("C-3", cf2)                  # not run here: `j4_sc5.py time` loads it under its sha guard
    lin5, lin = os.path.join(cf, "W", "LIN5.npz"), os.path.join(a.night, "lin", "lin_W.npz")
    fi, ci = os.path.join(cf2, "fit_info.json"), os.path.join(cf2, "report", "cf2_info.json")
    for p, why in ((lin5, "S-cheap's timing times it"), (lin, "the smoke's identity pairs and hn_inloop's base object")):
        if not os.path.exists(p):
            say("STOP: %s is missing (%s)" % (p, why))
            raise SystemExit(2)
    rec = {"A-L1": dict(file=os.path.join(cf, "W", "A-L1.npz"), sha256=al1, arm="C2", fit="J4a's A-L1 (S-cheap's C2)"),
           "C-5": dict(file=st5["path"], sha256=st5["sha256"], arm="K1", nb=st5["nb"], edges=st5["edges"],
                       charge_per_fire=SC5.charge5(len(st5["offs"]), True), fit="CF2's C-5 (S-c5's K1)"),
           "C-3": dict(file=st3["path"], sha256=st3["sha256"], fit="CF2's C-3: loaded by S-c5's timing only, not run"),
           "fit_info": dict(file=os.path.abspath(fi), sha256=_sha(fi)),
           "cf2_info": dict(file=os.path.abspath(ci), sha256=_sha(ci)),
           "LIN5": dict(file=os.path.abspath(lin5), sha256=_sha(lin5), fit="timed by S-cheap's timing, not run"),
           "ladder_lin_W": dict(file=os.path.abspath(lin), sha256=_sha(lin), fit="fit a (the smoke identity pairs; the "
                                "base object hn_inloop builds, replaced before use)")}
    p = os.path.join(H, "done", "sl_stencils.json")
    old = J.rjson(p)
    if old and {k: v["sha256"] for k, v in old.items()} != {k: v["sha256"] for k, v in rec.items()}:
        say("STOP: a file changed since this job's first segment (%s)" % p)
        raise SystemExit(2)
    try:
        SC.stencils(a, H)                                # S-cheap's own record of A-L1 / LIN5 / lin_W.npz in this H
    except SystemExit as ex:
        say("STOP: S-cheap's stencil record refused: %s" % (ex.code,))
        raise SystemExit(2)
    J.wjson(p, rec)
    say("files: %s" % {k: (v.get("sha256") or "")[:12] for k, v in rec.items()})
    return rec


# ================================================================================================ smoke
def smoke_rungs(dirs):
    """the stored records of every K1 smoke rung (S-c5's rung_records: n per tercile, c42 range, w).  A K1 smoke rung
    with no stored record is refused (check 2 needs its c42 range and its w).  -> (ok, {run key: record})"""
    recs, ok = {}, True
    for key, kw, (case, N) in SMOKE_RUNS_SL[1]:
        if kw.get("aid") != "K1":
            continue
        r = SC5.rung_records(dirs, case, N)
        r["c42_range_widened"] = SC5.c42_range(r)
        recs[key] = r
        if not r["n_records"]:
            ok = False
            say("REFUSED: %s N %d has no stored record (no c42 range, no w to check against)" % (case, N))
    return ok, recs


def smoke_lines(sm, c2):
    """per smoke run: arm, mode, gate, fires, fires per tercile, the verdict of check 2, exit rule ON"""
    kws = {key: kw for w in SMOKE_RUNS_SL for key, kw, _ in w}
    by = {x["run"]: x for x in c2.get("runs", [])}
    out = []
    for r in sm.get("runs", []):
        sv, kw = r.get("sc") or {}, kws.get(r["run"], {})
        hn = kw.get("plain") or ""
        p = hn.split("_") if hn.startswith("LIN_") else []
        x = by.get(r["run"])
        out.append(dict(run=r["run"], case=r["case"], N=r["N"], rule=RULE, ok=r.get("ok"),
                        arm=(kw.get("aid") or hn or ("LADDER W through j4_sc.py" if kw.get("ladder") else None)),
                        child=("j4_sc5.py" if kw.get("aid") == "K1" else "hn_inloop.py" if hn else "j4_sc.py"),
                        stencil=sv.get("stencil") or ("hn_inloop's own LIN" if p else None),
                        mode=sv.get("mode") or (p[1] if p else None),
                        gate=(sv.get("gate") if sv.get("gate") is not None else (p[2][1:] if p else None)),
                        fires=(r.get("lin_cnt") or {}).get("fires"), gate_open=(r.get("lin_cnt") or {}).get("gate_open"),
                        fires_per_tercile=(x or {}).get("fires_per_tercile"),
                        check2=(x["verdict"] if x else "not applicable (no tercile choice in this run)")))
    return out


def smoke_sl(a, H, recs):
    """S-cheap's smoke with this job's run list (its pass rules; its identity pairs), then S-c5's gating check 2 on the
    K1 smoke runs with the stored range of each rung"""
    with sl():
        sm = SC.smoke(a, H)
    c2 = SC5.check2(sm, recs) if sm.get("ok") else dict(ok=False, runs=[], note="S-cheap's smoke rules not passed")
    J.wjson(os.path.join(H, "done", "sl_check2.json"), c2)
    out = dict(sm, sl_ok=bool(sm.get("ok") and c2["ok"]), check2=c2, sl_runs=smoke_lines(sm, c2), rule=RULE,
               identity_fires_per_pair={k: (v.get("fires_hn_inloop"), v.get("fires_new_path"))
                                        for k, v in (sm.get("identity") or {}).items()})
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), out)
    if not out["sl_ok"]:
        J.wjson(os.path.join(H, "done", "smoke_FAILED.json"), out)
    say("smoke: %s; check 2: %s" % ("OK" if sm.get("ok") else "STOP", [(x["run"], x["fires"], x["fires_per_tercile"],
                                                                         x["verdict"]) for x in c2["runs"]]))
    return out


# ================================================================================================ timing, price check
def timing_record(H):
    """the two timing files of this job and the ratios the prices use.  C2: A-L1 of done/sc_timing.json (S-cheap's
    rule); K1: C-5 of done/sc5_timing.json.  sc5_timing.json also holds an A-L1 ratio: recorded beside, a consistency
    note only"""
    t1 = J.rjson(os.path.join(H, "done", "sc_timing.json"), {}) or {}
    t5 = J.rjson(os.path.join(H, "done", "sc5_timing.json"), {}) or {}
    r1, r5 = t1.get("ratio_to_N2") or {}, t5.get("ratio_to_N2") or {}
    a1, a5 = r1.get("A-L1"), r5.get("A-L1")
    return dict(ok=bool(a1 is not None and r5.get("C-5") is not None and r1.get("N2") is not None and r5.get("N2") is not None),
                ratio_C2_AL1_over_N2=a1, ratio_K1_C5_over_N2=r5.get("C-5"), ratio_AL1_over_N2_in_sc5_timing=a5,
                AL1_ratio_rel_diff_between_the_two_files=(abs(a1 - a5) / abs(a1) if a1 and a5 is not None else None),
                note="C2 is priced with the A-L1 ratio of sc_timing.json (S-cheap's own rule, as in S-cheap); K1 with the "
                     "C-5 ratio of sc5_timing.json; the A-L1 ratio of sc5_timing.json is a second timing of the same "
                     "map, recorded for consistency, not used",
                sc_timing=os.path.join(H, "done", "sc_timing.json"), sc5_timing=os.path.join(H, "done", "sc5_timing.json"))


def timing_sl(a, H):
    """alone on the card, one after the other: `j4_sc.py time` (done/sc_timing.json) and `j4_sc5.py time`
    (done/sc5_timing.json), each skipped when its file is there (resume).  -> timing_record"""
    for nm, script, extra in (("sc", "j4_sc.py", ["--cf", SC.cf_dir(a)]),
                              ("sc5", "j4_sc5.py", ["--cf2", SC5.cf2_dir(a), "--cf", SC.cf_dir(a)])):
        if not os.path.exists(os.path.join(H, "done", "%s_timing.json" % nm)):
            with open(os.path.join(H, "log", "%s_timing.log" % nm), "a") as lg:
                subprocess.call([J.PY, "-B", os.path.join(CODE, script), "time", "--night", a.night, "--sub", a.sub] + extra,
                                cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT)
    tr = timing_record(H)
    J.wjson(os.path.join(H, "done", "sl_timing.json"), tr)
    say("timing: A-L1 / N2 %s (C2), C-5 / N2 %s (K1); A-L1 / N2 in sc5_timing.json %s" % (
        tr["ratio_C2_AL1_over_N2"], tr["ratio_K1_C5_over_N2"], tr["ratio_AL1_over_N2_in_sc5_timing"]))
    return tr


def price_check_sl(a, H, sm):
    with sl():                                           # S-cheap's price_check: A-L1 and C-5 must both price
        return SC.price_check(a, H, sm)


def runs_sl(a, H, sm):
    say("S-large: %d runs through S-cheap's runs() (its packing, caps, resume; its log label reads 'S-cheap')" % (
        len(ARM_ORDER) * len(RUNGS14)))
    with sl():
        return SC.runs(a, H, sm)


# ================================================================================================ the recorded rules
def cost_rule_of(d):
    """(cost_rule, solve_record_passes) of a run folder: hl_v2price.WPPrice.bind's condition, hl_price10kb's strings"""
    if not d:
        return None, None
    try:
        with open(os.path.join(d, "solves_k_check.json")) as fh:
            ok = json.load(fh).get("ok")
    except (OSError, ValueError, AttributeError):
        ok = False
    p = bool(ok and os.path.exists(os.path.join(d, "solves_k.csv")))
    return (COST_PER_SOLVE if p else COST_KBAR), int(p)


_FIT = {}


def fit_rule_of(case, N):
    """the rule wp_report.choose_fit applies at this N, per solve family of the case's table, with the arguments
    wp_report.price_run gives it for meth 'hermes' (hl_v2price.WPPrice._price).  Record only: a failure is the cell"""
    k = (case, int(N))
    if k not in _FIT:
        try:
            P = J8.price8(None, case, int(N), None)
            WR, out = P.WR, []
            for kind in ("r", "c"):
                fam, mode = WR.FIT_OF[("hermes", kind)]
                _f, rule = WR.choose_fit(P.fits, P.ag.get("hermes") if isinstance(P.ag, dict) else None, "hermes", fam,
                                         mode, int(N))
                out.append("%s (%s, %s): %s [N_fit %s]" % (kind, fam, mode, rule.get("rule"), rule.get("N_fit")))
            _FIT[k] = "; ".join(out)
        except Exception as ex:                          # noqa: BLE001  record only
            _FIT[k] = "not available: %s: %s" % (type(ex).__name__, str(ex)[:160])
    return _FIT[k]


def _n(x):
    """a finite number or None"""
    x = SC._num(x)
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _div(x, y):
    x, y = _n(x), _n(y)
    return x / y if x is not None and y else None


# ================================================================================================ tables
def plain_row(H, arm, case, N):
    """HERM / AA1: the ladder's priced row of this job's own run (j4_sx.price_row = hn_inloop.price's row)"""
    row = SX.price_row(H, arm, case, N, run_dir_of(H, arm, case, N), LABEL)
    row.update(arm=ARM_WORDS[arm], arm_id=arm, stencil="", mode="", gate="", exit="on", rule=RULE)
    return row


def finish_row(row, aa1):
    """the columns this job adds to a priced row (record only)"""
    d = row.get("run")
    row.update(label=LABEL, exit="on", rule=RULE)
    if row.get("arm_id") in OWN and aa1 and aa1.get("ok"):
        row.update(eps_AA1=aa1.get("eps"), r_eps_vs_AA1=_div(row.get("eps"), aa1.get("eps")))
    if row.get("status") == "no records":
        return row
    row["cost_rule"], row["solve_record_passes"] = cost_rule_of(d)
    row["fit_rule"] = fit_rule_of(row["case"], row["N"])
    p = os.path.join(d, "hl_records_v2", "runs.csv") if d else None
    if p and os.path.exists(p):
        rr = (HI._rcsv(p) or [{}])[0]
        row.update(C_pieces=_n(rr.get("C_pieces")), C_rejected_attempts=_n(rr.get("C_rejected_attempts")))
    if row.get("ok") and _n(row.get("full_steps_accepted")) == 0:
        row["ppafs"] = None
        row["status"] = "; ".join(x for x in (row.get("status"), "no accepted full step") if x)
    return row


def sweep10_rows(path, herm):
    """4a (record only): this job's HERM against sweep10's rows of the same pricer (arm herm_lock6), read in place"""
    src, tab = dict(file=path, present=False, sha256=None), None
    if path and os.path.exists(path):
        try:
            tab = {(r["case"], int(float(r["N"]))): r for r in HI._rcsv(path) if r.get("arm") == HI.ARM}
            src.update(present=True, sha256=SC.sha256(path), rows_herm_lock6=len(tab))
        except Exception as ex:                          # noqa: BLE001  record only
            tab, src["error"] = None, "%s: %s" % (type(ex).__name__, str(ex)[:160])
    out = []
    base = lambda c, N, q: dict(check="4a HERM vs sweep10", case=c, N=N, arm_id="HERM", rule=RULE, quantity=q,     # noqa: E731
                                source=path)
    if tab is None:
        for (c, N), C in SWEEP10_EXPECT.items():
            out.append(dict(base(c, N, "C"), reference=repr(C), ok=None,
                            status="not available: %s (reference = the constant of the spec)" % (
                                src.get("error") or "sweep10's file is absent")))
        return out, src
    for c, N in RUNGS14:
        r, h = tab.get((c, N)), herm.get((c, N)) or {}
        if r is None:
            if (c, N) in SWEEP10_EXPECT:
                out.append(dict(base(c, N, "C"), reference=repr(SWEEP10_EXPECT[(c, N)]), ok=None,
                                status="not available: no herm_lock6 row of this rung in sweep10's file"))
            continue
        for q, mine, ref in (("C", h.get("C"), r.get("C")), ("err_rel_l2", h.get("eps"), r.get("err_rel_l2"))):
            x, y = (_n(mine) if h.get("ok") else None), _n(ref)
            row = dict(base(c, N, q), this_job=(repr(x) if x is not None else None), reference=(repr(y) if y is not None else ref))
            if x is None or y is None or not y:
                row.update(ok=None, status="not available: %s" % ("no priced HERM row of this job" if x is None else
                                                                  "no number in sweep10's row"))
            else:
                row.update(rel_dev=abs(x - y) / abs(y), ok=bool(abs(x - y) <= SWEEP10_TOL * abs(y)))
            if q == "C" and (c, N) in SWEEP10_EXPECT and y is not None:
                e = SWEEP10_EXPECT[(c, N)]
                row["status"] = "; ".join(s for s in (row.get("status"), "sweep10's C %s the spec's constant %r" % (
                    "equals" if abs(y - e) <= SWEEP10_TOL * abs(e) else "DIFFERS from", e)) if s)
            out.append(row)
        mine = h.get("cost_rule") if h.get("ok") else None
        out.append(dict(base(c, N, "cost_rule"), this_job=mine, reference=r.get("cost_rule"),
                        ok=(None if mine is None else bool(mine == r.get("cost_rule"))),
                        status=(None if mine is not None else "not available: no priced HERM row of this job")))
    return out, src


def census_rows(herm):
    """4b (record only): this job's HERM against the census of stage A' (the constants CENSUS)"""
    out = []
    for c, N in RUNGS14:
        h = herm.get((c, N)) or {}
        for q, ref in zip(("steps", "full_steps_accepted", "steps_fell_back"), CENSUS[(c, N)]):
            x = _n(h.get(q)) if h.get("ok") else None
            out.append(dict(check="4b HERM vs the census (stage A')", case=c, N=N, arm_id="HERM", rule=RULE, quantity=q,
                            this_job=(None if x is None else int(x) if x == int(x) else x), reference=ref,
                            ok=(None if x is None else bool(x == ref)),
                            status=(None if x is not None else "not available: no priced HERM row of this job"),
                            source=CENSUS_SRC["orcd"]))
    return out


def identity_rows(rows, fc):
    """4c (record only): per row steps == accepted full + redone; HERM / AA1: fires == 0; fired C2 / K1 rows:
    C == C_without_fire + fires x price_fire_measured; the fire-count checks of table 2"""
    out = []
    fcs = {(r["arm_id"], r["case"], r["N"]): r for r in fc}
    for r in rows:
        b = dict(case=r["case"], N=r["N"], arm_id=r["arm_id"], rule=RULE, source=r.get("run"))
        if not r.get("ok"):
            out.append(dict(b, check="4c row identities", quantity="all", ok=None,
                            status="not available: %s" % (r.get("status") or "the row is not ok")))
            continue
        st, ac, rd = _n(r.get("steps")), _n(r.get("full_steps_accepted")), _n(r.get("steps_fell_back"))
        got = None not in (st, ac, rd)
        out.append(dict(b, check="4c row identities", quantity="steps == full_steps_accepted + steps_fell_back",
                        this_job=(st if got else None), reference=(ac + rd if got else None),
                        ok=(bool(st == ac + rd) if got else None), status=(None if got else "not available: a count is missing")))
        fires = _n(r.get("fires"))
        if r["arm_id"] in PLAIN:
            out.append(dict(b, check="4c row identities", quantity="fires == 0", this_job=fires, reference=0,
                            ok=(None if fires is None else bool(fires == 0)),
                            status=(None if fires is not None else "not available: no rate_trajectories.csv")))
            continue
        if fires:
            C, c0, pt = _n(r.get("C")), _n(r.get("C_without_fire")), _n(r.get("price_fire_measured"))
            got = None not in (C, c0, pt)
            ref = c0 + fires * pt if got else None
            out.append(dict(b, check="4c row identities", quantity="C == C_without_fire + fires x price_fire_measured",
                            this_job=(repr(C) if got else None), reference=(repr(ref) if got else None),
                            rel_dev=(abs(C - ref) / abs(ref) if got and ref else None),
                            ok=(bool(abs(C - ref) <= 1e-9 * abs(ref)) if got else None),
                            status=(None if got else "not available: a price is missing")))
        f = fcs.get((r["arm_id"], r["case"], r["N"])) or {}
        out.append(dict(b, check="4c fire-count checks (table 2)", quantity="fc_ok", this_job=f.get("fc_ok"), reference=True,
                        ok=bool(f.get("fc_ok")), status=f.get("fc_status"), source=f.get("source")))
    return out


def by_arm(rows):
    """footnote aggregate: totals per arm over the rungs with an ok row"""
    out = []
    for arm in ARM_ORDER:
        mine = [r for r in rows if r["arm_id"] == arm]
        got = [r for r in mine if r.get("ok")]
        t = dict(arm_id=arm, arm=(mine[0]["arm"] if mine else arm), rule=RULE, rungs=len(mine), rungs_ok=len(got))
        for k in ("C", "C_without_fire", "C_HERM", "C_AA1", "steps", "full_steps_accepted", "steps_fell_back", "passes_total",
                  "passes_pieces", "fires", "rejected_after_fire"):
            v = [_n(r.get(k)) for r in got]
            t["sum_" + k] = sum(x for x in v if x is not None) if any(x is not None for x in v) else None
        t["note"] = ("FOOTNOTE aggregate only: totals over the rungs with an ok row (of the 14); two cases are fit cases "
                     "of C-5 and two are held out; the per-rung rows of sl_table_A.csv are the table")
        out.append(t)
    return out


def tables_sl(a, H):
    """the tables of the order, per rung first.  Returns the failed runs of this job (all four arms are this job's)"""
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    dirs, info_p = SC5.prep_dirs(a)
    rows, bad, fc, tc, herm_by = [], [], [], [], {}
    with sl():
        for c, N in RUNGS14:
            herm, aa1 = plain_row(H, "HERM", c, N), plain_row(H, "AA1", c, N)
            SX.ratios(aa1, herm)
            blk = [herm, aa1]
            for aid in OWN:
                r = SC.own_row(a, H, aid, c, N, herm, None)
                r.update(note="the fire priced at this job's card timing (%s)" % (
                    "done/sc_timing.json, S-cheap's rule" if aid == "C2" else "done/sc5_timing.json, the CFL in the charge"))
                SC.vs_aa1(r, aa1)
                fc.append(dict(SC.fire_count_row(a, H, aid, c, N, r), rule=RULE))    # before the status note is added
                blk.append(r)
            for r in blk:
                finish_row(r, aa1)
                if not r.get("ok"):
                    bad.append("%s %s N %s" % (r["arm_id"], c, N))
            herm_by[(c, N)] = herm
            rows += blk
            tc.append(SC5.tercile_row(a, H, c, N, dirs))
        labels = dict(ARM_WORDS, **{x: SC.label_of(x) for x in OWN})
    out = [dict([(k, r.get(k)) for k in FIRST_COLS] + [(k, v) for k, v in r.items() if k not in FIRST_COLS]) for r in rows]
    HI._wcsv(os.path.join(rep, "sl_table_A.csv"), out)
    HI._wcsv(os.path.join(rep, "sl_fire_counts.csv"), fc)
    HI._wcsv(os.path.join(rep, "sl_tercile_counts.csv"), tc)
    s10, s10_src = sweep10_rows(getattr(a, "sweep10", None) or SWEEP10, herm_by)
    cons = s10 + census_rows(herm_by) + identity_rows(rows, fc)
    HI._wcsv(os.path.join(rep, "sl_consistency.csv"), [dict((k, r.get(k)) for k in CONS_COLS) for r in cons])
    HI._wcsv(os.path.join(rep, "sl_by_arm.csv"), by_arm(rows))
    name = lambda r: "%s: %s %s N %s: %s (this job %s, reference %s)%s" % (                                 # noqa: E731
        r["check"], r["arm_id"], r["case"], r["N"], r["quantity"], r.get("this_job"), r.get("reference"),
        "; " + r["status"] if r.get("status") else "")
    cons_bad = [name(r) for r in cons if r["ok"] is False]
    cons_na = [name(r) for r in cons if r["ok"] is None]
    fc_bad = ["%s %s N %s: %s" % (r["arm_id"], r["case"], r["N"], r["fc_status"]) for r in fc if not r["fc_ok"]]
    J.wjson(os.path.join(rep, "sl_status.json"), dict(
        failed=bad, runs=len(rows), rule="exit rule ON on every run and every row", arms=labels,
        rungs=[list(x) for x in RUNGS14], consistency_failed=cons_bad, consistency_not_available=cons_na,
        consistency_note="record only: a consistency failure never stops the job and does not withhold done/DONE",
        fire_count_checks_failed=fc_bad,
        tercile_rows_without_fire_log=[("%s N %s" % (r["case"], r["N"])) for r in tc if r["fires_total"] is None],
        columns=COLUMNS, fire_count_columns=SC.FC_LEGEND,
        tercile_columns=dict(fires_t2="fires of the K1 run whose weight set was tercile 2 (sc5_fires.csv); t0, t1 likewise",
                             records_t2="stored records of the rung (prep csvs of CF2's sources) in tercile 2; t0, t1 likewise"),
        pricing="HERM, AA1: j4_sx.price_row (hn_inloop.price's row; hl_job8.checks_of); C2, K1: j4_sc.own_row, the fire at "
                "its measured price; cost_rule / fit_rule are recorded per row, they change no number",
        timing=dict(timing_record(H), sc_timing_json=J.rjson(os.path.join(H, "done", "sc_timing.json")),
                    sc5_timing_json=J.rjson(os.path.join(H, "done", "sc5_timing.json"))),
        stencils=J.rjson(os.path.join(H, "done", "sl_stencils.json")),
        census=dict(CENSUS_SRC, constants={"%s N %d" % k: list(v) for k, v in CENSUS.items()},
                    columns="steps, accepted full steps, rejected (= steps redone in pieces)"),
        sweep10=dict(s10_src, tol=SWEEP10_TOL, expected_in_spec={"%s N %d" % k: v for k, v in SWEEP10_EXPECT.items()}),
        cf2_info=dict(file=info_p, sha256=(_sha(info_p) if dirs is not None else None), prep_folders=dirs),
        note_tercile=NOTE_TERCILE, form_K1=SC5.FORM5, charge_rule_K1=SC5.CFL_RULE, form_C2=SC.FORM))
    say("S-large tables: %d rows; failed %s; consistency failures %d, not available %d; fire-count checks not held %d" % (
        len(rows), bad, len(cons_bad), len(cons_na), len(fc_bad)))
    return bad


# ================================================================================================ driver
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("all", "tables", "plan"))
    ap.add_argument("--night", required=True)
    ap.add_argument("--sub", default="sl")
    ap.add_argument("--sc", default="sc")                 # S-cheap's folder under NIGHT (never the output folder)
    ap.add_argument("--sc5", default="sc5")               # S-c5's folder under NIGHT (never the output folder)
    ap.add_argument("--j2", default="j2r2")               # the ladder's folder under NIGHT (never the output folder)
    ap.add_argument("--cf")                               # J4a's closed forms (W/A-L1.npz, W/LIN5.npz)
    ap.add_argument("--cf2")                              # CF2's folder (W/C-5.npz, fit_info.json, report/cf2_info.json)
    ap.add_argument("--sweep10", default=SWEEP10)         # sweep10's priced rows (consistency 4a, read in place)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    a = ap.parse_args(argv)
    a.only, a.sq, a.sg = None, "sq", "sg"                 # names S-cheap's / S-c5's functions read
    H = os.path.join(a.night, a.sub)
    out_guard(a, H)
    if a.cmd == "plan":                                   # prints, writes nothing
        P = plan14(a, H)
        for tid, arm, c, N, cmd, env, base in P:
            print("%-44s %-4s %-13s N %4d  %s --arm %s --exit %s%s" % (
                tid, arm, c, N, os.path.basename(cmd[2]), cmd[cmd.index("--arm") + 1], cmd[cmd.index("--exit") + 1],
                (" --stencil %s" % cmd[cmd.index("--stencil") + 1]) if "--stencil" in cmd else ""))
        print("%d runs, exit rule ON on every run; output folder %s" % (len(P), H))
        return 0
    os.environ["HN_SUB"] = a.sub                          # hn_inloop's own folder name (as j4_sc5.main)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if a.cmd == "tables":
        return 5 if tables_sl(a, H) else 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    k1_guard()
    stencils_sl(a, H)
    dirs, info_p = SC5.prep_dirs(a)
    if dirs is None:
        say("STOP: CF2's record (%s) is missing or names no source: the stored records cannot be read" % info_p)
        return 2
    ok, recs = smoke_rungs(dirs)
    J.wjson(os.path.join(H, "done", "sl_smoke_rungs.json"), dict(ok=ok, rungs=recs, prep_folders=dirs))
    if not ok:
        J.wjson(os.path.join(H, "done", "smoke_FAILED.json"), dict(ok=False, why="a K1 smoke rung with no stored record",
                                                                   rungs=recs))
        return 5
    sm = smoke_sl(a, H, recs)
    if not sm.get("sl_ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if not timing_sl(a, H)["ok"]:
        say("STOP: a timing ratio is missing (done/sc_timing.json: A-L1; done/sc5_timing.json: C-5): no price of the fire "
            "(log/sc_timing.log, log/sc5_timing.log)")
        return 5
    if not price_check_sl(a, H, sm):
        say("STOP: the price of a fire could not be formed on the smoke runs (done/sc_price_check.json)")
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs_sl(a, H, sm)
    bad = tables_sl(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
