"""j4_ss.py -- S-stop (TO_LANE_053 section 4, changed by TO_LANE_054 section 3): the corrector's cost per rung, at
equal error, when a step may not stop on a rate that the correction made.  New file; no existing file is edited (j4_sc /
j4_sx / hn_inloop / eq_passes / hermlocked / rhem3 are imported as they are).  Exit rule ON on every run.
Pre-code note: FROM_LANE_069.

  A1  A-L1  ALT  gate 0.4  T1   S-cheap's child (j4_sc.run_child, C2's settings)      the 28 rungs of the ladder
  A2  A-L1  ALT  gate 0.4  T2   the same                                             the 28 rungs
  A3  A-L1  ALT  gate 0.4  T3   the same                                             the 28 rungs -> 84 runs
  (no C-5 arm: TO_LANE_054 section 3)
The variants (on a pass whose previous pass, in the same full-step attempt, was a fire; everything else unchanged).
A variant may only REMOVE a theta stop, never add one (TO_LANE_055 section 3): it acts only where rhem3's decision is
("stop", "theta"); every other decision, (None, None) included, is returned unchanged:
  T1   the theta stop is kept iff q_g < 1 and F(q_g) |d_k| <= theta e_ref, q_g = the gate reading of that fire,
       F = rhem3.fac_g7 (q / (1 - q), the solver's own F with its 0.98 cap)
  T2   the theta stop is removed
  T3   the theta stop is kept iff |d_k| <= theta e_ref (F = 1)
  off  the same wrappers, the decision passed through (smoke 1: bit for bit against the run without them)
  In every variant a floor stop and a rate reject of rhem3._v3_decide stay as they are.  theta_added stays a counter
  and must be 0 (asserted with --check; a table row with theta_added > 0 is not ok).
How (FROM_LANE_069 fact 4): eq_passes' loop calls the theta / floor tests through the INSTANCE attribute
sch._v3_decide (eq_passes.py:323), the seam hermlocked's exit rule already wraps.  In the child, a wrapper of
eq_passes.install_corr installs, after eq_passes' own install_corr and BEFORE hermlocked.install (so the exit rule wraps
this wrapper and reads the loop's (|d_k|, q_d) exactly as today):
  - correct / gate_open of the correction object (record only): the fire (attempt, k, q_g = the qg the loop hands
    in, |d|) and a count of gates that open on a pass after a fire (0 under ALT; with --check the child asserts 0);
  - sch._passes_v3: one id per full-step attempt (pieces are never touched: their _v3_decide calls pass through);
  - sch._v3_decide: rhem3's decision first; on a pass after a fire the theta decision is replaced as above.  Every
    pass after a fire is logged (sstop_afterfire.csv in the run folder): k, |d|, q_d (the loop's rate), q_g,
    F(q_d)|d|, F(q_g)|d|, F=1: |d|, the threshold, the decision before and after.  With --check (the smoke) the child
    ASSERTS on every such pass that the decision equals the variant's rule on the logged numbers and that no gate
    opened after a fire; after the run it cross-checks its log against the run's passes.csv (|d|, q_g = the fire
    row's q_phi, the stop column) -> sstop_variant.json.
References, read and never rerun: the ladder's HERM and Anderson depth 1 (NIGHT/j2r2), S-cheap's C2 (NIGHT/sc: its table
row and its run folders).
Smoke (exit 5 on failure, before the runs): 1) the variant off is bit for bit: S-cheap's two identity pairs with this
child (variant off, the ladder's W, LIN ONE gate 0.5 / 0.4) in place of S-cheap's new path, and C2 itself (S-cheap's
child against this child, variant off) on KHk0p0336_64 N 192 (j4_sx.identity, fires equal); 2) three steps on
KHk0p0336_64 N 192 per variant (T1, T2, T3) with --check: no assertion, 0 violations, >= 1 pass after a fire logged,
the cross-check against passes.csv holds, no gate open after a fire.
Price of a fire: S-cheap's rule on this job's card (j4_sc.sc_timing), as S-gate.
Tables (report/): ss_table.csv (per rung: HERM, AA1, C2 read; A1, A2, A3: C, C_without_fire, C_ops; C / HERM, C / AA1,
C / C2; the final-time error and its ratio to HERM, AA1, C2; accepted full steps, steps redone in pieces, fires per step,
passes per accepted full step, and after the first fire; stops by kind; theta stops after a fire (after an accelerated
pass for AA1); median last |d| / e_ref at acceptance; median |d_0|; share of steps with a first-pass rate above 1; for
A1-A3 the attempts whose pass after a fire was stopped / not stopped by the variant), ss_fire_counts.csv (attempts and
rejections by number of fires, j4_sc.fire_counts), ss_afterfire_all.csv (this job's logs), ss_status.json.  Writes
only NIGHT/sstop.  Scalars and csv only.
    python j4_ss.py run --variant T1|T2|T3|off --child sc --stencil A-L1|LADDER ... [--check]       (child, one run)
    python j4_ss.py all    --night NIGHT [--sc sc] [--j2 j2r2] [--cf CF] [--smoke-only]
    python j4_ss.py tables --night NIGHT
    python j4_ss.py plan   --night NIGHT                                                (prints the runs, writes nothing)"""
import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sc as SC  # noqa: E402  (no jax: j4_sx -> hn_inloop; the tree root and the solver folders on sys.path)

SX, HI, J = SC.SX, SC.HI, SC.J
LABEL = "S-stop"
RULE = "exit rule ON"
SUB = "sstop"
VARIANTS = ("T1", "T2", "T3", "off")
HN_ARM = "LIN_ALT_g0.4"                                  # C2's arm in hn_inloop (ALT, gate 0.4, exit rule on)
RUNGS28 = SC.RUNGS28
# id, stencil, child, variant, the reference arm whose settings it has
ARMS_SS = (("A1", "A-L1", "sc", "T1", "C2"), ("A2", "A-L1", "sc", "T2", "C2"), ("A3", "A-L1", "sc", "T3", "C2"))
ARM_SS = {x[0]: x for x in ARMS_SS}
SMOKE_RUNG = ("KHk0p0336_64", 192)
SMOKE_STEPS = 3
AL1_SHA_PREFIX = SC.AL1_SHA_PREFIX                       # 084780b8 (J4a's A-L1.npz)
AF_COLS = ("scheme", "attempt", "t1", "h", "k", "k_fire", "nd", "q_d", "q_g", "nd_fire", "e_ref", "theta", "thr",
           "F_qd_nd", "F_qg_nd", "F1_nd", "value_used", "before", "after", "changed", "variant", "violation")
REL = 1e-14


def say(m):
    print("[j4_ss %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def _fac():
    from integrators.scheme import rhem3 as R3       # no jax (rhem3 imports numpy only at module level)
    return R3.fac_g7


# ================================================================================================ the rule (pure)
def decide_after_fire(variant, res, it, nd, qg, e_ref, theta, fac):
    """the decision on a pass whose previous pass was a fire.  res = rhem3's (action, kind) for this pass.
    -> (new res, value used by the theta test or None, threshold or None).  A variant only removes a theta stop: any
    res other than ("stop", "theta") (a floor stop, a rate reject, (None, None)) is returned unchanged; the theta test
    exists only with e_ref and from pass 2 (rhem3._v3_decide)"""
    thr = float(theta) * float(e_ref) if e_ref is not None else None
    if variant == "off" or thr is None or it < 2:
        return res, None, thr
    if res != ("stop", "theta"):
        return res, None, thr
    if variant == "T2":
        return (None, None), None, thr
    if variant == "T3":
        v = float(nd)
        return (("stop", "theta") if v <= thr else (None, None)), v, thr
    if variant != "T1":
        raise ValueError("j4_ss: variant %r" % variant)
    if qg is None or not math.isfinite(float(qg)) or float(qg) >= 1.0:
        return (None, None), None, thr
    v = float(fac(qg)) * float(nd)
    return (("stop", "theta") if v <= thr else (None, None)), v, thr


def rule_holds(variant, res, new, it, nd, qg, e_ref, theta, fac, v):
    """the smoke's assertion, from the numbers alone (not from decide_after_fire's branches)"""
    if variant == "off":
        return new == res
    if e_ref is None or it < 2 or res != ("stop", "theta"):
        return new == res
    if variant == "T2":
        return new == (None, None)
    thr = float(theta) * float(e_ref)
    if variant == "T3":
        return v == float(nd) and ((new == ("stop", "theta")) == (float(nd) <= thr)) and new in (("stop", "theta"),
                                                                                                  (None, None))
    if qg is None or not math.isfinite(float(qg)) or float(qg) >= 1.0:
        return new == (None, None) and v is None
    want = float(fac(qg)) * float(nd)
    return v == want and ((new == ("stop", "theta")) == (want <= thr)) and new in (("stop", "theta"), (None, None))


def _s(res):
    return "%s:%s" % (res[0], res[1])


# ================================================================================================ the wrappers (child)
def wrap_corr(corr, box, check=False):
    """record only: the fire (attempt, k, q_g, |d|) on the scheme handed to correct(); gates open after a fire"""
    if getattr(corr, "_ss_wrapped", False):
        return corr
    c0, g0 = corr.correct, corr.gate_open

    def correct(sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        c, info = c0(sch, it, u, d, nd, nv, qg, un, h, floor_nu)
        st = getattr(sch, "_ss", None)
        if st is not None and st["full"] and c is not None:
            st["fire"] = (st["att"], int(it), None if qg is None else float(qg), float(nd))
            st["cnt"]["fires"] += 1
        return c, info

    def gate_open(it, qg):
        r = g0(it, qg)
        st = box.get("active")
        if r and st is not None and after_fire(st, it):
            st["cnt"]["gate_open_after_fire"] += 1
            if check:
                raise AssertionError("j4_ss: the corrector's gate opened on a pass after a fire (k %s)" % it)
        return r
    corr.correct, corr.gate_open = correct, gate_open
    corr._ss_wrapped = True
    return corr


def after_fire(st, it):
    f = st["fire"]
    return bool(st["full"] and f is not None and f[0] == st["att"] and f[1] == int(it) - 1)


def wrap_scheme(s, variant, box, check=False):
    """sch._passes_v3 (attempt id) and sch._v3_decide (the variant), on ONE scheme instance, BEFORE hermlocked.install"""
    if getattr(s, "_ss", None) is not None:
        return s
    fac = _fac()
    idx = box["n_schemes"] = box.get("n_schemes", 0) + 1
    st = dict(att=0, full=False, fire=None, t1=None, h=None, idx=idx,
              cnt=dict(fires=0, after_fire=0, changed=0, theta_removed=0, theta_added=0, theta_kept=0,
                       gate_open_after_fire=0, violations=0))
    box.setdefault("states", []).append(st)
    s._ss = st
    p0, d0 = s._passes_v3, s._v3_decide

    def _passes_v3(*a, **k):
        keep_full, keep_act = st["full"], box.get("active")
        st["att"] += 1
        st.update(full=True, fire=None, h=(float(a[6]) if len(a) > 6 else None),
                  t1=(float(a[7]) if len(a) > 7 else None))
        box["active"] = st
        try:
            return p0(*a, **k)
        finally:
            st.update(full=keep_full, fire=None)
            box["active"] = keep_act

    def _v3_decide(it, nd, nu, q, floor, e_ref=None):
        res = d0(it, nd, nu, q, floor, e_ref)
        if not after_fire(st, it):
            return res
        _, kf, qg, ndf = st["fire"]
        theta = float(s.theta)
        new, v, thr = decide_after_fire(variant, res, it, nd, qg, e_ref, theta, fac)
        ok = rule_holds(variant, res, new, it, nd, qg, e_ref, theta, fac, v)
        c = st["cnt"]
        c["after_fire"] += 1
        c["changed"] += int(new != res)
        c["theta_removed"] += int(res == ("stop", "theta") and new != res)
        c["theta_added"] += int(new == ("stop", "theta") and new != res)
        c["theta_kept"] += int(new == res == ("stop", "theta"))
        c["violations"] += int(not ok)
        fq = lambda x: (float(fac(x)) * float(nd)) if (x is not None and math.isfinite(float(x))) else None  # noqa: E731
        box["log"].append(dict(scheme=idx, attempt=st["att"], t1=st["t1"], h=st["h"], k=int(it), k_fire=kf, nd=float(nd),
                               q_d=(None if q is None else float(q)), q_g=qg, nd_fire=ndf, e_ref=e_ref, theta=theta,
                               thr=thr, F_qd_nd=fq(q), F_qg_nd=fq(qg), F1_nd=float(nd), value_used=v, before=_s(res), after=_s(new),
                               changed=int(new != res), variant=variant, violation=int(not ok)))
        if check:
            assert ok, ("j4_ss: the %s rule does not hold on a pass after a fire" % variant, box["log"][-1])
            assert c["gate_open_after_fire"] == 0, "j4_ss: gate_open_after_fire %d" % c["gate_open_after_fire"]
            assert c["theta_added"] == 0, ("j4_ss: theta_added %d (a variant may only remove a theta stop)"
                                            % c["theta_added"], box["log"][-1])
        return new
    _v3_decide._ss_inner = True
    s._passes_v3, s._v3_decide = _passes_v3, _v3_decide
    return s


def make_install_ss(install_corr0, variant, box, check=False):
    """the wrapper put in place of eq_passes.install_corr IN THE CHILD, before S-cheap's own wrapper: theirs
    replaces hn_inloop's correction object by the stencil object and calls this one with it"""
    if variant not in VARIANTS:
        raise SystemExit("j4_ss: --variant is one of %s (got %r)" % (VARIANTS, variant))
    box.setdefault("log", [])

    def install_corr(s, corr):
        out = install_corr0(s, corr)
        wrap_corr(corr, box, check)
        wrap_scheme(s, variant, box, check)
        box["corr"] = corr
        return out
    return install_corr


# ================================================================================================ files (pure)
def _fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return statistics.median(v) if v else None


def _rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _solves(rows):
    by = {}
    for r in rows:
        by.setdefault((r["step"], r["solve"]), []).append(r)
    for rs in by.values():
        rs.sort(key=lambda r: int(r["k"]))
    return by


def after_fire_rows(rows):
    """passes.csv rows of full steps whose previous row (same step, solve; k - 1) fired: [(row, fire row)]"""
    out = []
    for rs in _solves(rows).values():
        for i in range(1, len(rs)):
            a, b = rs[i - 1], rs[i]
            if b["kind"] == "full" and a["net_on"] == "1" and int(b["k"]) == int(a["k"]) + 1:
                out.append((b, a))
    return out


def stop_stats(p):
    """one run's passes.csv -> the stop columns of the table (FROM_LANE_069 fact 5's definitions).  Accepted full step
    = a full row with a stop; 'after fire' = a theta stop whose previous row (same solve) fired; 'after accel' (Anderson)
    = a theta stop whose previous row did not fire and has D != d (an accelerated pass)"""
    rows = _rows(p)
    acc, kinds, af, accel, last = 0, {}, [], 0, []
    for rs in _solves(rows).values():
        for i, r in enumerate(rs):
            if r["kind"] != "full" or not r.get("stop"):
                continue
            acc += 1
            kinds[r["stop"]] = kinds.get(r["stop"], 0) + 1
            e, nds = _fnum(r.get("e_ref")), _fnum(r.get("nd_stop"))
            if e and nds is not None:
                last.append(nds / e)
            prev = rs[i - 1] if i > 0 and int(rs[i - 1]["k"]) == int(r["k"]) - 1 else None
            if prev is None or r["stop"] not in ("theta", "phi_pre_theta"):
                continue
            if prev["net_on"] == "1":
                af.append(dict(dr=(nds / e if e and nds is not None else None), qs=_fnum(r.get("q_stop")),
                               qg=_fnum(prev.get("q_phi"))))
            elif _fnum(prev.get("D")) is not None and _fnum(prev.get("D")) != _fnum(prev.get("d")):
                accel += 1
    paf = []                                             # accepted full attempts that fired: passes after the first fire
    for rs in _solves(rows).values():
        if not rs or rs[0]["kind"] != "full" or not rs[-1].get("stop"):
            continue
        ks = [int(r["k"]) for r in rs if r["net_on"] == "1"]
        if ks:
            paf.append(int(rs[-1]["k"]) - ks[0])
    d0, r1 = [], []
    steps = {}
    for r in rows:
        if r["kind"] == "full":
            steps.setdefault(r["step"], []).append(r)
    for rs in steps.values():
        sol = min(int(r["solve"]) for r in rs)
        rs = sorted([r for r in rs if int(r["solve"]) == sol], key=lambda r: int(r["k"]))
        if rs and int(rs[0]["k"]) == 0 and _fnum(rs[0].get("d")) is not None:
            d0.append(_fnum(rs[0]["d"]))
        if len(rs) > 1 and int(rs[1]["k"]) == 1 and _fnum(rs[1].get("q_D")) is not None:
            r1.append(_fnum(rs[1]["q_D"]) > 1.0)
    return dict(steps_seen=len(steps), full_accepted_rows=acc,
                redone_in_pieces_steps=len({r["step"] for r in rows if r["kind"] != "full"}),
                stop_theta=kinds.get("theta", 0), stop_floor=kinds.get("floor", 0),
                stop_phi_pre_floor=kinds.get("phi_pre_floor", 0), stop_phi_pre_theta=kinds.get("phi_pre_theta", 0),
                stop_other=sum(v for k, v in kinds.items() if k not in ("theta", "floor", "phi_pre_floor", "phi_pre_theta")),
                theta_after_fire=len(af), theta_after_accel=accel,
                med_last_d_over_eref=_med(last), med_last_d_over_eref_after_fire=_med([x["dr"] for x in af]),
                med_q_stop_after_fire=_med([x["qs"] for x in af]), med_q_g_after_fire=_med([x["qg"] for x in af]),
                accepted_full_fired=len(paf),
                ppafs_after_first_fire=(sum(paf) / float(len(paf)) if paf else None),
                med_d0=_med(d0), share_rate1_gt1=(sum(r1) / float(len(r1)) if r1 else None), n_rate1=len(r1))


def _close(x, y):
    if x is None or y is None:
        return x is None and y is None
    return x == y or abs(x - y) <= REL * max(abs(x), abs(y))


def check_afterfire(passes_rows, log_rows, variant, fac):
    """the run's own log against its passes.csv (the recorder of nof_core, independent of this file's wrappers): the
    same passes after a fire in the same order, |d| == nd_stop, q_g == the fire row's q_phi, theta stop in passes.csv
    <=> 'stop:theta' in the log; no theta stop after a fire where rhem3's decision ('before') was not 'stop:theta' (a
    variant only removes); T2: no theta stop after a fire; T1: every theta stop after a fire has q_g < 1 and
    F(q_g) |d| <= theta e_ref, and where 'before' is 'stop:theta' a pass without a stop or reject fails it (T3 the
    same with F = 1)"""
    A = after_fire_rows(passes_rows)
    sch = sorted({int(r["scheme"]) for r in log_rows})
    L = [r for r in log_rows if int(r["scheme"]) == (sch[0] if sch else 0)]
    bad = []
    if len(sch) > 1:
        bad.append("log rows from %d schemes (%s): only the first compared" % (len(sch), sch))
    if len(A) != len(L):
        bad.append("passes after a fire: passes.csv %d, log %d" % (len(A), len(L)))
    for (b, f), l in zip(A, L):
        nd, qg, e = _fnum(b.get("nd_stop")), _fnum(f.get("q_phi")), _fnum(b.get("e_ref"))
        th = _fnum(b.get("theta"))
        th = 0.1 if th is None else th
        st = b.get("stop") or ""
        if int(b["k"]) != int(l["k"]) or not _close(nd, _fnum(l["nd"])) or not _close(qg, _fnum(l["q_g"])):
            bad.append("step %s k %s: passes (k %s, |d| %r, q_g %r) vs log (k %s, |d| %r, q_g %r)" % (
                b["step"], b["k"], b["k"], nd, qg, l["k"], l["nd"], l["q_g"]))
            continue
        if (st == "theta") != (l["after"] == "stop:theta"):
            bad.append("step %s k %s: stop %r in passes.csv, %r in the log" % (b["step"], b["k"], st, l["after"]))
        if st == "theta" and l["before"] != "stop:theta":
            bad.append("step %s k %s: theta stop added (rhem3's decision %r)" % (b["step"], b["k"], l["before"]))
        if variant == "T2" and st == "theta":
            bad.append("step %s k %s: theta stop after a fire under T2" % (b["step"], b["k"]))
        if variant == "T1" and e is not None and int(b["k"]) >= 2:
            passes_t1 = qg is not None and qg < 1.0 and float(fac(qg)) * nd <= th * e
            if st == "theta" and not passes_t1:
                bad.append("step %s k %s: theta stop although F(q_g)|d| > theta e_ref (T1)" % (b["step"], b["k"]))
            if not st and not b.get("reject") and passes_t1 and l["before"] == "stop:theta":
                bad.append("step %s k %s: no stop although the T1 test holds" % (b["step"], b["k"]))
        if variant == "T3" and e is not None and int(b["k"]) >= 2:
            passes_t3 = nd <= th * e
            if st == "theta" and not passes_t3:
                bad.append("step %s k %s: theta stop although |d| > theta e_ref (T3)" % (b["step"], b["k"]))
            if not st and not b.get("reject") and passes_t3 and l["before"] == "stop:theta":
                bad.append("step %s k %s: no stop although the T3 test holds" % (b["step"], b["k"]))
    return dict(ok=not bad, passes_after_fire=len(A), log_rows=len(L), schemes=sch, problems=bad[:10],
                n_problems=len(bad))


def afterfire_counts(log_rows):
    """this job's log -> the attempts whose pass after a fire was stopped by the variant (a theta stop on that pass) /
    not stopped, and how often the variant changed rhem3's decision"""
    att = {}
    for r in log_rows:
        key = (r.get("scheme"), r.get("attempt"))
        att[key] = att.get(key, False) or r.get("after") == "stop:theta"
    ch = [r for r in log_rows if str(r.get("changed")) == "1"]
    return dict(af_attempts=len(att), af_attempts_stopped=sum(att.values()),
                af_attempts_not_stopped=len(att) - sum(att.values()), af_passes=len(log_rows),
                af_passes_stopped=sum(1 for r in log_rows if r.get("after") == "stop:theta"),
                af_theta_removed=sum(1 for r in ch if r.get("before") == "stop:theta"),
                af_theta_added=sum(1 for r in ch if r.get("after") == "stop:theta"))


def write_log(p, rows):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=AF_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in AF_COLS})


def read_log(p):
    return _rows(p) if p and os.path.exists(p) else []


# ================================================================================================ one run (child)
def run_child(a):
    import hl_driver as D
    D.code_paths()
    import eq_passes as EP
    box = {}
    EP.install_corr = make_install_ss(EP.install_corr, a.variant, box, check=bool(a.check))
    if a.child != "sc":
        raise SystemExit("j4_ss run: --child sc")
    rc = SC.run_child(a)                                 # S-cheap's child, unchanged (it wraps this install_corr)
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    os.makedirs(d, exist_ok=True)
    write_log(os.path.join(d, "sstop_afterfire.csv"), box.get("log", []))
    pp = os.path.join(d, "passes.csv")
    try:
        xc = check_afterfire(_rows(pp), read_log(os.path.join(d, "sstop_afterfire.csv")), a.variant, _fac()) \
            if os.path.exists(pp) else dict(ok=False, problems=["no passes.csv"])
    except Exception as ex:                              # noqa: BLE001  recorded
        xc = dict(ok=False, problems=["cross-check raised %s: %s" % (type(ex).__name__, str(ex)[:300])])
    cnt = {}
    for st in box.get("states", []):
        for k, v in st["cnt"].items():
            cnt[k] = cnt.get(k, 0) + v
    J.wjson(os.path.join(d, "sstop_variant.json"), dict(
        variant=a.variant, child=a.child, stencil=a.stencil, arm=a.arm, exit=a.exit, rule=RULE, check=bool(a.check),
        schemes=box.get("n_schemes", 0), counts=cnt, violations=cnt.get("violations", 0),
        gate_open_after_fire=cnt.get("gate_open_after_fire", 0), after_fire_logged=len(box.get("log", [])),
        cross_check=xc, rc=rc,
        rule_text=dict(T1="after a fire, where rhem3 stops on theta: the stop kept iff q_g < 1 and fac_g7(q_g) |d_k| <= "
                          "theta e_ref; every other decision unchanged",
                       T2="after a fire, where rhem3 stops on theta: the stop removed; every other decision unchanged",
                       T3="after a fire, where rhem3 stops on theta: the stop kept iff |d_k| <= theta e_ref (F = 1); "
                          "every other decision unchanged",
                       off="the decision passed through"),
        order="eq_passes.install_corr -> this wrapper (inner) -> hermlocked exit rule (outer, reads the loop's (|d|, q_d))"))
    say("%s %s N %s: rc %s, after-fire passes %d, changed %d, violations %d, cross-check %s" % (
        a.variant, a.case, a.N, rc, len(box.get("log", [])), cnt.get("changed", 0), cnt.get("violations", 0),
        xc.get("ok")))
    return rc


# ================================================================================================ driver
def tag_ss(aid, variant=None):
    _, st, _, var, _ = ARM_SS[aid]
    return "%s_%s_ALT_g0p4_exiton_%s" % (aid, st.replace("-", ""), variant or var)


def label_ss(aid):
    _, st, _, var, ref = ARM_SS[aid]
    return "%s %s ALT gate 0.4 %s (%s's settings)" % (aid, st, var, ref)


def arms_of(a):
    return list(ARMS_SS)


def job_dir(a):
    return os.path.join(a.night, SUB)


def cmd_ss(a, H, case, N, aid, max_steps=None, variant=None):
    """(cmd, env, base) of one run of this file's child: hn_inloop's command (arm LIN_ALT_g0.4, exit on) with this
    file as the script + the child's stencil arguments + --child / --variant [--check]"""
    _, st, child, var, _ = ARM_SS[aid]
    var = variant or var
    base = SX.base_of(H, tag_ss(aid, var), bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, HN_ARM, "on", HI.attempt_root(base), max_steps)
    cmd[2] = os.path.join(CODE, "j4_ss.py")
    cmd += ["--stencil", st, "--cf", SC.cf_dir(a)]
    cmd += ["--child", child, "--variant", var] + (["--check"] if max_steps else [])
    return cmd, env, base


def cmd_ladder_off(a, H, case, N, mode, gate, max_steps):
    """smoke 1: S-cheap's identity pair with this child (variant off) in place of S-cheap's new path: the ladder's W"""
    base = SX.base_of(H, "LADDERW_%s_g%s_ssoff" % (mode, gate.replace(".", "p")), bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, SC.hn_arm(mode, gate), "on", HI.attempt_root(base), max_steps)
    cmd[2] = os.path.join(CODE, "j4_ss.py")
    cmd += ["--stencil", SC.LADDER, "--cf", SC.cf_dir(a), "--child", "sc", "--variant", "off", "--check"]
    return cmd, env, base


def plan(a, H):
    out = []
    for aid, st, child, var, ref in arms_of(a):
        for c, N in RUNGS28:
            cmd, env, base = cmd_ss(a, H, c, N, aid)
            out.append(("%s_%s_N%04d" % (tag_ss(aid), c, N), aid, c, N, cmd, env, base))
    return out


def reads(a):
    n = a.night
    return [n, os.path.join(n, a.sc), os.path.join(n, "sc5"), os.path.join(n, a.j2), os.path.join(n, "lin"),
            os.path.join(n, "j4a"), os.path.join(n, "af"), SC.cf_dir(a), os.path.join(n, "cap")]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    if h != os.path.realpath(os.path.join(a.night, SUB)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, SUB))
        raise SystemExit(2)


def ref_guard(a):
    """the references must be complete: S-cheap (C2) done with its table, the ladder's folder present.  STOP, exit 2"""
    miss = []
    if not os.path.exists(os.path.join(a.night, a.sc, "done", "DONE")):
        miss.append("S-cheap not done (%s)" % os.path.join(a.night, a.sc, "done", "DONE"))
    if not os.path.isfile(os.path.join(a.night, a.sc, "report", "sc_table_A.csv")):
        miss.append("S-cheap's table missing")
    if not os.path.isdir(os.path.join(a.night, a.j2, "runs")):
        miss.append("the ladder's runs missing (%s)" % os.path.join(a.night, a.j2, "runs"))
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)


def stencil_guard(a):
    p = os.path.join(SC.cf_dir(a), "W", "A-L1.npz")
    sha = SC.sha256(p) if os.path.exists(p) else None
    if not sha or not sha.startswith(AL1_SHA_PREFIX):
        say("STOP: %s is not J4a's A-L1 (sha256 %s, required %s...)" % (p, sha, AL1_SHA_PREFIX))
        raise SystemExit(2)
    out = {"A-L1": dict(path=p, sha256=sha)}
    lin = os.path.join(a.night, "lin", "lin_W.npz")
    out["ladder_lin_W"] = dict(path=lin, sha256=(SC.sha256(lin) if os.path.exists(lin) else None))
    return out


def _launch(H, items):
    """items: (key, cmd, env, case, N); one wave on the card -> {key: (rc, run folder)}"""
    import hl_driver as D
    procs, out = [], {}
    for key, cmd, env, case, N in items:
        lg = open(os.path.join(H, "log", "smoke_%s.log" % key.replace(".", "p")), "a")
        procs.append((key, cmd, case, N, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
    for key, cmd, case, N, pr, lg in procs:
        rc = pr.wait()
        lg.close()
        out[key] = (rc, D.run_folder(cmd[cmd.index("--out-root") + 1], HI.ARM, case, N) + "_smoke")
    return out


def _peak(case, N, d, rc):
    try:
        r, _ = SC.J8.checks_of(None, case, HI.ARM, N, d, rc, True)
    except Exception as ex:                              # noqa: BLE001
        r = dict(failed=["checks raised %s: %s" % (type(ex).__name__, ex)], peak_bytes=None, C=None)
    return r


def smoke_items(a, H):
    """the two waves of the smoke: [(key, cmd, env, case, N, role)]; role 'ref' | 'off' | 'arm'"""
    ms = SMOKE_STEPS
    c0, n0 = SC.SMOKE_C0
    cs, ns = SMOKE_RUNG
    w1 = []
    for mode, gate in (("ONE", "0.5"), ("ONE", "0.4")):
        cmd, env, _ = SC.cmd_of(a, H, c0, n0, max_steps=ms, plain="LIN_%s_g%s" % (mode, gate))
        w1.append(("hn_%s_g%s" % (mode, gate), cmd, env, c0, n0, "ref"))
        cmd, env, _ = cmd_ladder_off(a, H, c0, n0, mode, gate, ms)
        w1.append(("ssoff_%s_g%s" % (mode, gate), cmd, env, c0, n0, "off"))
    cmd, env, _ = SC.cmd_of(a, H, cs, ns, aid="C2", max_steps=ms)
    w1.append(("sc_C2", cmd, env, cs, ns, "ref"))
    w2 = []
    cmd, env, _ = cmd_ss(a, H, cs, ns, "A1", max_steps=ms, variant="off")
    w2.append(("ssoff_C2", cmd, env, cs, ns, "off"))
    for aid, *_ in arms_of(a):
        cmd, env, _ = cmd_ss(a, H, cs, ns, aid, max_steps=ms)
        w2.append((aid, cmd, env, cs, ns, "arm"))
    return [w1, w2]


IDENT = (("S-cheap identity pair LIN ONE 0.5: hn_inloop == this child, variant off", "hn_ONE_g0.5", "ssoff_ONE_g0.5"),
         ("S-cheap identity pair LIN ONE 0.4: hn_inloop == this child, variant off", "hn_ONE_g0.4", "ssoff_ONE_g0.4"),
         ("C2 (S-cheap's child) == this child with C2's settings, variant off", "sc_C2", "ssoff_C2"))


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    res, ok, peaks, dirs, rows = dict(tree_commit=J.tree(), runs=[]), True, [], {}, {}
    for wave in smoke_items(a, H):
        got = _launch(H, [x[:5] for x in wave])
        for key, cmd, env, c, N, role in wave:
            rc, d = got[key]
            dirs[key] = d
            r = _peak(c, N, d, rc)
            peaks.append(r.get("peak_bytes") or 0)
            v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
            ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
            g = bool(J.nof_accept(d, rc)[0] and v.get("exit_installed") and not v.get("rec_errors"))
            if role in ("off", "arm"):
                xc = ss.get("cross_check") or {}
                g = g and bool(ss) and ss.get("violations") == 0 and ss.get("gate_open_after_fire") == 0 \
                    and bool(xc.get("ok")) and ss.get("schemes", 0) >= 1
                if role == "arm" or key == "ssoff_C2":
                    g = g and int(ss.get("after_fire_logged") or 0) >= 1
            rows[key] = dict(run=key, role=role, case=c, N=N, rc=rc, ok=g, dir=d, C=r.get("C"), failed=r.get("failed"),
                             lin_cnt=v.get("lin_cnt"), exit=v.get("exit"), sstop=ss)
            res["runs"].append(rows[key])
            ok = ok and g
    idn = {}
    for name, ka, kb in IDENT:
        x = SX.identity(dirs[ka], dirs[kb], short=True)
        x["fires_ref"] = (rows[ka].get("lin_cnt") or {}).get("fires")
        x["fires_new"] = (rows[kb].get("lin_cnt") or {}).get("fires")
        idn[name] = x
        ok = ok and bool(x.get("ok")) and x["fires_ref"] == x["fires_new"]
    two = {}
    for aid, *_ in arms_of(a):
        ss = rows[aid]["sstop"]
        lg = read_log(os.path.join(rows[aid]["dir"], "sstop_afterfire.csv"))
        two[aid] = dict(variant=ss.get("variant"), after_fire=ss.get("after_fire_logged"), counts=ss.get("counts"),
                        cross_check=ss.get("cross_check"),
                        numbers=[{k: r.get(k) for k in ("k", "nd", "q_d", "q_g", "F_qd_nd", "F_qg_nd", "F1_nd", "value_used", "thr",
                                                       "before", "after")} for r in lg[:20]])
    res.update(identity=idn, smoke2=two, ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s (identity %s; smoke 2 %s)" % ("OK" if ok else "STOP", {k[:40]: v.get("ok") for k, v in idn.items()},
                                                {k: (rows[k]["ok"], v["after_fire"]) for k, v in two.items()}))
    return res


def timing(a, H):
    """the fire's price on this job's card: S-cheap's (A-L1, LIN5, and hn_inloop's LIN / N2), as S-gate"""
    return SC.sc_timing(a, H)


def runs(a, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = min(nproc, 9, int(a.cpus))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes" % (mf, nproc))
    tasks = []
    for i, (tid, aid, c, N, cmd, env, base) in enumerate(plan(a, H)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i, done=lambda base=base, c=c, N=N: SX.run_ok(base, c, N)))
    return cs.run_dag(H, tasks, nproc, "S-stop, %d runs" % len(tasks))


# ------------------------------------------------------------------------------------------------ tables
def ref_dirs(a, c, N):
    """the run folders of the references (read only)"""
    out = dict(HERM=SX.j2_run(a, "HERM", c, N), AA1=SX.j2_run(a, "AA1", c, N),
               C2=HI.run_dir(SX.base_of(os.path.join(a.night, a.sc), SC.tag_of("C2")), c, N))
    return out


def _numok(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def vs(row, ref, name):
    """C, C_without_fire, C_ops and the final-time error against a reference row"""
    if not ref or not ref.get("ok") or not _numok(ref.get("C")) or not ref["C"]:
        row["ref_status_%s" % name] = "no %s row" % name
        return row
    d = lambda x, y: (x / y) if (_numok(x) and _numok(y) and y) else None      # noqa: E731
    row.update({"C_%s" % name: ref["C"], "r_C_vs_%s" % name: d(row.get("C"), ref["C"]),
                "r_C_without_fire_vs_%s" % name: d(row.get("C_without_fire"), ref["C"]),
                "r_C_ops_vs_%s" % name: d(row.get("C_ops"), ref.get("C_ops", ref["C"])),
                "eps_%s" % name: ref.get("eps"), "r_eps_vs_%s" % name: d(SX._f(row.get("eps")), SX._f(ref.get("eps")))})
    return row


def add_stops(row, d):
    p = d and os.path.join(d, "passes.csv")
    if not p or not os.path.exists(p):
        row["stops_status"] = "no passes.csv"
        return row
    try:
        row.update(stop_stats(p))
        fc = SC.fire_counts(p)
        row.update({k: fc[k] for k in ("attempts_total", "rejected_total", "rejected_f0", "rejected_f1", "rejected_f2",
                                       "rejected_f3", "rejected_f4", "rejected_f5plus", "rejected_pass_budget",
                                       "rejected_rate_gt1")})
    except Exception as ex:                              # noqa: BLE001  named in the row
        row["stops_status"] = "passes.csv not counted: %s: %s" % (type(ex).__name__, str(ex)[:160])
    return row


def own_row(a, H, aid, c, N, herm):
    _, st, child, var, ref = ARM_SS[aid]
    d = HI.run_dir(SX.base_of(H, tag_ss(aid)), c, N)
    row = SX.price_row(H, HN_ARM, c, N, d, LABEL)
    row.update(arm=label_ss(aid), arm_id=aid, stencil=st, mode="ALT", gate="0.4", variant=var, settings_of=ref,
               exit="on", rule=RULE)
    if row.get("status") != "no records":
        sv = J.rjson(os.path.join(d, "sc_variant.json"), {}) or {}
        ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
        SC.fire_price(row, H, c, N, d, st)
        row.update(sstop_after_fire=ss.get("after_fire_logged"), sstop_changed=(ss.get("counts") or {}).get("changed"),
                   sstop_theta_removed=(ss.get("counts") or {}).get("theta_removed"),
                   sstop_theta_added=(ss.get("counts") or {}).get("theta_added"),
                   sstop_violations=ss.get("violations"), sstop_cross_check=(ss.get("cross_check") or {}).get("ok"))
        row["ok"] = bool(row.get("ok") and row.get("C") is not None and sv.get("stencil") == st
                         and ss.get("variant") == var and ss.get("violations") == 0
                         and (ss.get("counts") or {}).get("theta_added") == 0
                         and (ss.get("cross_check") or {}).get("ok") is True)
    SX.ratios(row, herm)
    return add_stops(row, d)


FIRST = ("label", "case", "N", "arm", "arm_id", "variant", "stencil", "exit", "rule", "ok", "status", "C", "C_without_fire",
         "C_ops", "r_C", "r_C_vs_AA1", "r_C_vs_C2", "r_C_without_fire", "r_C_without_fire_vs_AA1",
         "r_C_without_fire_vs_C2", "eps", "r_eps", "r_eps_vs_AA1", "r_eps_vs_C2", "full_steps_accepted",
         "steps_fell_back", "fires_per_step", "ppafs", "ppafs_after_first_fire", "af_attempts_stopped",
         "af_attempts_not_stopped", "rejected_after_fire", "stop_theta", "stop_floor",
         "stop_phi_pre_floor", "stop_phi_pre_theta", "theta_after_fire", "theta_after_accel", "med_last_d_over_eref",
         "med_d0", "share_rate1_gt1")
LEGEND = dict(
    C="cost with the fire at its measured price (S-cheap's rule; this job's card timing for A1 / A2 / A3)",
    C_without_fire="cost without any price for the fire", C_ops="cost with the fire at its arithmetic price",
    r_C="C / C of the ladder's HERM (exit rule on), same rung; r_C_vs_AA1 / _vs_C2 likewise",
    eps="final-time error err_rel_l2 (the run's own record); r_eps* = eps / the reference's eps",
    full_steps_accepted="the pricer's count (hl_records)", steps_fell_back="steps redone in pieces (the pricer's count)",
    rejected_after_fire="attempts rejected after a fire (rate trajectories); rejected_f1 .. f5plus: by number of fires "
                        "(j4_sc.fire_counts on passes.csv)",
    stop_theta="accepted full steps by stop kind (passes.csv, step 0 included); stop_phi_pre_* = the pre-tests",
    theta_after_fire="theta stops whose previous pass fired; theta_after_accel (AA1) = previous pass accelerated (D != d)",
    med_last_d_over_eref="median over accepted full steps of the |d| the stop read / e_ref",
    med_d0="median |d_0| (first pass of each step's first full attempt)",
    share_rate1_gt1="share of steps whose first full attempt has |D_1| / |D_0| > 1",
    sstop_changed="this job's runs: decisions changed on passes after a fire (sstop_variant.json)",
    ppafs_after_first_fire="passes after the first fire per accepted full attempt that fired (last k - first fire k)",
    af_attempts_stopped="this job's runs: full attempts whose pass after a fire was stopped by the variant (a theta "
                        "stop there, sstop_afterfire.csv); af_attempts_not_stopped: the others with a pass after a fire")


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    sc, sc_src = SC.sc_rows(a)
    rows, bad, afl = [], [], []
    for c, N in RUNGS28:
        rd = ref_dirs(a, c, N)
        herm, aa1 = (SC.ladder_row(a, H, arm, "on", c, N) for arm in ("HERM", "AA1"))
        SX.ratios(aa1, herm)
        c2 = SC.sc_row(sc, sc_src, "C2", c, N)
        refs = dict(HERM=herm, AA1=aa1, C2=c2)
        for name, r in refs.items():
            r.update(exit="on", rule=RULE, arm_id=r.get("arm_id") or name)
            if name != "HERM":
                vs(r, aa1, "AA1") if name != "AA1" else None
            add_stops(r, rd.get(name))
            rows.append(r)
        for aid, *_ in arms_of(a):
            r = own_row(a, H, aid, c, N, herm)
            vs(r, aa1, "AA1")
            vs(r, c2, "C2")
            if not r.get("ok"):
                bad.append("%s %s N %s" % (aid, c, N))
            d = HI.run_dir(SX.base_of(H, tag_ss(aid)), c, N)
            lg = read_log(d and os.path.join(d, "sstop_afterfire.csv"))
            r.update(afterfire_counts(lg))
            afl += [dict(x, arm_id=aid, case=c, N=N) for x in lg]
            rows.append(r)
    rows = [dict([(k, r.get(k)) for k in FIRST] + [(k, v) for k, v in r.items() if k not in FIRST]) for r in rows]
    HI._wcsv(os.path.join(rep, "ss_table.csv"), rows)
    fcols = ("case", "N", "arm_id", "attempts_total", "rejected_total", "rejected_f0", "rejected_f1", "rejected_f2",
             "rejected_f3", "rejected_f4", "rejected_f5plus", "rejected_pass_budget", "rejected_rate_gt1")
    HI._wcsv(os.path.join(rep, "ss_fire_counts.csv"), [{k: r.get(k) for k in fcols} for r in rows])
    HI._wcsv(os.path.join(rep, "ss_afterfire_all.csv"), afl or [dict(empty=1)])
    J.wjson(os.path.join(rep, "ss_status.json"), dict(
        label=LABEL, rule="exit rule ON on every row", failed=bad, runs=len(plan(a, H)), arms={x[0]: label_ss(x[0]) for x in
                                                                                          arms_of(a)},
        columns=LEGEND, tree_commit=J.tree(), stencils=J.rjson(os.path.join(H, "done", "ss_stencils.json")),
        references=dict(ladder=os.path.join(a.night, a.j2), s_cheap_table=sc_src,
                        note="HERM / AA1: the ladder's priced records; C2: S-cheap's table row (its card timing); the "
                             "stop columns of every row from that run's own passes.csv")))
    say("tables: %d rows; failed %s" % (len(rows), bad))
    return bad


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "tables", "plan"))
    ap.add_argument("--night")
    ap.add_argument("--sc", default="sc")
    ap.add_argument("--j2", default="j2r2")
    ap.add_argument("--cf")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    # the child (hn_inloop's / S-cheap's arguments, then this file's)
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on", "off"))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--stencil", choices=("A-L1", SC.LADDER))
    ap.add_argument("--child", choices=("sc",))
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--check", action="store_true")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.sub = SUB
    if a.cmd == "run":
        if a.child is None or a.variant is None or a.stencil is None:
            raise SystemExit("j4_ss run: --child, --variant and --stencil are required")
        if a.exit != "on":
            raise SystemExit("j4_ss run: exit rule ON only")
        return run_child(a)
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
    ref_guard(a)
    sg = stencil_guard(a)
    old = J.rjson(os.path.join(H, "done", "ss_stencils.json"))
    if old and {k: v["sha256"] for k, v in old.items()} != {k: v["sha256"] for k, v in sg.items()}:
        say("STOP: a stencil file changed since this job's first segment")
        return 2
    J.wjson(os.path.join(H, "done", "ss_stencils.json"), sg)
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if not timing(a, H):
        say("STOP: the stencil timing is missing: no price of the fire (log/sc_timing.log)")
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
