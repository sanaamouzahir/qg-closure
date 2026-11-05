"""test_fs.py -- laptop tests of the faster-scheme job (CPU, numpy only, no jax; ONE python process; tiny toys).
    python -B experiments/S5_3d/faster_scheme/code/test_fs.py      (env S5_EXPERIMENTS = the main tree's experiments;
                                                                    run from a short subst drive: Windows MAX_PATH)
 (1) the new rhem3 switches at their defaults are BIT-IDENTICAL to a6355ac9 (the g10 job's commit): toy marches with the
     g10 preset through the nnj + wiring path (normal and forced fallbacks) and the night control; and piece_size 'rate'
     with the size rule pinned to d = 1 equals 'halves' bit for bit (the new bookkeeping changes no number);
 (2) skip_qhat 'max': after every fallback, q_hat = max over EVERY piece of (dt / h) x its largest pass rate (a failed
     piece max(1, rates)), recomputed from the piece log; 'pass1' keeps today's top-level pass-1 rule;
 (3) piece_size 'rate': each fallback uses 2^d equal top pieces, d = size_select(the previous fallback's q_full); the
     size rule itself; d > 1 occurs in the forced toy; the smallest piece is still dt/32;
 (4) the audit is record only: a toy march with hfa's per-step log + the audit (numpy RK3 flow) is bit-identical to the
     same march without it (states, counters, ledger); every step and kept piece carries a finite true local error;
     the flow check (h/2 vs h/4 sub-steps) is recorded on the first objects;
 (5) the identity rule (fs.judge) on job 27911326's real g10 plain row (laptop copy): the row with the audit / fs keys
     added PASSES; a changed count, a 1-ulp error change or a non-default new switch FAIL;
 (6) import on the laptop copy of job 27911326's output (inventory, byte-identical copies, idempotent) and the report on
     relabelled control rows: headline = total - start, the audit-vs-control equality check, ratios 1, missing rows and
     a perturbed audit row flagged;
 (7) import order (AST): fs.arms / fs.identity / fs.probes import nnj FIRST (the jax-first lesson);
 (8) fs.slurm gates match the files (fs_stamp --check), every gated path exists, bash -n of fs.slurm / fs_stages.sh."""
import ast
import copy
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, HERE, os.path.join(S5, "halves_fullT_vs_ark3", "code"), os.path.join(S5, "beat_ark3_night", "code"),
           os.path.join(S5, "halves_fd_relstop", "code"), os.path.join(S5, "g10_fullrun", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402  (the numpy toy problem of the night job)

MAIN = TB.MAIN
BASE = "a6355ac9"
G10_FETCH = os.environ.get("FS_G10_FETCH", os.path.join(MAIN, "experiments", "S5_3d", "g10_fullrun", "run_g10"))
PRICES = os.path.join(MAIN, "experiments", "S5_3d", "fullT_group_meeting_plots_3d", "run_fullT3d", "prices",
                      "cost_breakeven_3d_like_1d")
RESULTS = []


def old_rhem3():
    src = subprocess.run(["git", "-C", SI, "show", "%s:./integrators/scheme/rhem3.py" % BASE], capture_output=True,
                         check=True).stdout.decode("utf-8")
    m = types.ModuleType("rhem3_%s" % BASE)
    m.__file__ = os.path.join(SI, "integrators", "scheme", "rhem3.py")
    exec(compile(src, "rhem3_%s" % BASE, "exec"), m.__dict__)
    return m


def build(R3mod, arm_opts, prob=None):
    """the scheme as nnj.scheme + hfa.wire_scheme build it (RULES_G7, warm start on, then the wiring's warm start off /
    halves / substep_net off, then the arm's options)"""
    prob = prob or TB.ToyProb()
    o = dict(R3mod.RULES_G7)
    o["warm_start"] = "on"
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(arm_opts)
    theta = o.pop("theta", None)
    kw = {"theta": theta} if theta is not None else {}
    return R3mod.RHEM3(prob, **kw, **o), prob


def run(sch, prob, dt=0.25, nsteps=24):
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    return M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")


def logged(sch):
    """record only (test): per step (rec, the step's piece-log entries)"""
    sch.piece_log = []
    out = []
    step0 = sch.step

    def step(S, dt, tight=False):
        S2, rec = step0(S, dt, tight=tight)
        out.append((dt, rec, list(sch.piece_log)))
        del sch.piece_log[:]
        return S2, rec
    sch.step = step
    return out


def same(a, b):
    (sa, ra), (sb, rb) = a, b
    assert ra["status"] == rb["status"] == "ok", (ra["status"], rb["status"])
    assert np.array_equal(ra["u"], rb["u"]), float(np.max(np.abs(ra["u"] - rb["u"])))
    assert sa.cnt.d == {k: v for k, v in sb.cnt.d.items() if k in sa.cnt.d}, "counters differ"
    assert sa.led.totals_by_key() == sb.led.totals_by_key(), "ledger differs"


FORCE = dict(picard_rate=0.3, max_slow=0)                    # forces rate rejections -> fallbacks (test_bn's cell)


# ------------------------------------------------------------------------------------------------ (1)
def test_defaults_identical():
    from integrators.scheme import rhem3 as R3
    R0 = old_rhem3()
    n = 0
    for opts, dt in (({"preset": "g10"}, 0.25), ({"preset": "g10"}, 0.6), (dict({"preset": "g10"}, **FORCE), 0.25),
                     (TB.control_opts(), 0.25), (dict(TB.control_opts(), **FORCE), 0.25)):
        a = build(R0, opts)
        b = build(R3, opts)
        same((a[0], run(*a, dt=dt)), (b[0], run(*b, dt=dt)))
        n += 1
    nfb = b[0].cnt.d["n_subfb"]
    assert nfb > 0
    # piece_size 'rate' with the size rule pinned to d = 1 (= halves): bit for bit equal to the old halves
    q0, dm0 = R3.SIZE_Q, R3.SIZE_DMAX
    try:
        R3.SIZE_Q = 1e300
        a = build(R0, dict({"preset": "g10"}, **FORCE))
        b = build(R3, dict({"preset": "g10", "piece_size": "rate"}, **FORCE))
        same((a[0], run(*a)), (b[0], run(*b)))
        assert b[0].sizecnt and set(b[0].sizecnt) == {1}, b[0].sizecnt
    finally:
        R3.SIZE_Q, R3.SIZE_DMAX = q0, dm0
    RESULTS.append("(1) defaults bit-identical to %s: %d toy marches (g10 preset dt 0.25 / 0.6, forced fallbacks %d "
                   "steps, the night control, forced); piece_size 'rate' pinned to d = 1 = halves bit for bit" % (
                       BASE, n, nfb))


# ------------------------------------------------------------------------------------------------ (2)
def _qmax_of(dt, pieces):
    qs = []
    for p in pieces:
        rs = [float(x) for x in p["rates"] if math.isfinite(float(x))]
        r = max(rs) if rs else None
        if not p["ok"]:
            r = max([1.0] + rs)
        if r is not None:
            qs.append(dt / p["h"] * r)
    return max(qs) if qs else None


def test_skip_qhat():
    from integrators.scheme import rhem3 as R3
    sch, prob = build(R3, dict({"preset": "g10", "skip_qhat": "max"}, **FORCE))
    log = logged(sch)
    r = run(sch, prob)
    assert r["status"] == "ok"
    n = 0
    for dt, rec, pcs in log:
        if not rec.get("substep_fallback") or not pcs:
            continue
        want = _qmax_of(dt, pcs)
        got = rec["skip_state"]["qhat"]
        assert (want is None and got is None) or abs(got - want) <= 1e-12 * max(1.0, want), (got, want)
        assert rec["q_full_pred"] == got
        n += 1
    assert n > 0
    # 'pass1' (default): q_hat from the TOP-level pieces' pass-1 rates (today's rule; a failed top piece >= 1)
    sch, prob = build(R3, dict({"preset": "g10"}, **FORCE))
    log = logged(sch)
    run(sch, prob)
    m = 0
    for dt, rec, pcs in log:
        if not rec.get("substep_fallback") or not pcs:
            continue
        top = [p for p in pcs if p["depth"] == 0]
        qs = [dt / p["h"] * (p["rates"][0] if p["ok"] else max([1.0] + p["rates"])) for p in top if p["rates"] or not
              p["ok"]]
        want = max(qs) if qs else None
        got = rec["skip_state"]["qhat"]
        assert (want is None and got is None) or abs(got - want) <= 1e-12 * max(1.0, want), (got, want)
        assert "q_full_pred" not in rec
        m += 1
    RESULTS.append("(2) skip_qhat 'max': q_hat = max over every piece of (dt/h) x its largest rate, %d fallbacks "
                   "checked; 'pass1' = today's top-level pass-1 rule, %d checked" % (n, m))


# ------------------------------------------------------------------------------------------------ (3)
def test_piece_size():
    from integrators.scheme import rhem3 as R3
    assert [R3.size_select(q) for q in (None, float("nan"), 0.3, 0.6, 1.2, 1.3, 2.4, 2.5, 4.8, 9.0)] == \
        [1, 1, 1, 1, 1, 2, 2, 3, 3, 3]
    sch, prob = build(R3, dict({"preset": "g10", "piece_size": "rate"}, **FORCE))
    log = logged(sch)
    r = run(sch, prob, dt=0.6)
    assert r["status"] == "ok"
    d_next, n, seen = 1, 0, set()
    for dt, rec, pcs in log:
        if not rec.get("substep_fallback"):
            continue
        d = rec["piece_size_d"]
        assert d == d_next, (d, d_next)
        top = [p for p in pcs if p["depth"] == d - 1]
        assert top and all(abs(p["h"] - dt / 2 ** d) <= 1e-12 for p in top), [(p["h"], p["depth"]) for p in pcs]
        assert min(p["h"] for p in pcs) >= dt / 32 - 1e-12
        assert rec["piece_size_d_next"] == R3.size_select(rec["q_full_pred"])
        assert abs((rec["q_full_pred"] or 0.0) - (_qmax_of(dt, pcs) or 0.0)) <= 1e-12 * max(1.0, rec["q_full_pred"] or 0)
        d_next = rec["piece_size_d_next"]
        seen.add(d)
        n += 1
    assert n > 0 and max(seen) > 1, seen
    q0 = R3.SIZE_Q                                     # review item 16: d = 3 (top pieces at depth 2) exercised
    try:
        R3.SIZE_Q = 0.01
        sch, prob = build(R3, dict({"preset": "g10", "piece_size": "rate"}, **FORCE))
        log = logged(sch)
        r = run(sch, prob, dt=0.6)
        assert r["status"] == "ok"
        ds = [rec["piece_size_d"] for dt, rec, pcs in log if rec.get("substep_fallback")]
        assert 3 in ds, ds
        for dt, rec, pcs in log:
            if rec.get("substep_fallback"):
                d = rec["piece_size_d"]
                assert sum(1 for p in pcs if p["depth"] == d - 1 and p["ok"]) + sum(
                    1 for p in pcs if p["depth"] == d - 1 and not p["ok"]) >= 2 ** d
                assert min(p["h"] for p in pcs) >= dt / 32 - 1e-12
        seen |= set(ds)
    finally:
        R3.SIZE_Q = q0
    RESULTS.append("(3) piece_size 'rate': size rule table ok; %d fallbacks, each with 2^d top pieces of dt/2^d, d = the "
                   "rule on the previous q_full (d seen %s); smallest piece >= dt/32" % (n, sorted(seen)))


# ------------------------------------------------------------------------------------------------ (4)
class _Case:
    def __init__(self, prob, h):
        self.prob = types.SimpleNamespace(_f=lambda u: prob.f(u, 0.0))
        self.h = h


class _RF:
    @staticmethod
    def Norm(ur):
        return lambda e: float(np.sqrt(np.mean(e * e)))


def test_audit():
    import fs as FS
    import hfa as H
    from integrators.scheme import rhem3 as R3
    opts = dict({"preset": "g10"}, **FORCE)
    a = build(R3, opts)
    ra = run(*a)
    b = build(R3, opts)
    H._CUR.update(steps=[], arm_opts={"preset": "g10"})
    try:
        H._install_log(b[0])
        FS.record_fs(b[0])
        aud = FS.Audit(b[0], _Case(b[1], 0.01), _RF(), jit=None).install()
        rb = run(*b)
        steps = list(H._CUR["steps"])
    finally:
        H._CUR.update(steps=None, arm_opts={})
    same((a[0], ra), (b[0], rb))
    n_mac = n_pc = n_ali = 0
    chk = []
    for s in steps:
        au = s.get("audit")
        assert au is not None, "a step without its audit"
        e = au["macro"]["err"]
        assert math.isfinite(e["rel_l2"]) and math.isfinite(e["scheme"]) and e["rel_l2"] >= 0
        n_mac += 1
        if au["macro"].get("check"):
            chk.append(au["macro"]["check"]["flow_diff"]["rel_l2"])
        n_ali += int("attempt_last_iterate" in au)
        for p in s.get("pieces") or []:
            pa = p.get("audit")
            assert pa is not None
            if p.get("ok"):
                assert math.isfinite(pa["err"]["rel_l2"]) and pa["kind"] == "piece" and pa["npass"] == p["npass"]
                n_pc += 1
                if pa.get("check"):
                    chk.append(pa["check"]["flow_diff"]["rel_l2"])
    assert n_mac > 0 and n_pc > 0 and aud.n_checked == FS.AUDIT_CHECK_N
    # the toy flow at h/2 vs h/4 agrees closely (an independent check of the RK3 sub-stepping)
    assert len(chk) == FS.AUDIT_CHECK_N and all(x < 1e-6 for x in chk), chk
    RESULTS.append("(4) audit: the march with the audit is bit-identical to the one without (states, counters, ledger); "
                   "%d steps and %d kept pieces audited, %d rejected-attempt last iterates; flow checks %s" % (
                       n_mac, n_pc, n_ali, ["%.1e" % x for x in chk]))


# ------------------------------------------------------------------------------------------------ (5)
def _g10_row(aid="g10_plain", case="KHr_64", N=65):
    p = os.path.join(G10_FETCH, "json", "halves_fullT_vs_ark3_3d", "runs", aid, "%s_N%04d.json" % (case, N))
    return json.load(open(p)) if os.path.exists(p) else None


def test_judge():
    import fs as FS
    old = _g10_row()
    if old is None:
        RESULTS.append("(5) SKIPPED: no laptop copy of job 27911326's rows")
        return
    new = copy.deepcopy(old)
    new["arm_id"] = "fs_audit_plain"
    new["scheme_options"] = dict(new["scheme_options"], skip_qhat="pass1", piece_size="halves")
    for s in new["steps_detail"]:
        s["audit"] = {"macro": {"err": {"rel_l2": 1e-9}}}
        s["fs"] = {"q_full_pred": None}
        for p in s.get("pieces") or []:
            p["audit"] = {"kind": "piece"}
    v, rec = FS.judge(old, new, "g10_plain")
    assert v == "PASS", rec["diffs"]
    fails = []
    x = copy.deepcopy(new)
    x["counters"]["n_f"] += 1
    fails.append(FS.judge(old, x, "g10_plain")[0])
    x = copy.deepcopy(new)
    x["err_T_rel_l2"] = float(np.nextafter(x["err_T_rel_l2"], 1.0))
    fails.append(FS.judge(old, x, "g10_plain")[0])
    x = copy.deepcopy(new)
    x["scheme_options"]["skip_qhat"] = "max"
    fails.append(FS.judge(old, x, "g10_plain")[0])
    x = copy.deepcopy(new)
    x["steps_detail"][3]["counters"] = dict(x["steps_detail"][3]["counters"], n_pass=999)
    fails.append(FS.judge(old, x, "g10_plain")[0])
    assert fails == ["FAIL"] * 4, fails
    RESULTS.append("(5) identity rule on job 27911326's KH N 65 plain row: audit / fs keys added -> PASS; a count, "
                   "1 ulp of the error, a non-default switch, a per-step counter -> FAIL (4 / 4)")


# ------------------------------------------------------------------------------------------------ (6)
def test_import_report():
    import fs as FS
    import fs_report as FR
    if not (os.path.isdir(G10_FETCH) and os.path.isdir(PRICES)):
        RESULTS.append("(6) SKIPPED: no laptop copy of job 27911326's output / the price tables")
        return
    items = FS.import_items(G10_FETCH)
    cnt = {k: sum(1 for x in items if x[0].startswith(k)) for k in ("reference/", "ark3/", "runs/", "match")}
    assert cnt["reference/"] == 2 and cnt["runs/"] == 30 and cnt["match"] == 120 and cnt["ark3/"] >= 80, cnt
    tmp = tempfile.mkdtemp(prefix="fsrep_")
    try:
        out = os.path.join(tmp, "out")
        a = types.SimpleNamespace(out=out, g10_out=G10_FETCH)
        assert FS.do_import(a) == 0 and FS.do_import(a) == 0          # idempotent
        man = json.load(open(os.path.join(FS.jroot(out), "import", "IMPORT.json")))
        assert len(man["items"]) == len(items)
        J = lambda *p: os.path.join(FS.jroot(out), *p)               # noqa: E731
        # synthetic fs rows: the control rows relabelled as the audit arm (must equal the control) + one arm
        for p in sorted(glob.glob(J("runs", "g10_plain", "*.json"))):
            r = json.load(open(p))
            for aid in ("fs_audit_plain", "fs_rq_plain"):
                y = copy.deepcopy(r)
                y["arm_id"] = aid
                y["scheme_options"] = dict(y["scheme_options"], skip_qhat="max" if aid == "fs_rq_plain" else "pass1",
                                           piece_size="halves")
                y["code_commit"] = "c" * 40
                os.makedirs(J("runs", aid), exist_ok=True)
                json.dump(y, open(J("runs", aid, os.path.basename(p)), "w"))
        os.makedirs(J("identity"), exist_ok=True)
        json.dump(dict(case="KHr_64", arm_id="fs_audit_plain", N=65, verdict="PASS", code_commit="c" * 40,
                       stored_job="27911326", stored_arm_id="g10_plain", diffs=[], errors_bit_equal=True,
                       options_compared={"equal": True}), open(J("identity", "x.json"), "w"))
        rc = FR.report(types.SimpleNamespace(out=out, price_root=PRICES, final=False))
        md = open(os.path.join(out, "md", "FASTER_SCHEME.md"), encoding="utf-8").read()
        rows = list(__import__("csv").DictReader(open(os.path.join(out, "csv", "fs_rows.csv"), encoding="utf-8")))
        k100 = next(x for x in rows if x["arm_id"] == "g10_plain" and x["case"] == "KHr_64" and x["N"] == "100")
        assert abs(float(k100["feq_total"]) - float(k100["feq_start"]) - float(k100["feq_headline"])) < 1e-6
        assert round(float(k100["feq_headline"])) == 13099 and round(float(k100["feq_start"])) == 297, k100
        pairs = list(__import__("csv").DictReader(open(os.path.join(out, "csv", "fs_pairs.csv"), encoding="utf-8")))
        assert pairs and all(float(q["cost_ratio"]) == 1.0 and float(q["err_rel_l2_ratio"]) == 1.0 for q in pairs)
        assert rc == 1 and "MISSING row" in md and "not bit-equal" not in md, "the expected checks"
        assert "fs_rq_plain N 65: switch" not in md
        # a perturbed audit row is caught
        p = J("runs", "fs_audit_plain", "KHr_64_N0080.json")
        y = json.load(open(p))
        y["err_T_rel_l2"] *= 1.0 + 1e-12
        json.dump(y, open(p, "w"))
        FR.report(types.SimpleNamespace(out=out, price_root=PRICES, final=False))
        md2 = open(os.path.join(out, "md", "FASTER_SCHEME.md"), encoding="utf-8").read()
        assert "KHr_64 fs_audit_plain N 80: errors / counts not bit-equal" in md2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    RESULTS.append("(6) import of job 27911326's output (%s items: %s), idempotent; report: headline = total - start "
                   "(KH N 100 plain 13099 + 297), pairs = 1, missing rows and a perturbed audit row flagged" % (
                       len(items), cnt))


# ------------------------------------------------------------------------------------------------ (7)
def test_import_order():
    tree = ast.parse(open(os.path.join(HERE, "fs.py"), encoding="utf-8").read())
    for name in ("arms", "identity", "probes"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        first = fn.body[0]
        assert isinstance(first, ast.Import) and first.names[0].name == "nnj", "fs.%s must import nnj FIRST" % name
    RESULTS.append("(7) import order: fs.arms / identity / probes import nnj first (AST)")


# ------------------------------------------------------------------------------------------------ (8)
def test_stamp():
    import fs_stamp as S
    assert S.main(["--check"]) == 0, "fs.slurm gates differ (restamp: python -B code/fs_stamp.py)"
    for g in S.GATED:
        assert os.path.isfile(os.path.join(SI, g)), g
    bash = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
    for f in (os.path.join(STUDY, "fs.slurm"), os.path.join(HERE, "fs_stages.sh")):
        subprocess.run([bash, "-n", f], check=True)
    RESULTS.append("(8) fs.slurm %d gates match and exist; bash -n ok" % len(S.lines()))


def main():
    for t in (test_defaults_identical, test_skip_qhat, test_piece_size, test_audit, test_judge, test_import_report,
              test_import_order, test_stamp):
        t()
        print("PASS", RESULTS[-1], flush=True)
    print("== %d / 8 tests pass" % len(RESULTS))


if __name__ == "__main__":
    main()
