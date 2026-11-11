"""test_n2d3_lowq.py -- laptop tests of the task-(b) job options of the combined NN2 diagnostic job (11 Nov): the open
gate-rate band N2D3_QBAND, the per-cell plan subsample N2D3_PLAN_PER_CELL, N2D3_PLAN_ONLY, the deadline
N2D3_DEADLINE_EPOCH, the checker n2d3_lowq_check.py and the task script n2d3_lowq_task.sh.  numpy toy only.
    python -B test_n2d3_lowq.py
(1) DEFAULT UNCHANGED: with every option unset the generator equals the tree that built run_reduced (de0630ca, loaded from
    git): useful() on a q / k / |d| grid, plan_list (pilot / reduced / full / all), the queue order, the lane loop, and one
    toy step end to end (every record array byte-equal, every record scalar equal, DONE.json equal up to walls / times);
(2) the band 0.2 < q < 0.4 selects EXACTLY the open band (edges out), k >= 2 and the floor drop kept, the recording stop at
    the first q > 1 kept; malformed bands refused;
(3) a toy step with the band: every record in the open band with the extra scalars (q_phi, q_D, q_in, pass index, solve
    id, label route / status, max|d_f| per field); the checker passes it (rc 0) and flags a planted non-finite (rc 9) and
    an out-of-band record (rc 5);
(4) the per-cell plan, coverage-first queue order, PLAN_ONLY, the deadline; (5) the task script's numerics block is the
    production body's verbatim and it refuses production output folders."""
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_n2d3 as TN  # noqa: E402  (sets the paths and the toy; runs nothing at import)
import numpy as np  # noqa: E402
import n2d3_core as K  # noqa: E402
import n2d3_names as NM  # noqa: E402
import n2d3_lowq_check as LC  # noqa: E402

BUILT = "de0630ca"            # the tree that built run_reduced (job 28640481)
REL = "experiments/S5_3d/nn2_data_v3/code/n2d3_core.py"
ENVS = (K.QBAND_ENV, K.PLAN_PER_CELL_ENV, K.PLAN_ONLY_ENV, K.DEADLINE_ENV)
OK = TN.OK
check = TN.check


class env:
    """set / unset job options for a block (None = unset); restores the previous values"""

    def __init__(self, **kw):
        self.kw, self.old = kw, {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def unset():
    return env(**{k: None for k in ENVS})


def old_core():
    src = subprocess.run(["git", "-C", TN.SI, "show", "%s:./%s" % (BUILT, REL)], capture_output=True, check=True).stdout
    m = types.ModuleType("n2d3_core_built")
    m.__file__ = os.path.join(HERE, "n2d3_core_built.py")
    exec(compile(src.decode("utf-8"), "n2d3_core_built", "exec"), m.__dict__)
    return m


def toy_with(core, out, **kw):
    """test_n2d3.toy_step with the given core module (TN.K swapped for the call)"""
    keep = TN.K
    TN.K = core
    try:
        return TN.toy_step(out, **kw)[0]
    finally:
        TN.K = keep


def strip_done(dn):
    d = copy.deepcopy(dn)
    for k in ("walls", "utc", "peak_memory", "bytes"):
        d.pop(k, None)
    for t in (d.get("targets") or {}).values():
        for kk in list(t):
            if "wall" in kk:
                t.pop(kk)
        for sub in t.values():
            if isinstance(sub, dict):
                for kk in list(sub):
                    if "wall" in kk:
                        sub.pop(kk)
    return json.loads(json.dumps(d, default=K._jd))


def same_records(a_dir, b_dir, names):
    for n in names:
        with np.load(os.path.join(a_dir, n), allow_pickle=False) as za, np.load(os.path.join(b_dir, n), allow_pickle=False) as zb:
            if sorted(za.files) != sorted(zb.files):
                return False, "%s: arrays %s vs %s" % (n, za.files, zb.files)
            for f in za.files:
                if f == "_scalars":
                    sa, sb = json.loads(str(za[f])), json.loads(str(zb[f]))
                    if sa != sb:
                        dk = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
                        return False, "%s: scalars differ in %s" % (n, dk)
                elif za[f].dtype != zb[f].dtype or za[f].shape != zb[f].shape or za[f].tobytes() != zb[f].tobytes():
                    return False, "%s: array %s differs" % (n, f)
    return True, "%d records" % len(names)


# ------------------------------------------------------------------------------------------------ (1) default unchanged
def default_unchanged(O):
    with unset():
        check("default band = the production window [0.4, 1], closed: %s" % (K.q_band(),),
              K.q_band() == (NM.Q_LO, NM.Q_HI, False) and (NM.Q_LO, NM.Q_HI) == (0.4, 1.0))
        grid = [(k, q, nd) for k in (0, 1, 2, 3, 7) for q in (None, float("nan"), 0.0, 0.1, 0.2, 0.2000001, 0.3, 0.3999999,
                                                                 0.4, 0.4000001, 0.7, 0.9999999, 1.0, 1.0000001, 3.0)
                for nd in (8e-10, 9e-10, 9.1e-10, 1e-6)]
        diff = [g for g in grid if K.useful(g[0], g[1], g[2], 1.0) != O.useful(g[0], g[1], g[2], 1.0)]
        check("useful() on %d (k, q, |d|/nu) points = the %s generator's exactly (diffs %s)" % (len(grid), BUILT, diff[:3]),
              not diff)
        okp = all(K.plan_list(w) == O.plan_list(w) for w in ("pilot", "reduced", "full", "all"))
        check("plan_list pilot / reduced (%d) / full / all = %s's (same rows, same order, no extra key)" % (
            len(K.plan_list("reduced")), BUILT), okp and len(K.plan_list("reduced")) == 404)
        t = tempfile.mkdtemp(prefix="lowq_q_")
        try:
            rows = K.plan_list("reduced")
            ga = [g["gid"] for g in K.queue_build(os.path.join(t, "a"), rows, t, log=lambda m: None)]
            gb = [g["gid"] for g in O.queue_build(os.path.join(t, "b"), rows, t, log=lambda m: None)]
            fa = sorted(os.listdir(os.path.join(t, "a", "todo", "KHr_64")))
            fb = sorted(os.listdir(os.path.join(t, "b", "todo", "KHr_64")))
            check("queue order (%d groups) and todo file names = %s's" % (len(ga), BUILT), ga == gb and fa == fb)
        finally:
            shutil.rmtree(t, ignore_errors=True)
        ran = []
        t = tempfile.mkdtemp(prefix="lowq_l_")
        try:
            rc, cnt = K.lane_loop([dict(sid="a"), dict(sid="b")], t, lambda pr: ran.append(pr["sid"]), log=lambda m: None)
            check("lane loop without a deadline runs every step (%s, %s)" % (ran, cnt), ran == ["a", "b"] and
                  cnt == dict(skipped=0, done=2, failed=0) and rc == 0)
        finally:
            shutil.rmtree(t, ignore_errors=True)
        ta, tb = tempfile.mkdtemp(prefix="lowq_new_"), tempfile.mkdtemp(prefix="lowq_old_")
        keep_req = NM.NEWTON_POLISH_REQUIRED
        try:
            da, db = toy_with(K, ta), toy_with(O, tb)
            ok, why = same_records(K.step_dir(ta, da["sample"]), K.step_dir(tb, db["sample"]), da["records"])
            check("toy step, options unset: records = %s's byte for byte (arrays) and key for key (scalars): %s" % (BUILT, why),
                  ok and da["records"] == db["records"] and len(da["records"]) > 0)
            sa, sb = strip_done(da), strip_done(db)
            check("toy step, options unset: DONE.json = %s's (walls / times aside; no q_band key)" % BUILT,
                  sa == sb and "q_band" not in da)
            n1, _ = K.assemble(ta, os.path.join(ta, "root"), log=lambda m: None)
            n2, _ = O.assemble(tb, os.path.join(tb, "root"), log=lambda m: None)
            ma = json.load(open(os.path.join(ta, "root", "out", "test_rung", "KHr_64", "N0080", "meta.json")))
            mb = json.load(open(os.path.join(tb, "root", "out", "test_rung", "KHr_64", "N0080", "meta.json")))
            ma.pop("utc"), mb.pop("utc")
            check("assemble, options unset: meta.json = %s's (useful %s)" % (BUILT, ma["useful"]), n1 == n2 and ma == mb)
        finally:
            NM.NEWTON_POLISH_REQUIRED = keep_req
            shutil.rmtree(ta, ignore_errors=True)
            shutil.rmtree(tb, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (2) the band
def band_rule():
    with env(**{K.QBAND_ENV: "0.2,0.4"}):
        check("N2D3_QBAND=0.2,0.4 -> the open band %s" % (K.q_band(),), K.q_band() == (0.2, 0.4, True))
        qs = [0.0, 0.1, 0.19999999, 0.2, 0.20000001, 0.25, 0.3, 0.39999999, 0.4, 0.40000001, 0.7, 1.0, 1.5, float("nan"),
              float("inf")]
        got = [K.useful(3, q, 1e-6, 1.0) for q in qs]
        want = [(0.2 < q < 0.4) for q in qs]
        check("band: useful exactly for 0.2 < q < 0.4 (0.2 and 0.4 out; [0.4, 1] out; nan / inf out): %s" % (
            [q for q, g in zip(qs, got) if g]), got == want)
        check("band: k < 2 never useful; |d|/nu <= 9e-10 never useful; None never",
              not K.useful(1, 0.3, 1e-6, 1) and not K.useful(0, 0.3, 1e-6, 1) and not K.useful(2, 0.3, 9e-10, 1)
              and K.useful(2, 0.3, 9.1e-10, 1) and not K.useful(2, None, 1e-6, 1))
        col = K.Collector(np.array)
        TN.stream(col, "full", [0.9, 0.3, 0.5, 0.25, 1.3, 0.3, 0.35], ok=False)
        s = col.solves[0]
        check("band Collector: kept k %s (q 0.3 at k 2, 0.25 at k 4); q 0.5 not; recording stops at the first q > 1 (k %s)"
              % ([r["k"] for r in s["keep"]], s["rec_stopped_at"]), [r["k"] for r in s["keep"]] == [2, 4] and
              s["rec_stopped_at"] == 5 and all(0.2 < r["q"] < 0.4 for r in s["keep"]))
        col = K.Collector(np.array)
        TN.stream(col, "full", [0.9] + [0.3] * 30, nd0=1e30, ok=True)   # nd stays above the floor drop
        stop = TN.stream(col, "piece", [0.3] * 5)
        ks = [r["k"] for r in col.solves[0]["keep"]]
        col.finish()
        check("band: budget 10 and the even pick unchanged (k %s; first piece not run: %s)" % (ks, stop),
              len(ks) == 10 and ks[0] == 2 and ks[-1] == 31 and stop)
    bad = []
    for v in ("0.4", "0.4,0.2", "a,b", "0.2,0.3,0.4", "-0.1,0.4", "nan,0.4", "0.2,inf"):
        with env(**{K.QBAND_ENV: v}):
            try:
                K.q_band()
                bad.append(v)
            except ValueError:
                pass
    check("malformed bands refused (ValueError): accepted %s" % bad, not bad)
    with env(**{K.QBAND_ENV: ""}):
        check("an empty N2D3_QBAND = unset (production window)", K.q_band() == (0.4, 1.0, False))


# ------------------------------------------------------------------------------------------------ (3) toy with the band
def toy_band():
    t = tempfile.mkdtemp(prefix="lowq_band_")
    try:
        with env(**{K.QBAND_ENV: "0.2,0.4"}):
            dn = None
            for dt in (0.9, 0.6, 1.2, 0.45):              # the first toy dt that gives records in the band
                d0 = os.path.join(t, "dt%g" % dt)
                dn = toy_with(K, d0, dt=dt)
                if dn["n_records"] > 0:
                    break
            out = d0
            d = K.step_dir(out, dn["sample"])
            recs = [K.read_scalars(os.path.join(d, f)) for f in dn["records"]]
            allq = [p["q"] for s in dn["solves"] for p in s["passes"] if p["q"] is not None and p["k"] >= 2]
            check("toy step (dt %g) with the band: %d records (passes with k >= 2 had q %s)" % (
                dt, len(recs), ["%.3g" % q for q in allq[:12]]), len(recs) > 0)
            keys = ("q_phi", "q_D", "q_d", "q_in", "q_clean", "pass_index", "k", "solve_id", "label_route", "label_status",
                    "target_route", "max_abs_d_f", "max_abs_d_prev_f", "n_fields", "q_band_open", "select_rate")
            check("every band record: 0.2 < q_phi < 0.4, q_phi = q_D = q_clean, k >= 2, all extra keys (%s)" % (
                [r["q_phi"] for r in recs]), recs and all(
                all(k in r for k in keys) and 0.2 < r["q_phi"] < 0.4 and r["q_phi"] == r["q_D"] == r["q_clean"] and
                r["k"] >= 2 and r["pass_index"] == r["k"] and r["q_band_useful"] == [0.2, 0.4] for r in recs))
            check("band DONE.json carries q_band (open 0.2, 0.4)", dn.get("q_band", {}).get("open") is True and
                  [dn["q_band"]["lo"], dn["q_band"]["hi"]] == [0.2, 0.4])
            with np.load(os.path.join(d, dn["records"][0])) as z:
                sd = np.asarray(z["sd"], dtype=np.float64).ravel()
            check("max_abs_d_f (host d_k, float64) = the record's sd (pass_channels' path): %s vs %s" % (
                recs[0]["max_abs_d_f"], sd.tolist()), np.allclose(sd, recs[0]["max_abs_d_f"], rtol=1e-12, atol=0))
            K.assemble(out, os.path.join(out, "trainer_root"), log=lambda m: None)
            res = LC.check(out, log=lambda m: None)
            check("checker on the band toy output: rc %d, %d records, %d assembled, problems %s" % (
                res["rc"], res["n_records"], res["n_assembled"], res["problems"][:2]),
                res["rc"] == 0 and res["n_records"] == len(recs) == res["n_assembled"] and
                os.path.exists(os.path.join(out, "lowq", "lowq_records.csv")))
            import csv
            with open(os.path.join(out, "lowq", "lowq_records.csv"), newline="") as fh:
                rows = list(csv.DictReader(fh))
            check("lowq_records.csv: one row per record with q_phi, q_D, q_in, pass_index, solve_id, label_route, "
                  "max_abs_d_f", len(rows) == len(recs) and all(k in rows[0] for k in (
                      "q_phi", "q_D", "q_in", "pass_index", "solve_id", "label_route", "max_abs_d_f", "file")))
            # planted faults on copies: a non-finite scalar (rc 9) and an out-of-band q (rc 5)
            for what, val, want in (("nonfinite", float("nan"), 9), ("outofband", 0.5, 5)):
                c = os.path.join(t, what)
                shutil.copytree(out, c)
                f = os.path.join(K.step_dir(c, dn["sample"]), dn["records"][0])
                with np.load(f) as z:
                    arrs = {k: z[k] for k in z.files}
                sc = json.loads(str(arrs["_scalars"]))
                if what == "nonfinite":
                    sc["e_k_over_nu"] = val
                else:
                    sc["q_phi"] = sc["q_D"] = sc["q_clean"] = sc["q_d"] = val
                arrs["_scalars"] = np.array(json.dumps(sc))
                os.remove(f)
                np.savez_compressed(f, **arrs)
                r2 = LC.check(c, log=lambda m: None)
                check("checker flags a planted %s record: rc %d (want %d)" % (what, r2["rc"], want), r2["rc"] == want)
        with unset():
            r3 = LC.check(out, log=lambda m: None)
            check("checker refuses to run without the band option (rc 2)", r3["rc"] == 2)
    finally:
        shutil.rmtree(t, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (4) plan / queue / deadline
def plan_queue_deadline():
    with unset():
        red = K.plan_list("reduced")
    cells = {}
    for r in red:
        cells.setdefault((r["case"], r["N"], r["split"]), []).append(r)
    with env(**{K.PLAN_PER_CELL_ENV: "2"}):
        pc = K.plan_list("reduced")
    got = {}
    for r in pc:
        got.setdefault((r["case"], r["N"], r["split"]), []).append(r)
    ok = set(got) == set(cells) and all(len(got[c]) == min(2, len(cells[c])) for c in cells)
    check("per-cell 2: every (case, rung, split) cell of the reduced plan kept (%d cells), min(2, n) steps each -> %d "
          "steps" % (len(cells), len(pc)), ok)
    check("per-cell 2: a subset of the reduced plan, same rows (+ cell_rank, plan_per_cell), lane order kept",
          [r["sid"] for r in pc] == [r["sid"] for r in red if r["sid"] in set(x["sid"] for x in pc)] and
          all({k: v for k, v in r.items() if k not in ("cell_rank", "plan_per_cell")} ==
              next(x for x in red if x["sid"] == r["sid"]) for r in pc))
    check("per-cell 2: the earliest and the latest step of each cell (even pick), ranks 0 / 1", all(
        sorted(x["step"] for x in got[c]) == sorted({min(x["step"] for x in cells[c]), max(x["step"] for x in cells[c])})
        and sorted(x["cell_rank"] for x in got[c]) == list(range(len(got[c]))) for c in cells))
    t = tempfile.mkdtemp(prefix="lowq_qq_")
    try:
        g = K.queue_build(os.path.join(t, "q"), pc, t, log=lambda m: None)
        rk = [min(r["cell_rank"] for r in x["rows"]) for x in g]
        check("coverage-first queue: every group holding a cell's first pick before any group of second picks (%s)" % (
            "".join(str(x) for x in rk)), rk == sorted(rk))
        with env(**{K.DEADLINE_ENV: str(time.time() - 1.0)}):
            ran = []
            rc, cnt = K.lane_loop([dict(sid="a"), dict(sid="b")], t, lambda pr: ran.append(pr["sid"]), log=lambda m: None)
            check("deadline passed: the lane loop starts no step (%s), rc 0, steps stay resumable" % cnt,
                  ran == [] and rc == 0 and cnt.get("deadline") == 2)
            n = []
            K.worker_loop(os.path.join(t, "q"), "KHr_64", "w", lambda grp: n.append(grp) or 0, log=lambda m: None)
            check("deadline passed: the worker claims no group; next_case -> None", n == [] and
                  K.next_case(os.path.join(t, "q"), {}) is None)
        with env(**{K.DEADLINE_ENV: str(time.time() + 3600.0)}):
            check("deadline ahead: next_case still assigns a case (%s)" % K.next_case(os.path.join(t, "q"), {}),
                  K.next_case(os.path.join(t, "q"), {}) in NM.CASES)
    finally:
        shutil.rmtree(t, ignore_errors=True)
    with env(**{K.PLAN_ONLY_ENV: "KHr_64__N100__s000, TGVL_64__N080__s000", K.PLAN_PER_CELL_ENV: "2"}):
        po = K.plan_list("reduced")
    check("PLAN_ONLY: exactly the named samples (%s)" % [r["sid"] for r in po],
          sorted(r["sid"] for r in po) == ["KHr_64__N100__s000", "TGVL_64__N080__s000"])


# ------------------------------------------------------------------------------------------------ (5) the task script
def task_script():
    body = open(os.path.join(HERE, "n2d3_body.sh")).read().splitlines()
    task = open(os.path.join(HERE, "n2d3_lowq_task.sh")).read().splitlines()
    i0 = task.index('export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"')
    i1 = task.index("# ---- end of the verbatim block")
    blk = task[i0:i1]
    j0 = body.index(blk[0])
    check("task script: the numerics block (%d lines: XLA flags, preallocate off, S5 / HFA / G10P env) = n2d3_body.sh's "
          "verbatim" % len(blk), body[j0:j0 + len(blk)] == blk)
    txt = "\n".join(task)
    pat = re.search(r'case "\$N2D3_OUT" in\n(.*?)\n', txt).group(1).strip()
    globs = [g.strip() for g in pat.rstrip(")").split("|")]
    import fnmatch
    prod = ("/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced", "/x/run_reduced/", "/x/run_full", "/x/run_pilot2",
            "/x/run_reduced_inloop")
    hit = {o: any(fnmatch.fnmatch(o, g) for g in globs) for o in prod}
    fresh = "/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_lowq_band"
    check("task script refuses run_reduced / run_full / run_pilot* / run_reduced_inloop as N2D3_OUT (%s) and accepts a "
          "fresh run_lowq_band" % hit, all(hit.values()) and not any(fnmatch.fnmatch(fresh, g) for g in globs))
    sc = open(os.path.join(HERE, "n2d3_lowq_score.sh")).read()
    check("task script: STEP 6 clearly marked, runs n2d3_lowq_score.sh with the checker rc; the scorer is called once "
          "there, with --root/--steps of the new folder and the --fits FLAG",
          "STEP 6 SCORE" in txt and "LOWQ_CHECK_RC=$rc5" in txt and "n2d3_lowq_score.sh" in txt and
          sc.count('hq_score_task.py --root "$N2D3_OUT/trainer_root"') == 1 and '--fits "$HQ_FITS"' in sc)
    score_stub()


STUB = '''import argparse, json, os, sys
# stub of task (a)'s hq_score_task.py (873da6c0) CLI: the same arguments and the same m7 refusal off run_reduced
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--steps", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--stages", default="scan,pred,scheme,tables,check"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--fits", default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
json.dump(dict(argv=sys.argv[1:], fits=a.fits, env_fits=os.environ.get("HQ_FITS")), open(os.path.join(a.out, "stub_call.json"), "w"))
main_root = os.path.normpath(a.root).replace(os.sep, "/").endswith("nn2_data_v3/run_reduced/trainer_root")
if not main_root and not a.fits:
    print("[hq_score] REFUSED: --root is not the main run_reduced records and no --fits given"); sys.exit(2)
sys.exit(0)
'''


def score_stub():
    """runs the REAL n2d3_lowq_score.sh against a stub scorer with a's CLI rule: --fits passed; gate on a's rc_check.txt"""
    sh = shutil.which("bash")
    if sh is None:
        check("score step against a stub (SKIP: no bash)", True)
        return
    t = tempfile.mkdtemp(prefix="lowq_sc_")
    try:
        hq, aout = os.path.join(t, "hq"), os.path.join(t, "a_out")
        os.makedirs(hq)
        os.makedirs(os.path.join(aout, "tables"))
        open(os.path.join(hq, "hq_score_task.py"), "w").write(STUB)
        fits = os.path.join(aout, "tables", "fits.json")
        open(fits, "w").write('{"beta_f": [1, 2, 3, 4, 5]}')
        u = lambda p: p.replace("\\", "/")                                        # noqa: E731

        def run(case, rc_check, check_rc="0"):
            out = os.path.join(t, "b_" + case)
            os.makedirs(os.path.join(out, "trainer_root"))
            arc = os.path.join(aout, "rc_check.txt")
            if rc_check is None:
                if os.path.exists(arc):
                    os.remove(arc)
            else:
                open(arc, "w").write(rc_check + "\n")
            e = dict(os.environ, N2D3_OUT=u(out), PY=u(sys.executable), SEG="t", LOWQ_CHECK_RC=check_rc, HQ_CODE=u(hq),
                     HQ_FITS=u(fits), N2D3_LOWQ_FITS_WAIT_S="0")
            r = subprocess.run([sh, u(os.path.join(HERE, "n2d3_lowq_score.sh"))], capture_output=True, text=True, env=e)
            call = os.path.join(out, "score", "stub_call.json")
            return r.returncode, (json.load(open(call)) if os.path.exists(call) else None), r.stdout
        rc, call, so = run("ok", "0")
        check("score step, a's rc_check 0: the scorer ran with --fits <a's fits.json> (argv %s), rc %d, done marker" % (
            call and call["argv"], rc), rc == 0 and call is not None and call["fits"] == u(fits) and
            "--fits" in call["argv"] and os.path.exists(os.path.join(t, "b_ok", "score", "LOWQ_SCORE_DONE")) and
            os.path.exists(os.path.join(t, "b_ok", "score", "fits_provenance.txt")))
        rc, call, so = run("afail", "4")
        check("score step, a's rc_check 4: refused, scorer not called, rc %d (want 10)" % rc, rc == 10 and call is None)
        rc, call, so = run("amissing", None)
        check("score step, a's rc_check absent (wait 0): refused, scorer not called, rc %d (want 10)" % rc,
              rc == 10 and call is None)
        rc, call, so = run("bfail", "0", check_rc="9")
        check("score step, b's own checker rc 9: scorer not called, rc %d (want 9)" % rc, rc == 9 and call is None)
        e = dict(os.environ, N2D3_OUT=u(os.path.join(t, "b_unwired")), PY=u(sys.executable), LOWQ_CHECK_RC="0")
        e.pop("HQ_CODE", None)
        e.pop("HQ_FITS", None)
        r = subprocess.run([sh, u(os.path.join(HERE, "n2d3_lowq_score.sh"))], capture_output=True, text=True, env=e)
        check("score step unwired (no HQ_CODE / HQ_FITS): rc %d (want 10)" % r.returncode, r.returncode == 10)
    finally:
        shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    O = old_core()
    default_unchanged(O)
    band_rule()
    toy_band()
    plan_queue_deadline()
    task_script()
    with unset():
        check("options restored: production window after the tests", K.q_band() == (0.4, 1.0, False))
    n_ok = sum(1 for _n, v in OK if v)
    print("test_n2d3_lowq: %d / %d OK" % (n_ok, len(OK)))
    sys.exit(0 if n_ok == len(OK) else 1)
