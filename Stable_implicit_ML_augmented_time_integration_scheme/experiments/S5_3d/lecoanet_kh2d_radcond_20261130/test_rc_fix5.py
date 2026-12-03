"""test_rc_fix5.py -- laptop tests of rc fix5 (Sanaa 3 Dec 2026; job 31385907, RUN radcond_sweep_64_5, tree 2f644ca6),
on REAL inputs of that RUN (sha256 = the RUN's files on ORCD, testdata/fix5/SHA256_orcd.txt) and through the production
code paths; no hand-made record, plan, setup or rung file:
  (a) arith slope -- wp_table's arith net price 'unavailable' on a non-positive axpy slope, never a crash
      slope_real         production cost3d.axpy_slope on a REAL timing sample with a negative LSQ slope (the per-row
                         medians of state c0 of the lambda 0.01 table of this RUN: -6.0e-12 s/entry) raises 'non-positive
                         slope' (the crash class of 31385907); rc_arith.guarded returns (nan, nan, points) + the reason;
                         on the same state's real means (positive slope) guarded == production, bit for bit
      wiring_child       a child launched like the vtable's (`python -B rc_chain.py entry <script>`, lk_chain.entry +
                         POST hooks) that imports cs_table then wp_table as cs_table.main does: wp_table.table / wjson are
                         rc_arith's (the registration reaches the real child)
      table_context      wp_table.table (wrapped) runs its body with cost3d.axpy_slope = the guarded one (probed at the
                         body's first statement) and restores the production function afterwards
      record_writer      the REAL lambda 0.01 record: every state's nn block recomputed with wp_table's formula (state c0
                         on the negative real sample, states 1-4 on their recorded means -> equal to the recorded values),
                         wp_table.summarise (real) and the hooked writer wp_table.wjson -> strict JSON (no NaN): c0
                         arith None + 'unavailable' + reason; measured fields == the record's; arith summary over 4
                         states; wp_report.price_keys (the price reader) reads it
  (b) self-calls through rc_job.py
      routing            rc_job.run_tasks on the REAL plan.json + smoke.json: hermext / armext / rkfallback commands run
                         rc_job.py; no task command names lk_job.py
      child_hermext      the routed hermext command, run as the pool runs it (task env, cwd), on the REAL setup.json,
                         reference record and the 4 HERM rungs (row / summary / bn_lock) of LKHr1em2_64: rc 0, the radiative
                         config ACCEPTED, herm_extension.json done (stop rule from the real errors; no rung launched)
      child_armext       the routed armext command: rc 0, arm_extension.json done, no extension rung
      old_path_refused   the same hermext command on lk_job.py (the 31385907 command): rc 2 'REFUSED: config'
      refusal_kept       rc_job.py hermext with lk_config.json: rc 2 'REFUSED: config' (rc_job's own refusal in force)
  (c) RK fallbacks dropped
      rk_drop            drop_rk_cold on the REAL plan: exactly the two fallback tasks leave plan.tasks (recorded with the
                         ruling under plan.rc.rk_cold_dropped), the four primaries stay, idempotent; lk_job.run_tasks on
                         the dropped plan has no rkfallback task
  (d) tree continue (rc_job.slurm + rc_resume.py), on a sandbox tree = the files of rc_code_files.txt (changed files
      from this worktree, the others = the committed bytes of 2f644ca6, RC_FIX5_BASE), the REAL CODE_SHA256_rc.txt /
      TREE_rc.txt of the RUN
      slurm_no_flag      without RC_CONTINUE_*: 'STOP: tree' exit 2, pins untouched
      slurm_wrong_from   RC_CONTINUE_FROM != TREE_rc.txt: rc_resume REFUSED, exit 2, pins untouched
      slurm_continue     both trees named: rc_resume OK, changed set == the declared set exactly, both trees recorded,
                         old pins renamed *.2f644ca6, new pins written; the slurm passes its sha256 -c (no STOP line) and
                         reaches its first laptop-only step (sourcing round2/il2_env.sh, absent here)
      slurm_requeue      a second segment with the same env: no second audit, sha check passes
      resume_undeclared  a sandbox with one undeclared file changed (lk_job.py): REFUSED 'changed outside the declared set'
    <wsl python> -B test_rc_fix5.py      env: as test_rc_guard.py + RC_FIX5_BIG = the folder holding the RUN's
                                          runs/herm_lock6/LKHr1em2_64/N*/plain/{row,summary,bn_lock}.json (row.json is
                                          10-16 MB each: not committed; sha256 in testdata/fix5/SHA256_orcd.txt)"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "lecoanet_kh2d"))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
TD = os.path.join(HERE, "testdata", "fix5")
BIG = os.environ.get("RC_FIX5_BIG", "")
CASE = "LKHr1em2_64"
CAMP = "halves_fullT_vs_ark3_3d"
OLD = "2f644ca6d71fd958ab007c2a2e0420f78312c219"
NEW_TEST = "f5f5f5f5" + "0" * 32                     # the sandbox's commit (the real one is stamped by the deploy)
DECLARED = sorted("experiments/S5_3d/lecoanet_kh2d_radcond_20261130/" + f for f in (
    "rc_job.py", "rc_chain.py", "rc_arith.py", "rc_resume.py", "rc_job.slurm", "rc_code_files.txt"))
RES = {}


def check(name, fn):
    try:
        ok, info = fn()
    except Exception as ex:                                  # noqa: BLE001
        ok, info = False, dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]),
                               tail=traceback.format_exc().splitlines()[-3:])
    RES[name] = bool(ok)
    print("  %-17s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def J():
    import rc_job
    return rc_job


def table_rec():
    return json.load(open(os.path.join(TD, "table_LKHr1em2_64__main.json")))


def axpy(st, stat):
    return {k: v[stat] for k, v in st["keys"].items() if k.startswith("axpy[")}


def cost3d():
    if SI not in sys.path:
        sys.path.insert(0, SI)
    from integrators.tools import cost3d as C3
    return C3


def wp_table():
    """wp_table imported the production way in a process where rc_chain is applied and lk_chain's hooks installed"""
    J()
    import lk_chain as LKC
    LKC.install_hooks()
    for d in (os.path.join(S5, "nn2_inloop1", "wp16"), os.path.join(S5, "lowq_recost", "code")):
        if d not in sys.path:
            sys.path.insert(1, d)
    import wp_table as W
    return W


# ------------------------------------------------------------------------------------------------ (a) arith slope
def t_slope_real():
    import rc_arith as RA
    C3 = cost3d()
    st = table_rec()["per_state"][0]
    neg, pos = axpy(st, "median"), axpy(st, "mean")
    try:
        C3.axpy_slope(neg)
        raised = None
    except C3.PricingError as ex:
        raised = str(ex)
    RA.STATE["notes"] = dict(calls=0, unavailable={})
    try:
        g = RA.guarded(C3.axpy_slope, C3.PricingError)
        b, a, pts = g(neg)
        notes = dict(RA.STATE["notes"])
        same = g(pos) == C3.axpy_slope(pos)
    finally:
        RA.STATE["notes"] = None
    ok = (raised is not None and "non-positive slope" in raised and math.isnan(b) and math.isnan(a) and len(pts) == 4
          and notes["unavailable"].get(0, "").endswith(raised) and same
          and C3.axpy_slope(pos)[0] == st["nn"]["b_axpy_s"])
    return ok, dict(production_raised=raised, guarded=(b, a), reason=notes["unavailable"].get(0), positive_same=same)


PROBE = r'''
import json, os, sys
out = sys.argv[1]
root = os.environ["S5_CODE_ROOT"]
sys.path.insert(1, os.path.join(root, "experiments", "S5_3d", "nn2_inloop1", "cs16"))
import cs_table                                   # the vtable child's script module (cs_table.py: cs_wire, wp16 path)
import wp_table                                   # cs_table.main imports it this way
from integrators.tools import cost3d as C3
json.dump(dict(table=bool(getattr(wp_table.table, "_rc_arith", False)),
               wjson=bool(getattr(wp_table.wjson, "_rc_arith", False)), wp_table_file=wp_table.__file__,
               cs_table_file=cs_table.__file__, slope_stock=not getattr(C3.axpy_slope, "_rc_guarded", False)),
          open(out, "w"))
'''


def t_wiring_child():
    d = tempfile.mkdtemp(prefix="rcfix5_probe_")
    try:
        p, o = os.path.join(d, "probe_table_child.py"), os.path.join(d, "probe.json")
        open(p, "w").write(PROBE)
        r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "rc_chain.py"), "entry", p, o], cwd=SI,
                           capture_output=True, text=True, timeout=300)
        got = json.load(open(o)) if os.path.isfile(o) else {}
        ok = r.returncode == 0 and got.get("table") and got.get("wjson") and got.get("slope_stock")
        return ok, dict(rc=r.returncode, got=got, tail=(r.stdout + r.stderr).strip().splitlines()[-2:])
    finally:
        shutil.rmtree(d, ignore_errors=True)


class _Stop(Exception):
    pass


def t_table_context():
    W = wp_table()
    C3 = cost3d()
    stock = C3.axpy_slope
    seen = {}

    class Probe(object):
        @property
        def tag(self):                                   # table()'s first statement reads a.tag
            seen["slope"] = C3.axpy_slope
            raise _Stop()
    try:
        W.table(Probe())
        stopped = False
    except _Stop:
        stopped = True
    g = seen.get("slope")
    ok = (stopped and getattr(W.table, "_rc_arith", False) and getattr(g, "_rc_guarded", False)
          and getattr(g, "_stock", None) is stock and C3.axpy_slope is stock)
    return ok, dict(wrapped=getattr(W.table, "_rc_arith", False), inside_guarded=getattr(g, "_rc_guarded", False),
                    restored=C3.axpy_slope is stock)


def t_record_writer():
    import rc_arith as RA
    import rcs as R
    W = wp_table()
    C3 = cost3d()
    rec0 = table_rec()
    rec = json.loads(json.dumps(rec0))
    nnr = rec["nn_net"]
    RA.STATE["notes"] = dict(calls=0, unavailable={})
    g = RA.guarded(C3.axpy_slope, C3.PricingError)
    eq = []
    try:
        for i, st in enumerate(rec["per_state"]):                   # wp_table.table's per-state nn lines
            b, a_, pts = g(axpy(st, "median" if i == 0 else "mean"))
            arith_s = (nnr["macs_per_point"] + nnr["tanh_per_point"]) * int(st["nn"]["points"]) * b
            if i:
                eq.append(arith_s == st["nn"]["arith_s"] and b == st["nn"]["b_axpy_s"])
            st["nn"].update(arith_s=arith_s, b_axpy_s=b, a_axpy_s=a_, axpy_points=pts,
                            feq_arith=arith_s / st["keys"]["f"]["mean"])
        rec["summary"] = W.summarise(rec["per_state"], R)
        d = tempfile.mkdtemp(prefix="rcfix5_rec_")
        p = os.path.join(d, "tables", "%s__main.json" % CASE)
        W.wjson(p, rec)                                              # the hooked writer
    finally:
        RA.STATE["notes"] = None

    def no_nan(x):
        raise ValueError("NaN/Infinity token %s in the written record" % x)
    back = json.loads(open(p).read(), parse_constant=no_nan)
    shutil.rmtree(d, ignore_errors=True)
    n0 = back["per_state"][0]["nn"]
    meas_same = all(back["per_state"][i]["nn"]["measured"] == rec0["per_state"][i]["nn"]["measured"] and
                    back["per_state"][i]["nn"]["feq_measured"] == rec0["per_state"][i]["nn"]["feq_measured"]
                    for i in range(len(rec0["per_state"])))
    sm, sm0 = back["summary"]["nn"], rec0["summary"]["nn"]
    import wp_report as WR
    pr, nnp = WR.price_keys({"main": back})
    ok = (all(eq) and len(eq) == 4 and n0["arith_status"] == "unavailable" and n0["arith_s"] is None and
          n0["feq_arith"] is None and n0["b_axpy_s"] is None and "non-positive slope" in n0["arith_unavailable_reason"]
          and meas_same and sm["feq_measured"] == sm0["feq_measured"] and sm["measured_s"] == sm0["measured_s"]
          and sm["feq_arith"]["n_states"] == 4 and sm0["feq_arith"]["n_states"] == 5
          and back["arith_guard"]["n_unavailable"] == 1 and back["arith_guard"]["unavailable"][0]["index"] == 0
          and nnp["measured"] == sm0["feq_measured"]["mean"] and math.isfinite(nnp["arith"]))
    return ok, dict(states_1_4_recomputed_equal=eq, c0=dict((k, n0.get(k)) for k in ("arith_status", "arith_s",
                                                                                      "arith_unavailable_reason")),
                    measured_same=meas_same, arith_n_states=sm["feq_arith"]["n_states"],
                    price_keys=dict(measured=nnp["measured"], arith=nnp["arith"]))


# ------------------------------------------------------------------------------------------------ (b) self-calls
def make_run(with_rungs=False):
    run = tempfile.mkdtemp(prefix="rcfix5_run_")
    for sub in ("done", "log", "checks", "report"):
        os.makedirs(os.path.join(run, sub), exist_ok=True)
    shutil.copyfile(os.path.join(TD, "plan.json"), os.path.join(run, "plan.json"))
    shutil.copyfile(os.path.join(TD, "smoke.json"), os.path.join(run, "done", "smoke.json"))
    cd = os.path.join(run, "cases", CASE)
    os.makedirs(cd)
    shutil.copyfile(os.path.join(TD, "setup_LKHr1em2_64.json"), os.path.join(cd, "setup.json"))
    rd = os.path.join(run, "ref_out", "json", CAMP, "reference")
    os.makedirs(rd)
    shutil.copyfile(os.path.join(TD, "ref_record_LKHr1em2_64.json"), os.path.join(rd, CASE + ".json"))
    if with_rungs:
        src = os.path.join(BIG, "runs", "herm_lock6", CASE)
        if not os.path.isdir(src):
            raise RuntimeError("RC_FIX5_BIG=%r has no runs/herm_lock6/%s (the real rung files)" % (BIG, CASE))
        for n in sorted(os.listdir(src)):
            dst = os.path.join(run, "runs", "herm_lock6", CASE, n, "plain")
            os.makedirs(dst)
            for f in ("row.json", "summary.json", "bn_lock.json"):
                shutil.copyfile(os.path.join(src, n, "plain", f), os.path.join(dst, f))
    return run


def tasks_of(run):
    RJ = J()
    LJ = RJ.LJ
    a = argparse.Namespace(grid=64, out=run, config=RJ.CONFIG, case=None, arm=None, v_run=None, date=None)
    cfg = LJ.load_cfg(RJ.CONFIG)
    return RJ, a, cfg, RJ.run_tasks(a, cfg, run)


def t_routing():
    run = make_run()
    try:
        RJ, _a, _c, T = tasks_of(run)
        lk = os.path.realpath(os.path.join(os.path.dirname(HERE), "lecoanet_kh2d", "lk_job.py"))
        selfc = {t.id: t.cmd for t in T if t.id.startswith(("hermext__", "armext__")) or
                 any(str(x) == "rkfallback" for x in t.cmd)}
        to_rc = {i: os.path.realpath(str(c[2])) == os.path.realpath(os.path.join(HERE, "rc_job.py")) for i, c in selfc.items()}
        any_lk = [t.id for t in T if any(str(x).endswith(".py") and os.path.realpath(str(x)) == lk for x in t.cmd)]
        ok = len(selfc) == 12 and all(to_rc.values()) and not any_lk
        return ok, dict(n_self_calls=len(selfc), all_rc_job=all(to_rc.values()), naming_lk_job=any_lk[:4],
                        example=[os.path.basename(str(x)) for x in selfc.get("hermext__" + CASE, [])[:6]])
    finally:
        shutil.rmtree(run, ignore_errors=True)


def run_task(t, cmd=None):
    e = dict(os.environ, **{k: str(v) for k, v in t.env.items()})
    r = subprocess.run([str(x) for x in (cmd or t.cmd)], env=e, cwd=J().LJ.SI, capture_output=True, text=True,
                       timeout=600)
    return r.returncode, (r.stdout + r.stderr)


def t_child_hermext():
    run = make_run(with_rungs=True)
    try:
        _RJ, _a, _c, T = tasks_of(run)
        t = [x for x in T if x.id == "hermext__" + CASE][0]
        rc, out = run_task(t)
        ej = json.load(open(os.path.join(run, "runs", "herm_lock6", CASE, "herm_extension.json")))
        ok = rc == 0 and "REFUSED" not in out and ej.get("done") and not ej.get("steps") and ej.get("stop_rule") in (
            "reference_floor_5x", "target_5e-10")
        return ok, dict(rc=rc, stop_rule=ej.get("stop_rule"), stop=ej.get("stop"), steps=ej.get("steps"),
                        tail=out.strip().splitlines()[-1:])
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_child_armext():
    run = make_run(with_rungs=True)
    try:
        _RJ, _a, _c, T = tasks_of(run)
        t = [x for x in T if x.id == "armext__herm_lock6_noexit__" + CASE][0]
        rc, out = run_task(t)
        ej = json.load(open(os.path.join(run, "runs", "herm_lock6_noexit", CASE, "arm_extension.json")))
        ok = rc == 0 and "REFUSED" not in out and ej.get("done") and ej.get("rungs") == [] and not ej.get("steps")
        return ok, dict(rc=rc, rungs=ej.get("rungs"), tail=out.strip().splitlines()[-1:])
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_old_path_refused():
    run = make_run(with_rungs=True)
    try:
        RJ, _a, _c, T = tasks_of(run)
        t = [x for x in T if x.id == "hermext__" + CASE][0]
        lk = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d", "lk_job.py")
        cmd = [lk if str(x) == RJ.SELF else x for x in t.cmd]
        rc, out = run_task(t, cmd)
        made = os.path.exists(os.path.join(run, "runs", "herm_lock6", CASE, "herm_extension.json"))
        ok = rc == 2 and "REFUSED: config" in out and "lk_config.json != lk_job.build_config()" in out and not made
        return ok, dict(rc=rc, out=[x for x in out.splitlines() if "REFUSED" in x][:1], wrote_extension=made)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_refusal_kept():
    run = make_run(with_rungs=True)
    try:
        RJ, _a, _c, T = tasks_of(run)
        t = [x for x in T if x.id == "hermext__" + CASE][0]
        lkcfg = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d", "lk_config.json")
        cmd = list(t.cmd)
        cmd[cmd.index("--config") + 1] = lkcfg
        rc, out = run_task(t, cmd)
        ok = rc == 2 and "REFUSED: config" in out
        return ok, dict(rc=rc, out=[x for x in out.splitlines() if "REFUSED" in x][:1])
    finally:
        shutil.rmtree(run, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (c) RK fallbacks
def t_rk_drop():
    RJ = J()
    plan = json.load(open(os.path.join(TD, "plan.json")))
    rk0 = sorted(t["id"] for t in plan["tasks"] if t["scheme"] in ("rk3", "rk4"))
    ids = RJ.drop_rk_cold(plan)
    again = RJ.drop_rk_cold(plan)
    rk1 = sorted(t["id"] for t in plan["tasks"] if t["scheme"] in ("rk3", "rk4"))
    rec = plan["rc"]["rk_cold_dropped"]
    want = ["rk3_cold__LKHr1em2_64__N207613", "rk4_cold__LKHr1em2_64__N187113"]
    run = make_run()
    try:
        json.dump(plan, open(os.path.join(run, "plan.json"), "w"))
        _RJ, _a, _c, T = tasks_of(run)
        fb = [t.id for t in T if any(str(x) == "rkfallback" for x in t.cmd)]
        rk_tasks = sorted(t.id for t in T if t.id.startswith(("rk3_", "rk4_")))
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = (ids == want and again == [] and rk1 == sorted(set(rk0) - set(want)) and len(rk1) == 4 and
          sorted(t["id"] for t in rec["tasks"]) == want and "FALLBACK" in rec["ruling"] and not fb and
          rk_tasks == rk1 and not any(d in want for t in plan["tasks"] for d in t.get("deps", ())))
    return ok, dict(dropped=ids, second_call=again, kept=rk1, fallback_tasks_after=fb)


# ------------------------------------------------------------------------------------------------ (d) tree continue
def base_bytes(rel):
    """the committed bytes of the base tree 2f644ca6 (RC_FIX5_BASE: `git show 2f644ca6:<file>` of every listed file,
    exported by the test driver; their sha256 == the RUN's CODE_SHA256_rc.txt, checked in slurm_continue)"""
    base = os.environ.get("RC_FIX5_BASE", "")
    p = os.path.join(base, *rel.split("/"))
    if not os.path.isfile(p):
        raise RuntimeError("RC_FIX5_BASE=%r lacks %s" % (base, rel))
    return open(p, "rb").read()


def sandbox(undeclared=False):
    """root = every file of the NEW rc_code_files.txt: the declared (changed) files from this worktree (LF checked),
    the others = the base tree's committed bytes (what the deploy copies); COMMIT.txt names NEW_TEST"""
    root = tempfile.mkdtemp(prefix="rcfix5_root_")
    lst = [x.strip() for x in open(os.path.join(HERE, "rc_code_files.txt")) if x.strip() and not x.startswith("#")]
    for f in lst:
        dst = os.path.join(root, *f.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if f in DECLARED:
            b = open(os.path.join(SI, *f.split("/")), "rb").read()
            if b"\r" in b:
                raise RuntimeError("CR in %s" % f)
        else:
            b = base_bytes(f)
        open(dst, "wb").write(b)
    if undeclared:
        p = os.path.join(root, "experiments", "S5_3d", "lecoanet_kh2d", "lk_job.py")
        open(p, "ab").write(b"\n# one byte more\n")
    open(os.path.join(root, "COMMIT.txt"), "w").write("commit %s\nsandbox of test_rc_fix5\n" % NEW_TEST)
    os.chmod(os.path.join(root, *"experiments/S5_3d/lecoanet_kh2d_radcond_20261130/rc_job.slurm".split("/")), 0o755)
    return root, lst


def sandbox_run():
    run = tempfile.mkdtemp(prefix="rcfix5_srun_")
    for f in ("CODE_SHA256_rc.txt", "TREE_rc.txt"):
        shutil.copyfile(os.path.join(TD, f), os.path.join(run, f))
    for sub in ("done", "log", "checks"):
        os.makedirs(os.path.join(run, sub), exist_ok=True)
    home = tempfile.mkdtemp(prefix="rcfix5_home_")
    b = os.path.join(home, "Stable_implicit_ML_augmented_time_integration_scheme", "env", "bin")
    os.makedirs(b)
    os.symlink(sys.executable, os.path.join(b, "python"))
    return run, home


def slurm(root, run, home, extra):
    e = dict(PATH="/usr/local/bin:/usr/bin:/bin", HOME=home, RUN=run, S5_CODE_ROOT=root, RC_TREE=NEW_TEST, RC_GRID="64",
             RC_CONFIG_SHA256="85187ae0864cf286f7f8dff962f79951a266a071096e07de3cc11411ae95873e", **extra)
    sl = os.path.join(root, "experiments", "S5_3d", "lecoanet_kh2d_radcond_20261130", "rc_job.slurm")
    r = subprocess.run(["/bin/bash", sl], env=e, cwd=run, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


ENV_STEP = "il2_env.sh: No such file or directory"    # the slurm's first laptop-only step: AFTER the tree guard + sha check


def pins(run):
    return {f: open(os.path.join(run, f)).read() for f in sorted(os.listdir(run)) if f.startswith(("TREE_rc",
                                                                                                    "CODE_SHA256_rc"))}


def t_slurm_no_flag():
    root, _l = sandbox()
    run, home = sandbox_run()
    try:
        p0 = pins(run)
        rc, out = slurm(root, run, home, {})
        ok = rc == 2 and "== STOP: tree %s != TREE_rc.txt" % NEW_TEST in out and pins(run) == p0
        return ok, dict(rc=rc, stop=[x for x in out.splitlines() if "STOP" in x][:1])
    finally:
        for d in (root, run, home):
            shutil.rmtree(d, ignore_errors=True)


def t_slurm_wrong_from():
    root, _l = sandbox()
    run, home = sandbox_run()
    try:
        p0 = pins(run)
        rc, out = slurm(root, run, home, dict(RC_CONTINUE_FROM="1" * 40, RC_CONTINUE_TO=NEW_TEST))
        rec = json.load(open(os.path.join(run, "checks", "tree_continue_11111111_%s.json" % NEW_TEST[:8])))
        ok = (rc == 2 and "rc_resume] REFUSED" in out and "STOP: tree continue refused" in out and pins(run) == p0
              and rec["ok"] is False)
        return ok, dict(rc=rc, why=rec["why"][:1])
    finally:
        for d in (root, run, home):
            shutil.rmtree(d, ignore_errors=True)


def t_slurm_continue():
    root, _l = sandbox()
    run, home = sandbox_run()
    try:
        old_pin = open(os.path.join(run, "TREE_rc.txt")).read().strip()
        rc, out = slurm(root, run, home, dict(RC_CONTINUE_FROM=OLD, RC_CONTINUE_TO=NEW_TEST))
        rec = json.load(open(os.path.join(run, "checks", "tree_continue_%s_%s.json" % (OLD[:8], NEW_TEST[:8]))))
        p = pins(run)
        stops = [x for x in out.splitlines() if "STOP" in x]
        ok = (old_pin == OLD and rec["ok"] and sorted(rec["changed"]) == DECLARED and rec["old_tree"] == OLD and
              rec["new_tree"] == NEW_TEST and "rc_resume] OK" in out and
              p.get("TREE_rc.txt", "").strip() == NEW_TEST and p.get("TREE_rc.txt.%s" % OLD[:8], "").strip() == OLD and
              "CODE_SHA256_rc.txt.%s" % OLD[:8] in p and not stops and ENV_STEP in out and
              out.index("rc_resume] OK") < out.index(ENV_STEP) and
              "continued %s -> %s" % (OLD, NEW_TEST) in open(os.path.join(run, "TREES_rc.txt")).read())
        # requeue: the same env again
        rc2, out2 = slurm(root, run, home, dict(RC_CONTINUE_FROM=OLD, RC_CONTINUE_TO=NEW_TEST))
        st2 = [x for x in out2.splitlines() if "STOP" in x]
        RES["slurm_requeue"] = bool(not st2 and ENV_STEP in out2 and "rc_resume]" not in out2 and pins(run) == p)
        print("  %-17s %s  %s" % ("slurm_requeue", "ok  " if RES["slurm_requeue"] else "FAIL",
                                  dict(rc=rc2, stop=st2[:1], reached_env_step=ENV_STEP in out2)), flush=True)
        return ok, dict(rc=rc, changed=rec["changed"], n_same=rec["n_same"], phases_old=rec[
            "phases_finished_on_old_tree"], stop=stops[:1], tail=out.strip().splitlines()[-3:])
    finally:
        for d in (root, run, home):
            shutil.rmtree(d, ignore_errors=True)


def t_resume_undeclared():
    root, _l = sandbox(undeclared=True)
    run, home = sandbox_run()
    try:
        p0 = pins(run)
        rc, out = slurm(root, run, home, dict(RC_CONTINUE_FROM=OLD, RC_CONTINUE_TO=NEW_TEST))
        rec = json.load(open(os.path.join(run, "checks", "tree_continue_%s_%s.json" % (OLD[:8], NEW_TEST[:8]))))
        ok = (rc == 2 and not rec["ok"] and any("changed outside the declared set" in w and "lk_job.py" in w
                                                 for w in rec["why"]) and pins(run) == p0)
        return ok, dict(rc=rc, why=rec["why"][:1])
    finally:
        for d in (root, run, home):
            shutil.rmtree(d, ignore_errors=True)


def main():
    only = set(sys.argv[1:])
    for name, fn in (("slope_real", t_slope_real), ("wiring_child", t_wiring_child), ("table_context", t_table_context),
                     ("record_writer", t_record_writer), ("routing", t_routing), ("child_hermext", t_child_hermext),
                     ("child_armext", t_child_armext), ("old_path_refused", t_old_path_refused),
                     ("refusal_kept", t_refusal_kept), ("rk_drop", t_rk_drop), ("slurm_no_flag", t_slurm_no_flag),
                     ("slurm_wrong_from", t_slurm_wrong_from), ("slurm_continue", t_slurm_continue),
                     ("resume_undeclared", t_resume_undeclared)):
        if not only or name in only:
            check(name, fn)
    bad = [k for k, v in RES.items() if not v]
    print("test_rc_fix5: %d checks, %d failed %s" % (len(RES), len(bad), bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
