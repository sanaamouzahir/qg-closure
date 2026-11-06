"""test_ltj.py -- laptop toys for the lean jobs (ONE python process, numpy only, no jax, no subprocess, no sims):
the scheduler's admission and preflight rules, the monitor + guard, the guard row, the q extraction, the reference
cross-check on tiny files, and the job-2 task graph.  The scheduler loop itself (subprocesses, signals, markers) is
exercised by the CPU dry run on ORCD (ltj_dry.slurm).
    S5_EXPERIMENTS=<laptop main tree>/experiments python -B test_ltj.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import ltj_sched as SC  # noqa: E402
import ltj_checks as LC  # noqa: E402

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name))


# ---- scheduler rules
D = {"a": 8000, "b": 10000}
TOT = 46068
ok, why = SC.admissible("a", [], D, {}, TOT, TOT, 0.92, 2048, 8)
check("admit on an empty card", ok)
ok, why = SC.admissible("a", [("a", 500)] * 5, D, {}, 40000, TOT, 0.92, 2048, 8)
check("budget refuses the 6th declared 8 GB task (5 x 8000 + 8000 > 0.92 x 46068)", not ok and why.startswith("budget"))
ok, why = SC.admissible("a", [("a", 500)] * 5, D, {"a": 3000}, 40000, TOT, 0.92, 2048, 8)
check("measured peak 3 GB admits the 6th", ok)
ok, why = SC.admissible("a", [("a", 500)] * 4, D, {"a": 3000}, 9000, TOT, 0.92, 2048, 8)
check("memory: free 9000 - reserve 4 x 2500 < 3000 + 2048 holds", not ok and why.startswith("memory"))
ok, why = SC.admissible("a", [("a", 3500)], D, {"a": 3000}, 40000, TOT, 0.92, 2048, 8)
check("est never below an alive task's use (3500 > 3000)", SC.est_of("a", D, {"a": 3000}, [3500]) == 3500 and ok)
ok, why = SC.admissible("a", [("a", 1)] * 8, D, {"a": 1}, 40000, TOT, 0.92, 0, 8)
check("max_procs", not ok and why.startswith("max_procs"))
env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
cfg = dict(budget=0.92, margin_mib=2048, max_procs=4, declared_mib=D,
           tasks=[dict(id="t%d" % i, type="a", deps=[], cmds=[["x"]]) for i in range(4)])
check("preflight ok (4 x 8000 first wave)", SC.check_config(cfg, TOT, env) == [])
check("preflight refuses budget 0.95", any("budget" in b for b in SC.check_config(dict(cfg, budget=0.95), TOT, env)))
check("preflight refuses a memory fraction", any("fraction" in b for b in SC.check_config(
    cfg, TOT, dict(env, XLA_PYTHON_CLIENT_MEM_FRACTION="0.22"))))
check("preflight refuses PREALLOCATE unset", any("PREALLOCATE" in b for b in SC.check_config(cfg, TOT, {})))
big = dict(cfg, max_procs=6, tasks=[dict(id="t%d" % i, type="b", deps=[], cmds=[["x"]]) for i in range(6)])
check("preflight refuses a first wave 6 x 10000 > 0.92 card", any("first wave" in b for b in SC.check_config(big, TOT, env)))
check("preflight refuses an unknown dependency", any("unknown dependency" in b for b in SC.check_config(
    dict(cfg, tasks=cfg["tasks"] + [dict(id="z", type="a", deps=["nope"], cmds=[])]), TOT, env)))
check("preflight refuses a declared peak > budget x card", any("declared" in b for b in SC.check_config(
    dict(cfg, declared_mib={"a": 45000, "b": 1}), TOT, env)))

# ---- monitor + guard (fake probe)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "smooth_flux_cmp", "code"))
import ltj as L  # noqa: E402


def probe(u):
    u = np.asarray(u)
    return np.array([float(np.all(np.isfinite(u))), 1.0, float(np.nanmin(u[0])), float(np.nanmin(u[4])),
                     float(np.sum(u[0] < 0.5)), 0.0])


tmp = tempfile.mkdtemp()
M = L.Monitor(probe, np, "toy", dump_dir=tmp)
u = np.ones((5, 2, 2, 2))
M.observe(0.1, u)
u2 = u.copy()
u2[0, 0, 0, 0] = 0.3
M.observe(0.2, u2)
u3 = u.copy()
u3[1, 1, 1, 1] = np.nan
try:
    M.observe(0.3, u3)
    check("guard aborts on NaN", False)
except L.GuardAbort as ex:
    check("guard aborts on NaN (a FloatingPointError: hfa's BREAK class)", isinstance(ex, FloatingPointError))
dm = M.fired["dumps"]
check("guard dumps last clean + first bad", dm["last_clean"]["saved"] and dm["first_bad"]["saved"])
z = np.load(dm["last_clean"]["path"])
check("last clean dump = the previous state at its t", np.array_equal(z["u"], u2) and float(z["t"]) == 0.2)
s = M.summary()
check("summary: 3 observed, theta census 1 step, min rho 0.3", s["n_observed"] == 3 and s["steps_with_theta_lt_1"] == 1
      and abs(s["rho_min"] - 0.3) < 1e-15 and s["guard"]["step_index"] == 2)
sv = M.save(os.path.join(tmp, "x", "s.npz"))
check("series saved", sv["saved"] and np.load(sv["path"])["series"].shape == (3, 7))
r, k = L.guard_row({"status": "error:GuardAbort", "error": "e", "traceback": "t", "N": 4}, "error", M.fired)
check("guard row: BREAK with hfa's break status, not a code error", k == "broke" and r["status"] == "broke:exception"
      and r.get("guard_break") and
      "error" not in r and r["guard_error"] == "e" and r["completed"] is False)
r2, k2 = L.guard_row({"status": "ok"}, "completed", None)
check("no guard: row unchanged", k2 == "completed" and r2 == {"status": "ok"})

# ---- q extraction, cross-check
row = {"steps_log": [{"attempt_rates": [0.1, 0.3]}, {"attempt_rates": [0.2]}],
       "steps_detail": [{"pieces": [{"rates": [0.5, 0.7]}]}, {"pieces": []}]}
a, p = LC.q_of(row)
check("q: attempts and pieces separately", a == [0.1, 0.3, 0.2] and p == [0.5, 0.7] and LC.med(a) == 0.2)
ur = np.ones((5, 2, 2, 2))
uf = ur * (1 + 1e-6)
np.save(os.path.join(tmp, "ref_T.npy"), ur)
np.savez(os.path.join(tmp, "lf.npz"), u=uf, t=1.0)
e = float(np.linalg.norm(uf - ur) / np.linalg.norm(ur))
runs = [("p", dict(case="C", comparator="rk3", completed=True, dt=0.01, N=10, err_T_rel_l2=e,
                   last_field=dict(saved=True, path=os.path.join(tmp, "lf.npz")))),
        ("q", dict(case="C", comparator="rk3", completed=True, dt=0.02, N=5, err_T_rel_l2=8 * e,
                   last_field=dict(saved=True, path="/nonexistent")))]
x = LC.cross_check("C", runs, os.path.join(tmp, "ref_T.npy"), {"self_convergence": {"richardson_err_h4_at_T": {
    "rel_l2": 1e-9}}}, np)
check("cross-check: finest RK3 picked, consistent, resolved -> PASS", x["N"] == 10 and x["verdict"] == "PASS")
x = LC.cross_check("C", runs, os.path.join(tmp, "ref_T.npy"), {"self_convergence": {"richardson_err_h4_at_T": {
    "rel_l2": 1e-7}}}, np)
check("cross-check: reference within 10x -> FLAG", x["verdict"].startswith("FLAG"))

# ---- job-2 task graph (no jax: sfc / foc import chain is jax-free)
os.environ["LTJ_JOB"] = "2"
L.wire("2")


class A:
    pass


a = A()
a.job, a.py, a.out, a.work, a.stock_work, a.code_root, a.price_root = "2", "py", "/o", "/w", "/wh", "/d", "/p"
a.net_a, a.net_sha_a, a.net_b, a.net_sha_b = "/na", "sa", "/nb", "sb"
a.budget, a.margin_mib, a.max_procs = 0.92, 2048, 8
cfg = L.task_config(a)
ids = [t["id"] for t in cfg["tasks"]]
check("job 2: 2 identities, 2 refs, 6 arm ladders, 8 comparator tasks", len(ids) == 18 and
      sum(i.startswith("arms:") for i in ids) == 6 and sum(i.startswith("cmp:") for i in ids) == 8)
cm = [t for t in cfg["tasks"] if t["id"] == "cmp:KHr_64:ark3"][0]
check("ark3 task: cold, both norms, after every arm of the case", len(cm["cmds"]) == 2 and "cold" in cm["cmds"][0] and
      set(cm["deps"]) == {"ref:KHr_64", "~arms:KHr_64:plain", "~arms:KHr_64:netA", "~arms:KHr_64:netB"})
check("no warm variant anywhere", not any("warm" in " ".join(c) for t in cfg["tasks"] for c in t["cmds"]))
check("job 2 preflight ok", SC.check_config(cfg, TOT, env) == [])
check("scope: foc's cases = KH + TGV", sorted(L.F.ALL) == ["KHr_64", "TGVL_64"])
check("resolve_auto: rungs + window", L.resolve_auto(["arms", "--case", "KHr_64", "--rungs", "auto", "--window-h", "auto"])
      == ["arms", "--case", "KHr_64", "--rungs", "100,80,65,50,40,33,25,20", "--window-h", "2000"])
n_bad = sum(1 for _n, v in OK if not v)
print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
sys.exit(1 if n_bad else 0)
