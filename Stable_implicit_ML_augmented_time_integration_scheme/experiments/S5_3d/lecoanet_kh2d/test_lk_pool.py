"""test_lk_pool.py -- V_3 lesson (24 Nov: OOM-killed tasks left the phase at rc 0, failed: false): lk_job.pool and the
phase bookkeeping on plain-python children (no jax, light): a task whose output shows RESOURCE_EXHAUSTED and exits 1
is retried under cs9's OOM rule, then GIVEN UP; pool() returns non-zero, done/pool_failures.jsonl lists it with oom
true, failed_tasks() lists it, and its dependent is skipped and listed; a clean task is not listed.
    python -B test_lk_pool.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CS_CARD_MIB", "46068")
import lk_job as J  # noqa: E402


def main():
    out = tempfile.mkdtemp()
    for d in ("done", "log"):
        os.makedirs(os.path.join(out, d))
    py = sys.executable
    oom = "import sys; print('jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to " \
          "allocate 4.7GiB'); sys.exit(1)"
    os.environ["CS_MF_SOLVER"] = "0.1"
    T = [J._task("t_oom", [py, "-c", oom], {}, "solver"), J._task("t_ok", [py, "-c", "print('fine')"], {}, "solver"),
         J._task("t_dep", [py, "-c", "print('never')"], {}, "solver", deps=("t_oom",))]
    import cs
    sl0 = cs.time.sleep
    cs.time.sleep = lambda s: sl0(min(s, 0.2))                 # the pool's 5 s poll, shortened for the test
    try:
        rc = J.pool(out, T, "test pool", 2)
    finally:
        cs.time.sleep = sl0
    rows = [json.loads(x) for x in open(os.path.join(out, "done", "pool_failures.jsonl"))]
    ft = J.failed_tasks(out)
    ids = {x["id"]: x for x in ft}
    checks = dict(pool_rc_nonzero=rc != 0, oom_recorded=any(r["id"] == "t_oom" and r["oom"] for r in rows),
                  oom_in_failed=("t_oom" in ids and ids["t_oom"]["oom"]), dependent_listed="t_dep" in ids,
                  clean_not_listed="t_ok" not in ids,
                  oom_attempts=len(ids.get("t_oom", {}).get("attempts", [])))
    ok = all(v for k, v in checks.items() if k != "oom_attempts") and checks["oom_attempts"] >= 2
    print("  pool_failures  %s  %s" % ("ok  " if ok else "FAIL", checks))
    print("test_lk_pool: 1 check, failed %s" % ([] if ok else ["pool_failures"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
