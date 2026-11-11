"""test_hq_score_task.py -- unit tests of the task (a) driver's failure handling (review B1, m7, m9); numpy-free, no jax.
  python test_hq_score_task.py        (exit 0 = all pass)"""
import csv
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("hqs", os.path.join(HERE, "hq_score_task.py"))
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)
F = ("rho", "mx", "my", "mz", "E")
RES = []


def ok(name, cond):
    RES.append((name, bool(cond)))
    print("%s %s" % ("PASS" if cond else "FAIL", name))


class FakeProc:
    def __init__(self, rc):
        self.rc = rc

    def wait(self):
        return self.rc


def fake_popen(rcs):
    it = iter(rcs)

    def popen(cmd, **kw):
        kw["stdout"].close()
        return FakeProc(next(it))
    return popen


def write_out(d, n_scan, n_sch, n_exp, dup=False, nonfinite=False, tables_ok=True):
    os.makedirs(os.path.join(d, "tables"), exist_ok=True)
    paths = ["/r/r_%d.npz" % i for i in range(n_scan)]
    if dup and n_scan > 1:
        paths[-1] = paths[0]
    with open(os.path.join(d, "per_record.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "case", "error"])
        w.writeheader()
        for p in paths:
            w.writerow(dict(path=p, case="KHr_64", error="not recorded"))
    keys = ["path", "n_e1", "n_r", "n_c", "n_d", "chk_nd"] + ["sq_%s_%s" % (a, f) for a in ("e1", "r", "c") for f in F]
    with open(os.path.join(d, "scheme_norm_per_record_KHr_64.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for i in range(n_sch):
            row = {k: 1.0 for k in keys}
            row["path"] = paths[i] if i < len(paths) else "/r/x_%d" % i
            if nonfinite and i == 0:
                row["n_r"] = "nan"
            w.writerow(row)
    json.dump(dict(n_expected=n_exp), open(os.path.join(d, "n_expected.json"), "w"))
    json.dump(dict(ok=tables_ok), open(os.path.join(d, "tables", "taskA_checks.json"), "w"))


def main():
    # B1: return codes
    ok("stage_rc all zero -> 0", H.stage_rc([0, 0, 0]) == 0)
    ok("stage_rc killed shard -9 -> 9 (max() would give 0)", H.stage_rc([0, -9, 0]) == 9)
    ok("stage_rc scancel -15 -> 15", H.stage_rc([-15]) == 15)
    ok("stage_rc ordinary failure 1 -> 1", H.stage_rc([0, 1]) == 1)
    with tempfile.TemporaryDirectory() as d:
        logs = [os.path.join(d, "l%d.log" % i) for i in range(4)]
        r = H.run([["py", "x", "scan", str(i)] for i in range(4)], {}, None, logs, popen=fake_popen([0, 0, -9, 0]))
        ok("run(): one of 4 shards killed by SIGKILL (rc -9) -> stage rc 9", r == 9)
        r = H.run([["py", "x", "scan", str(i)] for i in range(4)], {}, None, logs, popen=fake_popen([0, 0, 0, 0]))
        ok("run(): all shards rc 0 -> 0", r == 0)
    # B1: population check
    for name, kw, want in (("complete population -> 0", dict(n_scan=5, n_sch=5, n_exp=5), 0),
                           ("killed shard: scan 4 of expected 5 (scan == scheme) -> 4", dict(n_scan=4, n_sch=4, n_exp=5), 4),
                           ("scheme short of scan -> 4", dict(n_scan=5, n_sch=4, n_exp=5), 4),
                           ("duplicate record path -> 4", dict(n_scan=5, n_sch=5, n_exp=5, dup=True), 4),
                           ("non-finite scheme value -> 4", dict(n_scan=5, n_sch=5, n_exp=5, nonfinite=True), 4),
                           ("tables production-dot check failed -> 4", dict(n_scan=5, n_sch=5, n_exp=5, tables_ok=False), 4)):
        with tempfile.TemporaryDirectory() as d:
            write_out(d, **kw)
            ok("check(): " + name, H.check(d) == want)
    with tempfile.TemporaryDirectory() as d:
        write_out(d, 5, 5, 5)
        os.remove(os.path.join(d, "n_expected.json"))
        ok("check(): no n_expected.json -> 4 (population never assumed)", H.check(d) == 4)
    # m7: a non-main root without --fits is refused
    env = dict(os.environ)
    try:
        os.environ.update(HQ_CODE=HERE, TRAINER_TREE="t", DATA_TREE="d")
        with tempfile.TemporaryDirectory() as d:
            sys.argv = ["x", "--root", "/pool/hq/run_lowq/trainer_root", "--steps", "s", "--out", d, "--stages", "check"]
            ok("main(): low-q root without --fits refused (rc 2)", H.main() == 2)
    finally:
        os.environ.clear()
        os.environ.update(env)
    n_fail = sum(1 for _n, c in RES if not c)
    print("test_hq_score_task: %d/%d passed" % (len(RES) - n_fail, len(RES)))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
