"""test_lk_pool.py -- the two defects of job 30371171 (V_3), no jax:
  sizing     with V_3's MEASURED smoke peaks (rk3_s_256 2.012 GB, rk3_s_512 7.605 GB, rk3_h_256 2.115 GB, rk3_h_512 7.742 GB)
             and the L40S (46068 MiB), each fraction leaves at least the failing request seen in V_3 on top of the peak
             (512: 4.71 GiB, 256: 1.26 GiB); every task fits alone; the pool's packing (sum <= 0.9) starts both 512s
             first (with the 256s as they fit: 0.895 of the card for all four at V_3's peaks)
  accounting a fake RUN (LK_TEST_SCALE 16): children that exit 1 without end.json (one log with RESOURCE_EXHAUSTED) and one
             that completes: runs() returns 4 (nonzero), phase_runs ok false, the dead tasks failed:true with fail.json
             (rc, oom flag, log tail), the completed one done:true; a task whose fraction can never fit is failed
             ('could not start') instead of waiting forever
    python -B test_lk_pool.py OUT_DIR"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-10s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def sizing(V):
    card = 46068.0
    peaks = {"rk3_s_256": 2011936768, "rk3_s_512": 7605093632, "rk3_h_256": 2114901760, "rk3_h_512": 7742492672}
    fail_req = {"256": 1.26 * 2 ** 30, "512": 4.71 * 2 ** 30}
    fr = {k: V.frac_of(p, card) for k, p in peaks.items()}
    room = {k: fr[k] * card * 2 ** 20 - p - fail_req[k[-3:]] for k, p in peaks.items()}
    fits = all(V.fits_alone(p, card) for p in peaks.values())
    order = sorted(peaks, key=lambda k: -peaks[k])
    used, started = 0.0, []
    for k in order:
        if used + fr[k] <= V.CARD_FRAC:
            used += fr[k]
            started.append(k)
    check("sizing", all(v > 0 for v in room.values()) and fits and used <= V.CARD_FRAC and
          {"rk3_s_512", "rk3_h_512"} <= set(started), fracs={k: round(v, 3) for k, v in fr.items()},
          spare_gib={k: round(v / 2 ** 30, 2) for k, v in room.items()}, first_wave=started, used=round(used, 3))


def accounting(V, out):
    os.environ["LK_TEST_SCALE"] = "16"
    os.environ.pop("SLURM_JOB_ID", None)
    T = [t["id"] for t in V.tasks()]
    plan = {t: dict(frac=0.1, est_wall_h_alone=1.0) for t in T}
    plan[T[-1]]["frac"] = 0.95                              # can never fit
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    os.makedirs(os.path.join(out, "log"), exist_ok=True)
    json.dump(dict(ok=True), open(os.path.join(out, "done", "phase_smoke.json"), "w"))
    json.dump(dict(ok=True, plan=plan), open(os.path.join(out, "done", "smoke.json"), "w"))
    good = T[0]

    def fake_launch(a, tid, frac, smoke=False, log=None):
        d = V.tdir(out, tid)
        os.makedirs(d, exist_ok=True)
        if tid == good:
            code = "import json; json.dump(dict(rc=0), open(%r, 'w'))" % os.path.join(d, "end.json")
        else:
            code = "import sys; print('jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory'); sys.exit(1)"
        fh = open(log, "a")
        return subprocess.Popen([sys.executable, "-c", code], stdout=fh, stderr=subprocess.STDOUT), fh
    V.launch = fake_launch
    V.POLL_S = 0.2

    class A:
        pass
    a = A()
    a.out = out
    rc = V.runs(a)
    ph = json.load(open(os.path.join(out, "done", "phase_runs.json")))
    dead = [t for t in T if t != good]
    fails = {t: json.load(open(os.path.join(V.tdir(out, t), "fail.json"))) for t in dead}
    ok = (rc == 4 and ph["ok"] is False and ph["tasks"][good]["done"] and not ph["tasks"][good]["failed"] and
          all(ph["tasks"][t]["failed"] for t in dead) and fails[T[1]].get("oom") is True and
          "could not start" in fails[T[-1]]["why"])
    check("accounting", ok, rc=rc, phase_ok=ph["ok"], why={t: fails[t]["why"][:50] for t in dead})


def main():
    import lk_valid as V
    sizing(V)
    accounting(V, os.path.abspath(sys.argv[1]))
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_pool: %d checks, failed %s" % (len(RES), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
