"""test_v2_retry.py -- job 30206483: 9 generation tasks given up by cs (MAX_TRIES failed rc lines from job 30153455, the
leftover-twin block fixed in 29d67b24) were never retried, so B_gen stopped with rc 1.  On the REAL v2_job.pack and the
REAL cs.run_dag (hl_job.caps / cs9.card_mib stubbed, the gen command replaced by a stub that writes a clean gen_stat --
test input only):
 (a) without V2_GEN_RETRY the given-up task is not relaunched and the good task is not rerun (the old behaviour);
 (b) with V2_GEN_RETRY=1 the given-up task runs under the fresh id '<id>_r1' and ends good; the good task is still not
     rerun (its done predicate, stat_ok); the old rc file is kept unchanged.
    python -B test_v2_retry.py"""
import json
import os
import sys
import tempfile
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "nn2_inloop1", "cs16"))
import argparse  # noqa: E402
import v2_job as VJ  # noqa: E402
import v2_stageb as B  # noqa: E402
NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def main():
    sys.modules["cs9"] = types.SimpleNamespace(card_mib=lambda: 46000)
    sys.modules["hl_job"] = types.SimpleNamespace(caps=lambda peak, mib: (0.1, 2))
    import cs
    run = tempfile.mkdtemp()
    data = os.path.join(run, "data_r0")
    sd = os.path.join(data, "gen_stat")
    os.makedirs(sd)
    os.makedirs(os.path.join(run, "done"))
    json.dump(dict(peak_bytes=1), open(os.path.join(run, "done", "B_smoke.json"), "w"))
    T = [("KHr_64", 226, 10, 1, 1), ("TGVL_64", 200, 10, 1, 1)]
    B.tasks = lambda sel: T
    json.dump(dict(target_fail_frac=0.0), open(os.path.join(sd, "TGVL_64_N0200.json"), "w"))       # good
    json.dump(dict(target_fail_frac=1.0, why="nothing captured"), open(os.path.join(sd, "KHr_64_N0226.json"), "w"))
    old = "5 2026-11-23 01:12:35 5\n5 2026-11-23 01:12:40 5\n"
    open(os.path.join(run, "done", "v2gen_KHr_64_N0226.rc"), "w").write(old)                      # given up (2 fails)
    launched = []

    def gen_cmd(a, case, rung, d, *x):
        launched.append((case, rung))
        code = ("import json; json.dump(dict(target_fail_frac=0.0), open(%r, 'w'))"
                % os.path.join(sd, "%s_N%04d.json" % (case, rung)))
        return [sys.executable, "-c", code]
    VJ.gen_cmd = gen_cmd
    VJ.env_of = lambda c, case: {}
    os.environ["V2_GEN_FREE_GB"] = "100"
    a = argparse.Namespace(run=run)
    os.environ.pop("V2_GEN_RETRY", None)
    launched.clear()
    VJ.pack(a, {}, data)
    st0 = VJ.stat_ok(os.path.join(sd, "KHr_64_N0226.json"))
    ran0 = os.path.exists(os.path.join(run, "done", "v2gen_KHr_64_N0226_r1.rc"))
    check("(a) no V2_GEN_RETRY: given-up task stays given up (stat good %s, fresh-id rc %s)" % (st0, ran0),
          not st0 and not ran0)
    os.environ["V2_GEN_RETRY"] = "1"
    launched.clear()
    VJ.pack(a, {}, data)
    rc1 = open(os.path.join(run, "done", "v2gen_KHr_64_N0226_r1.rc")).read().split()[0] \
        if os.path.exists(os.path.join(run, "done", "v2gen_KHr_64_N0226_r1.rc")) else None
    check("(b) V2_GEN_RETRY=1: the blocked task ran under '_r1' (rc %s), now good %s; the good task not rerun %s; "
          "old rc kept %s" % (rc1, VJ.stat_ok(os.path.join(sd, "KHr_64_N0226.json")),
                             not os.path.exists(os.path.join(run, "done", "v2gen_TGVL_64_N0200_r1.rc")),
                             open(os.path.join(run, "done", "v2gen_KHr_64_N0226.rc")).read() == old),
          rc1 == "0" and VJ.stat_ok(os.path.join(sd, "KHr_64_N0226.json")) and not os.path.exists(os.path.join(run, "done", "v2gen_TGVL_64_N0200_r1.rc"))
          and open(os.path.join(run, "done", "v2gen_KHr_64_N0226.rc")).read() == old)
    print("%d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
