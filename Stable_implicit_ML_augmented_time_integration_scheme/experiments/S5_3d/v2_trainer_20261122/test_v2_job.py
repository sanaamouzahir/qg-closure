"""test_v2_job.py -- v2_job phase logic on the REAL v2_job / hl_job / bn_lock_run modules (subprocess and the census
builders stubbed; no solver): (a) B_extra accepts nof's production rc 6 (job 30122459 stopped on it) and does not rerun a
complete run; (b) a run folder whose rc is 3 stops the phase (rc 5); (c) per-round epochs '2,1,1'; (d) the REAL main and
extra_cmds / extra_tables (job 30127393: KeyError '_path' when the config came through main) with complete runs.
    python -B test_v2_job.py"""
import argparse
import importlib
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_job as VJ  # noqa: E402
PH0 = VJ.phase
import v2_stageb as B  # noqa: E402
import bn_lock_run as BL  # noqa: E402
NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def main():
    run = tempfile.mkdtemp()
    os.makedirs(os.path.join(run, "log"))
    root = os.path.join(run, "extra", "runs")
    cfg = json.load(open(os.path.join(os.path.dirname(HERE), "nn2_inloop1", "benign_v1", "bn_config_v2.json")))
    cmds = [("TGVL_64", 126, ["x"]), ("KHr_64", 186, ["y"])]
    B.extra_cmds = lambda c, r: cmds
    B.extra_tables = lambda c, r, o: os.path.join(o, "steps.csv")
    B.merge_census = lambda a_, e_, o_: (10, 2)
    VJ.env_of = lambda c, case: {}
    launched = []

    class P(object):
        def __init__(self, cmd, **kw):
            launched.append(cmd)

        def wait(self):
            return 6
    VJ.subprocess.Popen = P

    def summary(rc):
        for c, N, _ in cmds:
            d = BL.run_dir(root, c, N, False)
            os.makedirs(d, exist_ok=True)
            json.dump(dict(rc=rc), open(os.path.join(d, "summary.json"), "w"))
    a = argparse.Namespace(run=run, config="CFG", census="C", arm="A", epochs="2,1,1")
    summary(6)
    rc, rec = VJ.phase(a, cfg, "B_extra")
    check("(a) rc 6 runs accepted, none relaunched: rc %s, launched %d" % (rc, len(launched)), rc == 0 and not launched)
    summary(3)
    rc, rec = VJ.phase(a, cfg, "B_extra")
    check("(b) an rc-3 run stops the phase: rc %s (relaunched %d)" % (rc, len(launched)), rc == 5 and len(launched) == 2)
    check("(c) epochs per round 2,1,1", [VJ.epochs_of(a, r) for r in range(3)] == [2, 1, 1])
    # (d) job 30127393: the REAL main (config loading) + the REAL extra_cmds / extra_tables (only the census join and the
    # census tables stubbed) on complete runs -> phase done, merged census written
    import bn_census_join as BJ
    import bn_census as BN
    importlib.reload(B)
    VJ.B = B
    B.merge_census = lambda a_, e_, o_: (10, 2)
    joined = []
    BJ.join_one = lambda src, dst: joined.append(dst) or 0
    BN.tables = lambda ns, c: os.makedirs(os.path.join(ns.out, "census"), exist_ok=True)
    root2 = os.path.join(run, "extra", "runs")
    for c, rs in B.EXTRA_RUNGS.items():
        for N in rs:
            d = BL.run_dir(root2, c, N, False)
            os.makedirs(d, exist_ok=True)
            json.dump(dict(rc=6), open(os.path.join(d, "summary.json"), "w"))
    cfgp = os.path.join(os.path.dirname(HERE), "nn2_inloop1", "benign_v1", "bn_config_v2.json")
    rc = VJ.main(["B_extra", "--config", cfgp, "--run", run, "--census", "C", "--cn-json", "X"])
    check("(d) real main + extra_cmds / extra_tables: rc %s, joined %d runs, done marker %s" % (
        rc, len(joined), os.path.exists(os.path.join(run, "done", "B_extra.json"))),
        rc == 0 and len(joined) == sum(len(v) for v in B.EXTRA_RUNGS.values())
        and os.path.exists(os.path.join(run, "done", "B_extra.json")))
    # (e) main D26 packed arms: refused before arm A's B_index; then E, C, D, B in turn, each C0 then D0, resumable
    armA = tempfile.mkdtemp()
    try:
        VJ.main(["arms", "--config", cfgp, "--run", run, "--census", "C", "--cn-json", "X", "--data-from", armA])
        refused = False
    except SystemExit:
        refused = True
    os.makedirs(os.path.join(armA, "done"))
    open(os.path.join(armA, "done", "B_index.json"), "w").write("{}")
    calls = []
    VJ.phase = lambda a_, c_, p_: (calls.append((a_.arm, p_)) or (0, {}))
    VJ.main(["arms", "--config", cfgp, "--run", run, "--census", "C", "--cn-json", "X", "--data-from", armA])
    first = list(calls)
    VJ.main(["arms", "--config", cfgp, "--run", run, "--census", "C", "--cn-json", "X", "--data-from", armA])
    check("(e) arms: refused before B_index %s; order %s; resumed run repeats nothing %s" % (refused, first, calls == first),
          refused and first == [(x, p_) for x in "ECDB" for p_ in ("C0", "D0")] and calls == first)
    # (f) job 30135386: a task stat with 41 % unlabelled steps is NOT done (regenerated on resume); a clean one is
    sd = tempfile.mkdtemp()
    bad, good = os.path.join(sd, "b.json"), os.path.join(sd, "g.json")
    json.dump(dict(target_fail_frac=0.41, identity_bad=[]), open(bad, "w"))
    json.dump(dict(target_fail_frac=0.0, identity_bad=[]), open(good, "w"))
    check("(f) stat_ok: 41 %% unlabelled -> rerun, clean -> done, missing -> rerun",
          not VJ.stat_ok(bad) and VJ.stat_ok(good) and not VJ.stat_ok(os.path.join(sd, "none.json")))
    # (g) B_fdspot: a clean spot-check keeps the old tasks; a bad one marks them for regeneration and regenerates
    import v2_stageb as B2
    VJ.B = B2
    rf = tempfile.mkdtemp()
    d0 = os.path.join(rf, "data_r0")
    os.makedirs(os.path.join(d0, "gen_stat"))
    B2.write_csv(os.path.join(d0, "record_index.csv"),
                 [dict(case="TGVL_64", rung=220, rid="x", fd_map_residual_source=B2.FD_SRC_OLD)], B2.INDEX_COLS)
    json.dump(dict(target_fail_frac=0.0), open(os.path.join(d0, "gen_stat", "TGVL_64_N0220.json"), "w"))
    verdict = {"bad": []}

    def call(cmd, **kw):
        os.makedirs(os.path.join(d0, "fdspot"), exist_ok=True)
        json.dump(verdict, open(os.path.join(d0, "fdspot", "TGVL_64.json"), "w"))
        return 0
    VJ.subprocess.call = call
    packs = []
    VJ.pack = lambda a_, c_, d_, *x, **k: packs.append(d_) or 0
    B2.index = lambda c_, s_, d_: dict(ok=True)
    VJ.phase = PH0
    af = argparse.Namespace(run=rf, config="CFG", census="C", arm="A", epochs="2,1,1")
    rc1, r1 = VJ.phase(af, cfg, "B_fdspot")
    verdict["bad"] = ["x"]
    rc2, r2 = VJ.phase(af, cfg, "B_fdspot")
    st = json.load(open(os.path.join(d0, "gen_stat", "TGVL_64_N0220.json")))
    check("(g) B_fdspot: clean -> kept (rc %s, no regen %s); bad -> marked regen_fd_spot %s, regenerated %s, rc %s" % (
        rc1, not packs[:0], st.get("regen_fd_spot"), len(packs), rc2),
        rc1 == 0 and "regenerated" not in r1 and st.get("regen_fd_spot") and len(packs) == 1 and rc2 == 0)
    print("%d failed" % NF[0])
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
