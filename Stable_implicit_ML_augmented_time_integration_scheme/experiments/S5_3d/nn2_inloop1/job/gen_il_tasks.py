#!/usr/bin/env python3
"""gen_il_tasks.py -- writes tasks_stage1.json: STAGE 1 (generation) of the in-loop round-1 job, for dj_sched.py (the
diag job 3 scheduler, copied unchanged).  Stdlib only.
    python3 gen_il_tasks.py --tree-sha <40 hex> [--out tasks_stage1.json]
dj_sched internal stages:
  1  preflight (CPU tests: rhem5 gate, nzm, nof) + the EARLY GATE s10(a): arm IL0 (every new switch off, recording on)
     2 steps on both flows, then gate_stage1.py --steps 2 vs the Lock 2 check run 28768402 (net arm) -- critical: a
     failure STOPS everything;
  2  the generation runs, arm IL1 (net on, projection, plain-Phi pre-tests, per-member q_phi gate, round-1 recording),
     full window: KH N 80, TGV N 65 first (prio 2; preflight / early / gate prio 3), then KH N 65 / 100, TGV N 50 / 80; started at once beside stage 1;
  3  start-up checks on the IL1 runs (il_checks.py gate / projection / alpha), critical."""
import argparse
import json

NET = "/orcd/pool/005/sanaamz/S5_3d/nn2_lossE_eval/nets_zm/n2v2_out_E_zm"
NET_SHA = "532d65afb3a27ba3ca1e6c5376349089a1375c13f89a28ac0ee33078914a4406"
LOCK2 = "/orcd/pool/005/sanaamz/S5_3d/nn2_lossE_eval/lock2_check_be578786/e"
RUNS = (("KHr_64", 80, 2, 1700), ("TGVL_64", 65, 2, 1250), ("KHr_64", 100, 1, 2100), ("KHr_64", 65, 1, 1400),
        ("TGVL_64", 80, 1, 1500), ("TGVL_64", 50, 1, 1000))      # prio: dj_sched runs HIGHER prio first      # est_s: diag job 3 FA (1400 / 1000 s) x N ratio + 20 %
NETENV = {"N2D3_NET": NET, "N2D3_NET_SHA256": NET_SHA, "N2D3_V3_NET_STOP_READS": "D"}
GEN = "experiments/S5_3d/nn2_inloop1/code/il_gen.py"
CHK = "experiments/S5_3d/nn2_inloop1/code/il_checks.py"


def build(tree_sha):
    t = [dict(id="preflight", stage=1, kind="preflight", critical=True, prio=3, gpu=False, est_s=300,
              cmd="( JAX_PLATFORMS=cpu {PY} -B integrators/tests/test_rhem5_gate.py && JAX_PLATFORMS=cpu {PY} -B "
                  "experiments/S5_3d/nn2_netonoff/code/test_nof.py ) > {OUT}/log/preflight_tests.log 2>&1")]
    for case, N in (("KHr_64", 80), ("TGVL_64", 65)):
        t.append(dict(id="IL0e_%s" % case[:3], stage=1, kind="early", critical=True, prio=3, est_s=300, env=dict(NETENV),
                      cmd="{PY} -B %s run --case %s --N %d --arm IL0 --out {OUT}/early --max-steps 2 --no-save" % (
                          GEN, case, N)))
    t.append(dict(id="gate_early", stage=1, kind="gate", critical=True, prio=3, gpu=False, est_s=10,
                  after=["IL0e_KHr", "IL0e_TGV"],
                  cmd="{PY} -B {JOBDIR}/gate_stage1.py --steps 2 --report {OUT}/log/gate_early.json "
                      "--new {OUT}/early/KHr_64/N0080/IL0_smoke --old %s/KHr_64/N0080/net "
                      "--new {OUT}/early/TGVL_64/N0065/IL0_smoke --old %s/TGVL_64/N0065/net" % (LOCK2, LOCK2)))
    ids = []
    for case, N, prio, est in RUNS:
        i = "IL1_%s_N%d" % (case[:3], N)
        ids.append((i, case, N))
        t.append(dict(id=i, stage=2, kind="arm", arm="IL1", flow=case, N=N, prio=prio, est_s=est, net=True,
                      env=dict(NETENV), cmd="{PY} -B %s run --case %s --N %d --arm IL1 --out {OUT}/arms" % (GEN, case, N)))
    for i, case, N in ids:
        d = "{OUT}/arms/%s/N%04d/IL1" % (case, N)
        for c in ("gate", "projection", "alpha"):
            t.append(dict(id="chk_%s_%s" % (c, i), stage=3, kind="check", critical=True, gpu=False, est_s=20,
                          cmd="{PY} -B %s %s --run %s" % (CHK, c, d)))
    return dict(_doc="in-loop round 1, STAGE 1 (generation) for dj_sched.py; built by gen_il_tasks.py; pre-SEALED",
                tree_sha=tree_sha, vars=dict(TREE_SHA=tree_sha),
                inputs_must_exist=[NET + "/weights.pkl", NET + "/manifest.json", "{CODE}/COMMIT.txt", "{CODE}/" + GEN,
                                   LOCK2 + "/KHr_64/N0080/net/passes.csv", LOCK2 + "/TGVL_64/N0065/net/passes.csv"],
                tasks=t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree-sha", required=True)
    ap.add_argument("--out", default="tasks_stage1.json")
    a = ap.parse_args()
    assert len(a.tree_sha) == 40, a.tree_sha
    with open(a.out, "w", newline="\n") as f:
        json.dump(build(a.tree_sha), f, indent=1)
        f.write("\n")
    print("wrote", a.out)
