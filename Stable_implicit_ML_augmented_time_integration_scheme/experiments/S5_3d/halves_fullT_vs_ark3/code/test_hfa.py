"""test_hfa.py -- laptop tests of the halves vs ARK3 job (spec HALVES_FULLT_VS_ARK3 v1.4): tiny cases, the REAL modules
(nnj.run_arm, s5_run.cell / run_ark3, rhem3 halves + substep_net + piece_log, march3, rk3, ark3, c3d.load_net, cost3d,
ml3d/g7 models) on the 16^3 laptop wiring case TGV16; every stage in a FRESH interpreter with JAX_ENABLE_X64 unset (the
job's stage pattern).  Artefacts in one folder under %TEMP%/claude, deleted at the end (path printed).

    <jax venv python> -B experiments/S5_3d/halves_fullT_vs_ark3/code/test_hfa.py
(1) plan: whole N on the 2000 h_RK3 window, dt/h as the spec; (2) the exact integer search on synthetic err(N): monotone,
non-monotone, a break below N*, never reached; (3) ref stage: toy base, bit-exact check of the last stored state, the
extension on the grid, h/8 own error; a tampered base is REFUSED; (4) arms stage, both arms, forced rejections (test
opts): every formula step recorded, rejected attempts WITH their passes (the rejecting pass and its rate), halves pieces
(1/2, 1/2, children 1/4), the net in the attempt and in the pieces of arm (a) only, options checked, errors on the grid,
CFL per observed state, float64, resume skips; a wrong sha refuses; (5) ARK3 stage: equal-dt rows, exact matches with
both measured runs; (6) report: counts x unit prices, step f-eq sums <= run f-eq, pieces <= step, csv / md / png +
CAPTIONS.md, a NaN row does not crash; (7) the sha gates of hfa.slurm match the files."""
import csv
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
S5 = os.path.join(SI, "experiments", "S5_3d")
for _d in (SI, HERE, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "ark3_comparator", "code"), os.path.join(S5, "fullT_group_meeting_plots_3d", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)

TMP = tempfile.mkdtemp(prefix="hfa_", dir=os.path.join(tempfile.gettempdir(), "claude"))
OUT, WORK, PR = os.path.join(TMP, "o"), os.path.join(TMP, "w"), os.path.join(TMP, "p")
TOY = ["--window", "24", "--grid-every", "4"]
FORCE = json.dumps({"picard_rate": 0.3, "max_slow": 0})     # any attempt pass rate > 0.3 rejects -> the halves fallback


def stage(args, env_extra=None, expect=0):
    env = dict(os.environ)
    env.pop("JAX_ENABLE_X64", None)
    env.pop("SLURM_JOB_ID", None)
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "hfa.py")] + args, capture_output=True, text=True,
                       env=env)
    if p.returncode != expect:
        raise AssertionError("stage %s: rc %d (expected %d)\n%s\n%s" % (args[:1], p.returncode, expect,
                                                                         p.stdout[-3000:], p.stderr[-4000:]))
    return p


def toy_net():
    from ml3d.g7 import models as Mo
    d = os.path.join(TMP, "models", "n2_toy_picard")
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name="n2_toy_picard")
    consts = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
              [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
    net.set_params([(W * 1e-3, b * 0.0) for W, b in net.params])
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=consts, loop=1))
    return d, hashlib.sha256(open(os.path.join(d, "weights.pkl"), "rb").read()).hexdigest()


def test_plan():
    import hfa as H
    P = H.plan()
    assert len(P) == 15, len(P)
    want = {"KHr_64": [20, 25, 30.77, 40, 50, 60.61, 80, 100], "TGVL_64": [25, 30.77, 40, 50, 60.61, 80, 100]}
    for c, Ms in want.items():
        got = [round(M, 2) for cc, N, M in P if cc == c]
        assert got == Ms, (c, got)
        assert all(H.WINDOW % 1 == 0 and N * M == H.WINDOW or abs(N * M - H.WINDOW) < 1e-9 for cc, N, M in P if cc == c)
    assert H.grid(2000, 100)[-1] == 2000 and len(H.grid(2000, 100)) == 20
    print("(1) plan: 15 rungs, whole N on the 2000 h_RK3 window, dt/h = %s" % want)


def test_search():
    import hfa as H

    def mk(fn):
        calls = []

        def E(N):
            calls.append(N)
            v = fn(N)
            return (None, False) if v is None else (v, True)
        return E, calls
    E, calls = mk(lambda N: 1.0 / N ** 3)                       # monotone order 3
    m = H.search(E, 1.0 / 37.5 ** 3, 20, nmax=1000)
    assert m["N_star"] == 38 and m["N_star_minus_1"] == 37 and not m["non_monotone"], m
    assert m["err_N_star"] <= m["e_target"] < m["err_N_star_minus_1"]
    E, _ = mk(lambda N: 1.0 / N ** 3)                           # target above the start: search goes down
    m = H.search(E, 1.0 / 7.2 ** 3, 50, nmax=1000)
    assert (m["N_star"], m["N_star_minus_1"]) == (8, 7), m
    E, _ = mk(lambda N: None if N < 30 else 1.0 / N ** 3)       # ARK3 breaks before reaching the error
    m = H.search(E, 1.0 / 20.5 ** 3, 50, nmax=1000)
    assert m["N_star"] == 30 and m["broke_N_star_minus_1"] and "breaks before reaching" in m["verdict"], m
    E, _ = mk(lambda N: 1.0 / N ** 3 * (3.0 if N == 45 else 1.0))   # a bump: non-monotone measured run above N*
    m = H.search(E, 1.0 / 40.5 ** 3, 45, nmax=1000)
    assert m["N_star"] == 46 and m["non_monotone"] and any(x["N"] == 44 for x in m["non_monotone_runs"]), m
    E, _ = mk(lambda N: 1e-3)                                    # flat: never reached
    m = H.search(E, 1e-6, 10, nmax=200)
    assert m["N_star"] is None and "does not reach" in m["verdict"], m
    E, _ = mk(lambda N: 1.0 / N ** 3 * (100.0 if N == 70 else 1.0))  # an isolated bad run at the start: the crossing
    m = H.search(E, 1.0 / 40.5 ** 3, 70, nmax=1000)                  # found is 71 / 70, the N* - 2 check flags it
    assert m["N_star"] == 71 and m["non_monotone"] and any(x["N"] == 69 for x in m["non_monotone_runs"]), m
    # break vs code error: a ValueError raised inside integrators/ is a break, raised in the driver / wiring is not
    for fname, want in (("/t/SI/integrators/rhs/fake.py", True), ("/t/SI/experiments/S5_3d/code/fake.py", False)):
        g_ = {}
        exec(compile("def f():\n    raise ValueError('x')\n", fname, "exec"), g_)
        try:
            g_["f"]()
        except ValueError as ex:
            assert H.is_numeric_tb(ex.__traceback__) is want, fname
    print("(2) exact integer search: monotone (N* 38 / 37, down 8 / 7), break below N*, non-monotone flagged (incl. a "
          "miss above a meet), never reached -> stated; break vs code error by the raising frame")


def test_ref():
    stage(["ref", "--out", OUT, "--work", WORK, "--case", "TGV16", "--toy-base", "12"] + TOY)
    import hfa as H
    r = json.load(open(H.ref_json(OUT, "TGV16")))
    assert r["complete"] and r["bitexact_last_stored"] and r["c_base"] == 12 and r["window"] == 24, r
    assert r["grid"] == [4, 8, 12, 16, 20, 24] and len(r["stored_files"]) == 3
    o = r["own_error_at_T"]
    assert math.isfinite(o["rel_l2"]) and o["rel_l2"] > 0 and math.isfinite(o["scheme_norm"]), o
    # tamper: a base whose last file differs by one ulp-scale bump -> refused
    import numpy as np
    out2, work2 = os.path.join(TMP, "o2"), os.path.join(TMP, "w2")
    shutil.copytree(os.path.join(WORK, "toybase"), os.path.join(work2, "toybase"))
    p = os.path.join(work2, "toybase", "TGV16", "h4_000012.npy")
    a = np.load(p)
    a.flat[7] *= (1.0 + 1e-15)
    np.save(p, a)
    env = {}
    # the tamper must survive: run without --toy-base (which would rewrite the base) -> point base_of at the toy dir
    pr = stage(["ref", "--out", out2, "--work", work2, "--case", "TGV16", "--toy-base", "0"] + TOY, env, expect=2)
    assert "bit-exactly" in pr.stderr or "stored reference already" in pr.stderr or "REFUSED" in pr.stderr, pr.stderr
    print("(3) reference: toy base to c 12, last stored state reproduced bit-exactly, extension to 24 on the grid, "
          "own error at T rel l2 %.3g; tampered base refused (%s)" % (o["rel_l2"], pr.stderr.strip()[-90:]))


def test_arms(nd, sha):
    env = {"HFA_TEST_OPTS": FORCE}
    stage(["arms", "--out", OUT, "--work", WORK, "--case", "TGV16", "--arm", "plain_halves", "--Ns", "6,4"] + TOY, env,
          expect=None if False else 0)
    stage(["arms", "--out", OUT, "--work", WORK, "--case", "TGV16", "--arm", "nn2_halves", "--Ns", "6,4", "--net", nd,
           "--expect-sha", sha] + TOY, env)
    import hfa as H
    rows = []
    for aid in ("plain_halves", "nn2_halves__w" + sha[:8]):
        for N in (6, 4):
            p = H.run_path(OUT, aid, "TGV16", N)
            assert os.path.exists(p), p
            rows.append(json.load(open(p)))
    nfb = npc = nrej = 0
    for r in rows:
        so = r["scheme_options"]
        assert so["fallback_schedule"] == "halves" and so["warm_start"] == "off", so
        assert so["substep_net"] == ("on" if r["arm"] == "nn2_halves" else "off"), so
        assert r["x64"] is True and r["N"] in (6, 4) and r["arm_id"]
        assert r["cfl_series"] and all(len(x) == 2 for x in r["cfl_series"])
        if not r["completed"]:
            assert r["broke_reason"], r
            continue
        assert r["Nt"] == r["N"] and math.isfinite(r["err_T_rel_l2"]) and "24" in r["errors_rel_l2"], r["errors_rel_l2"]
        sd = r["steps_detail"]
        assert len(sd) == r["N"] - 3, (len(sd), r["N"])
        for s in sd:
            assert s["attempts"], s
            if s["fell_back"]:
                nfb += 1
                last = s["attempts"][-1]["passes"][-1]
                assert last.get("reject") or s["attempts"][-1].get("reason"), last
                if "rate_tested" in last:
                    nrej += 1
                top = sorted([p for p in s["pieces"] if p["ok"]], key=lambda p: p["t0"])
                assert abs(sum(p["h"] for p in top) - s["dt"]) <= 1e-12 * s["dt"], top
                assert all(p.get("schedule") == "halves" for p in s["pieces"])
                assert not any(k in p for p in s["pieces"] for k in H.PIECE_ARRAYS)
                npc += len(s["pieces"])
                nnet = sum(int(p.get("n_net", 0)) for p in s["pieces"])
                if r["arm"] == "plain_halves":
                    assert nnet == 0
        nn = sum(v for k, v in (r["ledger"] or {}).items() if k.startswith("nn["))
        if r["arm"] == "plain_halves":
            assert nn == 0
    assert nfb > 0 and npc >= 2 * nfb and nrej > 0, (nfb, npc, nrej)
    # resume skips; a wrong sha refuses
    stage(["arms", "--out", OUT, "--work", WORK, "--case", "TGV16", "--arm", "plain_halves", "--Ns", "6,4"] + TOY, env)
    stage(["arms", "--out", OUT, "--work", WORK, "--case", "TGV16", "--arm", "nn2_halves", "--Ns", "6", "--net", nd,
           "--expect-sha", "0" * 64] + TOY, env, expect=2)
    print("(4) arms: %d rows (completed %s); %d fallback steps, %d pieces, %d rejecting passes with their rate; halves "
          "pieces chain to dt; no net in the plain arm; resume skips; a wrong sha refuses" % (
              len(rows), [r["completed"] for r in rows], nfb, npc, nrej))
    return rows


def test_ark3():
    stage(["ark3", "--out", OUT, "--work", WORK, "--case", "TGV16", "--allow-ark3", "--nmax", "96"] + TOY)
    import hfa as H
    ms = [json.load(open(p)) for p in glob.glob(os.path.join(OUT, "json", H.CAMPAIGN, "match", "*", "*.json"))]
    eqdt = glob.glob(os.path.join(OUT, "json", H.CAMPAIGN, "ark3", "TGV16", "N0000[46].json"))
    assert len(eqdt) == 2, eqdt
    assert ms, "no match records"
    for m in ms:
        if m.get("N_star_minus_1"):
            assert m["err_N_star"] <= m["e_target"], m
            assert m.get("broke_N_star_minus_1") or m["err_N_star_minus_1"] > m["e_target"], m
    stage(["ark3", "--out", OUT, "--work", WORK, "--case", "TGV16"] + TOY, expect=2)    # the gate
    print("(5) ARK3: equal-dt rows N 6 / 4; %d exact matches: %s; the gate refuses without --allow-ark3" % (
        len(ms), [m["verdict"][:60] for m in ms]))


def write_prices():
    from integrators.tools import cost3d as CO, ledger3d as LG
    keys, dev = set(), None
    for p in glob.glob(os.path.join(OUT, "json", "*", "*", "*", "*.json")):
        if p.endswith((".attempts.json", ".error.json")):
            continue
        r = json.load(open(p))
        if "ledger" not in r:
            continue
        dev = r.get("device") or dev
        keys |= {k for (_c, k), n in CO.counts_of(r).items() if n}
    n = 5 * 16 ** 3
    P = {k: 1e-4 for k in keys if k not in LG.INFO_KEYS}
    P["f"] = 1e-3
    for d in (1, 2, 4, 8):
        P[LG.vkey("axpy", n // d)] = 1e-6 + 1e-9 * (n // d)
    path = LG.price_table_path(PR, "TGV16", 16, dev)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "median_s", "gpu"])
        w.writeheader()
        for k, v in sorted(P.items()):
            w.writerow(dict(key=k, median_s=v, gpu=dev))


def test_report():
    import hfa as H
    write_prices()
    # a NaN row beside the real ones (a broken run as recorded)
    src = H.run_path(OUT, "plain_halves", "TGV16", 6)
    j = json.load(open(src))
    j.update(N=5, completed=False, status="failed_run", err_T_rel_l2=float("nan"), broke_reason="test NaN row",
             steps_detail=[], finite_end=False)
    H.wjson(H.run_path(OUT, "plain_halves", "TGV16", 5), j)
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "hfa_report.py"), "--out", OUT, "--price-root", PR],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    for f in ("csv/hfa_runs.csv", "csv/hfa_steps.csv", "csv/hfa_passes.csv", "csv/hfa_equal_error.csv",
              "md/HFA_RESULTS.md", "png/%s/CAPTIONS.md" % H.CAMPAIGN, "png/%s/cost_vs_error_TGV16.png" % H.CAMPAIGN):
        assert os.path.isfile(os.path.join(OUT, f)), f
    runs = list(csv.DictReader(open(os.path.join(OUT, "csv", "hfa_runs.csv"), encoding="utf-8")))
    assert all(r["cost_status"] == "ok" for r in runs), [r["cost_status"] for r in runs]
    md = open(os.path.join(OUT, "md", "HFA_RESULTS.md"), encoding="utf-8").read()
    assert "$" not in md and "Consistency check failures" not in md
    print("(6) report: %d runs priced (counts x unit prices), checks pass, csv / md / png + CAPTIONS.md; NaN row ok" %
          len(runs))


def test_stamp():
    import hfa_stamp as ST
    assert ST.main(["--check"]) == 0
    print("(7) hfa.slurm sha gates match the files")


if __name__ == "__main__":
    only = sys.argv[1:]
    try:
        test_plan()
        test_search()
        if not only or "jax" in only:
            nd, sha = toy_net()
            test_ref()
            test_arms(nd, sha)
            test_ark3()
            test_report()
        test_stamp()
        print("ALL TESTS PASSED")
    finally:
        shutil.rmtree(("\\\\?\\" + os.path.abspath(TMP)) if os.name == "nt" else TMP, ignore_errors=True)
        print("deleted test artefacts: %s (exists after cleanup: %s)" % (TMP, os.path.exists(TMP)))
