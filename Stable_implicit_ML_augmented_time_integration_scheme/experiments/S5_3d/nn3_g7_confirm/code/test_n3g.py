"""test_n3g.py -- laptop tests of the 3-D NN3 g7 confirmation job (spec NN3_3D_G7_CONFIRM_spec.md v1).  The REAL modules
(rhem3, ledger3d, nnj, ft3d, cost3d, models3d, nn13_scheme) -- no stub of a production function (L011).

    <jax venv python> -B experiments/S5_3d/nn3_g7_confirm/code/test_n3g.py light     (no jax, no march; seconds)
    <jax venv python> -B experiments/S5_3d/nn3_g7_confirm/code/test_n3g.py stages    (fresh-process stages, 16^3 TGV16)
light: (1) plan = the 27564772 ladders x 2 arms; (2) the estimate records: pins match, per-case counts, the slab refused, a
tampered file refused; (3) ratio / gate / loss arithmetic; (4) decision flips on synthetic records (early, late, floor
ignored, first step skipped, the rejected attempts of a fallback step); (5) aligned passes; (6) the rhem3 option rules
(est 'learned' only under g7, 'ml' still refused under g7, est_shadow needs a learned estimate, est_check >= 0 int);
(7) rhem3._uncounted restores every count it touches; (8) the shadow-inert check; (9) identity vs job 27564772 rows;
(10) the sha gates of n3g.slurm match the files.
stages (each a fresh interpreter, JAX_ENABLE_X64 unset): train on toy records with a toy parent (gate pass and fail),
both arms on TGV16 (learned: shadow on the cold run only, inert, every step's estimate kind and ratio recorded; exact:
unchanged), report on those rows with a toy price table."""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for _d in (SI, HERE, os.path.join(SI, "experiments", "S5_3d", "code"), os.path.join(SI, "experiments", "S5_3d", "nn12_job", "code"),
           os.path.join(SI, "experiments", "S5_3d", "cost_like_1d", "code"),
           os.path.join(SI, "experiments", "S5_3d", "fullT_group_meeting_plots_3d", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)

import n3g as N  # noqa: E402

TMP = tempfile.mkdtemp(prefix="n3g_test_", dir=os.path.join(tempfile.gettempdir(), "claude"))
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append((name, bool(ok), info))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)


# ------------------------------------------------------------------------------------------------ light
def t_plan():
    import nnj as NJ
    P = N.plan()
    want = 2 * (sum(len(NJ.EVAL_M[c]) for c in ("KHr_64", "TGVL_64", "H1_64", "Q1a_64")) + len(N.F.HOT_M))
    check("plan = 27564772 ladders x 2 arms", len(P) == want, "%d cells (want %d)" % (len(P), want))
    check("plan arms", sorted({p[1] for p in P}) == ["exact", "learned"])
    check("fallback default halves", N.FALLBACK == "halves", N.FALLBACK)


def t_records():
    rows, counts = N.load_est_rows(_MAINEXP)
    by = {}
    for c, _M, s, _r in rows:
        by[(c, s)] = by.get((c, s), 0) + 1
    want = {("HOT_64", "train"): 48, ("KHm_64", "train"): 131, ("TGVm_64", "val"): 131,
            ("KHr_64", "heldout"): 131, ("TGVL_64", "heldout"): 131, ("H1_64", "heldout"): 47,
            ("Q1a_64", "heldout"): 61}
    check("records per case (slab excluded)", by == want, json.dumps({"%s/%s" % k: v for k, v in sorted(by.items())}))
    check("no slab row read", not any(c.startswith("SLAB") for c, _M, _s, _r in rows))
    check("no 128^3 row read (64^3 scope)", not any(c.endswith("_128") for c, _M, _s, _r in rows))
    slab = "S5_3d/full_campaign_four_test_cases/run_20261025/json/estimate_data/SLABprm_64_M5.json"
    try:
        N.load_est_rows(_MAINEXP, pins={slab: "0" * 64}, files=[slab])
        check("slab file refused", False)
    except N.Refused as e:
        check("slab file refused", "excluded" in str(e), str(e)[:80])
    rel = N.EST_FILES[0]
    d = os.path.join(TMP, "est")
    os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
    src = json.load(open(os.path.join(_MAINEXP, rel)))
    src["rows"][0]["y"] = float(src["rows"][0]["y"]) + 1e-9
    json.dump(src, open(os.path.join(d, rel), "w"))
    try:
        N.load_est_rows(d, files=[rel])
        check("tampered record refused", False)
    except N.Refused as e:
        check("tampered record refused", "pinned" in str(e), str(e)[:60])


def t_gate():
    st = N.ratio_stats([math.log10(0.6)] * 99 + [math.log10(0.3)])
    check("gate: 99 % >= 0.5, min 0.3 -> pass", N.gate_cell(st), json.dumps(st)[:120])
    st = N.ratio_stats([math.log10(0.6)] * 98 + [math.log10(0.3)] * 2)
    check("gate: 98 % -> fail", not N.gate_cell(st))
    st = N.ratio_stats([0.0] * 200 + [math.log10(0.24)])
    check("gate: one r < 0.25 -> fail", not N.gate_cell(st))
    check("gate: empty cell fails (L026)", not N.gate_cell(N.ratio_stats([])))
    rows = [("A", 1.0, "heldout", {"y": -0.1}), ("A", 1.0, "heldout", {"y": 0.0}), ("B", 2.0, "train", {"y": -0.2})]
    A = N.apriori(rows, [0.5, -0.5, -0.2])          # run-time min(0, y_hat): r = 10^(0 + 0.1), 10^-0.5, 1
    a = [x for x in A if x["case"] == "A"][0]
    check("apriori uses min(0, y_hat)", abs(a["ratio_max"] - 10 ** 0.1) < 1e-12 and abs(a["ratio_min"] - 10 ** -0.5) < 1e-12)
    check("apriori: gate only on held-out", "gate_pass" in a and "gate_pass" not in [x for x in A if x["case"] == "B"][0])
    A2 = N.apriori([("A", 1.0, "heldout", {"y": 0.0})] * 3, [0.0, float("nan"), 0.0])
    check("apriori: a non-finite prediction fails its cell (never read as e = e_bound)",
          A2[0]["n_nonfinite"] == 1 and A2[0]["gate_pass"] is False, json.dumps(A2[0])[:120])
    L = N.asym_loss_np([0.0, -1.0], [-0.5, 0.0], 10.0)  # over by 0.5 (w 1), under by 1 (w 10): (0.25 + 10) / 2
    check("asymmetric loss", abs(L - 5.125) < 1e-12, L)


def _att(e_prev, theta, bounds, stop_at=None, floor_at=None, reason=None):
    ps = []
    for k, b in enumerate(bounds):
        p = {"k": k, "bound": b}
        if stop_at == k:
            p["stop"] = "theta"
        if floor_at == k:
            p["stop"] = "floor"
        ps.append(p)
    return {"attempt": "main", "e_prev": e_prev, "thr": theta * e_prev, "passes": ps, "reason": reason}


def t_flips():
    th = 0.1
    S = [dict(est_used="learned", e_prev_kind="exact_first", e_est=1.0, e_exact_shadow=2.0, attempts=[_att(5.0, th, [1.0, 0.4], 1)]),
         # learned e_prev 1.0, exact 2.0: thr 0.1 vs 0.2; bounds 0.3, 0.15 -> learned stops at k 2 (bound 0.05) but exact at k 1
         dict(est_used="learned", e_prev_kind="learned", e_est=3.0, e_exact_shadow=3.0,
              attempts=[_att(1.0, th, [0.3, 0.15, 0.05], 2)]),
         # learned 3.0, exact 3.0: no flip
         dict(est_used="learned", e_prev_kind="learned", e_est=4.0, e_exact_shadow=1.0,
              attempts=[_att(3.0, th, [0.5, 0.2], 1)]),
         # learned 4.0 vs exact 1.0: thr 0.4 vs 0.1; bound 0.3 stops learned at k 0, exact would not -> early
         dict(est_used="learned", e_prev_kind="learned", e_est=1.0, e_exact_shadow=1.0,
              attempts=[_att(4.0, th, [0.3], 0)]),
         # a floor stop never flips; neither does a pass whose floor test held (floor_ok, record only)
         dict(est_used="learned", e_prev_kind="learned", e_est=1.0, e_exact_shadow=1.0,
              attempts=[_att(1.0, th, [0.5], floor_at=0)]),
         # a fallback step (e_est None) whose rejected attempt would have stopped with the exact estimate (2x larger)
         dict(est_used=None, e_prev_kind="learned", e_est=None, e_exact_shadow=None, substep_fallback=True,
              attempts=[_att(0.5, th, [0.09, 0.08, 0.2], None, reason="rate_gt1")])]
    S[4]["e_exact_shadow"] = 2.0                         # the next step's exact e_prev = 2 * learned 1.0
    f = N.decision_flips(S)
    S2 = [dict(S[0]), dict(est_used="learned", e_prev_kind="learned", e_est=1.0, e_exact_shadow=1.0,
                           attempts=[_att(5.0, th, [0.3], 0)])]
    S2[1]["attempts"][0]["passes"][0]["floor_ok"] = True   # learned thr 0.5 stops, exact thr 0.2 would not: but the
    check("flips: a pass with floor_ok never flips", N.decision_flips(S2)["n_flips"] == 0)   # floor held
    kinds = [(x["step"], x["kind"], x["k"]) for x in f["flips"]]
    check("flips: late (step 1, k 1), early (step 3, k 0), fallback late (step 5, k 0)",
          kinds == [(1, "late", 1), (3, "early", 0), (5, "late", 0)], json.dumps(kinds))
    check("flips: first step not compared", f["n_steps_compared"] == 5, f["n_steps_compared"])


def t_aligned():
    a = {"passes_per_step": [1, 2, 3], "steps_log": [{"t": 1.0}, {"t": 2.0}, {"t": 3.0}]}
    b = {"passes_per_step": [1, 3, 2], "steps_log": [{"t": 1.0}, {"t": 2.0}, {"t": 3.0}]}
    r = N.aligned_passes(a, b)
    check("aligned passes", r["aligned"] and r["steps_fewer_passes"] == 1 and r["steps_more_passes"] == 1, json.dumps(r))
    b["steps_log"][2]["t"] = 3.5
    check("unaligned times", N.aligned_passes(a, b)["aligned"] is False)


def t_options():
    from integrators.scheme import rhem3 as R3
    cases = [(dict(rules="g7", est="ml", est_net=object()), "g7 + ml refused"),
             (dict(rules="3d", est="learned", est_net=object()), "learned outside g7 refused"),
             (dict(rules="g7", est="exact", est_shadow="on"), "shadow without a learned estimate refused"),
             (dict(rules="g7", est="learned"), "learned without a net refused"),
             (dict(rules="g7", est="learned", est_net=object(), est_check=-1), "est_check < 0 refused"),
             (dict(rules="g7", est="learned", est_net=object(), est_check=1.5), "est_check float refused")]
    for kw, nm in cases:
        net = kw.pop("est_net", None)
        try:
            R3.RHEM3(None, est_net=net, **kw)
            check(nm, False, "constructed")
        except AssertionError as e:
            check(nm, True, str(e)[:70])
        except Exception as e:                           # noqa: BLE001
            check(nm, False, "%s (not the option assert)" % type(e).__name__)
    # the accepted value passes the option asserts (it then fails later on prob=None: not an AssertionError)
    try:
        R3.RHEM3(None, est_net=object(), rules="g7", est="learned", est_check=0, est_shadow="on")
        ok = False
    except AssertionError as e:
        ok, msg = False, str(e)
    except Exception:                                    # noqa: BLE001
        ok = True
    check("g7 + learned + est_check 0 + shadow accepted by the option rules", ok)
    check("defaults unchanged", R3.OPTIONS["est"] == "exact" and R3.OPTIONS["est_check"] == 32 and
          R3.OPTIONS["est_shadow"] == "off" and R3.RULES_G7["est"] == "exact")


def t_uncounted():
    from integrators.scheme import rhem3 as R3
    from integrators.tools import ledger3d as LG
    s = types.SimpleNamespace()
    s.led, s.cnt = LG.Ledger(), R3.Counters3()
    s.audit = {"est": {k: 1 for k in R3.AUDIT_KEYS}}
    s._audit_snap = lambda: {r: dict(d) for r, d in s.audit.items()}
    s.prob_raw = types.SimpleNamespace(solves=[{"vcycles": 3}])
    s.timer = LG.SyncTimer(True)
    s.timer.t, s.timer.n = {"f": 1.0}, {"f": 1}
    s._ws, s._nest = {("a",): 1}, 7
    s.led.charge("f", 2)
    s.cnt.d["n_actions"] = 5
    s.cnt.vcyc.append(("r", 4))
    before = (dict(s.led.counts), dict(s.cnt.d), list(s.cnt.vcyc), json.dumps(s.audit), list(s.prob_raw.solves),
              dict(s.timer.t), dict(s.timer.n), dict(s._ws), s._nest)
    with R3.RHEM3._uncounted(s):
        s.led.charge("f", 3)
        with s.led.component("einv"):
            s.led.charge("solve_r", 1)
        s.cnt.d["n_actions"] += 1
        s.cnt.d["n_new_key"] = 1
        s.cnt.vcyc.append(("c", 9))
        s.audit["est"]["actions"] += 1
        s.audit["new_role"] = {"actions": 1}
        s.prob_raw.solves.append({"vcycles": 9})
        s.timer.t["solve_r"] = 2.0
        s.timer.n["f"] = 2
        s._ws[("b",)] = 2
        s._nest += 1
    after = (dict(s.led.counts), dict(s.cnt.d), list(s.cnt.vcyc), json.dumps(s.audit), list(s.prob_raw.solves),
             dict(s.timer.t), dict(s.timer.n), dict(s._ws), s._nest)
    check("_uncounted restores ledger / counters / cycles / audit / solves / timer / warm store / nest", before == after)
    try:
        with R3.RHEM3._uncounted(s):
            s.led.charge("f", 9)
            raise ValueError("inside")
    except ValueError:
        pass
    check("_uncounted restores on an exception", dict(s.led.counts) == before[0])


def t_inert():
    a = dict(ledger={"f": 3}, ledger_by_comp={"main": {"f": 3}}, counters={"n_pass": 4}, passes_per_step=[1, 2],
             e_est=[1e-3, 2e-3], nsubfb=0)
    check("shadow inert: equal runs", N.shadow_inert(a, dict(a)) == [])
    b = dict(a, counters={"n_pass": 4, "n_actions": 1})
    check("shadow inert: a counter differs", N.shadow_inert(a, b) != [])
    check("shadow inert: a missing run fails", N.shadow_inert(None, a) != [])


def t_identity():
    old = os.path.join(TMP, "old")
    os.makedirs(os.path.join(old, "json", "cells", "plain_picard"))
    o = {"counters": {"n_pass": 10, "n_actions": 30, "n_f": 50, "n_subfb": 0}, "err_T_rel_l2": 1e-4}
    json.dump(o, open(os.path.join(old, "json", "cells", "plain_picard", "KHr_64_M2p5.json"), "w"))
    r = {"arm": "exact", "case": "KHr_64", "M": 2.5, "counters": dict(o["counters"]), "err_T_rel_l2": 1e-4}
    check("identity vs 27564772: equal", N.identity_vs_old(r, old)["identical"] is True)
    r["counters"] = dict(o["counters"], n_pass=11)
    check("identity vs 27564772: a count differs", N.identity_vs_old(r, old)["identical"] is False)
    r["counters"]["n_subfb"] = 1
    check("identity: rows with a fallback are not compared", N.identity_vs_old(r, old) is None)
    r2 = dict(r, M=5.0, counters=dict(o["counters"]))
    x = N.identity_vs_old(r2, old)
    check("identity: a missing 27564772 row is a failure (L026)", x["compared"] is False and x["identical"] is False)


def t_stamp():
    import n3g_stamp as ST
    check("n3g.slurm gates = files", ST.main(["--check"]) == 0)


def light():
    for t in (t_plan, t_records, t_gate, t_flips, t_aligned, t_options, t_uncounted, t_inert, t_identity, t_stamp):
        try:
            t()
        except Exception as e:                           # noqa: BLE001
            import traceback
            check(t.__name__, False, "%s: %s\n%s" % (type(e).__name__, e, traceback.format_exc()[-1500:]))


# ------------------------------------------------------------------------------------------------ stages (heavy)
def fresh(args, env_extra=None):
    """one stage in a fresh interpreter (JAX_ENABLE_X64 unset, as in the job)"""
    env = {k: v for k, v in os.environ.items() if k not in ("JAX_ENABLE_X64", "SLURM_JOB_ID")}
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "n3g.py")] + args, env=env, capture_output=True,
                       text=True, cwd=SI)
    return p.returncode, p.stdout + p.stderr


def toy_records(root, held_y):
    """toy estimate records under root/toy/ (one file per split case; 9 features; y given), a pin file, the N3G_TEST_EST
    json; returns its path"""
    import hashlib
    import numpy as np
    rng = np.random.default_rng(0)
    files = []
    for c, y0 in (("HOT_64", -0.1), ("KHm_64", -0.01), ("TGVm_64", -0.01), ("KHr_64", held_y), ("H1_64", held_y)):
        rel = "toy/%s_M1.json" % c
        rows = []
        for _ in range(30):
            f = [float(v) for v in rng.normal(size=9)]
            rows.append({"t": 0.0, "h": 1e-3, "feats": f, "e_sharp": 1.0, "e_bound": 1.0, "npass": 1,
                         "y": float(y0 + 0.001 * rng.normal())})
        p_ = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p_), exist_ok=True)
        json.dump({"case": c, "M": 1.0, "split": "x", "status": "ok", "rows": rows}, open(p_, "w"))
        files.append(rel)
    pins = os.path.join(root, "pins.sha256")
    with open(pins, "w") as fh:
        for rel in files:
            fh.write("%s  %s\n" % (hashlib.sha256(open(os.path.join(root, rel), "rb").read()).hexdigest(), rel))
    tj = os.path.join(root, "test_est.json")
    json.dump({"files": files, "pins": pins}, open(tj, "w"))
    return tj


def toy_parent(d):
    """a toy N3 parent (the models3d MLP), output scaled near 0; manifest with mu / sd (identity standardisation)"""
    import hashlib
    from ml3d import models3d as M3D
    import jax
    net = M3D.build("N3", seed=1, name="learned_estimate")
    net.params = jax.tree_util.tree_map(lambda a: a * 1e-3, net.params)
    M3D.save_net(d, net, dict(kind="N3", arch="mlp", cin=9, cout=1, mu=[0.0] * 9, sd=[1.0] * 9, complete=True))
    return hashlib.sha256(open(os.path.join(d, M3D.WEIGHTS), "rb").read()).hexdigest()


def write_prices(rows, PR):
    """a synthetic price table of TGV16 for the run's device (every counted key priced; axpy at n, n/2, n/4, n/8 linear;
    the net key deliberately NOT priced: the arithmetic override must price it)"""
    import csv
    from integrators.tools import cost3d as CO, ledger3d as LG
    keys = set()
    for r in rows:
        keys |= {k for (_c, k), n in CO.counts_of(r).items() if n}
    dev = rows[0]["device"]
    n = 5 * 16 ** 3
    P = {k: 1e-4 for k in keys if k not in LG.INFO_KEYS and not str(k).startswith("nn[")}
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
    return path


def stages():
    """every stage in a fresh interpreter (JAX_ENABLE_X64 unset, as in the job); 16^3 TGV16 laptop wiring case"""
    out = os.path.join(TMP, "out")
    par = os.path.join(TMP, "parent", "learned_estimate")
    psha = toy_parent(par)
    # (s1) train, gate FAIL: held-out y = +0.5 -> r = 10^(min(0, y_hat) - 0.5) < 0.5 on every step
    out_f = os.path.join(TMP, "out_fail")
    tj = toy_records(os.path.join(TMP, "recf"), 0.5)
    rc, log = fresh(["train", "--out", out_f, "--data-root", os.path.join(TMP, "recf"), "--parent", par,
                     "--expect-parent-sha", psha], {"N3G_TEST_EST": tj})
    gp = os.path.join(out_f, "json", N.CAMPAIGN, N.NET_NAME, "gate.json")
    g = json.load(open(gp)) if os.path.exists(gp) else {}
    check("(s1) train: gate FAIL recorded", rc == 0 and g.get("gate_pass") is False and g.get("complete") is True,
          "rc %d %s" % (rc, log[-800:] if rc else g.get("gate_failed_cells")))
    rc, log = fresh(["run", "--out", out_f, "--case", "TGV16", "--arm", "learned", "--Ms", "4", "--cend", "24",
                     "--repeats", "1"])
    check("(s1) a failed gate refuses the learned arm (exit 2)", rc == 2 and "gate not passed" in log, log[-300:])
    # (s2) train, gate PASS: held-out y = 0 (exact = bound); the run-time min(0, y_hat) can only under-estimate by the
    # net's negative part, which the under-estimate penalty pushes up
    tj = toy_records(os.path.join(TMP, "recp"), 0.0)
    rc, log = fresh(["train", "--out", out, "--data-root", os.path.join(TMP, "recp"), "--parent", par,
                     "--expect-parent-sha", psha], {"N3G_TEST_EST": tj})
    gp = os.path.join(out, "json", N.CAMPAIGN, N.NET_NAME, "gate.json")
    g = json.load(open(gp)) if os.path.exists(gp) else {}
    check("(s2) train: gate PASS, warm-start parent recorded", rc == 0 and g.get("gate_pass") is True and
          g.get("parent_sha256") == psha, "rc %d %s" % (rc, log[-1500:]))
    rc2, log2 = fresh(["train", "--out", out, "--data-root", os.path.join(TMP, "recp"), "--parent", par,
                       "--expect-parent-sha", psha], {"N3G_TEST_EST": tj})
    check("(s2) train resume skips", rc2 == 0 and "done" in log2, log2[-200:])
    rc, log = fresh(["train", "--out", os.path.join(TMP, "o3"), "--data-root", os.path.join(TMP, "recp"), "--parent",
                     par], {"N3G_TEST_EST": tj})
    check("(s2) the ruled parent sha refuses a toy parent", rc == 2, log[-200:])
    # (s3) both arms on TGV16 (M 3, 4; window 24 h_RK3), repeats 1 (cold + one timed run)
    for arm in ("exact", "learned"):
        rc, log = fresh(["run", "--out", out, "--case", "TGV16", "--arm", arm, "--Ms", "3,4", "--cend", "24",
                         "--repeats", "1"])
        check("(s3) run %s" % arm, rc == 0, log[-2500:])
    rows = N.read_cells(out)
    by = {(r["arm"], float(r["M"])): r for r in rows}
    check("(s3) 4 complete rows", len(rows) == 4, sorted(by))
    for (arm, M), r in sorted(by.items()):
        so = r["scheme_options"]
        steps = [s for s in r.get("steps_log") or [] if not s.get("substep_fallback")]
        check("(s3) %s M %g: options" % (arm, M), so["warm_start"] == "off" and so["fallback_schedule"] == "halves" and
              so["substep_net"] == "off" and so["rules"] == "g7" and
              so["est"] == ("learned" if arm == "learned" else "exact"),
              json.dumps({k: so.get(k) for k in ("warm_start", "fallback_schedule", "est", "est_check", "est_shadow")}))
        check("(s3) %s M %g: every step's estimate kind" % (arm, M), bool(steps) and all(
            s.get("est_used") == ("learned" if arm == "learned" else "exact") for s in steps) and all(
            s.get("e_prev_kind") in ("exact_first", "learned" if arm == "learned" else "exact") for s in steps))
        cn = r["counters"]
        led = r.get("ledger") or {}
        nn = sum(v for k, v in led.items() if k.startswith("nn["))
        if arm == "exact":
            check("(s3) exact M %g: no net, no shadow" % M, nn == 0 and cn.get("n_NN", 0) == 0 and
                  all(s.get("e_exact_shadow") is None for s in steps))
            continue
        cold = [s for s in r.get("steps_log_cold") or [] if not s.get("substep_fallback")]
        check("(s3) learned M %g: one net call per accepted step, key nn[learned_estimate], no exact check" % M,
              nn == cn.get("n_NN", 0) == len(steps) and "nn[learned_estimate]" in led and
              cn.get("n_est_check", 0) == 0, (nn, cn.get("n_NN"), len(steps), cn.get("n_est_check")))
        check("(s3) learned M %g: timed run has no shadow, cold run one per step" % M,
              all(s.get("e_exact_shadow") is None for s in steps) and bool(cold) and
              all(math.isfinite(float(s["e_exact_shadow"])) for s in cold))
        check("(s3) learned M %g: shadow inert (cold = timed counts, passes, estimates, end state)" % M,
              r.get("shadow_inert") is True, r.get("shadow_inert_failures"))
        er = r.get("est_ratio") or {}
        check("(s3) learned M %g: online ratio recorded" % M, er.get("n", 0) == len(cold), json.dumps(er)[:200])
        check("(s3) learned M %g: e <= e_bound on every step (e = e_bound 10^min(0, y_hat))" % M,
              all(float(s["e_est"]) <= float(s["e_bound"]) * (1 + 1e-12) for s in steps))
    # L003: on the first accepted step after the start both arms are at the same state: the learned arm's shadow (an
    # uncounted call of the exact formula) must equal the exact arm's own estimate
    ex, le = by.get(("exact", 3.0)), by.get(("learned", 3.0))
    if ex and le:
        e0 = [s for s in ex["steps_log"] if not s.get("substep_fallback")][0]["e_est"]
        s0 = [s for s in le["steps_log_cold"] if not s.get("substep_fallback")][0]["e_exact_shadow"]
        check("(s3) L003: shadow of step 1 = the exact arm's estimate of step 1", abs(float(e0) - float(s0)) <=
              1e-12 * abs(float(e0)), (e0, s0))
    rc, log = fresh(["run", "--out", out, "--case", "TGV16", "--arm", "learned", "--Ms", "3,4", "--cend", "24",
                     "--repeats", "1"])
    check("(s3) run resume skips (no cell rerun)", rc == 0 and " dt " not in log, log[-300:])
    rc, log = fresh(["run", "--out", out, "--case", "TGV16", "--arm", "learned", "--Ms", "5", "--cend", "24",
                     "--repeats", "0"])
    check("(s3) learned with repeats 0 refused", rc == 2, log[-200:])
    # (s3) the main-tree chain modules the run loaded (provenance record): with the ORCD overlay, the ORCD bytes
    ovl = os.environ.get("N3G_TEST_OVERLAY_FILES")
    pv = os.path.join(out, "json", N.CAMPAIGN, "provenance", "run__TGV16__exact.json")
    if os.path.isfile(pv):
        mods = json.load(open(pv))["modules"]
        e17 = [m for m in mods if m["path"].replace("\\", "/").endswith("E17_tgv_linear_weights/code/e17_gpu.py")]
        check("(s3) provenance lists the E31 chain (e17_gpu loaded)", bool(e17), len(mods))
        if ovl and e17:
            import hashlib
            want = hashlib.sha256(open(os.path.join(ovl, "experiments", "E17_tgv_linear_weights", "code", "e17_gpu.py"),
                                       "rb").read()).hexdigest()
            check("(s3) overlay: the loaded e17_gpu.py is the ORCD file", e17[0]["sha256"] == want, e17[0]["path"])
    # (s4) report with a toy price table and toy job-27564772 rows (the exact rows' own counts: identical)
    PR = os.path.join(TMP, "prices")
    write_prices(rows, PR)
    old = os.path.join(TMP, "old27564772")
    os.makedirs(os.path.join(old, "json", "cells", "plain_picard"))
    for r in rows:
        if r["arm"] == "exact":
            json.dump({"counters": r["counters"], "err_T_rel_l2": r["err_T_rel_l2"]},
                      open(os.path.join(old, "json", "cells", "plain_picard", "TGV16_M%s.json" % N.tag(r["M"])), "w"))
    rc, log = fresh(["report", "--out", out, "--price-root", PR])
    check("(s4) report without --old-fullt refused", rc == 2, log[-200:])
    rc, log = fresh(["report", "--out", out, "--price-root", PR, "--old-fullt", old])
    check("(s4) report", rc == 0 and os.path.isfile(os.path.join(out, "md", "N3G_RESULTS.md")) and
          os.path.isfile(os.path.join(out, "csv", "n3g_pairs.csv")), log[-1500:])
    rp = os.path.join(out, "csv", "n3g_rows.csv")
    if os.path.isfile(rp):
        import csv
        R = list(csv.DictReader(open(rp)))
        check("(s4) every row priced (net at the arithmetic price, one point per call)",
              all(r["cost_status"] == "ok" for r in R) and
              all(float(r["C_nn_arith"]) > 0 for r in R if r["arm"] == "learned"), [r["cost_status"] for r in R])
        check("(s4) cold run = timed run in both arms (determinism control + shadow inert)",
              all(r["cold_equals_timed"] == "True" for r in R), [r["cold_equals_timed"] for r in R])
    # a tampered 27564772 row (one pass more): flagged, rc 1
    q = os.path.join(old, "json", "cells", "plain_picard", "TGV16_M3.json")
    j = json.load(open(q))
    j["counters"] = dict(j["counters"], n_pass=int(j["counters"]["n_pass"]) + 1)
    json.dump(j, open(q, "w"))
    rc, log = fresh(["report", "--out", out, "--price-root", PR, "--old-fullt", old])
    check("(s4) a 27564772 row that differs is flagged (rc 1)", rc == 1 and "not identical" in log, log[-400:])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "light"
    try:
        light() if which == "light" else stages()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        print("== temp folder removed: %s" % TMP)
    bad = [r for r in RESULTS if not r[1]]
    print("== %d checks, %d failed" % (len(RESULTS), len(bad)))
    sys.exit(1 if bad else 0)
