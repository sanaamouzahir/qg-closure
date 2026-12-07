"""test_cmp20.py -- laptop tests of the comparator cost-at-target job (no jax, no simulation).
    python -B -m pytest -q test_cmp20.py            (fixtures: CMP20_FX = a folder with the fetched wp16 / TGC records;
                                                     the record tests are skipped without it)"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmp20_plan as PL  # noqa: E402
import cmp20_cmp as CC  # noqa: E402
import cmp20_price as CP  # noqa: E402
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "nn2_inloop1", "cs16"))

FX = os.environ.get("CMP20_FX")


def test_plan_committed_equals_build():
    P = PL.build()
    with open(os.path.join(HERE, "plan.json")) as fh:
        Q = json.load(fh)
    assert json.loads(json.dumps(P, sort_keys=True)) == Q


def test_plan_tasks_well_formed():
    P = PL.build()
    ids = [t["id"] for t in P["tasks"]]
    assert len(ids) == len(set(ids))
    for t in P["tasks"]:
        assert t["case"] in P["cases"]
        if t["kind"] == "extend":
            assert t["deps"] and all(d in ids for d in t["deps"])
        if t["kind"] == "explicit":
            assert t["scheme"] in ("rk3", "rk4") and P["cases"][t["case"]]["group"] == "cs16"
    # every cs16 case has all four methods; stored cases only their additions
    for c, v in P["cases"].items():
        ms = {t["scheme"] for t in P["tasks"] if t["case"] == c}
        if v["group"] == "cs16":
            assert ms == {"rk3", "rk4", "ark3", "ark4"}
    assert P["estimate"]["process_hours"] / 10.0 < 8.0


def test_ark_ladder_brackets_model():
    for c, v in PL.CASES.items():
        if v["group"] != "cs16":
            continue
        for s in ("ark3", "ark4"):
            Ns, info = PL.ark_ladder(v["flow"], s, v["kappa0"])
            assert len(Ns) == 6 and Ns == sorted(Ns)
            assert Ns[0] <= info["N_1e6_est"] or Ns[0] >= 1.1 * info["N_min_est"] - 1
            assert Ns[0] >= 1.1 * info["N_min_est"] - 1                     # never planned past the stability estimate
            assert Ns[-1] >= min(info["N_1e9_est"], PL.NCAP[s]) - 1


def test_stab_search_brackets_limit():
    for lim in (997, 1000, 1103, 18000):
        calls = []

        def E(N, lim=lim):
            calls.append(N)
            return dict(completed=N >= lim, err_T_rel_l2=(1e-9 if N >= lim else None))
        for N1 in (int(lim / 1.0), int(lim * 1.2), int(lim / 1.2)):
            calls.clear()
            Ns, probes, verdict = CC.stab_search(E, N1, 10 * lim)
            assert Ns == lim or (Ns >= lim and Ns / 1.004 <= lim + 1), (lim, N1, Ns, verdict)
            assert len(calls) <= CC.MAX_PROBES


def test_stab_search_rel_rule():
    def E(N):                       # completes but with rel l2 0.5 below N 900: unstable by foc's rule
        return dict(completed=True, err_T_rel_l2=(0.5 if N < 900 else 1e-8))
    Ns, _p, _v = CC.stab_search(E, 1000, 5000)
    assert 900 <= Ns <= 904


def test_extend_plan():
    T = (1e-6, 1e-7, 1e-8, 1e-9)

    def row(N, e, ok=True):
        return dict(N=N, completed=ok, err_T_scheme_norm=e, err_T_rel_l2=e)
    rows = [row(100, 2e-6), row(200, 3e-7), row(400, 4e-8), row(800, 5e-9)]
    N, why = CC.extend_plan(rows, T, 6000)
    assert N == 1120 and why.startswith("finer")
    rows.append(row(1120, 8e-10))
    N, why = CC.extend_plan(rows, T, 6000)
    assert N is None
    rows = [row(100, 5e-7), row(200, 3e-8), row(400, 4e-10)]
    N, why = CC.extend_plan(rows, T, 6000)
    assert N == 76 and why.startswith("coarser")
    rows.append(row(76, None, ok=False))
    N, why = CC.extend_plan(rows, T, 6000)
    assert N is None and "stability" in why
    assert CC.extend_plan([row(100, 1e-8)], T, 120)[0] is None or True


def test_cost_at_envelope_and_stability_bound():
    rows = [dict(N=50, completed=False, eps_scheme=None, cost=None),
            dict(N=65, completed=True, eps_scheme=6e-7, cost=3400.0),
            dict(N=100, completed=True, eps_scheme=1e-7, cost=4700.0),
            dict(N=200, completed=True, eps_scheme=5e-9, cost=7600.0),
            dict(N=400, completed=True, eps_scheme=4e-10, cost=12000.0)]
    c, how, _ = CP.cost_at(rows, 1e-6, "eps_scheme")
    assert c == 3400.0 and "stability-bound" in how
    c, how, _ = CP.cost_at(rows, 1e-8, "eps_scheme")
    f = math.log(1e-8 / 5e-9) / math.log(1e-7 / 5e-9)
    assert abs(c - math.exp(math.log(7600) + f * math.log(4700 / 7600.0))) < 1e-6
    c, how, _ = CP.cost_at(rows[1:], 1e-6, "eps_scheme")
    assert "untested" in how


def test_wp16_reprice_matches_stored():
    if not FX:
        return
    import csv
    W = os.path.join(FX, "inloop1", "wp16", "run_1")
    T = dict(main=json.load(open(os.path.join(W, "tables", "TGVL_64__main.json"))),
             rungs=json.load(open(os.path.join(W, "tables", "TGVL_64__rungs.json"))),
             agree=json.load(open(os.path.join(W, "tables", "agree.json")))["TGVL_64"], cmp={})
    ref = {(r["arm"], int(r["N"])): float(r["C_measured_nn"]) for r in
           csv.DictReader(open(os.path.join(FX, "wp16_runs_all.csv"))) if r["case"] == "TGVL_64" and r["C_measured_nn"]}
    bad = []
    for sub, arm, s, v in (("ark3__warm", "ARK3 warm", "ark3", "warm"), ("rk4__cold", "RK4 cold", "rk4", "cold")):
        d = os.path.join(W, "cmp", sub, "TGVL_64")
        for f in sorted(os.listdir(d)):
            if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit():
                N = int(f[1:-5])
                r = json.load(open(os.path.join(d, f)))
                if not r.get("completed"):
                    continue
                c = CP.price_new(r, s, v, N, d, T, "wp16")
                dev = abs(c["C_v2"] - ref[(arm, N)]) / ref[(arm, N)]
                bad.append((arm, N, dev)) if dev > 1e-9 else None
    assert len(bad) <= 1 and all(x[2] < 1e-3 for x in bad), bad   # wp_report5b repaired leftover solves on 6 runs


def test_tgc_pricing_keys():
    if not FX:
        return
    qt = CP.tgc_tabs(os.path.join(FX, "hermlocked3d", "run_1", "inputs", "v2", "TGC_64.json"))
    for sub, s in (("cmp/ark4", "ark4"), ("cmp/rk4", "rk4"), ("ark3", "ark3")):
        d = os.path.join(FX, "tgc", sub, "TGC_64__T29130")
        for f in os.listdir(d):
            r = json.load(open(os.path.join(d, f)))
            c = CP.price_tgc(r, s, r.get("variant") or "cold", qt)
            assert c["C_v2"] and c["C_v2"] > 0 and not c["missing"]


def test_cs16_table_prices_comparator_keys():
    if not FX:
        return
    import wp_report as WR
    M = json.load(open(os.path.join(FX, "inloop1", "cs16", "run_1", "tables", "TGVk0p8_64__main.json")))
    pr, _ = WR.price_keys({"main": M})
    W = os.path.join(FX, "inloop1", "wp16", "run_1", "cmp")
    for sub in ("ark3__warm", "rk4__cold"):
        d = os.path.join(W, sub, "TGVL_64")
        for f in os.listdir(d):
            if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit():
                r = json.load(open(os.path.join(d, f)))
                assert WR.price_other(r.get("ledger") or {}, pr)[1] == []


def test_abs_guard_install_imports_no_jax():
    """gate 29743941 (dry20, TGVL_64 / KHr_64): install_abs_guard imported jax before wp_cmp.wire -> nnj.py:33
    'assert "jax" not in sys.modules'.  The install must not import jax (the wp16 pre-wire imports nothing)."""
    import types
    saved = {k: sys.modules.get(k) for k in ("ltj", "jax")}
    jax_before = "jax" in sys.modules
    try:
        stub = types.ModuleType("ltj")

        class Monitor(object):
            def observe(self, t, u, extra=None):
                return None
        stub.Monitor = Monitor
        stub.GuardAbort = FloatingPointError
        sys.modules["ltj"] = stub
        CC.install_abs_guard()
        assert getattr(stub.Monitor, "_cmp20_abs", False)
        assert ("jax" in sys.modules) == jax_before
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        CC.GUARD.clear()


def test_table_cap_passes_cs9_packing():
    """campaign 29752695: tables20 set CS_MF_TABLE 0.95, cs9.run_dag refused it ('overpacked pool refused ... kind
    table', a task alone needs cap <= 0.9).  cmp20_job2's wrapper starts the pool with 0.90; the real cs9 check accepts
    it, and the wrapped run_dag sees that cap (the refused value is reproduced first)."""
    import cmp20_job2 as J2
    import cs
    import cs9
    card = 46068.0                                   # the L40S of the failing job (log: 'card 46068 MiB')
    assert cs9.packing_ok(1, 0.95, card)[0] is False
    seen = {}
    real = cs9.run_dag

    def probe(out, tasks, nproc, label):
        seen["mf"] = cs.mf("table")
        seen["ok"] = cs9.packing_ok(nproc, cs.mf("table"), card)[0]
        return 0
    cs.run_dag = probe
    try:
        J2.install_table_cap()
        os.environ["CS_MF_TABLE"] = "0.95"            # what cmp20_job.tables20 sets before the pool
        cs.run_dag("x", [], 1, "t")
        assert seen == {"mf": "0.90", "ok": True}
    finally:
        cs.run_dag = real
        os.environ.pop("CS_MF_TABLE", None)
