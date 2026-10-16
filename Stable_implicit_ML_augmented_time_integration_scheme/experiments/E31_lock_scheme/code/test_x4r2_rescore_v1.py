"""Regression test for the c-rounding checkpoint drop (INCIDENT_LOG 2026-10-16) and its offline rescore v1.

No jax, laptop or login node:  python test_x4r2_rescore_v1.py   (or pytest).
1. The production v2 arithmetic (x4_re31_v2: half2 start, S.t = t0 + dt, t += dt, c = round((t - t0)/h, 9)) with the
   H1_128 step unit / start time recovered bit-exactly from the round-1 entries gives c = 8999.999999999 at the
   RHEMP|H1_128|x450|base window end (and nowhere else among the queued X4R2 cells' planned paths).
2. OLD code drops it: e31_run_x4r2.ref_path(case, c) returns None although h4_009000.npy exists.
3. FIX: x4r2_rescore_v1 classifies it as dropped_by_rounding at unit 9000, the runner's ref_path finds the reference
   at the integer unit, and the saved-state file name (mtok) is u_9000.npy.
4. The real round-1 entry RHEM|H1_128|x450|base is flagged (window end, unit 9000) and no other RHEM entry is.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["E31_LANE"] = "R"
import e31_run_x4r2 as R31  # noqa: E402  (no jax at import)
import x4r2_rescore_v1 as RS  # noqa: E402

H = {"H1_128": 2.802058165838502e-06, "HOT_64": 3.2304790146553213e-08, "HOT_128": 8.076197536638303e-09,
     "Q1a_128": 2.3096753100284842e-05}
T0 = {"H1_128": 1.1000020124797114, "HOT_64": 0.0, "HOT_128": 0.0, "Q1a_128": 0.6000003901903609}
CELLS = [("HOT_64", 200, 4), ("H1_128", 2600, 3), ("HOT_64", 500, 31), ("HOT_64", 1000, 31), ("H1_128", 450, 20),
         ("H1_128", 1000, 13), ("H1_128", 1500, 9), ("H1_128", 2600, 5), ("H1_128", 3000, 4), ("Q1a_128", 300, 9),
         ("Q1a_128", 540, 7), ("HOT_64", 2000, 31), ("HOT_64", 2450, 31), ("HOT_64", 3000, 31), ("HOT_128", 2450, 31)]


def v2_regular_cs(case, M, nint):
    h, t0 = H[case], T0[case]
    dt = M * h
    t_end = t0 + nint * M * h
    t, out = t0 + dt, []
    while t < t_end - 0.5 * dt:
        t = t + dt
        out.append(round((t - t0) / h, 9))
    return out


def test_round1_arithmetic_reproduced():
    p = os.path.join(R31.ENT, "RHEM__H1_128__x450__base.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))["row"]
    h, t0 = H["H1_128"], T0["H1_128"]
    dt = r["M"] * h
    assert dt == r["dt"]
    t = t0 + dt
    for k, s in enumerate(r["steps"]):
        if k:
            t = t + dt
        assert t == s["t"] and round((t - t0) / h, 9) == s["c"], (k, t, s)


def test_planned_paths_only_h1_450_end():
    lost = []
    for case, M, nint in CELLS:
        cs = v2_regular_cs(case, M, nint)
        assert len(cs) == nint - 1
        for c in cs:
            if not RS.runner_accepts(c) and RS.unit_of(c) is not None:
                lost.append((case, M, c, RS.unit_of(c)))
    assert lost == [("H1_128", 450, 8999.999999999, 9000)], lost


def test_old_ref_path_drops_fix_recovers():
    c = v2_regular_cs("H1_128", 450, 20)[-1]
    assert c == 8999.999999999
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "H1_128"))
        open(os.path.join(d, "H1_128", "h4_009000.npy"), "wb").close()
        old_refs, old_recon = R31.refs, R31.RUN["recon"]
        R31.refs = lambda: {"H1_128": {"dir": d, "key": "H1_128", "recon": "UPWIND5"}}
        R31.RUN["recon"] = "UPWIND5"
        try:
            assert R31.ref_path("H1_128", c) is None                     # OLD: dropped silently
            u = RS.unit_of(c)
            assert u == 9000
            assert R31.ref_path("H1_128", float(u)).endswith("h4_009000.npy")   # FIX: integer unit
        finally:
            R31.refs, R31.RUN["recon"] = old_refs, old_recon
    assert R31.mtok(c) == "9000"                                         # the saved state is u_9000.npy
    rec = {"entry_id": "RHEMP|H1_128|x450|base", "row": {"M": 450, "status": "ok", "halvings": [], "steps":
           [{"j": 1, "c": 225.0, "start": "half2", "err": None}, {"j": 2, "c": 450.0, "start": "half2", "err": 1.0}]
           + [{"j": 2 + k, "c": c_, "err": 1.0} for k, c_ in enumerate(v2_regular_cs("H1_128", 450, 20), 1)]}}
    rec["row"]["steps"][-1]["err"] = None
    cl = RS.classify_entry(rec)
    assert [d["class"] for d in cl] == ["no_state_by_design", "dropped_by_rounding"], cl
    assert cl[-1]["unit"] == 9000 and cl[-1]["window_end"]


def test_real_round1_entries():
    _, files, rows = RS.plan("R", "RHEM*__*")
    if not files:
        return
    got = [(d["entry_id"], d["unit"], d["window_end"]) for d in rows]
    assert got == [("RHEM|H1_128|x450|base", 9000, True)], got


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            f()
            print("PASS", n)
