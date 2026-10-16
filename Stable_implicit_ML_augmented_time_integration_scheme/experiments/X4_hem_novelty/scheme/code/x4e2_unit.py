"""Unit checks of x4s_eform_v2.py (+wfacc), fake runner, no jax (Opus judge 2026-10-16).
U1 ramp step: 3 residual evaluations, post_step(ramp=True) -> no measurement, no rec['wform'].
U2 march step: 4 evaluations, post_step -> exactly ONE measurement, on the LAST evaluation's (self, u, F, out);
   G_E_equals_stop_rule_last True when the measured G_E equals G_norms_true[-1].
U3 march step with no counted evaluation -> 'unavailable', no measurement.
U4 a measurement exception is fail-soft (recorded, the cell goes on).
U5 KEEP_RAMP not extended under +wfacc; extended under +wform (v1 behaviour kept).
U6 +wform (v1 path) measures at every evaluation, unchanged.
U7 +wform with +wfacc refused.
U8 the reference is cleared after post_step (no state carried into the next step).
    python x4e2_unit.py   -> prints PASS n/n, exit 0
"""
import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SETF = os.path.join(HERE, "..", "..", "..", "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")


def load_mod():
    spec = importlib.util.spec_from_file_location("x4s_eform_v2_t%d" % load_mod.n, os.path.join(HERE, "x4s_eform_v2.py"))
    load_mod.n += 1
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


load_mod.n = 0


def fake_runner():
    d = json.load(open(SETF))
    poles = [complex(a, b) for a, b in d["poles"]]
    W8 = types.SimpleNamespace(ECO=tuple(d["E"]), PCO=d["P"], WN=d["Wn"], WNM1=d["Wnm1"], WNP1=d["Wnp1"], WD=d["Wd"])

    class StepR:
        def geval_cat(self, u, F):
            return ("G(%s)" % u, {"N": "N(%s)" % u, "Nd": "Nd(%s)" % u})

    R = types.SimpleNamespace(W8=W8, StepR=StepR)
    O = types.SimpleNamespace(load_set=lambda s: (d, poles), CUR={"set": "pe_pfloor"})
    R31 = types.SimpleNamespace(F=types.SimpleNamespace(R=R), O=O, KEEP_RAMP=("j", "status"))
    R31.post_calls = []
    R31.run_one_step = lambda S, cx, hist, dt, mem, e_hist, j, M: ("u", j)
    R31.post_step = lambda S, st, rec, fam, ramp=False: R31.post_calls.append(ramp) or "post"
    return R31, StepR


def main():
    ok, n = 0, 0

    def check(name, cond):
        nonlocal ok, n
        n += 1
        ok += bool(cond)
        print("%s %s" % ("PASS" if cond else "FAIL", name))

    # ---- +wfacc
    m = load_mod()
    R31, StepR = fake_runner()
    calls = []

    def fake_measure(R31_, st, u, Fv, out):
        calls.append((st, u, Fv, out))
        return {"k": 0, "G_E": 2.5, "G_W": 1e-9, "G_W_over_u": 1e-9, "identity_rel": 1e-12, "solve_rel_max": 1e-12}
    m._measure = fake_measure
    info = m.install(R31, ["e36", "wfacc"])
    check("U0 install reports the wfacc mode", info["wform"]["mode"].startswith("wfacc"))
    check("U5 KEEP_RAMP not extended under +wfacc", "wform" not in R31.KEEP_RAMP)
    st = StepR()
    S = {"cap": {"mh": "MH"}}
    # U1 ramp step
    R31.run_one_step(S, None, {}, 1.0, {}, [], 1, 10)
    for u in ("r0", "r1", "r2"):
        R31.F.R.StepR.geval_cat(st, u, "F")
    rec = {"G_norms_true": [1.0, 0.1, 0.01]}
    R31.post_step(S, st, rec, "H", ramp=True)
    check("U1 ramp: no measurement, no record", calls == [] and "wform" not in rec and R31.post_calls == [True])
    check("U8 reference cleared after a ramp post_step", m.WF["last"] is None)
    # U2 march step
    R31.run_one_step(S, None, {}, 1.0, {}, [], 2, 10)
    for u in ("m0", "m1", "m2", "m3"):
        R31.F.R.StepR.geval_cat(st, u, "F%s" % u)
    rec = {"G_norms_true": [3.0, 0.3, 0.03, 2.5], "s_hat_final": 1e-7, "e_raw_final": 3e-5, "stop_fired": "E1"}
    R31.post_step(S, st, rec, "H")
    check("U2 march: one measurement", len(calls) == 1)
    check("U2 on the LAST evaluation", calls and calls[0][1] == "m3" and calls[0][2] == "Fm3"
          and calls[0][3][0] == "G(m3)" and calls[0][0] is st)
    w = rec.get("wform", {})
    check("U2 record fields", w.get("at_last_eval", {}).get("G_W") == 1e-9 and w.get("G_E_equals_stop_rule_last") is True
          and w.get("s_hat_final") == 1e-7 and w.get("e_raw_final") == 3e-5 and w.get("stop_fired") == "E1"
          and len(w.get("evals", [])) == 1 and "t_wform_s" in w)
    rec2 = {"G_norms_true": [3.0, 2.4]}
    R31.run_one_step(S, None, {}, 1.0, {}, [], 3, 10)
    R31.F.R.StepR.geval_cat(st, "z", "F")
    R31.post_step(S, st, rec2, "H")
    check("U2b mismatch with the stop rule's last |G| is flagged", rec2["wform"]["G_E_equals_stop_rule_last"] is False)
    check("U8 reference cleared after a march post_step", m.WF["last"] is None)
    # U3 no evaluation
    n0 = len(calls)
    R31.run_one_step(S, None, {}, 1.0, {}, [], 4, 10)
    rec3 = {"G_norms_true": []}
    R31.post_step(S, st, rec3, "H")
    check("U3 no evaluation -> unavailable, no measurement",
          len(calls) == n0 and "unavailable" in rec3["wform"]["evals"][0])

    # U4 fail-soft
    def boom(*a):
        raise RuntimeError("solver blew up")
    m._measure = boom
    R31.run_one_step(S, None, {}, 1.0, {}, [], 5, 10)
    R31.F.R.StepR.geval_cat(st, "q", "F")
    rec4 = {"G_norms_true": [1.0]}
    out = R31.post_step(S, st, rec4, "H")
    check("U4 exception is recorded, post_step returns", out == "post"
          and "RuntimeError" in rec4["wform"]["evals"][0]["unavailable"])

    # ---- +wform (v1 path) in the v2 module
    m1 = load_mod()
    R31b, StepRb = fake_runner()
    calls1 = []
    m1._measure = lambda R31_, st, u, Fv, out: calls1.append(u) or {"k": len(calls1), "G_E": 1.0}
    m1.install(R31b, ["e36", "wform"])
    check("U5 KEEP_RAMP extended under +wform", "wform" in R31b.KEEP_RAMP)
    stb = StepRb()
    R31b.run_one_step({"cap": {"mh": 1}}, None, {}, 1.0, {}, [], 2, 10)
    for u in ("a", "b", "c"):
        R31b.F.R.StepR.geval_cat(stb, u, "F")
    recb = {"G_norms_true": [1.0, 0.5, 0.2]}
    R31b.post_step({}, stb, recb, "H")
    check("U6 +wform measures every evaluation (v1)", calls1 == ["a", "b", "c"] and len(recb["wform"]["evals"]) == 3)

    # U7 refusal
    m2 = load_mod()
    R31c, _ = fake_runner()
    try:
        m2.install(R31c, ["wform", "wfacc"])
        refused = False
    except AssertionError:
        refused = True
    check("U7 +wform with +wfacc refused", refused)
    print("x4e2_unit: %s %d/%d" % ("PASS" if ok == n else "FAIL", ok, n))
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
