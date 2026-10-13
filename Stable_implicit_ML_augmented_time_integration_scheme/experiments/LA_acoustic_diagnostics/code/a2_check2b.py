"""L-A2 v1.2 section 2b unit / identity checks (small, quick; 16^3 kappa x8, first ramp step of the CFL-2 march).
  C1 rebuild-off identity: arm 'XR' with the rebuild forced OFF reproduces arm 'X' bitwise (same u, same inner its, n_f);
     likewise 'HR' (rebuild off) == 'H'.  Proves the 2b arms differ from the section 2 arms by the rebuild only.
  C2 rebuild-on wiring: at every pass the refreshed FD chord product equals the exact JVP at the refreshed point to FD
     accuracy (~1e-7), the kept space is empty at every solve, and n_refresh == passes.  (The probe's own chord
     products add 1 f per pass (one FD product) to n_f in the C2 runs; they are diagnostics, not part of the arm.)
Usage: python a2_check2b.py -> results/A2/checks_2b.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_march as M  # noqa: E402
import a1_lib as AL  # noqa: E402

ST, S8, S6 = M.ST, M.S8, M.S6


def main():
    F_ = M.install_rules()
    ws = AL.weights("pe_pfloor")
    S = M._e29_state(16, 8)
    ops = AL.JX.make_ops(S)
    cx = ST.Cx(S, ops)
    gas = M.O.Gas(*cx.gas)
    cfl_h, _ = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3)
    M_ = 2.0 / cfl_h
    dt = M_ * S.h_rk3
    K, sizes = M.ramp_sizes(M_, dt)
    u0 = S.u
    f0 = ops._f(u0)
    e = S8.EPS_C * (1.0 + S6.f_(S6._n2(u0))) / S6.f_(S6._n2(f0))
    Jf0 = (ops._f(u0 + e * f0) - f0) / e
    h = sizes[0]
    hist = {"un1": u0 - h * f0, "fn1": f0 - h * Jf0, "un": u0, "fn": f0, "Jfn": Jf0}
    out = {"N": 16, "cfl": 2, "M": M_, "ramp_size_over_dt": h / dt}
    res = {}
    for tag, arm, rb in (("X", "X", False), ("XR_off", "XR", False), ("XR_on", "XR", True),
                         ("H", "H", False), ("HR_off", "HR", False), ("HR_on", "HR", True)):
        probe = {}
        u, fu, q, info = M.run_step(cx, hist, h, ws, arm, gas, F_, rebuild=rb, probe=probe)
        res[tag] = (np.asarray(u), info, probe)
        print(tag, info["stop"], "passes", info["passes"], "inner", info["inner_its"], "n_f", info["n_f"],
              "n_refresh", info["n_refresh"], "chord err", ["%.1e" % x for x in probe.get("chord_rel_err", [])], flush=True)
    for a, b in (("X", "XR_off"), ("H", "HR_off")):
        ua, ia, _ = res[a]
        ub, ib, _ = res[b]
        out["C1_%s_vs_%s" % (b, a)] = {"bitwise_u": bool(np.array_equal(ua, ub)), "inner_equal": ia["inner_its"] == ib["inner_its"],
                                       "n_f_equal": ia["n_f"] == ib["n_f"]}
    for t in ("XR_on", "HR_on"):
        u, info, probe = res[t]
        ce = probe.get("chord_rel_err", [])
        out["C2_" + t] = {"passes": info["passes"], "n_refresh": info["n_refresh"], "refresh_eq_passes": info["n_refresh"] == info["passes"],
                          "kept_empty_at_every_solve": all(k == 0 for k in probe.get("kept_at_solve", [])),
                          "chord_rel_err_max": max(ce) if ce else None, "chord_ok": bool(ce and max(ce) < 1e-5),
                          "inner_its": info["inner_its"], "n_f": info["n_f"], "stop": info["stop"]}
        base = res[t.replace("R_on", "")][1]
        out["C2_" + t]["frozen_same_step"] = {"passes": base["passes"], "inner_its": base["inner_its"], "n_f": base["n_f"]}
    out["PASS"] = bool(all(v["bitwise_u"] and v["inner_equal"] and v["n_f_equal"] for k, v in out.items() if k.startswith("C1"))
                       and all(v["refresh_eq_passes"] and v["kept_empty_at_every_solve"] and v["chord_ok"]
                               for k, v in out.items() if k.startswith("C2")))
    os.makedirs(os.path.join(M.OUT), exist_ok=True)
    json.dump(AL.jsonable(out), open(os.path.join(M.OUT, "checks_2b.json"), "w"), indent=1)
    print(json.dumps(AL.jsonable(out), indent=1), flush=True)


if __name__ == "__main__":
    main()
