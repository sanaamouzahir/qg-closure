"""E28 T9 marches, T2 protocol (t2_march.run_cell, read-only reuse) for T9 arms (t9_lib arm syntax).
Protocol: 1 RK3 start + 30 steps (T = 31 dt), guarded E1 (|G_k| <= 1e-3 |G0|), ruled fail-safe, caps 10 passes / 100
inner, production tau_in (3e-2 at rest, 3e-3 flowing) unless +tauX; error at T vs T2's RK3 reference (dt_RK3 / 4).
The weight set comes from E28_WEIGHTS (t9 runs: pe_pfloor).  The step class is replaced IN THIS PROCESS only.
Usage: python t9_march.py <state> <arm> --cfls 2,4,8 [--tag X] -> results/T9/march_<ws>/<state>__<arm>.json (resumable)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import t9_lib as L9  # noqa: E402  (registers T9 arms and counters first)
import t2_common as TC, t2_march as TM, e28_precond as P, t8_arms as A8, t8_march as M8  # noqa: E402,F401
RES = os.path.join(os.path.dirname(HERE), "results", "T9")


def _bind(solver, step):
    solver.step = step
    return solver


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("arm")
    ap.add_argument("--cfls", default="2,4,8"); ap.add_argument("--cell-wall", type=float, default=1500.0)
    ap.add_argument("--why", default="")
    a = ap.parse_args(); ws = P.get_ws(); st = dict(TC.build_state(a.state))
    o = L9.parse(a.arm)
    if o["tau_in"] is not None:
        st["tau_in"] = o["tau_in"]
    TC.ARMS[a.arm] = (a.arm, {})
    TM.P.Step28 = L9.step_class(a.arm)
    if o["exch"]:                                  # diagnostic: exact dense chord solves replace GCRO in this process
        _cls = TM.P.Step28
        _run = _cls.run

        def run_exch(self, *aa, **kk):
            G = P.GCRO
            P.GCRO = lambda *x, **y: _bind(L9.DenseGCRO(*x, **y), self)
            try:
                return _run(self, *aa, **kk)
            finally:
                P.GCRO = G
        _cls.run = run_exch
    d = os.path.join(RES, "march_%s" % ws.name); ck = os.path.join(d, "ck"); os.makedirs(ck, exist_ok=True)
    fn = os.path.join(d, "%s__%s.json" % (a.state, a.arm))
    res = json.load(open(fn)) if os.path.exists(fn) else {"cells": {}}
    res.update({"doc": __doc__ + "\n" + L9.__doc__, "state": a.state, "state_desc": st["desc"], "arm": a.arm,
                "base_change": A8.ARMS[o["base"]][0], "mods": o, "why": a.why,
                "ws": ws.name, "dx": st["dx"], "N": st["N"], "heat_ratio": st["heat_ratio"], "mach": st["mach"],
                "h_rk3": st["h_rk3"], "tau_in": st["tau_in"], "cfl_convention": "(c+|u|) dt / dx, max over cells"})
    refs, _ = TM.load_ref(a.state)
    for cfl in [float(x) for x in a.cfls.split(",")]:
        key = "%g" % cfl
        if key in res["cells"]:
            continue
        import t8_ramgate; t8_ramgate.wait()
        r = TM.run_cell(st, a.arm, cfl, ws, refs, a.cell_wall, ck, truecheck=o["tc"])
        r["stamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        res["cells"][key] = r
        TM.jdump(res, fn)
        TM.log("[T9] %s %s %s CFL %g (M %.1f, dt %.4g): %s; err %s; f/step %.1f; wall/step %.2fs; passes %.2f; inner/pass %s; shifts %s" % (
            ws.name, a.state, a.arm, cfl, r["M"], r["dt"], r["status"], ("%.3e" % r["err_end"]) if r["err_end"] is not None else "-",
            r["f_per_step"], r["wall_per_step_s"], r["passes_mean"] or -1, r["inner_per_pass_mean"], r["counts_total"].get("shift")))


if __name__ == "__main__":
    main()
