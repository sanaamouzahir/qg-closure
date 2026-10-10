"""E28 T8: marches, T2 protocol (t2_march.run_cell, read-only reuse) for T8 arms, optionally with the E25 floor band
mirrored in 1D (t8_arms.Step28T8.run).  Arm syntax: <t8 arm>[+band][+reset], e.g. P, P+band, P+reset, P+reset+band.
Protocol: 1 RK3 start + 30 steps (T = 31 dt), guarded E1 (|G_k| <= 1e-3 |G0|), ruled fail-safe, caps 10 / 100,
production tau_in; error vs T2's RK3 reference.  The step class used by run_cell is replaced IN THIS PROCESS only.
Usage: python t8_march.py <state> <arm> --cfls 4,8 -> results/T8/march_<ws>/<state>__<arm>.json (resumable)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import t2_common as TC, t2_march as TM, e28_precond as P, t8_arms as A8  # noqa
RES = os.path.join(os.path.dirname(HERE), "results", "T8")


class Step28T8Band(A8.Step28T8):
    band_on = True


def step_class(band, reset):
    return type("Step28T8_b%d_r%d" % (band, reset), (A8.Step28T8,), {"band_on": band, "kept_reset": reset})


_cls = TM.classify_step


def classify_step(info):                                 # also record the band outcome of a failed step
    out = _cls(info)
    if out is not None and "band" in info:
        out["band"] = info["band"]
    return out


TM.classify_step = classify_step


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("arm")
    ap.add_argument("--cfls", default="2,4,8"); ap.add_argument("--cell-wall", type=float, default=1500.0)
    a = ap.parse_args(); ws = P.get_ws(); st = TC.build_state(a.state)
    parts = a.arm.split("+")
    base, band, reset = parts[0], "band" in parts[1:], "reset" in parts[1:]
    TC.ARMS[a.arm] = (base, {})
    TM.P.Step28 = step_class(band, reset)
    d = os.path.join(RES, "march_%s" % ws.name); ck = os.path.join(d, "ck"); os.makedirs(ck, exist_ok=True)
    fn = os.path.join(d, "%s__%s.json" % (a.state, a.arm))
    res = json.load(open(fn)) if os.path.exists(fn) else {"cells": {}}
    res.update({"doc": __doc__ + "\n" + A8.__doc__, "state": a.state, "arm": a.arm, "change": A8.ARMS[base][0] + (" + E25 band" if band else "") + (" + kept space reset every pass" if reset else ""),
                "ws": ws.name, "dx": st["dx"], "heat_ratio": st["heat_ratio"], "mach": st["mach"], "h_rk3": st["h_rk3"], "tau_in": st["tau_in"]})
    refs, _ = TM.load_ref(a.state)
    for cfl in [float(x) for x in a.cfls.split(",")]:
        key = "%g" % cfl
        if key in res["cells"]:
            continue
        import t8_ramgate; t8_ramgate.wait()  # coordinator RAM rule: >= 1.5 GB free before each cell
        t0 = time.time()
        r = TM.run_cell(st, a.arm, cfl, ws, refs, a.cell_wall, ck)
        res["cells"][key] = r
        TM.jdump(res, fn)
        TM.log("%s %s CFL %g (M %.1f): %s; err %s; f/step %.1f; wall/step %.1fs; passes %.2f; inner/pass %s" % (
            a.state, a.arm, cfl, r["M"], r["status"], ("%.2e" % r["err_end"]) if r["err_end"] is not None else "-",
            r["f_per_step"], r["wall_per_step_s"], r["passes_mean"] or -1, r["inner_per_pass_mean"]))


if __name__ == "__main__":
    main()
