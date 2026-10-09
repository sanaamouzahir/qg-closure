"""E28 T7: 1D marches (T2 protocol, T2's driver imported read-only) for the dissipation-matched candidate.

Protocol = code/t2_march.py run_cell, unchanged: u_{-1} = U0, u_0 = RK3 start over dt, 30 steps of the adopted step
(linear-weight f, exact-L SBDF2 predictor, chord on FD products, GCRO(10) kept space carried across passes, reuse item 2
OFF, E1 + guard |G_k| <= 1e-3 |G0| + ruled fail-safe, caps 10 passes / 100 inner, production tau_in), end time
T = 31 dt, errors vs T2's RK3 reference at steps 10/20/30; ladder CFL (c+|u|) {0.25 .. 32}.
How T7 plugs in (no edit of other streams' files): T7 arms are registered in t2_common.ARMS IN THIS PROCESS ONLY, and the
step class used by t2_march.run_cell is replaced IN THIS PROCESS by Step28T7, whose make_prec builds the T7 forms via
t7_sweep.make (candidate (a) operators, t7_ops) and defers every other form to e28_precond unchanged.
Arms:
  F2            baseline F2 (T2's arm; here with T1's headline tau_S 1e-6, as every T7 baseline)
  F3adk2F2      baseline spec F3 (T2's arm, run here for a same-machine comparison)
  T7F3adAk2F2   ONE change from F3adk2F2: B inside A_lin = candidate (a) at w = 0 (frozen-coefficient J)
  T7F3adAk2F2a  ONE change from T7F3adAk2F2: base F2 -> F2(a) (shifted solves by exact sparse LU, labelled)
  T7F2a         ONE change from T2's F2: L_ac = candidate (a)
Usage: python t7_march.py <state> <arm> [--cfls ...] [--cell-wall 1500]  -> results/T7/march_<ws>/<state>__<arm>.json"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402  (read-only)
import t2_march as TM  # noqa: E402  (read-only)
import e28_precond as P  # noqa: E402
import t7_sweep as TS  # noqa: E402

T7_FORMS = {"T7F3adAk2F2": "F3adA-k2-F2", "T7F3adAk2F2a": "F3adA-k2-F2a", "T7F2a": "F2a"}
for arm, form in T7_FORMS.items():
    TC.ARMS[arm] = (form, {})
TC.ARM_PARENT.update({"T7F3adAk2F2": "F3adk2F2", "T7F3adAk2F2a": "T7F3adAk2F2", "T7F2a": "F2"})
TC.ARM_CHANGE.update({"T7F3adAk2F2": "B inside A_lin = candidate (a) (upwind-5 flux-split, Roe |A|) at w = 0",
                      "T7F3adAk2F2a": "base F2 -> F2(a) inside T7F3adAk2F2",
                      "T7F2a": "F2 with candidate (a) L_ac"})


class Step28T7(P.Step28):
    def make_prec(self, form, **opts):
        if form in T7_FORMS.values():
            return TS.make(self, form)
        if (form == "F3" and opts.get("alin_ac") in ("ad", "dop_ad")) or form in ("F1", "F2"):
            opts = dict(opts, tau_S=TS.TAU_S)          # T1 headline scalar tolerance (1e-6) for the baselines
        return super().make_prec(form, **opts)


TM.P.Step28 = Step28T7                                   # this process only: run_cell instantiates P.Step28

RES = os.path.join(os.path.dirname(HERE), "results", "T7")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state"); ap.add_argument("arm")
    ap.add_argument("--cfls", default=",".join("%g" % c for c in TC.LADDER))
    ap.add_argument("--cell-wall", type=float, default=1500.0)
    a = ap.parse_args()
    ws = P.get_ws()
    st = TC.build_state(a.state)
    d = os.path.join(RES, "march_%s" % ws.name)
    ckdir = os.path.join(d, "ck")
    os.makedirs(ckdir, exist_ok=True)
    fn = os.path.join(d, "%s__%s.json" % (a.state, a.arm))
    res = json.load(open(fn)) if os.path.exists(fn) else {"cells": {}}
    res.update({"doc": __doc__ + "\n\nT2 protocol:\n" + TM.__doc__, "state": a.state, "desc": st["desc"], "arm": a.arm,
                "arm_change": TC.ARM_CHANGE.get(a.arm), "arm_parent": TC.ARM_PARENT.get(a.arm),
                "form_opts": TC.ARMS[a.arm], "ws": ws.name, "N": st["N"], "dx": st["dx"], "kap0": st["kap0"],
                "heat_ratio": st["heat_ratio"], "mach": st["mach"], "smax": st["smax"], "h_rk3": st["h_rk3"],
                "tau_in": st["tau_in"], "cfl_convention": "acoustic CFL = max(c + |u|) dt / dx at U0",
                "why": "E28 T7: does the dissipation-matched L_ac carry the guarded march beyond CFL 12, at what cost/error"})
    refs, _ = TM.load_ref(a.state)
    for cfl in [float(x) for x in a.cfls.split(",")]:
        key = "%g" % cfl
        if key in res["cells"]:
            continue
        t0 = time.time()
        r = TM.run_cell(st, a.arm, cfl, ws, refs, a.cell_wall, ckdir)
        res["cells"][key] = r
        TM.jdump(res, fn)
        TM.log("%s %s CFL %g (M %.2f): %s; err %s; f/step %.1f; passes %.2f; inner/pass %.1f (max %s); capped %d; "
               "%.0f s" % (a.state, a.arm, cfl, r["M"], r["status"], ("%.2e" % r["err_end"]) if r["err_end"] is not None
                           else "-", r["f_per_step"], r["passes_mean"] or -1, r["inner_per_pass_mean"] or -1,
                           r["inner_per_pass_max"], r["capped_steps"], time.time() - t0))


if __name__ == "__main__":
    main()
