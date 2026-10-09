"""E28 T2: reference + comparators (RK3, corrected split) for one state, on the SAME linear-weight f as the arms.
Usage: python t2_comp.py <state> [<state> ...]        (resumable: each part is skipped if already recorded)
Writes results/T2/ref/ref_<state>.npz and results/T2/comp/<state>.json.
Parts (each one is the comparator at the cell end times T = 31 dt_CFL, see t2_common):
  ref       RK3 on f_fast at hb <= min(h_RK3/4, dt(CFL 1/32)) and 2hb in lockstep to the last checkpoint (e_ref by Richardson/7)
  rk3_own   RK3 on the canonical f at h = h_RK3 (last step before each checkpoint shortened to land on it), one run, error + cumulative
            raw f-calls + wall at every checkpoint
  rk3_lad   RK3 at each ladder dt from U0 for 31 steps (errors at 11, 21, 31 steps; finite or not)
  spl_lad   corrected split at each ladder dt (31 steps) when dt <= its acoustic max 0.9 dx/max(c+|u|), else not_run
  spl_own   corrected split at its own max step (acoustic CFL 0.9 recomputed every step), landing on every checkpoint
The weight set does not enter any comparator (recorded anyway).
"""
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402
import t2_comparators as C  # noqa: E402
import e28_precond as P  # noqa: E402


def log(msg):
    line = "%s %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)


def jdump(obj, fn):
    tmp = fn + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    os.replace(tmp, fn)


def strip(r):
    r = dict(r)
    r.pop("u_end", None)
    return r


def run_state(name, max_cfl=None):
    st = TC.build_state(name)
    U0, dx, k0, h = st["U0"], st["dx"], st["kap0"], st["h_rk3"]
    assert np.max(np.abs(P.f_lin(U0, dx, k0) - C.f_lin(U0, dx, k0))) == 0.0, "f differs from the T1 library f"
    tu = TC.t_unit(st)
    ladder = [c for c in TC.LADDER if max_cfl is None or c <= max_cfl]
    mults = sorted({TC.mult_of(c, s_) for c in ladder for s_ in TC.CHECK_STEPS})
    tag = "" if max_cfl is None else "_cfl%g" % max_cfl
    fn = os.path.join(TC.COMPD, "%s%s.json" % (name, tag))
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    res.update({"doc": __doc__, "state": name, "desc": st["desc"], "dx": dx, "N": st["N"], "kap0": k0,
                "heat_ratio": st["heat_ratio"], "mach": st["mach"], "smax": st["smax"], "h_rk3": h, "h_ac": st["h_ac"],
                "h_heat": st["h_heat"], "t_unit": tu, "mults": mults, "ws": P.get_ws().name,
                "fast_vs_canonical_relmax": C.check_fast(U0, dx, k0), "ladder_covered": ladder})
    # ---- reference
    t0 = time.perf_counter()
    ref, meta = C.reference(U0, dx, k0, h, tu, mults, cache=os.path.join(TC.REFD, "ref_%s%s.npz" % (name, tag)), log=log)
    res["ref_meta"] = meta
    refs = {m: ref[m][0] for m in mults}
    log("%s reference ready (%.0f s; hb/h_rk3 %.4f; max e_ref %.2e)" % (name, time.perf_counter() - t0,
                                                                      meta["h_base_over_hrk3"], max(meta["e_ref"].values())))
    jdump(res, fn)
    # ---- RK3 at its own step, one run, checkpoints at every mult
    if "rk3_own" not in res:
        cpt = {m * tu: m for m in mults}
        r = C.run_rk3_own(U0, h, dx, k0, cpt, refs=refs)
        r.update({"h_over_hrk3": 1.0, "acoustic_cfl": h * st["smax"] / dx})
        res["rk3_own"] = r
        jdump(res, fn)
        log("%s rk3_own done: %s, %d steps, %.0f s" % (name, r["status"], r["n_steps"], r["wall_s"]))
    # ---- RK3 and split at the ladder dts
    for part, meth in (("rk3_lad", "rk3"), ("spl_lad", "split")):
        res.setdefault(part, {})
        for cfl in ladder:
            key = "%g" % cfl
            if key in res[part]:
                continue
            dt = P.dt_of_cfl(st, cfl)
            if meth == "split" and dt > C.dt_ac(U0, dx) * (1 + 1e-12):
                res[part][key] = {"status": "not_run: ladder dt above the split's acoustic max (CFL 0.9)", "dt": dt}
                continue
            cps = {1 + s: TC.mult_of(cfl, s) for s in TC.CHECK_STEPS}
            r = strip(C.run_fixed(meth, U0, dt, 1 + TC.N_STEPS, dx, k0, checkpoints=cps, refs=refs, wall_cap=1800))
            r.update({"cfl": cfl, "M": dt / h})
            res[part][key] = r
            jdump(res, fn)
        log("%s %s done" % (name, part))
    # ---- split at its own max step
    if "spl_own" not in res:
        cpt = {m * tu: m for m in mults}
        r = C.run_split_own(U0, max(cpt), dx, k0, checkpoints_t=cpt, refs=refs)     # errs keyed by mult
        res["spl_own"] = r
        jdump(res, fn)
        log("%s spl_own done: %s, %d steps, %.0f s" % (name, r["status"], r["n_steps"], r["wall_s"]))
    res["done"] = True
    jdump(res, fn)


if __name__ == "__main__":
    args = sys.argv[1:]
    mc = None
    if "--max-cfl" in args:
        i = args.index("--max-cfl")
        mc = float(args[i + 1])
        del args[i:i + 2]
    for nm in args:
        run_state(nm, mc)
