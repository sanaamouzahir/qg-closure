"""E3 step-0 smoke (GPU, 32^3): validates the fixed-step mechanism before any ladder is launched.

    python e3_smoke.py --cases K1 Q1

Per case (32^3 case JSON of the archived run, numerics unchanged):
 A1  adaptive run (case numerics as-is) for NA steps, recording the dt of every step (time_control_variables
     .physical_timestep_size before the step) and the states.
 A2  fixed run with fixed_timestep = dt_1 (the adaptive sequence's first value), NO override: step 1 must equal
     the adaptive step 1 (same dt -> same arithmetic); steps 2..NA continue at fixed dt_1 and are reported
     against the adaptive states (difference = O(dt_n - dt_1), informational).
 A3  same fixed-step managers, step size of step n set to the adaptive dt_n through the time-control leaf the
     adaptive loop itself writes: must reproduce every adaptive state to round-off.
 A4  fixed run: dt after every step == prescribed dt exactly; t_n == sum of the steps.
 B   checkpoint/resume: 2*NB fixed steps straight vs NB steps + save_ckpt + NEW managers + load_ckpt + NB steps:
     bitwise equal.
 C   mini-ladder through the production run_rung (tag _smoke32, t_end = 0.02, out_dt = 0.01, dt_min = min of
     the NA adaptive dts) for m = 1, 2, 4, 8; then e3_post on it (numpy) -> runs/<case>_smoke32/analysis.
Writes runs/_smoke32/smoke_<case>.json; exit 1 if A1-A4 or B fails.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import e3_common as C          # noqa: E402
import e3_ladder as L          # noqa: E402
from e3_plan import make_plan  # noqa: E402

NA, NB = 6, 3


def cons_int(sm, jxf):
    return np.asarray(L.interior(sm, jxf.simulation_buffers.material_fields.conservatives))


def rel(a, b):
    d = float(np.max(np.abs(a - b)))
    return d, d / float(np.max(np.abs(b)))


def smoke_case(cid, tag="_smoke32", only_c=False):
    out = {"case": cid}
    case = json.load(open(C.case_json_path(cid, 32)))
    num = json.load(open(C.num_json_path(cid)))
    sd = os.path.join(C.E3, "runs", "_smoke32")
    os.makedirs(sd, exist_ok=True)
    # A1 adaptive
    _, sma, ja = L.build(case, num, None, save_path=os.path.join(sd, "unused"))
    dts, ad_states, ad_t = [], [], []
    for n in range(2 if only_c else NA):
        dts.append(float(ja.time_control_variables.physical_timestep_size))
        ja = L.step(sma, ja)
        ad_states.append(cons_int(sma, ja))
        ad_t.append(float(ja.time_control_variables.physical_simulation_time))
    out["adaptive_dts"] = dts
    if only_c:
        return run_c(cid, case, num, dts, tag, out, sd)
    # A2 fixed dt_1, no override
    _, smf, jf0 = L.build(case, num, dts[0], save_path=os.path.join(sd, "unused"))
    jf = jf0
    a2 = []
    for n in range(NA):
        jf = L.step(smf, jf)
        u = cons_int(smf, jf)
        d, r = rel(u, ad_states[n])
        a2.append({"step": n + 1, "max_abs": d, "max_rel": r, "bitwise": bool(np.array_equal(u, ad_states[n])),
                   "dt_after": float(jf.time_control_variables.physical_timestep_size),
                   "t": float(jf.time_control_variables.physical_simulation_time)})
    out["A2_fixed_dt1_vs_adaptive"] = a2
    out["A2_step1_pass"] = bool(a2[0]["max_rel"] <= 1e-13)
    # A4 dt constant and t = n dt (sum of equal steps, float64 accumulation)
    t_acc = 0.0
    a4 = True
    for n in range(NA):
        t_acc += dts[0]
        a4 &= (a2[n]["dt_after"] == dts[0]) and abs(a2[n]["t"] - t_acc) <= 1e-15 * max(1.0, t_acc)
    out["A4_pass"] = bool(a4)
    # A3 override with the adaptive sequence
    jf = jf0
    a3 = []
    for n in range(NA):
        jf = L.step(smf, L.with_dt(jf, dts[n]))
        u = cons_int(smf, jf)
        d, r = rel(u, ad_states[n])
        a3.append({"step": n + 1, "max_abs": d, "max_rel": r, "bitwise": bool(np.array_equal(u, ad_states[n])),
                   "t_minus_adaptive_t": float(jf.time_control_variables.physical_simulation_time) - ad_t[n]})
    out["A3_override_vs_adaptive"] = a3
    out["A3_pass"] = bool(max(x["max_rel"] for x in a3) <= 1e-12 and max(abs(x["t_minus_adaptive_t"]) for x in a3) == 0.0)
    # B resume
    jf = jf0
    for n in range(2 * NB):
        jf = L.step(smf, jf)
    u_straight = cons_int(smf, jf)
    jf = jf0
    for n in range(NB):
        jf = L.step(smf, jf)
    tmpd = os.path.join(sd, "ckpt_%s" % cid)
    L.save_ckpt(tmpd, jf, {"acc": {}})
    _, smr, jr = L.build(case, num, dts[0], save_path=os.path.join(sd, "unused"))
    jr, _ = L.load_ckpt(tmpd, jr)
    for n in range(NB):
        jr = L.step(smr, jr)
    u_res = cons_int(smr, jr)
    d, r = rel(u_res, u_straight)
    out["B_resume"] = {"max_abs": d, "max_rel": r, "bitwise": bool(np.array_equal(u_res, u_straight)),
                       "step": int(jr.time_control_variables.simulation_step)}
    out["B_pass"] = bool(np.array_equal(u_res, u_straight))
    out = run_c(cid, case, num, dts, tag, out, sd)
    out["pass"] = bool(out["A2_step1_pass"] and out["A3_pass"] and out["A4_pass"] and out["B_pass"])
    C.json_atomic(os.path.join(sd, "smoke_%s%s.json" % (cid, tag)), out)
    print("== E3 SMOKE %s: A2 step1 %s (rel %.2e) | A3 override %s (max rel %.2e) | A4 %s | B resume %s | "
          "C rungs %s post rc %s" % (cid, out["A2_step1_pass"], a2[0]["max_rel"], out["A3_pass"],
                                     max(x["max_rel"] for x in a3), out["A4_pass"], out["B_pass"], out["C_rungs"],
                                     out.get("C_post_rc")), flush=True)
    return out["pass"]


def run_c(cid, case, num, dts, tag, out, sd):
    # C mini-ladder through the production code path (+ e3_ad.py + e3_post.py)
    plan = make_plan(cid, 32, 0.02, 0.01, min(dts), "min of the first %d adaptive 32^3 dts (smoke)" % NA, tag,
                     extra={"heater": C.CASES[cid]["heater"], "pops": C.CASES[cid]["pops"],
                            "case_json_sha256": C.sha256(C.case_json_path(cid, 32))})
    pdir = os.path.dirname(C.plan_path(cid, tag))
    os.makedirs(pdir, exist_ok=True)
    shutil.copyfile(C.case_json_path(cid, 32), os.path.join(pdir, "case.json"))
    shutil.copyfile(C.num_json_path(cid), os.path.join(pdir, "numerical_setup.json"))
    C.json_atomic(C.plan_path(cid, tag), plan)
    t0 = time.time()
    st = {}
    for m in C.LADDER_M:
        st[m] = L.run_rung(cid, m, plan, case, num, t0, 3000.0, tag, log=lambda s: print(s, flush=True))
    out["C_rungs"] = st
    out["C_wall_s"] = time.time() - t0
    out["C_plan"] = {k: plan[k] for k in ("dt0", "n0", "n_out", "out_dt", "t_end")}
    if all(v == "ok" for v in st.values()):
        for script, extra in (("e3_ad.py", []), ("e3_post.py", ["--no-archive"])):
            r = subprocess.run([sys.executable, os.path.join(C.HERE, script), "--case", cid, "--tag", tag] + extra,
                               capture_output=True, text=True)
            key = script.split(".")[0].split("_")[1]
            out["C_%s_rc" % key] = r.returncode
            out["C_%s_tail" % key] = (r.stdout + r.stderr)[-3000:]
            print("== E3 SMOKE %s %s rc=%d%s" % (cid, script, r.returncode, (r.stdout + r.stderr)[-1500:]), flush=True)
        out["C_post_rc"] = out.get("C_post_rc")
    C.json_atomic(os.path.join(sd, "smoke_%s%s_C.json" % (cid, tag)), out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["K1", "Q1"])
    ap.add_argument("--tag", default="_smoke32")
    ap.add_argument("--only-c", action="store_true", help="mini-ladder + AD + post only (A/B already validated)")
    a = ap.parse_args()
    print("== E3 smoke devices=%s jax=%s" % (jax.devices(), jax.__version__), flush=True)
    ok = True
    for cid in a.cases:
        r = smoke_case(cid, a.tag, a.only_c)
        ok &= (r if isinstance(r, bool) else all(v == "ok" for v in r["C_rungs"].values())
               and r.get("C_ad_rc") == 0 and r.get("C_post_rc") == 0)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
