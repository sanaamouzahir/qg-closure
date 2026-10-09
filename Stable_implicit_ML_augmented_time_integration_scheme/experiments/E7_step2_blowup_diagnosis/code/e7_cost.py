"""E7 task A: cost of the predictor solve, from the STORED records only (pure python, no jax, no rerun).
    python e7_cost.py   ->  report/E7_predictor_cost.md (+ .json)
Runs compared (heater Q1a, 128^3, 20 x dt_RK3, heat-only preconditioner, constant top-rung weight 7/1440, L exact):
  exact-L predictor  ((3/2) I - dt L) u^P = rhs, L = J_G(u_n): energy-row reduction + GMRES(10), tau_P = 1e-6
  L_kappa predictor  ((3/2) I - dt L_kappa) u^P = rhs: energy-row Jacobi-CG, tau_P = 1e-6 (the blown-up run)
Time unit t_f = one evaluation of f, timed in the SAME process as the run (E2 time_jitted, 10 timed calls after warm-up:
the calibration of every earlier cost table); t_L = one exact heat-Jacobian product, t_Lk = one L_kappa product (same
process, same timing helper).
Measured: the predictor phase timer b_predictor (block_until_ready at both ends) and the whole step t_step.
The phase holds more than the solve; the solve alone is estimated by subtracting the separately-timed unit costs of the
other work in that phase (stated per run; an ESTIMATE, the isolated solve was not timed in these runs):
  exact-L : b_predictor - [ t_f (f(u^P)) + 4 t_L (L u_n, L u_{n-1} for the right side, L u^P for N^P, and one
            diagnostic five-field residual check L u^P that sits inside the timer) ]
  L_kappa : b_predictor - [ t_f (f(u^P)) + t_L (L u^P for N^P) + 2 t_Lk (L_kappa u_n, L_kappa u_{n-1}) ]
"""
import json
import math
import os

import e7_paths as P


def fmt(x, f="%.3g"):
    if x is None:
        return "-"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return str(x) if not math.isfinite(x) else f % x
    return str(x)


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def rows(d, kind):
    out = {}
    if d is None:
        return out
    u = d["extra"]["unit"]
    tf = d["row"]["t_f_job_ms"]
    tL, tLk = u["t_L_exact_ms"] / tf, u["t_L_frozen_ms"] / tf
    for s in d["row"]["steps"]:
        pc = (s.get("J1") or {}).get("pred_cg") or {}
        bp = (s.get("phases_tf") or {}).get("b_predictor")
        if kind == "exact":
            its, mv = pc.get("gmres_its"), pc.get("matvecs")
            other = 1.0 + 4.0 * tL
        else:
            its, mv = pc.get("cg_its"), (pc.get("cg_its") + 1 if pc.get("cg_its") is not None else None)
            other = 1.0 + tL + 2.0 * tLk
        solve = (bp - other) if bp is not None else None
        out[s["step"]] = {"its": its, "operator_applications": mv, "b_predictor_tf": bp, "solve_est_tf": solve,
                          "step_tf": s.get("t_step_over_tf"), "status": s.get("status"),
                          "solve_share_of_step": (solve / s["t_step_over_tf"]) if (solve is not None and s.get("t_step_over_tf")) else None,
                          "rel_residual": pc.get("gmres_rel_residual", pc.get("cg_rel"))}
    return out, {"t_f_ms": tf, "t_L_over_tf": tL, "t_Lk_over_tf": tLk, "job": d.get("job_id")}


def main():
    ex_id = P.run_entry("X", "", next(o for r, _, o in P.RUNS if r == "X"))["entry_id"]
    dX, dK = load(P.entry_path(ex_id)), load(P.REF_ENTRIES["X"])
    rX, uX = rows(dX, "exact")
    rK, uK = rows(dK, "kappa")
    L = ["# E7 task A: cost of the predictor solve (from stored records; no rerun)", "", __doc__.split("\n", 2)[2], "",
         "Calibration: exact-L run t_f = %s ms, t_L = %s t_f (job %s); L_kappa run t_f = %s ms, t_L = %s t_f, t_Lk = %s t_f "
         "(job %s)." % (fmt(uX.get("t_f_ms")), fmt(uX.get("t_L_over_tf")), uX.get("job"), fmt(uK.get("t_f_ms")),
                        fmt(uK.get("t_L_over_tf")), fmt(uK.get("t_Lk_over_tf")), uK.get("job")), "",
         "| step | exact-L: GMRES its (operator applications) | exact-L: predictor phase [t_f] | exact-L: solve est. [t_f] | "
         "exact-L: whole step [t_f] | exact-L: solve / step | L_kappa: CG its | L_kappa: predictor phase [t_f] | "
         "L_kappa: solve est. [t_f] | L_kappa: whole step [t_f] | L_kappa status |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(set(rX) | set(rK)):
        a, b = rX.get(k, {}), rK.get(k, {})
        L.append("| %d | %s (%s) | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            k, fmt(a.get("its")), fmt(a.get("operator_applications")), fmt(a.get("b_predictor_tf")),
            fmt(a.get("solve_est_tf")), fmt(a.get("step_tf")), fmt(a.get("solve_share_of_step"), "%.3f"),
            fmt(b.get("its")), fmt(b.get("b_predictor_tf")), fmt(b.get("solve_est_tf")), fmt(b.get("step_tf")),
            b.get("status") or "-"))
    L += ["", "L_kappa run steps after its non-finite step do not exist (it stopped at step 5; at step 5 no Newton solve "
          "ran, so its whole-step cost there is the predictor + diagnostics only)."]
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    for path, txt in ((os.path.join(P.REPORT_DIR, "E7_predictor_cost.md"), "\n".join(L) + "\n"),
                      (os.path.join(P.REPORT_DIR, "E7_predictor_cost.json"),
                       json.dumps({"exact": rX, "kappa": rK, "units": {"exact": uX, "kappa": uK}}, indent=1))):
        tmp = path + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as fh:
            fh.write(txt)
        os.replace(tmp, path)
    print("\n".join(L))


if __name__ == "__main__":
    main()
