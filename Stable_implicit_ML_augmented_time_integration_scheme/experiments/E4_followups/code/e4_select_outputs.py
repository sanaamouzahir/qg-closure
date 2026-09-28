"""L4 output choice (decision 6).  Pure python (no jax): runs on the login node or in any job.

    python e4_select_outputs.py            # writes setup/L4_outputs.json (refuses to change an existing choice)

For each P3 lane (TGV_k2, KH_k2, SLABp_k2, BLOBc_k1) and grid (64, 128), from the run's tables/diagnostics.csv
(rows with status ok, h5_found True, t > 0):
  rmin = the output with the smallest stiffness ratio  ratio_cv_over_ac_3vmag = lambda_diff/lambda_ac
         (lambda_diff = 12 max[kappa/(rho c_v)]/dx^2, lambda_ac = 3 max(|v|+c)/dx: the E2 definition);
  mmax = the output with the largest max_mach.
Per grid, independently (the spec names outputs per run).  States: <lane>r (rmin) and <lane>m (mmax); when both
roles select the same output on BOTH grids, one state <lane>rm carries both roles (recorded, no duplicate runs).
"""
import csv
import json
import os
import sys

from e4_paths import P3_LANES, P3_ORDER, GRIDS, L4_OUTPUTS_JSON, p3_run


def choose(run):
    p = os.path.join(run, "tables", "diagnostics.csv")
    with open(p) as fh:
        rd = csv.DictReader(fh)
        hdr = rd.fieldnames
        rows = list(rd)
    for c in ("t", "status", "h5_found", "ratio_cv_over_ac_3vmag", "max_mach", "lambda_diff_cv", "lambda_ac_3vmag"):
        assert c in hdr, (c, p)                                   # L022: explicit columns checked
    ok = [r for r in rows if r["status"] == "ok" and r["h5_found"] == "True" and float(r["t"]) > 0]
    a = min(ok, key=lambda r: float(r["ratio_cv_over_ac_3vmag"]))
    b = max(ok, key=lambda r: float(r["max_mach"]))

    def summ(r):
        return {k: (float(r[k]) if k != "binding_field" else r[k]) for k in
                ("t", "ratio_cv_over_ac_3vmag", "max_mach", "lambda_diff_cv", "lambda_ac_3vmag", "dt_next_steps",
                 "binding_field") if k in r}
    return {"diagnostics_csv": p, "n_rows": len(rows), "n_candidates": len(ok),
            "t_rmin": float(a["t"]), "t_mmax": float(b["t"]), "rmin_row": summ(a), "mmax_row": summ(b),
            "same_output": a["t"] == b["t"]}


def main():
    out = {"rule": __doc__, "lanes": {}}
    for lane in P3_ORDER:
        g = {str(n): choose(p3_run(lane, n)) for n in GRIDS}
        same_all = all(g[str(n)]["same_output"] for n in GRIDS)
        states = {lane + "rm": ["rmin", "mmax"]} if same_all else {lane + "r": ["rmin"], lane + "m": ["mmax"]}
        out["lanes"][lane] = {"case": P3_LANES[lane][0], "lane_stem": P3_LANES[lane][2], "grids": g,
                              "states": states}
    if os.path.exists(L4_OUTPUTS_JSON):
        old = json.load(open(L4_OUTPUTS_JSON))
        same = all(old["lanes"][l]["states"] == out["lanes"][l]["states"] and
                   all(old["lanes"][l]["grids"][str(n)]["t_rmin"] == out["lanes"][l]["grids"][str(n)]["t_rmin"] and
                       old["lanes"][l]["grids"][str(n)]["t_mmax"] == out["lanes"][l]["grids"][str(n)]["t_mmax"]
                       for n in GRIDS) for l in P3_ORDER)
        print("== existing choice %s" % ("identical" if same else "DIFFERS (not overwritten)"))
        return 0 if same else 3
    os.makedirs(os.path.dirname(L4_OUTPUTS_JSON), exist_ok=True)
    tmp = L4_OUTPUTS_JSON + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, L4_OUTPUTS_JSON)
    for lane in P3_ORDER:
        L = out["lanes"][lane]
        for n in GRIDS:
            G = L["grids"][str(n)]
            print("%-6s N%-3d rmin t=%.6f ratio=%.4g  mmax t=%.6f Mach=%.4g  states=%s" % (
                lane, n, G["t_rmin"], G["rmin_row"]["ratio_cv_over_ac_3vmag"], G["t_mmax"],
                G["mmax_row"]["max_mach"], list(L["states"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
