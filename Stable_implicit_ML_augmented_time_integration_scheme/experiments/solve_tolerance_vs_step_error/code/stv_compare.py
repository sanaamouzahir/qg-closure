"""STV reference local time-error table (spec decision 6).  Pure python + numpy (NO jax): login node or CPU job.

    python stv_compare.py           -> results/time_error_table.{json,csv}

READ-ONLY inputs: E2/E4 state metadata (via KB kb_paths.state_files), E3 setup/<cid>/{plan,case}.json,
E3 results/ladder.csv, results/norms.csv, runs/<cid>/analysis[_sKK]/post.csv, E4 results/L6/entries/*.json.

Matching (no lane-label matching: E2 B2's state.json says lane 'C3' while its case is C3_mu1em6, and E3 'C3v' is the
mu = 0.1 C3 case -- a lane match would pair the wrong physics):
  case:  the state's setup/case.json equals E3 setup/<cid>/case.json in material_properties, initial_condition,
         boundary_conditions, forcings and domain (64^3 only: E3 and E4 L6 are 64^3);
  time:  E3 output t_k with |t_k - t_state| <= 0.5 out_dt (L024); the nearest such output; else 'not available'.
Population: full (all cells), E3 rms per field (rho, mom, E) -- the norm of e3_common.rms.
Quantities, per (state, grid, h_mult), h = h_mult * h_RK3(state):
  [measured]  E3 local_err (ladder.csv, m = 1): rms_full(one RK3 step of h_loc from u_ref(t_k) - u_ref(t_k+h_loc))
              / (1 - (1/8)^3), at E3's own h_loc = plan dt0 (the from-IC base step; e3_combine h_loc = dt0/m)
  [estimated] local_err * (h/h_loc)^4
  [estimated] h^4 ||PE||                         (PE = E3 AD RK3 principal local-error vector, post.csv pe_rms)
  [measured]  ||u^(4)||, ||u^(5)||               (E4 L6 entries, AD derivatives of u_ref(t_k))
  [estimated] C h^5 ||u^(5)||  (C a symbol: the value printed is h^5 ||u^(5)||)
  [estimated] C' h^4 ||u^(4)|| (C' a symbol: the value printed is h^4 ||u^(4)||)
Checks (L003): L6 ||u^(5)|| vs E3 norms.csv N_ad (deriv 5) at the same (case, k, pop full, field);
E3 pe_rms vs ladder local_pred_PE / h_loc^4; local_err identical across E3 ladder starts sharing the reference run.
"""
import csv
import json
import math
import os
import sys

import stv_paths as P

sys.path.insert(0, P.KB_CODE)
from kb_paths import state_files  # noqa: E402  (pure python)

FIELDS = ("rho", "mom", "E")
E3_CIDS = ("Q1", "K1", "G125", "S", "C3b", "C3bp", "K0", "C3v", "P1", "KH", "SLAB", "TGV", "T1")
CASE_KEYS = ("material_properties", "initial_condition", "boundary_conditions", "forcings", "domain")


def check_cols(path, fieldnames, rows, cols):
    """L022 runtime guard: every declared float column is in the header and every non-empty value is a float
    literal (finite or nan), never a boolean literal."""
    for c in cols:
        if c not in fieldnames:
            raise ValueError("%s: column %r missing (header %s)" % (path, c, fieldnames))
    for i, r in enumerate(rows):
        for c in cols:
            v = r[c]
            if v in ("", None):
                continue
            if v in ("True", "False", "true", "false"):
                raise ValueError("%s row %d column %s: boolean %r" % (path, i, c, v))
            float(v)


def fnum(v):
    return float(v) if v not in ("", None) else float("nan")


def read_csv(path, cols, keep=None):
    rd = csv.DictReader(open(path))
    rows = [r for r in rd if keep is None or keep(r)]
    check_cols(path, rd.fieldnames, rows, cols)
    return rows


def e3_case_match(state, grid):
    sc = json.load(open(state_files(state, grid)["case"]))
    out = []
    for cid in E3_CIDS:
        p = os.path.join(P.E3_ROOT, "setup", cid, "case.json")
        if not os.path.exists(p):
            continue
        ec = json.load(open(p))
        if all(json.dumps(sc.get(k), sort_keys=True) == json.dumps(ec.get(k), sort_keys=True) for k in CASE_KEYS):
            out.append(cid)
    return out


def main():
    lad_cols = ["start_k", "k", "t", "m", "h", "local_err", "local_pred_PE"]
    lad = read_csv(os.path.join(P.E3_ROOT, "results", "ladder.csv"), lad_cols,
                   keep=lambda r: r["pop"] == "full" and r["m"] == "1")
    nrm = read_csv(os.path.join(P.E3_ROOT, "results", "norms.csv"), ["start_k", "k", "t", "deriv", "N_ad"],
                   keep=lambda r: r["pop"] == "full" and r["deriv"] == "5")
    rows, checks = [], []
    for state in P.STATES:
        for grid in P.GRIDS:
            meta = json.load(open(state_files(state, grid)["meta"]))
            t_s, h_rk3 = float(meta["t"]), float(meta["h_RK3"])
            base = {"state": state, "grid": grid, "t_state": t_s, "h_RK3": h_rk3, "population": "full (all cells)"}
            if grid != 64:
                for m in P.H_MULTS:
                    rows.append(dict(base, h_mult=m, h=m * h_rk3, available=False,
                                     reason="E3 ladders and E4 L6 are 64^3 only"))
                continue
            cids = e3_case_match(state, grid)
            match, why = None, None
            for cid in cids:
                plan = json.load(open(os.path.join(P.E3_ROOT, "setup", cid, "plan.json")))
                tol_t = 0.5 * float(plan["out_dt"])
                cand = [r for r in lad if r["case"] == cid and abs(fnum(r["t"]) - t_s) <= tol_t]
                if cand:
                    best = min(cand, key=lambda r: (abs(fnum(r["t"]) - t_s), int(r["start_k"])))
                    match = (cid, int(best["k"]), fnum(best["t"]), int(best["start_k"]), tol_t, plan)
                    break
                ts = sorted({fnum(r["t"]) for r in lad if r["case"] == cid})
                near = min(ts, key=lambda x: abs(x - t_s)) if ts else None
                why = ("E3 case %s matches the physics, but no E3 output within %.3g of t = %.4f (nearest E3 output "
                       "t = %s)" % (cid, tol_t, t_s, near))
            if match is None:
                if not cids:
                    why = "no E3 case with this case.json physics (material, IC, BC, forcing, domain)"
                for m in P.H_MULTS:
                    rows.append(dict(base, h_mult=m, h=m * h_rk3, available=False, reason=why, e3_case_matches=cids))
                continue
            cid, k, t_k, sk, tol_t, plan = match
            # E3 local error (m = 1) per field; all ladder starts at this k
            loc, spread = {}, {}
            for fld in FIELDS:
                rs = [r for r in lad if r["case"] == cid and int(r["k"]) == k and r["field"] == fld]
                vals = sorted({fnum(r["local_err"]) for r in rs if math.isfinite(fnum(r["local_err"]))})
                r0 = [r for r in rs if int(r["start_k"]) == sk][0]
                # h_loc = the plan's FROM-IC dt0 / m (e3_combine: h_loc = {m: dt0/m}); NOT the ladder row's h, which
                # is the rung step dt0_K/m of a restart ladder (KH: dt0_K = 2.04 dt0) -- found by the pe check below
                loc[fld] = {"local_err": fnum(r0["local_err"]), "h_loc": float(plan["dt0"]) / 1.0,
                            "ladder_row_h": fnum(r0["h"]), "local_pred_PE": fnum(r0["local_pred_PE"])}
                spread[fld] = (max(vals) - min(vals)) / max(vals) if vals else float("nan")
            # E3 PE norm from post.csv of the chosen start
            adir = "analysis" if sk == 0 else "analysis_s%02d" % sk
            pp = os.path.join(P.E3_ROOT, "runs", cid, adir, "post.csv")
            post = read_csv(pp, ["k", "value"], keep=lambda r: r["pop"] == "full" and r["quantity"] == "pe_rms")
            pe = {}
            for fld in FIELDS:
                rr = [r for r in post if int(r["k"]) == k and r["field"] == fld]
                assert len(rr) == 1, (pp, k, fld, len(rr))
                pe[fld] = fnum(rr[0]["value"])
            # E4 L6 norms
            l6p = os.path.join(P.E4_L6_ENTRIES, "L6__L6__%s__64__G__on__norms__%d.json" % (cid, k))
            l6 = json.load(open(l6p)) if os.path.exists(l6p) else None
            u45 = {}
            if l6 is not None:
                cd = l6["row"]["count_detail"]
                assert l6["row"]["status"] == "ok" and abs(float(cd["t"]) - t_k) < 1e-9, (l6p, cd["t"], t_k)
                for fld in FIELDS:
                    u45[fld] = {"u4": float(cd["norms"]["full"][fld]["u4"]), "u5": float(cd["norms"]["full"][fld]["u5"])}
            # checks
            for fld in FIELDS:
                nn = [r for r in nrm if r["case"] == cid and int(r["k"]) == k and r["field"] == fld]
                n_ad = sorted({fnum(r["N_ad"]) for r in nn})
                if l6 is not None and n_ad:
                    checks.append({"check": "L6 u5 vs E3 norms.csv N_ad(deriv 5)", "case": cid, "k": k, "field": fld,
                                   "L6_u5": u45[fld]["u5"], "E3_N_ad": n_ad,
                                   "max_rel_diff": max(abs(x - u45[fld]["u5"]) / u45[fld]["u5"] for x in n_ad)})
                h_l = loc[fld]["h_loc"]
                checks.append({"check": "E3 pe_rms vs ladder local_pred_PE / h_loc^4", "case": cid, "k": k,
                               "field": fld, "pe_rms": pe[fld], "local_pred_PE_over_h4": loc[fld]["local_pred_PE"] / h_l ** 4,
                               "rel_diff": abs(pe[fld] - loc[fld]["local_pred_PE"] / h_l ** 4) / pe[fld]})
                checks.append({"check": "E3 local_err spread across ladder starts at this k", "case": cid, "k": k,
                               "field": fld, "rel_spread": spread[fld]})
            for m in P.H_MULTS:
                h = m * h_rk3
                fl = {}
                for fld in FIELDS:
                    d = {"E3_local_err_measured": loc[fld]["local_err"], "E3_h_loc": loc[fld]["h_loc"],
                         "E3_local_err_scaled_h4_estimated": loc[fld]["local_err"] * (h / loc[fld]["h_loc"]) ** 4,
                         "E3_PE": pe[fld], "h4_PE_estimated": h ** 4 * pe[fld]}
                    if fld in u45:
                        d.update({"L6_u4": u45[fld]["u4"], "L6_u5": u45[fld]["u5"],
                                  "h5_u5_estimated_times_C": h ** 5 * u45[fld]["u5"],
                                  "h4_u4_estimated_times_Cp": h ** 4 * u45[fld]["u4"]})
                    fl[fld] = d
                rows.append(dict(base, h_mult=m, h=h, available=True, e3_case=cid, e3_k=k, e3_t=t_k,
                                 e3_start_k=sk, dt_state_minus_e3=t_s - t_k, time_tol=tol_t,
                                 e3_post_csv=os.path.relpath(pp, P.EXPERIMENTS),
                                 l6_entry=os.path.relpath(l6p, P.EXPERIMENTS) if l6 is not None else None,
                                 fields=fl, e3_case_matches=cids,
                                 note="E3/L6 numbers are at E3's fixed-step 64^3 reference state u_ref(t_k) of the same "
                                      "case, not at the E2/E4 state array itself"))
    os.makedirs(P.RESULTS_DIR, exist_ok=True)
    out = {"rows": rows, "checks": checks,
           "formulas": {"E3_local_err_measured": "rms_full(u_1step(h_loc) - u_ref(t_k + h_loc)) / (1 - (1/8)^3), "
                                                 "E3 ladder.csv local_err, m = 1 [measured]",
                        "E3_local_err_scaled_h4_estimated": "local_err * (h / h_loc)^4 [estimated]",
                        "h4_PE_estimated": "h^4 * rms_full(PE), PE = E3 AD RK3 principal local-error vector [estimated]",
                        "h5_u5_estimated_times_C": "C * h^5 * rms_full(u^(5)), value printed without C [estimated]",
                        "h4_u4_estimated_times_Cp": "C' * h^4 * rms_full(u^(4)), value printed without C' [estimated]",
                        "L6_u4/L6_u5": "rms_full of the E3 AD derivatives, E4 L6 entry [measured]"}}
    p = os.path.join(P.RESULTS_DIR, "time_error_table.json")
    json.dump(out, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)
    cols = ["state", "grid", "h_mult", "h", "available", "field", "E3_local_err_measured", "E3_h_loc",
            "E3_local_err_scaled_h4_estimated", "h4_PE_estimated", "L6_u4", "L6_u5", "h5_u5_estimated_times_C",
            "h4_u4_estimated_times_Cp", "e3_case", "e3_k", "e3_t", "reason"]
    with open(os.path.join(P.RESULTS_DIR, "time_error_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            for fld in (FIELDS if r["available"] else ("-",)):
                d = r.get("fields", {}).get(fld, {})
                w.writerow([r.get(c, d.get(c, "")) if c != "field" else fld for c in cols])
    for c in checks:
        print(json.dumps(c))
    print("rows: %d (available %d)" % (len(rows), sum(1 for r in rows if r["available"])))


if __name__ == "__main__":
    main()
