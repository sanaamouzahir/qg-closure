"""jx_tables.py -- S5 of the JAX-Fluids census (spec section 5), J1: every output file from the run folder's own records,
nothing re-derived that the pipeline already fixes.  CPU only (numpy, no jax; the slurm runs it with JAX_PLATFORMS=cpu).
Folder RUN/deliver/jaxfluids_cases_<date>/:
  cases.csv            per Pr: grid, boundaries, spin-up end, window, h_RK3, the S2 bisection (N_s, h_bis, probes), the
                       reference error (Richardson, observed order), the divergence value + halvings, the S0 difference,
                       the case status (STOP where / why)
  flow_numbers.csv     J3 definitions at the window start and end (states = the reference record's c 0 and c W, sha-checked):
                       Re, Pr, Pe, Pe_a, Ma_max, max(|u| + c), chi_max (lambda / (rho c_p)), chi_cv_max; HIT: U = u_rms of the
                       state, L = 1, rho0 = 1, T0 = 1 (the initializer's references), mu0 = mu(T0); Pe(rho0, T0) = Re Pr
                       checked; cfl.csv: CFL_a per (case, N) of every run (max(|u| + c) dt / dx at the window start / end)
  runs_all_methods.csv the delivery's columns (tgv_highk_order_and_comparators_20261120): HERM (locked) priced by
                       hl_price10i.one (lane decision 13; wp C_v2 per solve, kbar second) on THIS case's V2 table; RK3 /
                       RK4 / ARK3 / ARK4 by cmp20_price.price_new on the case's main table + its cmp20 ARK table
  census.csv, steps.csv, lock_budget.csv   the HERM runs joined (bn_census_join) and classed (bn_census.tables, classes =
                       alt17), census.csv + the pass-budget exits split late / early / wild (bn_aprime.budget_rows)
  regime.csv           the J10 columns (Section 9 run table of each HERM run + the J3 numbers of its case / N)
  provenance.json      commits, config sha, changed keys per case, price tables (sha), every check record
  README.md            what ran, what did not and why, every STOP and deviation
    python -B jx_tables.py --config CFG --out RUN"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "nn2_inloop1", "wp16"), os.path.join(S5, "lowq_recost", "code"),
           os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "hermlocked"),
           os.path.join(S5, "nn2_inloop1", "benign_v1"), os.path.join(S5, "cmp20"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import jx_case as JC  # noqa: E402
import jx_job as JJ  # noqa: E402

ARM = JJ.ARM
METHOD_WORDS = {"rk3": "RK3", "rk4": "RK4", "ark3": "ARK3", "ark4": "ARK4"}
RUN_COLS = ("case", "case_code", "method", "variant", "N", "dt", "dt_over_h_rk3", "steps", "completed", "status",
            "broke_reason", "abs_guard", "run_flag", "eps_scheme", "eps_rel_l2", "cost", "pricer", "cost_other",
            "other_convention", "solves_check", "source")
FLOW_COLS = ("case", "flow", "Pr", "lambda_law", "which", "t", "Re", "Pr_check", "Pe", "Pe_a", "Ma_max",
             "max_speed_plus_sound", "chi_max", "chi_cv_max", "Pe_at_rho0_T0", "Re_times_Pr", "Pe_check_rel", "U", "L",
             "rho0", "T0", "mu0", "gamma", "R", "c_p", "dx", "T_min", "T_max", "rho_min", "rho_max", "p_min", "u_rms")
CFL_COLS = ("case", "method", "N", "dt", "CFL_a_t0", "CFL_a_T", "CFL_a")
REGIME_COLS = ("case", "lambda0", "N", "dt", "arm", "predictor", "rules", "source", "completed", "Pe_a_t0", "Pe_a_T",
               "Pe_a_min", "CFL_a_t0", "CFL_a_T", "CFL_a", "any_full_step_rejected", "n_full_steps_rejected",
               "share_rejected", "median_q", "cap_60_reached", "max_passes_full_attempt")
REJ_KEYS = ("full_rejected_rate", "full_rejected_exit_rule", "full_rejected_nonfinite", "full_rejected_solver_failure",
            "full_rejected_inadmissible", "full_rejected_pass_cap", "full_rejected_other")


def rjson(p, d=None):
    return JJ.rjson(p, d)


def sha(p):
    return JJ.sha(p)


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def wcsv(p, rows, cols):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def rcsv(p):
    try:
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def words(c, cfg):
    return "HIT Pr %r" % JC.pr_of(c, cfg)


# ------------------------------------------------------------------------------------------------ cases.csv
def case_rows(out, cfg):
    P = JJ.P(out)
    st = rjson(os.path.join(out, "checks", "status.json"), {}) or {}
    bis = (rjson(os.path.join(out, "checks", "bisect.json"), {}) or {}).get("cases", {})
    div = rjson(os.path.join(out, "checks", "divergence.json"), {}) or {}
    s0 = rjson(os.path.join(P["s0"], "s0.json"), {}) or {}
    rows = []
    for c in JC.labels(cfg):
        rec = rjson(os.path.join(P["cases"], c, "setup.json"), {}) or {}
        rf = rjson(JJ.ref_record(out, c), {}) or {}
        sc = rf.get("self_convergence") or {}
        b = bis.get(c) or {}
        dv = (div.get(c) or {}).get("final") or {}
        stc = st.get(c) or {}
        rows.append(dict(
            case=words(c, cfg), case_code=c, Pr=JC.pr_of(c, cfg), grid="64^3", boundaries=cfg["case"]["boundaries"],
            t_spinup_end=rec.get("t0"), window_start=rf.get("t0", rec.get("window_start")),
            window_end=rf.get("T", rec.get("window_end")), T_window=rec.get("T_window_target"), W=rec.get("window"),
            h_rk3=rec.get("h_rk3"), N_s=b.get("N_s"), h_bis=b.get("h_bis"), h_bis_over_h_rk3=b.get("h_bis_over_h_rk3"),
            bisection=json.dumps(b.get("probes")), bisection_verdict=b.get("verdict"),
            ref_step=(rec["h_rk3"] / float(cfg["reference"]["sub_ref"])) if rec.get("h_rk3") else None,
            ref_step_le_h_bis_over_4=b.get("ref_step_le_h_bis_over_4"),
            ref_err_rel_l2=(sc.get("richardson_err_h4_at_T") or {}).get("rel_l2"),
            ref_err_scheme=(sc.get("richardson_err_h4_at_T") or {}).get("scheme_norm"),
            ref_order_rel_l2=(sc.get("order_at_T") or {}).get("rel_l2"),
            ref_order_scheme=(sc.get("order_at_T") or {}).get("scheme_norm"), ref_verdict=sc.get("verdict"),
            divergence_ref_vs_fine_rel_l2=dv.get("value"), window_halvings=dv.get("halvings"),
            divergence_flag=dv.get("flag", ""), s0_max_abs_diff=s0.get("max_abs_diff"),
            s0_max_abs_over_ref_peak=s0.get("max_abs_over_ref_peak"), s0_verdict=s0.get("verdict"),
            status=("STOP at %s: %s" % (stc.get("where"), stc.get("why"))) if stc.get("stopped") else "ok"))
    return rows


CASE_COLS = ("case", "case_code", "Pr", "grid", "boundaries", "t_spinup_end", "window_start", "window_end", "T_window",
             "W", "h_rk3", "N_s", "h_bis", "h_bis_over_h_rk3", "bisection", "bisection_verdict", "ref_step",
             "ref_step_le_h_bis_over_4", "ref_err_rel_l2", "ref_err_scheme", "ref_order_rel_l2", "ref_order_scheme",
             "ref_verdict", "divergence_ref_vs_fine_rel_l2", "window_halvings", "divergence_flag", "s0_max_abs_diff",
             "s0_max_abs_over_ref_peak", "s0_verdict", "status")


# ------------------------------------------------------------------------------------------------ flow numbers
def constants(case_json):
    import numpy as np
    mp = case_json["material_properties"]
    g = float(mp["equation_of_state"]["specific_heat_ratio"])
    R = float(mp["equation_of_state"]["specific_gas_constant"])
    mu = eval(mp["transport"]["dynamic_viscosity"]["value"], {"np": np, "jnp": np})  # the setup's own string  # noqa: S307
    pr = float(mp["transport"]["thermal_conductivity"]["prandtl_number"])
    cp = g * R / (g - 1.0)
    dom = case_json["domain"]
    dx = (float(dom["x"]["range"][1]) - float(dom["x"]["range"][0])) / int(dom["x"]["cells"])
    return dict(gamma=g, R=R, mu=mu, mu_str=mp["transport"]["dynamic_viscosity"]["value"], Pr=pr, cp=cp,
                cv=R / (g - 1.0), dx=dx, lam=(lambda T, _m=mu, _c=cp, _p=pr: _c * _m(T) / _p))


def state_numbers(u, C):
    import numpy as np
    rho = u[0]
    v2 = (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / (rho * rho)
    p = (C["gamma"] - 1.0) * (u[4] - 0.5 * rho * v2)
    if not (np.all(np.isfinite(u)) and np.all(rho > 0) and np.all(p > 0)):
        raise ValueError("state not admissible")
    cs = np.sqrt(C["gamma"] * p / rho)
    T = p / (rho * C["R"])
    lamT = C["lam"](T)
    speed = np.sqrt(v2) + cs
    return dict(speed_max=float(np.max(speed)), Ma_max=float(np.max(np.sqrt(v2) / cs)),
                chi_max=float(np.max(lamT / (rho * C["cp"]))), chi_cv_max=float(np.max(lamT / (rho * C["cv"]))),
                T_min=float(T.min()), T_max=float(T.max()), rho_min=float(rho.min()), rho_max=float(rho.max()),
                p_min=float(p.min()), u_rms=float(np.sqrt(np.mean(v2) / 3.0)))


def ref_state(rf, which):
    import numpy as np
    e = rf["files_read_sha256"]["0"] if which == "t0" else rf["files_written_sha256"][str(int(rf["window"]))]
    if sha(e["path"]) != e["sha256"]:
        raise ValueError("sha mismatch %s" % e["path"])
    return np.load(e["path"]), float(rf["t0"] if which == "t0" else rf["T"])


def flow_rows(out, cfg, shas):
    P = JJ.P(out)
    rows, nums = [], {}
    for c in JC.labels(cfg):
        rec = rjson(os.path.join(P["cases"], c, "setup.json"), {}) or {}
        rf = rjson(JJ.ref_record(out, c), {}) or {}
        if not (rec.get("complete") and rf.get("complete")):
            continue
        cp = rec["setup"]["files"]["case.json"]["path"]
        shas[cp] = sha(cp)
        C = constants(json.load(open(cp)))
        rho0, T0, L = 1.0, 1.0, 1.0
        mu0 = float(C["mu"](T0))
        for which in ("t0", "T"):
            u, t = ref_state(rf, which)
            s = state_numbers(u, C)
            U = s["u_rms"]
            Re = rho0 * U * L / mu0
            chi0 = C["lam"](T0) / (rho0 * C["cp"])
            Pe0 = U * L / chi0
            r = dict(case=c, flow="decaying isotropic turbulence (HIT)", Pr=C["Pr"],
                     lambda_law="PRANDTL: c_p (%s)(T) / %r" % (C["mu_str"], C["Pr"]), which=which, t=t, Re=Re,
                     Pr_check=C["cp"] * mu0 / C["lam"](T0), Pe=U * L / s["chi_max"],
                     Pe_a=s["speed_max"] * C["dx"] / s["chi_max"], Ma_max=s["Ma_max"],
                     max_speed_plus_sound=s["speed_max"], chi_max=s["chi_max"], chi_cv_max=s["chi_cv_max"],
                     Pe_at_rho0_T0=Pe0, Re_times_Pr=Re * C["Pr"], Pe_check_rel=abs(Pe0 - Re * C["Pr"]) / Pe0, U=U, L=L,
                     rho0=rho0, T0=T0, mu0=mu0, gamma=C["gamma"], R=C["R"], c_p=C["cp"], dx=C["dx"], T_min=s["T_min"],
                     T_max=s["T_max"], rho_min=s["rho_min"], rho_max=s["rho_max"], p_min=s["p_min"], u_rms=s["u_rms"])
            rows.append(r)
            nums[(c, which)] = dict(r, dx_=C["dx"])
    return rows, nums


def cfl_of(nums, c, N, T_window):
    a, b = nums.get((c, "t0")), nums.get((c, "T"))
    if not (a and b and N):
        return {}
    dt = T_window / float(N)
    x, y = a["max_speed_plus_sound"] * dt / a["dx_"], b["max_speed_plus_sound"] * dt / b["dx_"]
    return dict(dt=dt, CFL_a_t0=x, CFL_a_T=y, CFL_a=max(x, y))


# ------------------------------------------------------------------------------------------------ runs (priced)
def herm_rows(out, cfg):
    import hl_job8 as J8
    import hl_price10i as PI
    import hl_job as J
    jp = rjson(JJ.P(out)["jplan"], {}) or {}
    rows, records = [], []
    for c, v in (jp.get("cases") or {}).items():
        J8.CASES8.setdefault(c, dict(job=".."))           # inputs_dir(RUN, c) = RUN/inputs/.. = RUN: RUN/tables/<c>__main
        rec = rjson(os.path.join(JJ.P(out)["cases"], c, "setup.json"), {}) or {}
        W, h = int(rec.get("window") or 0), float(rec.get("h_rk3") or 0.0)
        for N in v["herm"]:
            d = JJ.herm_dir(JJ.P(out)["runs"], c, N)
            base = dict(case=words(c, cfg), case_code=c, method="HERM (locked)", variant="lock6", N=N,
                        dt=(W * h / N) if W else None, dt_over_h_rk3=(W / float(N)) if W else None,
                        source="new (this job)", pricer="case V2 table, hl_price10i (lane decision 13: wp C_v2 per "
                                                         "solve)", other_convention="mean GMRES count (C_v2_kbar)")
            guard = os.path.isfile(os.path.join(d, "bn_guard.json"))
            if not os.path.isfile(os.path.join(d, "summary.json")) and not guard:
                rows.append(dict(base, completed=False, status="not run / no summary"))
                continue
            sm = rjson(os.path.join(d, "summary.json"), {}) or {}
            na, why = J.nof_accept(d, None)
            r = dict(base, completed=bool(na and not guard), status=("NaN guard abort (last clean state kept)" if guard
                                                                     else why), abs_guard=("bn_herm_guard" if guard
                                                                                           else ""),
                     eps_scheme=sm.get("err_T_scheme_norm"), eps_rel_l2=sm.get("err_T_rel_l2"),
                     steps=sm.get("n_steps"))
            sec9 = (rcsv(os.path.join(d, "hl_records", "runs.csv")) or [{}])[0]
            if na and not guard:
                try:
                    pr = PI.one(out, c, ARM, N, d, os.path.join(out, "price", "herm", c, "N%05d" % N))
                    flags = []
                    if pr.get("cost_is_lower_bound"):
                        flags.append("lower bound")
                    if sec9.get("steps_fell_back") and sec9.get("counted_steps") and \
                            int(float(sec9["steps_fell_back"])) >= int(float(sec9["counted_steps"])):
                        flags.append("all-fallback")
                    r.update(cost=pr.get("C"), cost_other=pr.get("C_other_convention"),
                             solves_check=pr.get("solves_attributed"), run_flag="; ".join(flags),
                             eps_scheme=pr.get("err_scheme_norm", r["eps_scheme"]),
                             eps_rel_l2=pr.get("err_rel_l2", r["eps_rel_l2"]), steps=pr.get("counted_steps", r["steps"]))
                    records.append(pr)
                except Exception as ex:                              # noqa: BLE001  recorded, never dropped
                    r.update(cost=None, run_flag="pricing failed: %s: %s" % (type(ex).__name__, str(ex)[:200]))
            r["_sec9"] = sec9
            rows.append(r)
    return rows, records


def cmp_rows(out, cfg):
    import cmp20_price as CP
    plan = rjson(JJ.P(out)["plan"], {}) or {}
    rows = []
    for c in plan.get("cases") or {}:
        T = dict(main=rjson(os.path.join(out, "tables", "%s__main.json" % c), {}) or {},
                 cmp=rjson(os.path.join(out, "tables", "%s__cmp20.json" % c), {}) or {})
        seen = set()
        for t in plan["tasks"]:
            if t["case"] != c or (t["scheme"], t["variant"]) in seen:
                continue
            seen.add((t["scheme"], t["variant"]))
            d = os.path.join(out, "cmp", "%s__%s" % (t["scheme"], t["variant"]), c)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if not (f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit()):
                    continue
                rw = rjson(os.path.join(d, f), {}) or {}
                N = int(rw.get("N") or int(f[1:-5]))
                wp = rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}
                try:
                    cc = CP.price_new(rw, t["scheme"], t["variant"], N, d, T, "cs16") if T["main"].get("complete") \
                        else dict(C_v2=None, missing="no main V2 table")
                except Exception as ex:                              # noqa: BLE001
                    cc = dict(C_v2=None, missing="pricing failed: %s: %s" % (type(ex).__name__, str(ex)[:200]))
                expl = t["scheme"] in ("rk3", "rk4")
                rows.append(dict(
                    case=words(c, cfg), case_code=c, method=METHOD_WORDS[t["scheme"]], variant=t["variant"], N=N,
                    dt=rw.get("dt"), dt_over_h_rk3=rw.get("dt_over_h_rk3"), steps=rw.get("steps"),
                    completed=bool(rw.get("completed")), status=rw.get("status"), broke_reason=rw.get("broke_reason"),
                    abs_guard=((wp.get("abs_guard") or {}).get("abs_guard") if isinstance(wp.get("abs_guard"), dict)
                               else ""), run_flag=cc.get("missing", "") or cc.get("flags", ""),
                    eps_scheme=rw.get("err_T_scheme_norm"), eps_rel_l2=rw.get("err_T_rel_l2"), cost=cc.get("C_v2"),
                    pricer=("case V2 table, wp_report.price_other (explicit: ledger keys)" if expl else
                            "case V2 table + cmp20 ARK table, wp_report.price_run (per-solve when the record passes)"),
                    cost_other=(cc.get("C_v2") if expl else cc.get("C_v2_kbar")),
                    other_convention=("same (explicit: no solves)" if expl else "mean GMRES count (C_v2_kbar)"),
                    solves_check=(wp.get("solves_check") or {}).get("ok"), source="new (this job)"))
    return rows


# ------------------------------------------------------------------------------------------------ census
def census(out, cfg, dst, herm):
    import bn_census as BN
    import bn_census_join as BJ
    import bn_aprime as BA
    jp = rjson(JJ.P(out)["jplan"], {}) or {}
    J = os.path.join(out, "joined", ARM)
    res = dict(joined=[], refused=[])
    cc = dict(split=dict(FIT={}, SELECT={}, TEST={}), case_labels={}, ladders={}, build_optional={"KH_0p0101": True})
    for c, v in (jp.get("cases") or {}).items():
        fl = c[:-3]                                             # one 'flow' per case: its own ladder (bn_census API)
        pr = JC.pr_of(c, cfg)
        cc["split"]["TEST"][fl] = [pr]
        cc["case_labels"][fl] = {repr(float(pr)): c}
        cc["ladders"][fl] = list(v["herm"])
        for N in v["herm"]:
            d = JJ.herm_dir(JJ.P(out)["runs"], c, N)
            if os.path.isfile(os.path.join(d, "summary.json")) and not os.path.isfile(os.path.join(d, "bn_guard.json")):
                try:
                    res["joined"].append((c, N, BJ.join_one(d, os.path.join(J, c, "N%04d" % N, "plain"))))
                except (ValueError, OSError, KeyError) as ex:
                    res["refused"].append((c, N, str(ex)))
    tc = dict(cfg)
    tc.update(cc)
    tc["classes"] = dict(cfg["classes_alt17"])               # the ruled reading (bn_aprime.table_cfg)
    tmp = os.path.join(out, "census_work")
    os.makedirs(tmp, exist_ok=True)
    tc_path = os.path.join(tmp, "census_config.json")
    JJ.wjson(tc_path, {k: v for k, v in tc.items() if not k.startswith("_")})
    tcl = BN.load_cfg(tc_path)
    BN.tables(argparse.Namespace(out=tmp, solver_root=J), tcl)
    C = os.path.join(tmp, "census")
    br = BA.budget_rows(os.path.join(C, "steps.csv"), cfg) if os.path.isfile(os.path.join(C, "steps.csv")) else []
    bmap = {(b["case"], int(b["rung"])): b for b in br}
    cen = rcsv(os.path.join(C, "census.csv"))
    cols = list(cen[0].keys()) if cen else ["case"]
    extra = ("pass_budget", "pass_budget_late_not_wild", "pass_budget_early", "pass_budget_wild")
    for r in cen:
        b = bmap.get((r["case"], int(r["rung"])), {})
        for k in extra:
            r[k] = b.get(k, "")
    os.makedirs(dst, exist_ok=True)
    wcsv(os.path.join(dst, "census.csv"), cen, cols + list(extra))
    shutil.copyfile(os.path.join(C, "steps.csv"), os.path.join(dst, "steps.csv"))
    wcsv(os.path.join(dst, "lock_budget.csv"), br, list(br[0].keys()) if br else ["case"])
    sums = all(int(x["F"]) + int(x["M"]) + int(x["S"]) + int(x["L"]) + int(x["W"]) == int(x["steps"])
               for x in cen if x.get("status") == "ok")
    res.update(census_config=tc_path, census_config_sha256=tcl["_sha256"], n_rows=len(cen),
               n_ok=sum(1 for x in cen if x.get("status") == "ok"), class_sums_ok=sums)
    return res


# ------------------------------------------------------------------------------------------------ regime
def regime_rows(herm, nums, cfg, out):
    rows = []
    for r in herm:
        s = r.get("_sec9") or {}
        c, N = r["case_code"], int(r["N"])
        rec = rjson(os.path.join(JJ.P(out)["cases"], c, "setup.json"), {}) or {}
        Tw = (rec.get("window") or 0) * (rec.get("h_rk3") or 0.0)
        cf = cfl_of(nums, c, N, Tw)
        a, b = nums.get((c, "t0")), nums.get((c, "T"))
        acc = fnum(s.get("full_steps_accepted"))
        rej = sum(fnum(s.get(k)) or 0 for k in REJ_KEYS) if s else None
        steps, fb = fnum(s.get("counted_steps")), fnum(s.get("steps_fell_back"))
        cap = fnum(s.get("full_rejected_pass_cap"))
        rows.append(dict(case=c, lambda0="Pr %r (PRANDTL)" % JC.pr_of(c, cfg), N=N, dt=r.get("dt"), arm=ARM,
                         predictor="quintic", rules="lock6 (exact_est_record,exit_rule,start_tol)", source="this job",
                         completed="yes" if r.get("completed") else "no",
                         Pe_a_t0=(a or {}).get("Pe_a", ""), Pe_a_T=(b or {}).get("Pe_a", ""),
                         Pe_a_min=(min(a["Pe_a"], b["Pe_a"]) if (a and b) else ""),
                         CFL_a_t0=cf.get("CFL_a_t0", ""), CFL_a_T=cf.get("CFL_a_T", ""), CFL_a=cf.get("CFL_a", ""),
                         any_full_step_rejected=("" if rej is None else int(rej > 0)),
                         n_full_steps_rejected=("" if rej is None else int(rej)),
                         share_rejected=("" if not steps or fb is None else fb / steps),
                         median_q=s.get("q_k", ""), cap_60_reached=("" if cap is None else int(cap > 0)),
                         max_passes_full_attempt=s.get("max_passes_full_attempt", ""),
                         _acc=acc))
    return rows


# ------------------------------------------------------------------------------------------------ positivity counts
POS_COLS = ("tag", "category", "case", "processes", "f_calls", "interp_calls_active", "interp_total", "interp_max",
            "flux_calls_active", "flux_total", "flux_max", "errors")


def pos_category(tag):
    t = tag.split(":")[0].split("__")[0]
    for k in ("setup", "ref", "samples", "smoke_herm", "smoke_ark3", "herm", "table_main", "table_cmp20", "ext_ark3",
              "ext_ark4", "ark3", "ark4", "rk3", "rk4"):
        if t.startswith(k):
            return k
    return t


def pos_rows(out, cfg):
    """jx_poscount's per-process records summed per task tag (retries / requeues add processes)"""
    d = os.path.join(out, "poscount")
    agg = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        r = rjson(os.path.join(d, f), {}) or {}
        tag = r.get("tag") or f
        g = agg.setdefault(tag, dict(tag=tag, category=pos_category(tag),
                                     case=next((c for c in JC.labels(cfg) if c in tag), ""), processes=0, f_calls=0,
                                     interp_calls_active=0, interp_total=0, interp_max=0, flux_calls_active=0,
                                     flux_total=0, flux_max=0, errors=""))
        g["processes"] += 1
        g["f_calls"] += int(r.get("f_calls") or 0)
        bk = r.get("by_kind") or {}
        for k, pre in (("interpolation_limiter", "interp"), ("flux_limiter", "flux")):
            b = bk.get(k) or {}
            g[pre + "_calls_active"] += int(b.get("calls_active") or 0)
            g[pre + "_total"] += int(b.get("total") or 0)
            g[pre + "_max"] = max(g[pre + "_max"], int(b.get("max") or 0))
        if r.get("error"):
            g["errors"] = (g["errors"] + "; " if g["errors"] else "") + str(r["error"])[:200]
    return [agg[k] for k in sorted(agg)]


# ------------------------------------------------------------------------------------------------ README / provenance
def readme(cfg, crows, runs, cen, out, prov):
    st = rjson(os.path.join(out, "checks", "status.json"), {}) or {}
    L = ["# JAX-Fluids stock-case census, J1 (decaying isotropic turbulence), %s" % JJ.DATE, "",
         "Spec: %s (sha %s). %s" % (cfg["spec"]["path"], cfg["spec"]["sha256"][:12], cfg["spec"]["amendment"]), "",
         "## What ran", "",
         "- J1, JAX-Fluids %s %s, 64^3, Pr %s. Every changed key per case: provenance.json." % (
             cfg["jaxfluids"]["commit"][:7], cfg["jaxfluids"]["example"], cfg["case"]["prandtl"]),
         "- S0 the unchanged stock example vs Spyropoulos case 2 (cases.csv s0_*).",
         "- S1 spin-up to the window start %r; S2 reference RK3 h_RK3/%d (+ h/%d, h/%d legs), the bisected h in "
         "cases.csv; S3 the lock6 HERM ladder (12 N, 0.5 to 16 N_s); S4 RK3 / RK4 / ARK3 / ARK4 (cmp20 rules)." % (
             cfg["case"]["t0"], cfg["reference"]["sub_ref"], cfg["reference"]["sub_fine"],
             cfg["reference"]["sub_coarse"]),
         "- Runs: %d rows in runs_all_methods.csv (%d completed). Census rows: %s." % (
             len(runs), sum(1 for r in runs if r.get("completed")), cen.get("n_rows")), "",
         "## What did not run and why", "",
         "- J2 (TGV, symmetry walls), K1 (Rayleigh-Taylor, 2-D, Dirichlet + gravity), K3 (lid-driven cavity, 2-D walls): "
         "parked (preflight 20 Nov: the HERM L-split preconditioner / scalar heat operator is periodic-only and cubic; "
         "the 3-D residual path has no 2-D padding; K1's gravity would enter L). No boundary was approximated.",
         "- J3, J4, K2, K4: dropped by the amendment. HERMES: not run in this job.", "",
         "## Positivity limiters (measured, positivity_counts.csv)", ""]
    pr = prov.get("positivity") or {}
    gm = (rjson(os.path.join(out, "checks", "rhs_identity.json"), {}) or {})
    L += ["- counter mode %s (GPU gate checks/rhs_identity.json, ok %s: %s)" % (
        gm.get("mode"), gm.get("ok"), "every evaluation counted, incl. jvp / Hessian products" if gm.get("mode") == "all"
        else "plain f evaluations only; the tangent paths run the original f")]
    if pr.get("n_tags"):
        fired = pr.get("fired") or []
        L += ["- %d task tags, %d processes, %d right-hand sides recorded (jx_poscount: JAX-Fluids' own PositivityCounter "
              "of every f; interpolation = faces with the smooth blend active, theta < 1; flux = NASA flux-limiter "
              "cells)." % (pr["n_tags"], pr["processes"], pr["f_calls"]),
              ("- FIRED in: %s" % "; ".join(fired)) if fired else "- No activation in any recorded process."]
    else:
        L += ["- no positivity record found (the counter did not run): NOT VERIFIED"]
    L += ["", "## STOPs", ""]
    L += ["- %s at %s: %s" % (c, v.get("where"), v.get("why")) for c, v in sorted(st.items()) if v.get("stopped")] or \
        ["- none"]
    L += ["", "## Deviations and readings (recorded)", "",
          "- %s" % cfg["reference"]["rule"], "- %s" % cfg["case"]["window_start_rule"],
          "- %s" % cfg["divergence"]["rule"], "- S0 tolerance: %s" % cfg["s0"]["tol_doc"],
          "- ARK rungs: %s" % cfg["comparators"]["rule"],
          "- Comparator runs abort on a non-finite or unstable state (ltj guard + cmp20's absolute guard) without saving "
          "a state (wp_cmp refuses state writes by design); HERM runs keep the last clean state (bn_herm_guard).",
          "- Flow numbers for HIT: U = u_rms of the state, L = 1, rho0 = T0 = 1 (the initializer's references).", "",
          "## Files", "", "cases.csv, flow_numbers.csv, cfl.csv, runs_all_methods.csv, census.csv, steps.csv, "
          "positivity_counts.csv, lock_budget.csv, regime.csv, provenance.json, s0_series.csv, SHA256SUMS.txt. Every number in the report comes "
          "from these files."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = JC.load_cfg(a.config)
    JC.register(cfg)
    out = a.out
    D = JJ.P(out)["deliver"]
    os.makedirs(D, exist_ok=True)
    shas = {}
    checks = {}
    crows = case_rows(out, cfg)
    wcsv(os.path.join(D, "cases.csv"), crows, CASE_COLS)
    frows, nums = flow_rows(out, cfg, shas)
    wcsv(os.path.join(D, "flow_numbers.csv"), frows, FLOW_COLS)
    checks["Pe_equals_Re_Pr"] = all(r["Pe_check_rel"] <= 1e-12 for r in frows)
    herm, hrecs = herm_rows(out, cfg)
    cmp_ = cmp_rows(out, cfg)
    runs = herm + cmp_
    wcsv(os.path.join(D, "runs_all_methods.csv"), runs, RUN_COLS)
    cfl = []
    for r in runs:
        rec = rjson(os.path.join(JJ.P(out)["cases"], r["case_code"], "setup.json"), {}) or {}
        cf = cfl_of(nums, r["case_code"], r["N"], (rec.get("window") or 0) * (rec.get("h_rk3") or 0.0))
        if cf:
            cfl.append(dict(case=r["case_code"], method=r["method"], N=r["N"], **cf))
    wcsv(os.path.join(D, "cfl.csv"), cfl, CFL_COLS)
    try:
        cen = census(out, cfg, D, herm)
    except Exception as ex:                                      # noqa: BLE001  recorded; the other files stand
        cen = dict(error="%s: %s" % (type(ex).__name__, ex))
    checks["census"] = cen
    wcsv(os.path.join(D, "regime.csv"), regime_rows(herm, nums, cfg, out), REGIME_COLS)
    s0p = os.path.join(JJ.P(out)["s0"], "s0_series.csv")
    if os.path.isfile(s0p):
        shutil.copyfile(s0p, os.path.join(D, "s0_series.csv"))
    prow = pos_rows(out, cfg)
    wcsv(os.path.join(D, "positivity_counts.csv"), prow, POS_COLS)
    fired = ["%s (interp %d faces in %d f, flux %d cells in %d f)" % (r["tag"], r["interp_total"],
                                                                      r["interp_calls_active"], r["flux_total"],
                                                                      r["flux_calls_active"])
             for r in prow if r["interp_total"] or r["flux_total"]]
    checks["positivity"] = dict(n_tags=len(prow), processes=sum(r["processes"] for r in prow),
                                f_calls=sum(r["f_calls"] for r in prow), fired=fired,
                                errors=[r["tag"] for r in prow if r["errors"]])
    tabs = {}
    for f in sorted(os.listdir(os.path.join(out, "tables"))) if os.path.isdir(os.path.join(out, "tables")) else []:
        if f.endswith(".json"):
            tabs[f] = sha(os.path.join(out, "tables", f))
    cases = {}
    for c in JC.labels(cfg):
        rec = rjson(os.path.join(JJ.P(out)["cases"], c, "setup.json"), {}) or {}
        cases[c] = dict(Pr=JC.pr_of(c, cfg), changed_keys=rec.get("changed_keys"), diff_vs_stock=rec.get("diff_vs_stock"),
                        setup_files=(rec.get("setup") or {}).get("files"), start=rec.get("start"),
                        recon=(rec.get("setup") or {}).get("recon"),
                        reference_record_sha256=(sha(JJ.ref_record(out, c)) if os.path.isfile(JJ.ref_record(out, c))
                                                 else None))
    prov = dict(code_tree=os.environ.get("JX_TREE"), code_root=os.environ.get("S5_CODE_ROOT"),
                jaxfluids=cfg["jaxfluids"], config=cfg["_path"], config_sha256=cfg["_sha256"], spec=cfg["spec"],
                job=os.environ.get("SLURM_JOB_ID"), written=time.strftime("%FT%TZ", time.gmtime()),
                changes_rule=cfg["changes"], cases=cases, price_tables_sha256=tabs, inputs_sha256=shas,
                lock=dict(arm=ARM, flagset="lock6", predictor=cfg["twin"]["predictor"], use_nn1=cfg["use_nn1"],
                          lock_code_sha256=cfg["a_prime"]["lock_code_sha256"]),
                checks=dict(checks, stage=rjson(os.path.join(out, "checks", "stage.json")),
                            build=rjson(os.path.join(out, "checks", "build.json")),
                            bisect=rjson(os.path.join(out, "checks", "bisect.json")),
                            divergence=rjson(os.path.join(out, "checks", "divergence.json")),
                            smoke=rjson(os.path.join(out, "done", "smoke.json")),
                            vtable=rjson(os.path.join(out, "done", "vtable.json")),
                            s0=rjson(os.path.join(JJ.P(out)["s0"], "s0.json")),
                            rhs_identity_gate=rjson(os.path.join(out, "checks", "rhs_identity.json"))),
                herm_price_records=hrecs, positivity=checks["positivity"])
    JJ.wjson(os.path.join(D, "provenance.json"), prov)
    with open(os.path.join(D, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme(cfg, crows, runs, cen, out, prov))
    with open(os.path.join(D, "SHA256SUMS.txt"), "w") as fh:
        for f in sorted(os.listdir(D)):
            if f != "SHA256SUMS.txt" and os.path.isfile(os.path.join(D, f)):
                fh.write("%s  %s\n" % (sha(os.path.join(D, f)), f))
    ok = bool(runs) and bool(frows) and checks["Pe_equals_Re_Pr"] and not cen.get("error") and cen.get("class_sums_ok", False)
    JJ.done_phase(out, "tables", dict(ok=bool(ok), deliver=D, n_runs=len(runs)))
    print("[jx_tables] %d case rows, %d flow rows, %d runs, census %s -> %s (%s)" % (
        len(crows), len(frows), len(runs), cen.get("n_rows", cen.get("error")), D, "OK" if ok else "CHECK FAILED"))
    return 0 if ok else 6


if __name__ == "__main__":
    sys.exit(main())
