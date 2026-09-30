"""E3 combine (CPU, numpy only):  python e3_combine.py --cases Q1 K1 G125 [--tag ""] [--out results]

Reads runs/<case>/analysis/post.csv + setup/<case>/plan.json (+ rung.json limiter totals) and writes
<out>/{ladder.csv, norms.csv, h_acc.csv, checks.json, summary.json}.

Definitions (every value carries its population and field; fields rho, mom, E, T; populations e3_common):
  e_m(t)        = rms_P(u_{dt0/m}(t) - u_ref(t)), m = 1, 2, 4 (raw, reference = dt0/8)
  e_m^R(t)      = e_m / (1 - (m/8)^3)            (Richardson correction of the reference's own error, p = 3)
  p_succ(t)     = log2( ||u_dt0 - u_dt0/2|| / ||u_dt0/2 - u_dt0/4|| )      (reference-free observed order)
  p_ref12, p_ref24 = log2(e_1/e_2), log2(e_2/e_4)
  K(t)          = e_2^R / h_2^3,  h_2 = dt0/2    (measured RK3 error constant)
  N_k(t)        = rms_P(d^k u/dt^k), 7-node FD, spacing S1 = dt0 (reference steps x 8)
  model         e_p(h, t) = C h^p t N_{p+1}(t)    (p-th order one-step method; for u' = J u + c, RK3's
                leading global error is exactly (t h^3/24) u''''(t), so C_RK3 = 1/24)
  C_cal(t)      = e_2^R / (h_2^3 t N_4(t))       (RK3-calibrated constant; the gate compares it with 1/24)
  local ratio   = local_err(h) / ((h^4/24) N_4)  (one step of size h = dt0/m from u_ref(t_k))
  tol(t)        = rms_P(u_64ref(t) - R u_128(t)) (spatial error) where the case has 128^3; else
                  tol = 1e-2 and 1e-3 x rms_P(u_ref(t)) ("rel1e-2", "rel1e-3")
  h_acc(p,t)    = (tol / (C t N_{p+1}))^(1/p), C in {1, C_cal};  gain = h_acc / h_RK3(t)
  h_RK3(t), h_heat(t) (c_p form), h_ac(t): the adaptive 64^3 run's step and JAX-Fluids formula limits at t
  (nearest log row; e3_plan.py).
Gates (L003, pre-registered 2026-09-26, evaluated on the smooth populations and fields rho, mom, E):
  G1 order     : p_succ in [2.7, 3.3] in >= 80% of the (t, field) cells of each smooth population
  G2 predict   : C_cal / (1/24) in [0.5, 2] in >= 80% of the cells (the x2 rule of the spec); if not: STOP
  G2L local    : local ratio (h = dt0/2) in [0.5, 2] in >= 80% of the cells (diagnostic for G2); local gates
                 use only cells with h^4 ||PE|| > 1e-14 rms(u) (above round-off; excluded fraction reported)
  G3 ref       : e_4 (reference vs dt0/4) <= 0.1 tol at every t (tol = spatial error, or rel 1e-3)
  G4 L008      : rms(FD_1 - f(u)) / rms(f(u)) <= 1e-4 at every t
  G5 limiters  : limiter totals zero on every rung (rungs take different step counts; nonzero = report rates)
  G8 Taylor    : rms of the last Taylor term of the 64^3 time shift <= 0.1 tol at every t (shift is negligible)
  G6 fronts    : |R_s - R_s(fronts.csv of the archived adaptive run)| <= 2 dx where both exist (blast cases)
  G7 FD vs AD  : fraction >= 0.8 of (t, field, k <= 4) cells with min over FD spacings of
                 rms(FD_k - AD_k)/rms(AD_k) <= 1e-2 (two routes, L008; the rest = AD norm below the FD floor;
                 N_k = AD norms whenever e3_ad.py ran, FD s = dt0 otherwise; column N_source)
  G2PE / G2LPE : as G2 / G2L with the AD principal error vector PE instead of N_4/24 (report ratio = scheme
                 constant, coordinator 2026-09-26); G2LV: rms(local_err - h^4 PE)/rms(local_err) (vector check)
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

import e3_common as C

FIELDS3 = ("rho", "mom", "E")
TOL_FLOOR = 1e-8            # tolerance floor: tol = max(spatial error, 1e-8 rms_P(u_ref))
RO_FLOOR = 1e-14            # one-step truncation h^4 ||PE|| must exceed 1e-14 x rms(u) (~50 eps) to be testable
P_BAND = (2.7, 3.3)
FRAC = 0.8


# h_acc bases (coordinator 2026-09-26): every h_acc carries its basis.
#   exact-LMM : linear multistep, local truncation error exactly C_{p+1} h^{p+1} u^{(p+1)} (no trees), so the AD
#               norm N_{p+1} is an exact principal-error predictor; normalized error constants: BDF4 -12/125,
#               AM4 (3-step Adams-Moulton, beta_k = 3/8) -19/720 (Hairer-Norsett-Wanner I, III.2).  SBDF4 (Ascher-Ruuth-
#               Wetton 1995) = BDF4 implicit part (-12/125) + a 4th-order extrapolation of the explicit term whose
#               extra error (12/25) h^5 g^(4) needs d^4/dt^4 of the explicit part (not computed): the SBDF4 row is the
#               implicit part only, i.e. an upper bound on its h_acc.
#   RK-PE     : RK3 with its AD principal local-error vector PE (e = h^3 t ||PE||).
#   norm-bound: C = 1 x N_{p+1} (any p-th order one-step method; RK-type schemes such as ARK4(3)6L[2]SA can cancel,
#               so this is a bound, not a prediction);  norm-RK3cal: C = C_cal (RK3-calibrated, as E3_SPEC 5).
#   Global model for every basis: e(h, t) = |C| h^p t N (exact leading order for u' = J u + c, J constant).
def scheme_list(Nk, Ccal, PE):
    out = []
    for p in (1, 2, 3, 4):
        out.append(("p%d_C1" % p, "norm-bound", p, "1", 1.0, Nk(p + 1)))
        out.append(("p%d_Ccal" % p, "norm-RK3cal", p, "cal", Ccal, Nk(p + 1)))
    out += [("RK3_PE", "RK-PE", 3, "PE", 1.0, PE),
            ("BDF4", "exact-LMM", 4, "12/125", 12.0 / 125.0, Nk(5)),
            ("AM4", "exact-LMM", 4, "19/720", 19.0 / 720.0, Nk(5)),
            ("SBDF4_impl", "exact-LMM (implicit BDF4 part only; upper bound on h_acc)", 4, "12/125", 12.0 / 125.0, Nk(5)),
            ("ARK4", "norm-bound (RK-type, cancellation possible)", 4, "1", 1.0, Nk(5))]
    return out


def load_post(cid, tag, sfx=""):
    p = os.path.join(C.E3, "runs", cid + tag, "analysis" + sfx, "post.csv")
    V = {}
    with open(p) as fh:
        rd = csv.DictReader(fh)
        assert rd.fieldnames == ["case", "k", "t", "pop", "field", "quantity", "variant", "value"], rd.fieldnames
        for r in rd:
            V[(int(r["k"]), r["pop"], r["field"], r["quantity"], r["variant"])] = float(r["value"])
    return V


def fin(x):
    return x is not None and np.isfinite(x)


def safe_log2(a, b):
    return math.log2(a / b) if fin(a) and fin(b) and a > 0 and b > 0 else float("nan")


def frac_in(vals, lo, hi):
    v = [x for x in vals if fin(x)]
    return (sum(lo <= x <= hi for x in v) / len(v)) if v else float("nan"), len(v)


def combine_case(spec, tag, rows_ladder, rows_norms, rows_hacc):
    """spec = "<case>" (ladder from the IC) or "<case>@K" (rungs restarted from u_ref(t_K); the model time is
    tau = t - t_K, the time over which the rung has accumulated error)."""
    cid, K = (spec.split("@")[0], int(spec.split("@")[1])) if "@" in spec else (spec, 0)
    sfx = ("_s%02d" % K) if K else ""
    plan = json.load(open(C.plan_path(cid, tag)))
    V = load_post(cid, tag, sfx)
    popinfo = json.load(open(os.path.join(C.E3, "runs", cid + tag, "analysis" + sfx, "populations.json")))["per_output"]
    N, n_out, out_dt, dt0 = plan["N"], plan["n_out"], plan["out_dt"], plan["dt0"]
    dx = 1.0 / N
    pops = sorted({key[1] for key in V if key[3] == "ref_rms"})
    smooth = [p for p in C.SMOOTH_POPS[plan["pops"]] if p in pops]
    lim = {int(r["k"]): r for r in plan.get("limits_at_outputs", [])}
    has128 = any(key[3] == "space_err_rms" for key in V)
    assert has128 == bool(C.CASES.get(cid, {}).get("run128")) or tag, (cid, has128)      # review H2: no silent tol switch
    has_ad = all(fin(V.get((k, "full", "E", "deriv_rms", "k1_ad"))) for k in range(K + 1, n_out + 1))   # per CASE
    n_expect = (n_out - K) * len(FIELDS3)
    tolkinds = ["space128"] if has128 else ["rel1e-2", "rel1e-3"]
    def rung_dt(m):
        rj = json.load(open(os.path.join(C.ladder_run_dir(cid, N, m, tag) + sfx, "tables", "rung.json")))
        return float(rj["dt"])
    h = {m: rung_dt(m) for m in (1, 2, 4)}          # restart rungs may use dt0_K > dt0 (restart_n0)
    # one-step local tests (e3_ladder, reference run only): h_loc = dt0/m from u_ref(t_k), target = M_REF/m reference
    # steps later - the PLAN dt0, not the restart rung step dt0_K (h[m]); incident 2026-09-29 (G2L/G2LPE used h[2])
    h_loc = {m: dt0 / m for m in C.LOCAL_M}
    dref_rec = float(json.load(open(os.path.join(C.ladder_run_dir(cid, N, C.M_REF, tag), "tables", "rung.json")))["dt"])
    for m in C.LOCAL_M:         # machine check: h_loc == the step the ladder recorded for the local test (M_REF/m ref steps)
        assert abs(h_loc[m] - (C.M_REF // m) * dref_rec) <= 1e-12 * h_loc[m], ("h_loc vs ladder", spec, m, h_loc[m], dref_rec)
    h_ref = dt0 / C.M_REF
    G = defaultdict(list)          # gate cells
    t_s = K * out_dt
    ups = {int(M): v for M, v in json.load(open(os.path.join(C.E3, "runs", cid + tag, "analysis" + sfx,
                                                           "populations.json"))).get("up_rungs", {}).items()}
    hU = {}
    for M in ups:
        pj = os.path.join(C.ladder_run_dir(cid, N, -M, tag) + sfx, "tables", "rung.json")
        hU[M] = float(json.load(open(pj))["dt"])
    for k in range(K + 1, n_out + 1):
        t = k * out_dt
        tau = t - t_s               # accumulation time of the rung error (= t for the ladder from the IC)
        L = lim.get(k, {})
        hrk3 = L.get("h_RK3")
        for pop in pops:
            for fld in C.FIELDS:
                g = lambda q, v="": V.get((k, pop, fld, q, v), float("nan"))
                ref = g("ref_rms")
                e = {m: g("err_rms", str(m)) for m in (1, 2, 4)}
                eR = {m: e[m] / (1.0 - (h_ref / h[m]) ** 3) for m in (1, 2, 4)}
                s12, s24 = g("succ_rms", "1-2"), g("succ_rms", "2-4")
                p_succ = safe_log2(s12, s24)
                p12, p24 = safe_log2(eR[1], eR[2]), safe_log2(eR[2], eR[4])
                # up rungs (restart ladders): dt = M dt0; reference correction 1 - (1/(8M))^3
                eU = {M: g("err_rms", "x%d" % M) for M in ups}
                eU = {M: v for M, v in eU.items() if fin(v)}
                eUR = {M: v / (1.0 - (h_ref / hU[M]) ** 3) for M, v in eU.items()}
                hs_all = [hU[M] for M in eUR] + [h[m] for m in (1, 2, 4) if fin(eR[m])]
                es_all = list(eUR.values()) + [eR[m] for m in (1, 2, 4) if fin(eR[m])]
                ok_fit = [(a_, b_) for a_, b_ in zip(hs_all, es_all) if a_ > 0 and b_ > 0]
                p_fit = (float(np.polyfit(np.log([a_ for a_, _ in ok_fit]), np.log([b_ for _, b_ in ok_fit]), 1)[0])
                         if len(ok_fit) >= 3 else float("nan"))
                Mtop = max(eUR) if eUR else None
                p_up = (math.log(eUR[Mtop] / eR[1]) / math.log(hU[Mtop] / h[1])
                        if Mtop and fin(eR[1]) and eR[1] > 0 and eUR[Mtop] > 0 else float("nan"))
                h_tested = max(hs_all) if hs_all else float("nan")
                # coarse-pair order: the two largest tested steps (the regime h_acc extrapolates from)
                srt = sorted(ok_fit, key=lambda x: -x[0])
                p_coarse = (math.log(srt[0][1] / srt[1][1]) / math.log(srt[0][0] / srt[1][0])
                            if len(srt) >= 2 and srt[0][0] > srt[1][0] else float("nan"))
                ad_f = has_ad and fld != "T"          # T has no AD route: FD s = dt0, labelled in N_source
                Nk = lambda kk: g("deriv_rms", ("k%d_ad" % kk) if ad_f else ("k%d_s%d" % (kk, C.S1)))
                N4 = Nk(4)
                PE = g("pe_rms")
                Ccal = eR[2] / (h[2] ** 3 * tau * N4) if fin(N4) and N4 > 0 else float("nan")
                for m in (1, 2, 4):
                    rows_ladder.append(dict(case=cid, start_k=K, k=k, t=t, tau=tau, pop=pop, field=fld, m=m, h=h[m], err_rms=e[m],
                                            err_rel=e[m] / ref if ref > 0 else float("nan"), err_rich=eR[m],
                                            K=eR[m] / h[m] ** 3, err_linf=g("err_linf", str(m)),
                                            succ_rms=(s12 if m == 1 else s24 if m == 2 else float("nan")),
                                            p_succ=p_succ if m == 1 else float("nan"),
                                            p_fit_all_rungs=p_fit if m == 1 else float("nan"),
                                            p_coarse=p_coarse if m == 1 else float("nan"),
                                            p_up=p_up if m == 1 else float("nan"),
                                            h_max_tested=h_tested,
                                            h_lambda_diff_max=h[m] * V.get((k, pop, "-", "lambda_diff_max", ""), float("nan")),
                                            h_lambda_diff_median=h[m] * V.get((k, pop, "-", "lambda_diff_median", ""), float("nan")),
                                            p_ref=(p12 if m == 1 else p24 if m == 2 else float("nan")),
                                            local_err=g("local_err_rms", str(m)),
                                            local_pred=(h_loc[m] ** 4 / 24.0) * N4,
                                            local_pred_PE=h_loc[m] ** 4 * PE,
                                            local_vs_PE=g("local_vs_pe", str(m)),
                                            pred_A=C.C_RK3 * h[m] ** 3 * tau * N4, pred_PE=h[m] ** 3 * tau * PE,
                                            N_source="ad" if ad_f else "fd_s%d" % C.S1, ref_rms=ref))
                for M, eMR in eUR.items():
                    rows_ladder.append(dict(case=cid, start_k=K, k=k, t=t, tau=tau, pop=pop, field=fld, m="x%d" % M,
                                            h=hU[M], err_rms=eU[M], err_rel=eU[M] / ref if ref > 0 else float("nan"),
                                            err_rich=eMR, K=eMR / hU[M] ** 3, err_linf=float("nan"),
                                            succ_rms=g("succ_rms", "x%d-1" % M), p_succ=float("nan"),
                                            p_fit_all_rungs=float("nan"), p_coarse=float("nan"), p_up=float("nan"),
                                            h_max_tested=h_tested,
                                            h_lambda_diff_max=hU[M] * V.get((k, pop, "-", "lambda_diff_max", ""), float("nan")),
                                            h_lambda_diff_median=hU[M] * V.get((k, pop, "-", "lambda_diff_median", ""), float("nan")),
                                            p_ref=float("nan"), local_err=float("nan"), local_pred=float("nan"),
                                            local_pred_PE=float("nan"), local_vs_PE=float("nan"),
                                            pred_A=C.C_RK3 * hU[M] ** 3 * tau * N4,
                                            pred_PE=hU[M] ** 3 * tau * PE,
                                            N_source="ad" if ad_f else "fd_s%d" % C.S1, ref_rms=ref))
                for kk in range(1, 6):
                    n8, n4 = g("deriv_rms", "k%d_s%d" % (kk, C.S1)), g("deriv_rms", "k%d_s%d" % (kk, C.S2))
                    row = dict(case=cid, start_k=K, k=k, t=t, pop=pop, field=fld, deriv=kk, N_ad=g("deriv_rms", "k%d_ad" % kk),
                               N_s8=n8, N_s4=n4,
                               rel_s8_s4=abs(n8 - n4) / n8 if fin(n8) and n8 > 0 else float("nan"),
                               fd1_vs_f=(g("fd1_vs_f") if kk == 1 else float("nan")), ref_rms=ref)
                    best = (float("nan"), None)
                    for S in C.FD_SPACINGS:
                        row["N_s%d" % S] = g("deriv_rms", "k%d_s%d" % (kk, S))
                        dv = g("fd_vs_ad", "k%d_s%d" % (kk, S))
                        row["fdad_s%d" % S] = dv
                        if fin(dv) and not (fin(best[0]) and best[0] <= dv):
                            best = (dv, S)
                    row["fdad_best"], row["fdad_best_s"] = best
                    rows_norms.append(row)
                # tolerance and h_acc
                # tolerance floor (coordinator 2026-09-26, pre-registered): tol >= TOL_FLOOR x rms_P(u_ref), so a
                # population whose spatial error sits at round-off (uniform ambient, early times) cannot set h_acc
                tols = {}
                if has128:
                    tols["space128"] = max(g("space_err_rms"), TOL_FLOOR * ref) if fin(ref) else float("nan")
                else:
                    tols["rel1e-2"], tols["rel1e-3"] = 1e-2 * ref, 1e-3 * ref
                tol_floored = bool(has128 and fin(ref) and not (g("space_err_rms") >= TOL_FLOOR * ref))
                schemes = scheme_list(Nk, Ccal, PE if fld != "T" else float("nan"))
                for tk_, tol in tols.items():
                    for (scheme, basis, p, cv, Cc, Np1) in schemes:
                            ok = fin(tol) and tol > 0 and fin(Np1) and Np1 > 0 and fin(Cc) and Cc > 0
                            ha = (tol / (Cc * tau * Np1)) ** (1.0 / p) if ok else float("nan")
                            rows_hacc.append(dict(case=cid, start_k=K, k=k, t=t, tau=tau, pop=pop, field=fld, scheme=scheme, basis=basis,
                                                  p=p, C=cv,
                                                  N_source="ad" if ad_f else "fd_s%d" % C.S1,
                                                  C_value=Cc, tol_kind=tk_, tol=tol, tol_floored=tol_floored,
                                                  N_p1=Np1, h_acc=ha, h_max_tested=h_tested,
                                                  extrapolation=ha / h_tested if fin(ha) and fin(h_tested) else float("nan"),
                                                  h_RK3=hrk3, gain=ha / hrk3 if fin(ha) and hrk3 else float("nan"),
                                                  h_heat_cp=L.get("h_heat_cp"), h_heat_cv=L.get("h_heat_cv"),
                                                  h_ac=L.get("h_ac")))
                    # measured power law of the RK3 ladder itself: e(h) = e_top (h / h_top)^p_fit, p_fit = least-squares
                    # slope over all rungs at this (t, pop, field); h_top = largest tested step (no model, no norm)
                    e_top = max(es_all) if es_all else float("nan")
                    okm = fin(tol) and tol > 0 and fin(p_fit) and p_fit > 0.5 and fin(e_top) and e_top > 0
                    ham = h_tested * (tol / e_top) ** (1.0 / p_fit) if okm else float("nan")
                    rows_hacc.append(dict(case=cid, start_k=K, k=k, t=t, tau=tau, pop=pop, field=fld, scheme="RK3_fit",
                                          basis="measured RK3 power law (p_fit over all rungs)", p=p_fit, C="fit",
                                          N_source="-", C_value=e_top, tol_kind=tk_, tol=tol, tol_floored=tol_floored,
                                          N_p1=float("nan"), h_acc=ham, h_max_tested=h_tested,
                                          extrapolation=ham / h_tested if fin(ham) else float("nan"),
                                          h_RK3=hrk3, gain=ham / hrk3 if fin(ham) and hrk3 else float("nan"),
                                          h_heat_cp=L.get("h_heat_cp"), h_heat_cv=L.get("h_heat_cv"), h_ac=L.get("h_ac")))
                    # RK3 upward extrapolation with p = 3 from the largest tested step (coarse pairs give p ~ 3; the
                    # lower order appears only at the fine end, below the tested range) - the conservative RK3 basis
                    ok3 = fin(tol) and tol > 0 and fin(e_top) and e_top > 0
                    ha3 = h_tested * (tol / e_top) ** (1.0 / 3.0) if ok3 else float("nan")
                    rows_hacc.append(dict(case=cid, start_k=K, k=k, t=t, tau=tau, pop=pop, field=fld, scheme="RK3_top3",
                                          basis="measured RK3 error at the largest tested step, h^3 upward", p=3, C="top",
                                          N_source="-", C_value=e_top, tol_kind=tk_, tol=tol, tol_floored=tol_floored,
                                          N_p1=float("nan"), h_acc=ha3, h_max_tested=h_tested,
                                          extrapolation=ha3 / h_tested if fin(ha3) else float("nan"),
                                          h_RK3=hrk3, gain=ha3 / hrk3 if fin(ha3) and hrk3 else float("nan"),
                                          h_heat_cp=L.get("h_heat_cp"), h_heat_cv=L.get("h_heat_cv"), h_ac=L.get("h_ac")))
                # gate cells
                if pop in smooth and fld in FIELDS3:
                    above_ro = fin(PE) and h_loc[2] ** 4 * PE > RO_FLOOR * ref      # truncation above round-off
                    G["G1_" + pop].append(p_succ)
                    G["PFIT_" + pop].append(p_fit)
                    G["PC_" + pop].append(p_coarse)
                    G["G2_" + pop].append(Ccal / C.C_RK3 if fin(Ccal) else float("nan"))
                    G["G2PE_" + pop].append(eR[2] / (h[2] ** 3 * tau * PE) if fin(PE) and PE > 0 else float("nan"))
                    lpe = g("local_err_rms", "2") / (h_loc[2] ** 4 * PE) if fin(PE) and PE > 0 and above_ro else float("nan")
                    G["G2LPE_" + pop].append(lpe)
                    G["G2LV_" + pop].append(g("local_vs_pe", "2") if above_ro else float("nan"))
                    lr = g("local_err_rms", "2") / ((h_loc[2] ** 4 / 24.0) * N4) if fin(N4) and N4 > 0 and above_ro \
                        else float("nan")
                    G["G2L_" + pop].append(lr)
                    G["RO_" + pop].append(0.0 if above_ro else 1.0)
                    tolg = g("space_err_rms") if has128 else 1e-3 * ref
                    G["G3_" + pop].append(e[4] / tolg if fin(tolg) and tolg > 0 else float("nan"))
                    G["G4_" + pop].append(g("fd1_vs_f"))
                    tl = g("space_taylor_last") if has128 else float("nan")
                    G["G8_" + pop].append(tl / tolg if has128 and fin(tolg) and tolg > 0 else float("nan"))
                    for kk in range(1, 5):
                        dvs = [g("fd_vs_ad", "k%d_s%d" % (kk, S)) for S in C.FD_SPACINGS]
                        dvs = [x for x in dvs if fin(x)]
                        G["G7_" + pop].append(min(dvs) if dvs else float("nan"))
    checks = {}
    for pop in smooth:
        f1, n1 = frac_in(G["G1_" + pop], *P_BAND)
        f2, n2 = frac_in(G["G2_" + pop], 0.5, 2.0)
        f2l, n2l = frac_in(G["G2L_" + pop], 0.5, 2.0)
        g3 = [x for x in G["G3_" + pop] if fin(x)]
        g4 = [x for x in G["G4_" + pop] if fin(x)]
        g8 = [x for x in G["G8_" + pop] if fin(x)]
        g7 = [x for x in G["G7_" + pop] if fin(x)]
        checks[pop] = {
            "G1_order": {"frac_in_band": f1, "n": n1, "band": P_BAND, "pass": bool(f1 >= FRAC),
                         "p_fit_all_rungs_frac_in_band": frac_in(G["PFIT_" + pop], *P_BAND)[0],
                         "p_coarse_frac_in_band": frac_in(G["PC_" + pop], *P_BAND)[0],
                         "p_coarse_median": float(np.nanmedian(G["PC_" + pop])) if G["PC_" + pop] else None,
                         "p_fit_min": float(np.nanmin(G["PFIT_" + pop])) if G["PFIT_" + pop] else None,
                         "p_fit_max": float(np.nanmax(G["PFIT_" + pop])) if G["PFIT_" + pop] else None,
                         "p_succ_min": float(np.nanmin(G["G1_" + pop])) if n1 else None,
                         "p_succ_max": float(np.nanmax(G["G1_" + pop])) if n1 else None},
            "G2_prediction_x2": {"frac_in_band": f2, "n": n2, "pass": bool(f2 >= FRAC),
                                 "Ccal_over_C_RK3_min": float(np.nanmin(G["G2_" + pop])) if n2 else None,
                                 "Ccal_over_C_RK3_max": float(np.nanmax(G["G2_" + pop])) if n2 else None},
            "G2L_local_x2": {"frac_in_band": f2l, "n": n2l, "pass": bool(f2l >= FRAC),
                             "min": float(np.nanmin(G["G2L_" + pop])) if n2l else None,
                             "max": float(np.nanmax(G["G2L_" + pop])) if n2l else None},
            "G3_ref_vs_dt0_4_over_tol_max": {"value": max(g3) if g3 else None, "n": len(g3), "n_expected": n_expect,
                                             "pass": bool(len(g3) == n_expect and max(g3) <= 0.1)},
            "G4_fd1_vs_f_max": {"value": max(g4) if g4 else None, "n": len(g4), "n_expected": n_expect,
                                "pass": bool(len(g4) == n_expect and max(g4) <= 1e-4)},
            "G8_taylor_last_over_tol_max": ({"value": max(g8), "n": len(g8), "n_expected": n_expect,
                                             "pass": bool(len(g8) == n_expect and max(g8) <= 0.1)} if has128 else
                                            {"value": None, "pass": None, "note": "no 128^3 tolerance"}),
            "G7_fd_plateau_vs_ad_max_k<=4": {"value": frac_in(g7, 0.0, 1e-2)[0] if g7 else None, "n": len(g7),
                                             "max": max(g7) if g7 else None,
                                             "pass": bool(g7 and frac_in(g7, 0.0, 1e-2)[0] >= FRAC),
                                             "note": "value = fraction of (t, field, k<=4) cells where FD at its best "
                                                     "spacing agrees with AD to 1e-2; the rest are cells where the "
                                                     "AD norm lies below the FD round-off/truncation floor"},
            "local_cells_below_roundoff_frac": float(np.mean(G["RO_" + pop])) if G["RO_" + pop] else None,
            "G2PE_global_x2": dict(zip(("frac_in_band", "n"), frac_in(G["G2PE_" + pop], 0.5, 2.0)),
                                   min=float(np.nanmin(G["G2PE_" + pop])) if G["G2PE_" + pop] else None,
                                   max=float(np.nanmax(G["G2PE_" + pop])) if G["G2PE_" + pop] else None),
            "G2LPE_local_x2": dict(zip(("frac_in_band", "n"), frac_in(G["G2LPE_" + pop], 0.5, 2.0)),
                                   min=float(np.nanmin(G["G2LPE_" + pop])) if G["G2LPE_" + pop] else None,
                                   max=float(np.nanmax(G["G2LPE_" + pop])) if G["G2LPE_" + pop] else None),
            "G2LV_local_minus_h4PE_rel_max": {"value": float(np.nanmax(G["G2LV_" + pop])) if G["G2LV_" + pop] else None}}
        for key in ("G2PE_global_x2", "G2LPE_local_x2"):
            checks[pop][key]["pass"] = bool(fin(checks[pop][key]["frac_in_band"]) and checks[pop][key]["frac_in_band"] >= FRAC)
    # G5 limiter totals
    tots = {}
    for m in C.LADDER_M:
        rj = json.load(open(os.path.join(C.ladder_run_dir(cid, N, m, tag) + (sfx if m != C.M_REF else ""),
                                         "tables", "rung.json")))
        tots[m] = rj["limiter_totals"]
    # rungs take different step counts, so totals can only be compared as "zero on every rung" (review LOW)
    checks["G5_limiters"] = {"totals": tots, "pass": all(v.get("ni", 0) == 0 and v.get("nf", 0) == 0 for v in tots.values())}
    checks["has_ad"] = has_ad
    if not has_ad:   # AD-based gates were not run: report None, not FAIL (review M4)
        for pop in smooth:
            for key in ("G7_fd_plateau_vs_ad_max_k<=4", "G2PE_global_x2", "G2LPE_local_x2"):
                checks[pop][key]["pass"] = None
                checks[pop][key]["note"] = "not run (no AD derivatives)"
    # G6 fronts
    d6 = []
    for k, inf in popinfo.items():
        if inf.get("R_s") is not None and inf.get("R_s_fronts_csv") is not None:
            d6.append(abs(inf["R_s"] - inf["R_s_fronts_csv"]) / dx)
    checks["G6_fronts_max_cells"] = {"value": max(d6) if d6 else None, "n": len(d6),
                                     "pass": bool(d6 and max(d6) <= 2.0) if d6 else None}
    checks["tol_kinds"] = tolkinds
    checks["smooth_pops"] = smooth
    checks["start_k"] = K
    return plan, checks, tolkinds, smooth


def summarize(spec, plan, checks, tolkinds, smooth, rows_ladder, rows_hacc):
    cid, K = (spec.split("@")[0], int(spec.split("@")[1])) if "@" in spec else (spec, 0)
    L = [r for r in rows_hacc if r["case"] == cid and r["start_k"] == K]
    rows_ladder = [r for r in rows_ladder if r["start_k"] == K]
    lim = plan.get("limits_at_outputs", [])[1:]
    s = {"case": cid, "start_k": K, "t_start": K * plan["out_dt"], "dt0": plan["dt0"], "dt_min_adaptive": plan["dt_min_adaptive"],
         "t_at_dt_min": plan.get("t_at_dt_min"),
         "h_heat_cp_min": min((r["h_heat_cp"] for r in lim if fin(r.get("h_heat_cp"))), default=None),
         "h_heat_cv_min": min((r["h_heat_cv"] for r in lim if fin(r.get("h_heat_cv"))), default=None),
         "h_ac_min": min((r["h_ac"] for r in lim if fin(r.get("h_ac"))), default=None),
         "h_RK3_min_at_outputs": min((r["h_RK3"] for r in lim if fin(r.get("h_RK3"))), default=None),
         "per_pop": {}}
    pops = sorted({r["pop"] for r in L})
    for pop in pops:
        d = {}
        lad = [r for r in rows_ladder if r["case"] == cid and r["pop"] == pop and r["field"] in FIELDS3 and r["m"] == 1]
        ps = [r["p_succ"] for r in lad if fin(r["p_succ"])]
        d["p_succ_range"] = [min(ps), max(ps)] if ps else None
        d["p_succ_frac_in_band"] = frac_in(ps, *P_BAND)[0] if ps else None
        for tk_ in tolkinds:
            for scheme in sorted({r["scheme"] for r in L}):
                if True:
                    sel = [r for r in L if r["pop"] == pop and r["field"] in FIELDS3 and r["tol_kind"] == tk_
                           and r["scheme"] == scheme and fin(r["h_acc"])]
                    if not sel:
                        continue
                    rmin = min(sel, key=lambda r: r["h_acc"])
                    gmin = min((r for r in sel if fin(r["gain"])), key=lambda r: r["gain"], default=None)
                    d["%s|%s" % (tk_, scheme)] = {"basis": sel[0]["basis"], "p": sel[0]["p"],
                        "extrapolation_at_min": rmin.get("extrapolation"), "h_max_tested_at_min": rmin.get("h_max_tested"),
                        "tol_floored_at_min": rmin.get("tol_floored"),
                        "h_acc_min": rmin["h_acc"], "t_at_min": rmin["t"], "field_at_min": rmin["field"],
                        "gain_min": gmin["gain"] if gmin else None, "t_gain_min": gmin["t"] if gmin else None,
                        "field_gain_min": gmin["field"] if gmin else None}
        s["per_pop"][pop] = d
    # time windows reported separately (registry "windows", e.g. TGV/KH pre/post transition)
    for wn, (w0, w1) in C.CASES.get(cid, {}).get("windows", {}).items():
        for pop in pops:
            for tk_ in tolkinds:
                for scheme in sorted({r["scheme"] for r in L}):
                    sel = [r for r in L if r["pop"] == pop and r["field"] in FIELDS3 and r["tol_kind"] == tk_
                           and r["scheme"] == scheme and fin(r["h_acc"]) and w0 - 1e-9 <= r["t"] <= w1 + 1e-9]
                    if not sel:
                        continue
                    rmin = min(sel, key=lambda r: r["h_acc"])
                    gmin = min((r for r in sel if fin(r["gain"])), key=lambda r: r["gain"], default=None)
                    s["per_pop"][pop]["win:%s[%g,%g]|%s|%s" % (wn, w0, w1, tk_, scheme)] = {
                        "basis": sel[0]["basis"], "p": sel[0]["p"], "h_acc_min": rmin["h_acc"], "t_at_min": rmin["t"],
                        "gain_min": gmin["gain"] if gmin else None, "extrapolation_at_min": rmin.get("extrapolation")}
    s["gates"] = checks
    return s


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.10g" % v if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(C.E3, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows_ladder, rows_norms, rows_hacc = [], [], []
    checks_all, summ = {}, {}
    for cid in a.cases:
        plan, checks, tolkinds, smooth = combine_case(cid, a.tag, rows_ladder, rows_norms, rows_hacc)
        checks_all[cid] = checks
        summ[cid] = summarize(cid, plan, checks, tolkinds, smooth, rows_ladder, rows_hacc)
    write_csv(os.path.join(a.out, "ladder.csv"), rows_ladder)
    write_csv(os.path.join(a.out, "norms.csv"), rows_norms)
    write_csv(os.path.join(a.out, "h_acc.csv"), rows_hacc)
    C.json_atomic(os.path.join(a.out, "checks.json"), {"definitions": __doc__, "cases": checks_all})
    C.json_atomic(os.path.join(a.out, "summary.json"), summ)
    for cid in a.cases:
        print("== E3 combine %s gates: %s" % (cid, json.dumps(
            {pop: {g: (v.get("pass") if isinstance(v, dict) else v) for g, v in d.items()}
             if isinstance(d, dict) and pop in summ[cid]["per_pop"] else
             (d.get("pass") if isinstance(d, dict) else d) for pop, d in checks_all[cid].items()})), flush=True)


if __name__ == "__main__":
    main()
