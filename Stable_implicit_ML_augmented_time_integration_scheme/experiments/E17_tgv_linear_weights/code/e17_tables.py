"""E17 tables (no jax; runs on ORCD in the final CPU job, or on the laptop on fetched copies).
    python e17_tables.py [e17_results_dir] [out_md] [e12_results_dir] [e15_results_dir] [e17_refdir] [e12_refdir]
Reads the E17 entries / plan, the WENO-Z comparison entries of E12 and E15 (Taylor-Green 128^3), computes the
cross-reference difference (linear vs WENO-Z h/4 references at t0 + K h_RK3) and writes report/E17_tables.md plus
results/xref.json and results/xref_slice.npz.  Empty populations print '-', never crash.
"""
import hashlib
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E17 = os.path.dirname(HERE)
EXP = os.path.dirname(E17)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E17, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E17, "report", "E17_tables.md")
E12R = sys.argv[3] if len(sys.argv) > 3 else os.path.join(EXP, "E12_cheap_variant_decisive", "results")
E15R = sys.argv[4] if len(sys.argv) > 4 else os.path.join(EXP, "E15_final_config_validation", "results")
REF17 = sys.argv[5] if len(sys.argv) > 5 else "/orcd/pool/005/sanaamz/E17/ref"
REF12 = sys.argv[6] if len(sys.argv) > 6 else "/orcd/pool/005/sanaamz/E12/ref"
SMOKE = os.path.basename(os.path.normpath(RES)).startswith("smoke")
CASE = "TGVL_64" if SMOKE else "TGVL_128"
WZCASE = "TGVr_64" if SMOKE else "TGVr_128"
NAME = "Taylor–Green 64³ (smoke)" if SMOKE else "Taylor–Green 128³"
FIELDS = ["ρ", "m_x", "m_y", "m_z", "E"]
ARMN = {"a": "adopted (E1 stop)", "cb": "current best (fixed 1e-6 stop)"}
SCHEME = ("new scheme (implicit slope, option-B weights, FD slope), exact-L SBDF2 predictor τ_P 1e-3, true G, chord "
          "frozen at u_n, κ′ preconditioner (5 factors: frozen-κ Jacobi-CG τ_CG 1e-3 + one exact-L correction), GCRO(10) "
          "with the Krylov space kept (item 1), τ_in 3e-3, caps 10 passes / 100 inner iterations, pass cap = fail; "
          "LINEAR reconstruction weights (0.1, 0.6, 0.3) in every f")
STOP = {"a": "E1 stop (ŝ ≤ 0.1 e_est) with the ruled floor fail-safe (floor over passes ≤ 1e-3‖G0‖ accepts at 10·floor, "
             "else the step fails)",
        "cb": "fixed ruled stop: ‖G‖ ≤ 1e-6‖G0‖, or 10·floor if floor ≤ 1e-3‖G0‖, else the step fails"}


def ld(base, eid):
    try:
        return json.load(open(os.path.join(base, "entries", eid.replace("|", "__") + ".json")))
    except Exception:
        return None


def row(base, eid):
    r = ld(base, eid)
    return r["row"] if r else None


def g(x, f="%.3g"):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f % x if math.isfinite(x) else str(x)
    return str(x)


def mt(M):
    return ("%g" % M).replace(".", "p")


def interp(pts, xq):
    """log-log interpolation of y at x = xq on the polyline through pts (sorted by x); None outside."""
    pts = sorted(p for p in pts if p[0] and p[1] and p[0] > 0 and p[1] > 0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= xq <= x1 and x1 > x0:
            t = (math.log(xq) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0)))
    return None


def ok_end(r):
    if not r or "steps" not in r:
        return False
    st = r["steps"]
    return bool(st) and not st[-1]["failed"] and st[-1]["j"] == r["n_intervals"] and st[-1].get("err") is not None


def march_totals(r):
    st = r["start"]
    fcs = [s.get("fcount") for s in r["steps"]]
    if any(x is None for x in fcs):
        return None, None
    return (st.get("fcount_start", 0.0) + sum(fcs), st["wall_rk3_s"] + st["wall_hist_s"] + sum(s["wall_s"] for s in r["steps"]))


def stops(r):
    d = {}
    for s in r.get("steps", []):
        d[s["stop_fired"]] = d.get(s["stop_fired"], 0) + 1
    return d


def stop_triplet(r, arm):
    d = stops(r)
    conv = d.get("E1", 0) if arm == "a" else d.get("S0_rel1e-6", 0)
    other = d.get("S0_rel1e-6", 0) if arm == "a" else 0
    fl = d.get("S0_floor_passes", 0)
    fail = sum(v for k, v in d.items() if k in ("FAIL_floor_gt_1e-3", "cap_hit", "nonfinite", "nonfinite_before_solve"))
    return conv, other, fl, fail


def lim_steps(r):
    """(total interp, total flux, max per step interp, max per step flux, steps with activation) over the new-scheme
    steps of a march (ops._f channel), plus the RK3 start interval."""
    ss = [s.get("limiter") or {} for s in r.get("steps", [])]
    if not ss or any("interp_faces" not in s for s in ss):
        return None
    ti = sum(s["interp_faces"] for s in ss)
    tf = sum(s["flux_sum"] for s in ss)
    mi = max(s["interp_faces"] for s in ss)
    mf = max(s["flux_sum"] for s in ss)
    na = sum(1 for s in ss if s["interp_faces"] + s["flux_sum"] > 0)
    si = r.get("limiter_start_interval")
    if isinstance(si, dict):
        ti += si["interp_faces"]
        tf += si["flux_sum"]
        mi = max(mi, si["max_step_interp"])
        mf = max(mf, si["max_step_flux"])
        na += si["steps_with_activation"]
    return ti, tf, mi, mf, na, sum(s["n_calls"] for s in ss)


def lim_acc(d):
    if not isinstance(d, dict):
        return None
    return d["interp_faces"], d["flux_sum"], d["max_step_interp"], d["max_step_flux"], d["steps_with_activation"], d["steps"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ cross reference
def xref(K, h, t0):
    out = {"status": "not_available"}
    pl = os.path.join(REF17, CASE, "h4_%06d.npy" % K)
    pz = os.path.join(REF12, WZCASE, "h4_%06d.npy" % K)
    if not (os.path.exists(pl) and os.path.exists(pz)):
        out["missing"] = [p for p in (pl, pz) if not os.path.exists(p)]
        return out, None
    r4z = row(E12R, "REF4|%s" % WZCASE) or {}
    rc15 = row(E15R, "REFCHK|%s" % WZCASE) or {}
    out.update({"file_linear": pl, "file_WENO_Z": pz, "sha256_linear": sha(pl), "sha256_WENO_Z": sha(pz),
                "E12_REF4_t0": r4z.get("t0"), "E12_REF4_h_rk3": r4z.get("h_rk3"), "E17_t0": t0, "E17_h_rk3": h,
                "same_start_state": (r4z.get("t0") == t0 and r4z.get("h_rk3") == h)})
    man = (rc15.get("manifest_sha256") or {}).get("h4_%06d" % K)
    out["E15_REFCHK_manifest_sha256"] = man
    out["sha_matches_E15_manifest"] = (man == out["sha256_WENO_Z"]) if man else None
    ul, uz = np.load(pl), np.load(pz)
    assert ul.dtype == np.float64 and uz.dtype == np.float64 and ul.shape == uz.shape
    d = ul - uz
    N = ul.shape[1]
    byf = []
    for i in range(5):
        rms = float(np.sqrt(np.mean(d[i] ** 2)))
        mz, ml = float(np.max(np.abs(uz[i]))), float(np.max(np.abs(ul[i])))
        byf.append({"field": FIELDS[i], "rms_abs": rms, "max_abs_diff": float(np.max(np.abs(d[i]))),
                    "max_abs_u_WZ": mz, "max_abs_u_lin": ml, "scheme_norm": rms / mz if mz > 0 else None,
                    "rms_abs_u_WZ": float(np.sqrt(np.mean(uz[i] ** 2)))})
    out["by_field"] = byf
    out["scheme_norm_total"] = float(np.sqrt(np.mean([b["scheme_norm"] ** 2 for b in byf])))
    k = np.fft.fftfreq(N) * N
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    edges = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
    masks = [("k=0", kk == 0)] + [("[%d,%d)" % e, (kk >= e[0]) & (kk < e[1])) for e in edges] + \
        [("[%d,%d]" % (N // 4, N // 2), (kk >= N // 4) & (kk <= N // 2)), ("corner |k|>%d" % (N // 2), kk > N // 2)]
    if N != 128:
        masks = [("k=0", kk == 0)] + [("[%d,%d)" % e, (kk >= e[0]) & (kk < e[1])) for e in edges if e[1] <= N // 4] + \
            [("[%d,%d]" % (N // 4, N // 2), (kk >= N // 4) & (kk <= N // 2)), ("corner |k|>%d" % (N // 2), kk > N // 2)]
    spec = {}
    for nm, q in (("diff", d), ("u_lin", ul), ("u_WZ", uz)):
        spec[nm] = []
        for i in range(5):
            Q = np.abs(np.fft.fftn(q[i])) ** 2 / float(N) ** 6
            spec[nm].append({lab: float(Q[m].sum()) for lab, m in masks})
            spec[nm][-1]["total"] = float(Q.sum())
            spec[nm][-1]["mean_square_check"] = float(np.mean(q[i] ** 2))
            spec[nm][-1]["n_modes"] = {lab: int(m.sum()) for lab, m in masks}
    out["spectra"] = spec
    out["shells"] = [lab for lab, _ in masks]
    out["status"] = "ok"
    sl = {"d_%d" % i: d[i][:, :, N // 2] for i in range(5)}
    return out, sl


# ------------------------------------------------------------------------------------------------ main
def main():
    L = ["# E17 tables (generated by code/e17_tables.py)", ""]
    p = None
    try:
        p = json.load(open(os.path.join(RES, "plan_%s.json" % CASE)))
    except Exception:
        pass
    su = row(RES, "SETUP|%s" % CASE) or {}
    r4, r2 = row(RES, "REF4|%s" % CASE) or {}, row(RES, "REF2|%s" % CASE) or {}
    rk = row(RES, "RK3c|%s" % CASE) or {}
    h = r4.get("h_rk3") or rk.get("h_rk3")
    t0 = r4.get("t0") or rk.get("t0")
    K = (p or {}).get("K") or r4.get("K")
    dx = r4.get("dx") or rk.get("dx")
    L += ["Case: %s, Mach 0.35, κ = 0.05 T³, Δx = %s, h_RK3 = %s, window t₀ = %s → t₀ + %s h_RK3 = %s. Every f of every "
          "method uses the LINEAR reconstruction weights d = (0.1, 0.6, 0.3) (fifth-order upwind); HLLC flux, positivity "
          "limiters (NASA flux limiter, interpolation limiter), viscous and heat terms unchanged." % (
              NAME, g((dx or [None])[0], "%.6g"), g(h, "%.6g"), g(t0, "%.10g"), g(K),
              g(t0 + K * h, "%.10g") if (t0 and h and K) else "–"), "",
          "End-time rule: each cell ends at T_M = ⌊K/M⌋·M·h_RK3 (the largest multiple of Δt ≤ K h_RK3); interval 1 = RK3 "
          "at h_RK3. Errors: scheme norm (per field RMS over every cell of x / max|u_ref,field|, then RMS over the 5 "
          "fields; no mask) against the linear-weight RK3 h/4 reference at the cell's own T_M. Cost columns (both "
          "measured): f-count = counted f calls + 0.055 per exact L + 0.012 per frozen-κ L (new scheme), counted f + "
          "f_heat × t_fheat/t_f + 0.012 per frozen-κ L (split), counted f (RK3); wall = plain seconds on L40S after a "
          "warm-up, device-synced, diagnostics excluded. 'scaled' = cost × K/(T_M/h_RK3) (cost per unit simulated time, "
          "declared). RK3 comparisons are EQUAL-TIME (RK3 at the same T_M).", ""]
    # ---------------- SETUP
    L += ["## Setup and sanity checks (entry SETUP)", ""]
    if su:
        ck = su.get("checks", {})
        cp = ck.get("code_path", {})
        lw = ck.get("limiter_counts_WZ_along_E12_h4_refs") or {}
        ll = ck.get("limiter_counts_lin_along_E12_h4_refs") or {}
        L += ["| check | value | verdict |", "|---|---|---|",
              "| ‖f_lin − f_WZ‖/‖f_WZ‖ at u(t₀) | %s (per field %s) | %s |" % (
                  g(ck.get("f_lin_vs_f_WZ_rel_l2")), [g(x) for x in ck.get("f_lin_vs_f_WZ_rel_l2_per_field") or []],
                  g(su.get("verdicts", {}).get("f_differs"))),
              "| WENO-Z residual rebuilt here vs the stored lane f | %s | %s |" % (
                  g(ck.get("f_WZ_vs_stored_lane_f_rel_l2")), g(su.get("verdicts", {}).get("WZ_residual_is_lane"))),
              "| reconstruction alone: max additivity defect / scale (3 axes × 2 sides) | %s | %s |" % (
                  g(su.get("additivity_max")), g(su.get("verdicts", {}).get("additivity_le_1e-14"))),
              "| reconstruction alone: max homogeneity defect / scale | %s | %s |" % (
                  g(su.get("homogeneity_max")), g(su.get("verdicts", {}).get("homogeneity_le_1e-14"))),
              "| impulse response = (2, −13, 47, 27, −3)/60 (max abs diff, j = 0 / 1) | %s | %s |" % (
                  [g((v or {}).get("max_abs_diff_vs_classical")) for v in
                   ((ck.get("recon_linear_weights") or {}).get("impulse_response_axis0") or {}).values()],
                  g(su.get("verdicts", {}).get("impulse_equals_classical_le_1e-14"))),
              "| contrast: WENO5-Z reconstruction additivity defect | %s | %s (nonlinear, as expected) |" % (
                  g(su.get("WENO5Z_additivity_max")), g(su.get("verdicts", {}).get("WENO5Z_not_additive_contrast"))),
              "| counted vs uncounted compilation of f_lin (rel. L2) | %s | %s |" % (
                  g(ck.get("counted_vs_uncounted_f_lin_rel_l2")), g(su.get("verdicts", {}).get("counted_vs_uncounted_le_1e-14"))),
              "| our scheme's f entry point is the counted f_lin (bitwise) | %s | %s |" % (
                  g(ck.get("ops_f_vs_FC_bitwise")), g(su.get("verdicts", {}).get("ops_f_is_FC"))),
              "| RK3 / reference / start-interval builders identical (bitwise) | %s | %s |" % (
                  g(cp.get("rk3_builders_bitwise_equal")), g(cp.get("rk3_builders_bitwise_equal"))),
              "| uncounted f disabled for every method | %s | %s |" % (
                  g(cp.get("uncounted_RC_f_disabled")), g(cp.get("uncounted_RC_f_disabled"))),
              "| t_f: uncounted / counted / WENO-Z (ms) | %s / %s / %s | – |" % (
                  g(ck.get("t_f_uncounted_ms"), "%.2f"), g(ck.get("t_f_counted_ms"), "%.2f"), g(ck.get("t_f_WZ_ms"), "%.2f")),
              "| limiter counts at u(t₀), linear f [interp faces, flux sum] | %s | – |" % ck.get("limiter_counts_at_u0_lin"),
              "| WENO-Z f at the %s stored E12 WENO-Z h/4 reference states: interp faces / flux sum / states with any "
              "activation | %s / %s / %s | – |" % (lw.get("n_states"), g(lw.get("interp_faces_total")),
                                                  g(lw.get("flux_sum_total")), lw.get("states_with_activation")),
              "| linear f at the same states | %s / %s / %s | – |" % (g(ll.get("interp_faces_total")),
                                                                     g(ll.get("flux_sum_total")),
                                                                     ll.get("states_with_activation")), ""]
        L += ["- Reconstruction read-back: %s; positivity block as parsed by JAX-Fluids: %s." % (
            {k: (su.get("recon") or {}).get(k) for k in ("setup_original", "live_class", "live_dr", "jvp_rule",
                                                          "lane_limiters")},
            (su.get("recon") or {}).get("positivity_readback")),
              "- Status: %s." % su.get("status"), ""]
    else:
        L += ["Not recorded.", ""]
    # ---------------- references
    rkby = {r["c"]: r for r in rk.get("rows", [])}
    L += ["## Row 6: reference (RK3 at h/4 and h/2) and its certificate", ""]
    if r4:
        cert = [(c, r) for c, r in sorted(rkby.items()) if r.get("p_obs") is not None]
        ps = [r["p_obs"] for _, r in cert]
        L += ["- Case %s; scheme SSP-RK3 at h/4 = %s (%s steps) and h/2 = %s (%s steps); Δx = %s; t₀ = %s → %s. Why: the "
              "error yardstick of every cell. What: one march each from the stored start, saved at %d checkpoints. "
              "Criterion: observed order of RK3 from (h, h/2, h/4) and the reference error e_ref = d₁/(2^p − 1) (p > 0.3, "
              "else d₁) ≤ 0.1 × each cell's error, else the cell is flagged RL. Result: status %s / %s; observed p over %d "
              "checkpoints: min %s, median %s, max %s; at T = K: p = %s, e_ref = %s." % (
                  NAME, g(r4.get("dt"), "%.4g"), r4.get("n_steps"), g(r2.get("dt"), "%.4g"), r2.get("n_steps"),
                  g((dx or [None])[0], "%.6g"), g(t0, "%.10g"), g(t0 + K * h, "%.10g") if (t0 and h and K) else "–",
                  len(r4.get("rows", [])), r4.get("status"), r2.get("status"), len(ps), g(min(ps) if ps else None),
                  g(statistics.median(ps) if ps else None), g(max(ps) if ps else None),
                  g(rkby.get(K, {}).get("p_obs")), g(rkby.get(K, {}).get("ref_err_est"))), ""]
        L += ["| c (h_RK3) | d₁ = ‖u_h/2 − u_h/4‖ | d₂ = ‖u_h − u_h/2‖ | p_obs | e_ref | RK3 error | RK3 RL |", "|---|---|---|---|---|---|---|"]
        for c, r in cert[:: max(1, len(cert) // 20)] + ([cert[-1]] if cert else []):
            L.append("| %d | %s | %s | %s | %s | %s | %s |" % (c, g(r.get("d1")), g(r.get("d2")), g(r.get("p_obs"), "%.2f"),
                                                             g(r.get("ref_err_est")), g(r.get("err")),
                                                             g(r.get("ref_err_est") is not None and r.get("err") and
                                                               r["ref_err_est"] > 0.1 * r["err"])))
        L.append("")
    else:
        L += ["Not recorded.", ""]
    # ---------------- RK3
    L += ["## Row 4: RK3 at h_RK3", ""]
    if rk:
        L += ["- Case %s; scheme SSP-RK3 (the counted linear-weight f); Δt = 1 × h_RK3 = %s; Δx = %s; t₀ → t₀ + %s h_RK3, "
              "%s steps. Why: the explicit baseline. What: one march with an instrumented f counter and a wall timer at "
              "every interval end of every cell. Criterion: f calls per step traced = run-time check; errors and observed "
              "order at the checkpoints. Result: status %s; f calls per step traced %s / run time %s; wall per step %s s "
              "(= %s t_f); error at T = K: %s." % (
                  NAME, g(h, "%.6g"), g((dx or [None])[0], "%.6g"), K, K, rk.get("status"),
                  rk.get("f_calls_per_rk3_step_traced"), rk.get("f_calls_per_rk3_step_runtime"),
                  g(rk.get("wall_per_rk3_step_s"), "%.4g"), g(rk.get("wall_per_rk3_step_over_t_f"), "%.2f"),
                  g(rkby.get(K, {}).get("err"))), ""]
    # ---------------- probe
    pr = row(RES, "PROBE|%s|a" % CASE) or {}
    L += ["## Row 1: probe of the adopted arm (20 steps per try)", ""]
    if pr:
        L += ["- Case %s; scheme: %s; %s. Δt = M × h_RK3 tried as below; Δx = %s; t₀ → t₀ + (21 M) h_RK3 (RK3 start "
              "interval + 20 steps). Why: the largest step the adopted arm handles. What: %s. Criterion: %s. Result: "
              "M_obs = %s." % (NAME, SCHEME, STOP["a"], g((dx or [None])[0], "%.6g"), pr.get("rule"), pr.get("criterion"),
                               pr.get("M_obs")), "",
              "| M | Δt | pass | steps | converged | clauses | failed at | reason | f-count/step | wall/step s | limiter: interp faces / flux sum (all steps) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for M, v in sorted((pr.get("tried") or {}).items(), key=lambda kv: int(kv[0])):
            lf = os.path.join(RES, "probe_limiter", ("PROBE|%s|a|x%s" % (CASE, mt(int(M)))).replace("|", "__") + ".json")
            lim = "–"
            try:
                z = json.load(open(lf))
                ls = [s["limiter"] for s in z["steps"] if s.get("limiter")]
                si = z.get("start_interval") or {}
                lim = "%s / %s" % (g(sum(s["interp_faces"] for s in ls) + si.get("interp_faces", 0.0)),
                                   g(sum(s["flux_sum"] for s in ls) + si.get("flux_sum", 0.0)))
            except Exception:
                pass
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                M, g(int(M) * h, "%.4g") if h else "–", g(v["pass"]), v["n_steps"], v.get("n_converged"), v.get("stops"),
                v.get("failed_at_interval"), v.get("fail_reason"), g(v.get("fcount_mean"), "%.1f"),
                g(v.get("wall_mean_s"), "%.2f"), lim))
        L.append("")
    else:
        L += ["Not recorded.", ""]
    # ---------------- rows 2 and 3
    curves = {"a": [], "cb": [], "split": []}
    errs_by_c = {"a": {}, "cb": {}}
    cells = {}
    Ms = (p or {}).get("Ms_new") or []
    for arm in ("a", "cb"):
        L += ["## Row %s: %s, linear weights" % ("2" if arm == "a" else "3", ARMN[arm]), "",
              "Scheme: %s; %s." % (SCHEME, STOP[arm]), "",
              "| M | Δt | T_M (h) | steps | status | %s / %s / floor / fail | passes mean / max | inner its total (mean per pass) | max final ‖G‖/‖G0‖ | error at T_M | RL | f-count | wall s | scaled f / wall | RK3 at T_M: f / wall / error | limiter interp / flux (total; max per step; steps active) |" % (
                  ("E1", "1e-6") if arm == "a" else ("1e-6", "–")),
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        cards = []
        for M in Ms:
            eid = "NEW|%s|x%s|%s" % (CASE, mt(M), arm)
            r = row(RES, eid)
            TM = (K // M) * M if K else None
            if r is None or "steps" not in r:
                L.append("| %s | %s | %s | – | %s | – | – | – | – | – | – | – | – | – | – | – |" % (
                    M, g(M * h, "%.4g") if h else "–", TM, (r or {}).get("status", "not recorded")))
                continue
            ss = r["steps"]
            c1, c2, fl, fa = stop_triplet(r, arm)
            pss = [s["passes"] for s in ss]
            inner = [sum(x or 0 for x in s.get("inner_its_per_pass") or []) for s in ss]
            gmax = max((s.get("G_final_over_G0") or 0.0) for s in ss) if ss else None
            fin = ok_end(r)
            err = ss[-1].get("err") if fin else None
            fcn, wl = march_totals(r)
            scale = K / float(TM) if TM else None
            rkT = rkby.get(TM, {})
            eref = rkT.get("ref_err_est")
            rl = (eref is not None and err is not None and eref > 0.1 * err)
            lm = lim_steps(r)
            for s in ss:
                if s.get("err") is not None and not s["failed"]:
                    errs_by_c[arm].setdefault(M, {})[s["c"]] = s["err"]
            if fin and fcn:
                curves[arm].append((M, fcn * scale, wl * scale, err, fcn, wl, TM))
            cells[(arm, M)] = {"err": err, "f": fcn, "wall": wl, "fin": fin}
            L.append("| %s | %s | %s | %s | %s | %s / %s / %s / %s | %s / %s | %s (%s) | %s | %s | %s | %s | %s | %s / %s | %s / %s / %s | %s |" % (
                M, g(M * h, "%.4g"), TM, len(ss), r.get("status"), c1, c2 if arm == "a" else "–", fl, fa,
                g(statistics.mean(pss) if pss else None, "%.2f"), max(pss) if pss else "–", sum(inner),
                g(sum(inner) / max(sum(pss), 1), "%.1f"), g(gmax), g(err), g(rl) if err else "–", g(fcn, "%.0f"),
                g(wl, "%.1f"), g(fcn * scale if fcn else None, "%.0f"), g(wl * scale if wl else None, "%.1f"),
                g(rkT.get("f_calls_cum")), g(rkT.get("wall_cum_s"), "%.1f"), g(rkT.get("err")),
                ("%s / %s; %s / %s; %s" % (g(lm[0]), g(lm[1]), g(lm[2]), g(lm[3]), lm[4])) if lm else "–"))
            res = ("completed to T_M, error %s (RK3 at T_M: %s; ratio %s), f-count %s (%s × RK3), wall %s s (%s × RK3)" % (
                g(err), g(rkT.get("err")), g(err / rkT["err"] if (err and rkT.get("err")) else None), g(fcn, "%.0f"),
                g(fcn / rkT["f_calls_cum"] if (fcn and rkT.get("f_calls_cum")) else None, "%.2f"), g(wl, "%.1f"),
                g(wl / rkT["wall_cum_s"] if (wl and rkT.get("wall_cum_s")) else None, "%.2f"))) if fin else (
                "FAILED at interval %s (%s)" % (r.get("failed_at_interval"), r.get("fail_reason")))
            cards.append("- **%s, %s, Δt = %d × h_RK3 = %s.** Case %s; scheme: the %s arm (above); Δx = %s; t₀ → t₀ + "
                         "%d h_RK3 = %s, 1 RK3 interval + %d new-scheme steps. Why: %s. What: a march from the stored "
                         "start with per-step stop clause, passes, inner iterations, true ‖G‖/‖G0‖, f calls, wall, "
                         "limiter counts. Criterion: no failed step; error at T_M vs the linear h/4 reference "
                         "(RL flag if e_ref > 0.1 × error). Result: %s." % (
                             ARMN[arm], NAME, M, g(M * h, "%.4g"), NAME, ARMN[arm], g((dx or [None])[0], "%.6g"), TM,
                             g(t0 + TM * h, "%.8g") if t0 else "–", (K // M) - 1,
                             "ladder point" + (" (M_obs from the probe)" if M == (p or {}).get("M_obs") and
                                               M not in [2, 5, 10, 20, 30, 40, 50, 60, 70] else ""), res))
        L += [""] + cards + [""]
    # ---------------- split
    L += ["## Row 5: RK3 + split implicit heat, conduction CG τ = 1e-10", ""]
    srows = []
    for M in ((p or {}).get("split") or {}).get("t10", []):
        r = row(RES, "SPLc|%s|x%s|t10" % (CASE, mt(M)))
        TM = (K // M) * M
        if not r or r.get("status") != "ok":
            srows.append("| %s | %s | %s | – | – | – | – | – | – |" % (M, g(M * h, "%.4g") if h else "–", (r or {}).get("status")))
            continue
        rr = r["rows"]
        err = next((x.get("err") for x in rr[::-1] if x["c"] == TM), None)
        fcn, wl = sum(x["fcount"] for x in rr), sum(x["wall_s"] for x in rr)
        cgi = sum(x["counts"]["cg_its"] for x in rr)
        lm = lim_acc(r.get("limiter"))
        if err:
            curves["split"].append((M, fcn * K / TM, wl * K / TM, err, fcn, wl, TM))
        srows.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            M, g(M * h, "%.4g"), sum(x["n_substeps"] for x in rr), g(err), g(fcn, "%.1f"), g(wl, "%.2f"), cgi,
            g(r.get("any_x_above_1")), ("%s / %s; %s / %s; %s of %s" % tuple(g(v) for v in lm)) if lm else "–"))
    rf = row(RES, "SPLFc|%s|t10" % CASE)
    if rf and rf.get("status") == "ok":
        lm = lim_acc(rf.get("limiter"))
        dts = [x["dt_over_h"] for x in rf["rows"]]
        if rf.get("err_T_end"):
            curves["split"].append(("own max", rf["fcount_total"], rf["wall_total_s"], rf["err_T_end"],
                                    rf["fcount_total"], rf["wall_total_s"], K))
        srows.append("| own max (CFL 0.9; mean %s h, min %s h) | – | %s | %s | %s | %s | %s | – | %s |" % (
            g(statistics.mean(dts), "%.1f"), g(min(dts), "%.1f"), rf["n_steps"], g(rf.get("err_T_end")),
            g(rf["fcount_total"], "%.1f"), g(rf["wall_total_s"], "%.2f"),
            sum(x["counts"]["cg_its"] for x in rf["rows"]), ("%s / %s; %s / %s; %s of %s" % tuple(g(v) for v in lm)) if lm else "–"))
    L += ["- Case %s; scheme: %s; Δx = %s; t₀ → T_M (all four ladder Δt divide K; own max ends at K h_RK3 with the last step "
          "shortened). Why: the fair split curve (tight conduction solve). What: Strang substeps, one per interval while "
          "Δt ≤ the CFL-0.9 limit, subdivided otherwise (flag 'x > 1'). Criterion: error at T vs the linear h/4 reference. "
          "Result: below." % (NAME, (rf or {}).get("method") or "Strang split, τ_CG 1e-10", g((dx or [None])[0], "%.6g")), "",
          "| M | Δt | substeps | error at T | f-count | wall s | CG its | x > 1 | limiter interp / flux (total; max per step; steps active of steps) |",
          "|---|---|---|---|---|---|---|---|---|"] + srows + [""]
    # ---------------- cost at equal error / error at equal cost
    L += ["## Cost at equal error and error at equal cost (log–log interpolation; costs scaled to K h_RK3)", ""]
    rkK = rkby.get(K, {})
    names = {"a": "adopted", "cb": "current best", "split": "split τ 1e-10"}
    for col, ci in (("f-count", 1), ("wall s", 2)):
        L += ["### Column: %s" % col, "",
              "| point | its error | its cost (scaled) | on adopted: cost at equal error / error at equal cost | on current best | on split | RK3 (one point, equal-time at K): cost / error |",
              "|---|---|---|---|---|---|---|"]
        for src in ("a", "cb", "split"):
            for pt in curves[src]:
                cellsx = []
                for dst in ("a", "cb", "split"):
                    if dst == src:
                        cellsx.append("(same curve)")
                        continue
                    ce = interp([(q[3], q[ci]) for q in curves[dst]], pt[3])
                    ec = interp([(q[ci], q[3]) for q in curves[dst]], pt[ci])
                    cellsx.append("%s (%s×) / %s (%s×)" % (g(ce), g(ce / pt[ci] if ce else None, "%.2f"), g(ec),
                                                           g(ec / pt[3] if ec else None, "%.2f")) if (ce or ec) else
                                  "outside the curve")
                rkc = rkK.get("f_calls_cum") if ci == 1 else rkK.get("wall_cum_s")
                L.append("| %s %s | %s | %s | %s | %s | %s | %s / %s |" % (
                    names[src], ("Δt = %s h" % pt[0]) if not isinstance(pt[0], str) else pt[0], g(pt[3]), g(pt[ci], "%.4g"),
                    cellsx[0], cellsx[1], cellsx[2], g(rkc, "%.4g"), g(rkK.get("err"))))
        L.append("")
    L += ["Ratios in parentheses: (interpolated cost ÷ the point's cost) and (interpolated error ÷ the point's error). "
          "'outside the curve' = no interpolation possible (the point's error or cost lies beyond the other curve's range).", ""]
    # ---------------- order
    L += ["## Order", ""]
    for arm in ("a", "cb"):
        e = errs_by_c[arm]
        ms = sorted(m for m in e if cells.get((arm, m), {}).get("fin"))
        sl = []
        for ma, mb in zip(ms, ms[1:]):
            com = sorted(set(e[ma]) & set(e[mb]))
            if not com:
                continue
            c = com[-1]
            ea, eb = e[ma][c], e[mb][c]
            sl.append("%s→%s h at c = %d: %s → %s, slope %s" % (ma, mb, c, g(ea), g(eb),
                                                               g(math.log(eb / ea) / math.log(mb / ma), "%.2f")))
        L.append("- %s (converged cells only): %s." % (ARMN[arm], "; ".join(sl) if sl else "–"))
    ps = [r["p_obs"] for r in rk.get("rows", []) if r.get("p_obs") is not None]
    L.append("- RK3 observed order p = log₂(d₂/d₁) over %d checkpoints: min %s, median %s, max %s (expected 3)." % (
        len(ps), g(min(ps) if ps else None), g(statistics.median(ps) if ps else None), g(max(ps) if ps else None)))
    sp = [q for q in curves["split"] if not isinstance(q[0], str)]
    sp = sorted(sp)
    L.append("- Split (τ 1e-10) error vs Δt slopes: %s (Strang ⇒ 2)." % (
        "; ".join("%s→%s h: %s" % (a[0], b[0], g(math.log(b[3] / a[3]) / math.log(b[0] / a[0]), "%.2f"))
                  for a, b in zip(sp, sp[1:])) or "–"))
    L.append("")
    # ---------------- side by side vs WENO-Z
    L += ["## Linear weights vs WENO-Z, side by side (WENO-Z cells against their own WENO-Z h/4 reference)", ""]
    pz12 = row(E12R, "PROBE|%s|a" % WZCASE) or {}
    pz15 = row(E15R, "PROBE|%s|a" % WZCASE) or {}
    L += ["- M_obs: linear adopted %s | WENO-Z adopted (E15) %s | WENO-Z current best (E12) %s; linear current best: "
          "not probed (same ladder as the adopted arm)." % (pr.get("M_obs"), pz15.get("M_obs") if pz15 else "pending / "
                                                           "not recorded", pz12.get("M_obs")), "",
          "| method | M | weights | status | stop clauses | passes mean | inner its total | max ‖G‖/‖G0‖ | error at T_M | f-count | wall s | limiter interp / flux |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, src_wz, lab in (("a", E15R, "E15"), ("cb", E12R, "E12")):
        Mz = sorted(set(Ms) | {int(f.split("__x")[1].split("__")[0]) for f in os.listdir(os.path.join(src_wz, "entries"))
                               if f.startswith("NEW__%s__x" % WZCASE) and f.endswith("__a.json")}
                    if os.path.isdir(os.path.join(src_wz, "entries")) else set(Ms))
        for M in Mz:
            for wl_, base, eid in (("linear", RES, "NEW|%s|x%s|%s" % (CASE, mt(M), arm)),
                                   ("WENO-Z (%s)" % lab, src_wz, "NEW|%s|x%s|a" % (WZCASE, mt(M)))):
                r = row(base, eid)
                if r is None or "steps" not in r:
                    L.append("| %s | %s | %s | %s | – | – | – | – | – | – | – | – |" % (
                        ARMN[arm], M, wl_, (r or {}).get("status", "not run / pending" if wl_ != "linear" else "not in ladder")))
                    continue
                ss = r["steps"]
                fcn, wll = march_totals(r)
                lm = lim_steps(r)
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    ARMN[arm], M, wl_, r.get("status"), stops(r),
                    g(statistics.mean([s["passes"] for s in ss]) if ss else None, "%.2f"),
                    sum(sum(x or 0 for x in s.get("inner_its_per_pass") or []) for s in ss),
                    g(max((s.get("G_final_over_G0") or 0.0) for s in ss) if ss else None),
                    g(ss[-1].get("err") if ok_end(r) else None), g(fcn, "%.0f"), g(wll, "%.1f"),
                    ("%s / %s" % (g(lm[0]), g(lm[1]))) if lm else "not recorded"))
    for wl_, base, eid in (("linear", RES, "RK3c|%s" % CASE), ("WENO-Z (E12)", E12R, "RK3c|%s" % WZCASE)):
        r = row(base, eid) or {}
        rr = {x["c"]: x for x in r.get("rows", [])}
        lm = lim_acc(r.get("limiter"))
        L.append("| RK3 | 1 | %s | %s | – | – | – | – | %s | %s | %s | %s |" % (
            wl_, r.get("status", "–"), g(rr.get(K, {}).get("err")), g(rr.get(K, {}).get("f_calls_cum")),
            g(rr.get(K, {}).get("wall_cum_s"), "%.1f"), ("%s / %s" % (g(lm[0]), g(lm[1]))) if lm else "not recorded"))
    for M in [2, 5, 10, 20] if not SMOKE else [5]:
        for wl_, base, eid in (("linear", RES, "SPLc|%s|x%s|t10" % (CASE, mt(M))),
                               ("WENO-Z (E15, τ 1e-10)", E15R, "SPLc|%s|x%s|t10" % (WZCASE, mt(M))),
                               ("WENO-Z (E12, τ 1e-6)", E12R, "SPLc|%s|x%s" % (WZCASE, mt(M)))):
            r = row(base, eid) or {}
            rr = r.get("rows", [])
            err = next((x.get("err") for x in rr[::-1] if x.get("c") == K), None)
            lm = lim_acc(r.get("limiter"))
            L.append("| split | %s | %s | %s | – | – | – | – | %s | %s | %s | %s |" % (
                M, wl_, r.get("status", "not run / pending"), g(err), g(sum(x["fcount"] for x in rr) if rr else None, "%.1f"),
                g(sum(x["wall_s"] for x in rr) if rr else None, "%.2f"), ("%s / %s" % (g(lm[0]), g(lm[1]))) if lm else "not recorded"))
    for wl_, base, eid in (("linear", RES, "SPLFc|%s|t10" % CASE), ("WENO-Z (E15, τ 1e-10)", E15R, "SPLFc|%s|t10" % WZCASE),
                           ("WENO-Z (E12, τ 1e-6)", E12R, "SPLFc|%s" % WZCASE)):
        r = row(base, eid) or {}
        lm = lim_acc(r.get("limiter"))
        L.append("| split own max | – | %s | %s | %s steps | – | – | – | %s | %s | %s | %s |" % (
            wl_, r.get("status", "not run / pending"), r.get("n_steps"), g(r.get("err_T_end")), g(r.get("fcount_total"), "%.1f"),
            g(r.get("wall_total_s"), "%.2f"), ("%s / %s" % (g(lm[0]), g(lm[1]))) if lm else "not recorded"))
    L += ["", "WENO-Z limiter counts: E12 and E15 discarded the counter ('not recorded'); the counts of the WENO-Z f at "
          "the E12 WENO-Z reference states are in the setup table.", ""]
    # ---------------- limiter summary
    L += ["## Limiter activations, every cell (interpolation limiter = limited cell faces; NASA flux limiter = Σ(1 − θ) "
          "over faces; JAX-Fluids sums both over the 3 directions and the fields: per-field counts are not available)", "",
          "| cell | f calls (or steps) counted | interp faces total | flux sum total | max per step interp / flux | steps with activation |",
          "|---|---|---|---|---|---|"]
    for nm, d in (("reference h/4", lim_acc(r4.get("limiter"))), ("reference h/2", lim_acc(r2.get("limiter"))),
                  ("RK3 at h_RK3", lim_acc(rk.get("limiter")))):
        L.append("| %s | %s steps | %s | %s | %s / %s | %s |" % ((nm,) + ((g(d[5]), g(d[0]), g(d[1]), g(d[2]), g(d[3]), d[4]) if d else ("–",) * 6)))
    for arm in ("a", "cb"):
        for M in Ms:
            r = row(RES, "NEW|%s|x%s|%s" % (CASE, mt(M), arm))
            lm = lim_steps(r) if r and "steps" in r else None
            L.append("| %s %s h | %s f calls + %s RK3 start steps | %s | %s | %s / %s | %s |" % (
                ARMN[arm], M, (g(lm[5]) if lm else "–"), M, *((g(lm[0]), g(lm[1]), g(lm[2]), g(lm[3]), lm[4]) if lm else ("–",) * 5)))
    for M in ((p or {}).get("split") or {}).get("t10", []):
        r = row(RES, "SPLc|%s|x%s|t10" % (CASE, mt(M))) or {}
        d = lim_acc(r.get("limiter"))
        L.append("| split %s h | %s flow steps | %s | %s | %s / %s | %s |" % ((M,) + ((g(d[5]), g(d[0]), g(d[1]), g(d[2]), g(d[3]), d[4]) if d else ("–",) * 6)))
    d = lim_acc((rf or {}).get("limiter"))
    L.append("| split own max | %s flow steps | %s | %s | %s / %s | %s |" % (((g(d[5]), g(d[0]), g(d[1]), g(d[2]), g(d[3]), d[4]) if d else ("–",) * 6)))
    L.append("")
    # ---------------- cross reference
    L += ["## Cross-reference difference: linear-weight h/4 reference − WENO-Z h/4 reference at t₀ + K h_RK3", ""]
    xr, sl = (xref(K, h, t0) if (K and h) else ({"status": "no plan"}, None))
    json.dump(xr, open(os.path.join(RES, "xref.json"), "w"), indent=1)
    if sl is not None:
        np.savez(os.path.join(RES, "xref_slice.npz"), **sl)
    if xr.get("status") == "ok":
        L += ["- Files: %s (sha256 %s) and %s (sha256 %s). Same start state: E12 REF4 t₀ = %s, h_RK3 = %s vs E17 t₀ = %s, "
              "h_RK3 = %s → %s. E15 REFCHK manifest sha of the WENO-Z file: %s (match %s)." % (
                  xr["file_linear"], xr["sha256_linear"][:16], xr["file_WENO_Z"], xr["sha256_WENO_Z"][:16],
                  xr["E12_REF4_t0"], xr["E12_REF4_h_rk3"], xr["E17_t0"], xr["E17_h_rk3"], g(xr["same_start_state"]),
                  (xr["E15_REFCHK_manifest_sha256"] or "no E15 REFCHK entry")[:16], g(xr["sha_matches_E15_manifest"])),
              "- Population: every cell of the full periodic box (no mask); spectra by numpy FFT of the full periodic box, "
              "no window, no mask; |k| in integer mode numbers.", "",
              "| field | RMS of difference (raw units) | max abs difference | normalising max|u_WZ| | max|u_lin| | scheme norm RMS/max|u_WZ| |",
              "|---|---|---|---|---|---|"]
        for b in xr["by_field"]:
            L.append("| %s | %s | %s | %s | %s | %s |" % (b["field"], g(b["rms_abs"]), g(b["max_abs_diff"]),
                                                       g(b["max_abs_u_WZ"], "%.6g"), g(b["max_abs_u_lin"], "%.6g"),
                                                       g(b["scheme_norm"])))
        L += ["", "- Total scheme norm (RMS over the 5 fields): %s." % g(xr["scheme_norm_total"]), "",
              "Energy per spherical shell, Σ_shell |q̂_k|²/N⁶ (shells + k = 0 sum to the mean of q²):", ""]
        sh = xr["shells"]
        L += ["| field | quantity | " + " | ".join(sh) + " | total | modes check |", "|---|---|" + "---|" * (len(sh) + 2)]
        for i in range(5):
            for nm in ("diff", "u_lin", "u_WZ"):
                s = xr["spectra"][nm][i]
                L.append("| %s | %s | %s | %s | %s |" % (FIELDS[i], nm, " | ".join(g(s[x]) for x in sh), g(s["total"]),
                                                        "mean q² %s" % g(s["mean_square_check"])))
        L += ["", "Modes per shell: %s." % xr["spectra"]["diff"][0]["n_modes"], ""]
    else:
        L += ["Not available: %s." % xr, ""]
    # ---------------- appendix
    L += ["## Appendix: unit costs and jobs", "", "| entry | job | node | t_f ms | t_L/t_f | t_Lκ/t_f | t_fheat/t_f |", "|---|---|---|---|---|---|---|"]
    for f in sorted(os.listdir(os.path.join(RES, "entries"))) if os.path.isdir(os.path.join(RES, "entries")) else []:
        z = json.load(open(os.path.join(RES, "entries", f)))
        r = z.get("row") or {}
        u = r.get("unit") or {}
        tf = u.get("t_f_ms")
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (z.get("entry_id"), z.get("job_id"), z.get("node"), g(tf, "%.2f"),
                                                         g(u.get("t_L_exact_ms") / tf if (tf and u.get("t_L_exact_ms")) else None, "%.3f"),
                                                         g(u.get("t_L_frozen_ms") / tf if (tf and u.get("t_L_frozen_ms")) else None, "%.3f"),
                                                         g(u.get("t_fG_ms") / tf if (tf and u.get("t_fG_ms")) else None, "%.3f")))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    json.dump({k: [list(map(lambda v: v if not isinstance(v, float) or math.isfinite(v) else None, q)) for q in c]
               for k, c in curves.items()}, open(os.path.join(RES, "curves.json"), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
