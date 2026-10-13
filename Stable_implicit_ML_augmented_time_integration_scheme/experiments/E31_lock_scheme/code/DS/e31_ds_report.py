"""E31 lane DS: report/stage0_refs_S.md from results/DS/entries (laptop, no jax).  Numbers only from entries.
Every ratio recomputed here; consistency checks printed into the report (a failed check is flagged, not hidden)."""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
ENT = os.path.join(E31, "results", "DS", "entries")
OUT = os.path.join(E31, "report", "stage0_refs_S.md")
sys.path.insert(0, HERE)
CASES = {
    "TGV128": ("Taylor–Green 128³", 1.019992646953953e-04, 400, 1200, [2, 5, 10, 20, 40, 80, 120, 150, 200, 300]),
    "TGV64": ("Taylor–Green 64³", 4.0801502738578e-04, 200, 600, [2, 5, 10, 20, 40, 80, 120]),
    "TGVm_64": ("Taylor–Green P3 64³", 0.0002730562676330205, 400, 1200, [1, 2, 5, 10, 20, 50, 100, 150, 200]),
    "KHr_64": ("Kelvin–Helmholtz lowest stiffness 64³", 0.0003834593551573516, 400, 400, [1, 2, 5, 10, 20, 50, 75, 100]),
    "KHm_64": ("Kelvin–Helmholtz largest Mach 64³", 0.00011266830175945046, 400, 1200, [1, 2, 5, 10, 20, 50, 100, 150, 200]),
    "SLABprm_64": ("slab with pressure 64³", 0.001229579318116269, 400, 400, [1, 2, 3, 5, 10, 20, 50]),
}
for _c in list(CASES):
    _n, _h, _K, _KX, _l = CASES[_c]
    CASES[_c] = (_n + " [upwind-5]", _h, _K, _KX, _l)
    if _c in ("KHr_64", "KHm_64", "SLABprm_64"):
        CASES[_c + "_wz"] = (_n + " [WENO5-Z]", _h, _K, _KX, _l)
ORDER = ["TGV128", "TGV64", "TGVm_64", "KHr_64", "KHm_64", "SLABprm_64", "KHr_64_wz", "KHm_64_wz", "SLABprm_64_wz"]
RK3L = [1, 1.25, 1.5, 1.75, 2, 2.5, 3]


def mt(M):
    return ("%g" % M).replace(".", "p")


def load(eid):
    p = os.path.join(ENT, eid.replace("|", "__") + ".json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def row(eid):
    r = load(eid)
    return r["row"] if r else None


def g(x, f="%.3g"):
    return "—" if x is None else (f % x)


def err_at(r, c):
    if not r:
        return None
    e = r.get("errs") or {}
    return e.get(str(c), e.get(c))


def refcheck(c, k):
    """R = e(h)/e(h/2) at k (both vs the h/4 reference), p = log2(R-1), e_ref = e(h/2)/(2^p-1)."""
    e1, e2 = err_at(row("RK3L|%s|x1" % c), k), err_at(row("RK3H|%s" % c), k)
    if e1 is None or e2 is None:
        return None
    R = e1 / e2
    p = math.log2(R - 1.0) if R > 1.0 else float("nan")
    eref = e2 / (2.0 ** p - 1.0) if p == p and p > 0 else float("nan")
    return {"k": k, "e_h": e1, "e_h2": e2, "R": R, "p": p, "e_ref": eref}


def h8_section(c):
    r8 = row("REF8|%s" % c)
    if not r8:
        return []
    name, h, K, KX, lad = CASES[c]
    out = ["", "%s, RK3 at Δt_RK3/8 (status %s): distance of the Δt_RK3/4 reference from the Δt_RK3/8 run, and the "
           "check (Δt_RK3/2, Δt_RK3/4 against Δt_RK3/8):" % (name, r8.get("status")), "",
           "| time | e(h/4 vs h/8) | e(h/2 vs h/8) | R₈ = e(h/2)/e(h/4) | p₈ = log2(R₈−1) |", "|---|---|---|---|---|"]
    rh = row("RK3H|%s" % c) or {}
    e2_8 = {x["c"]: x.get("err_vs_h8") for x in rh.get("rows") or [] if x.get("err_vs_h8") is not None}
    for rr in r8.get("rows") or []:
        k = rr["c"]
        if (k % 100 == 0 or k in (10, 50)) and rr.get("err_h4_vs_h8") is not None:
            e4 = rr["err_h4_vs_h8"]
            e2 = rr.get("err_h2_vs_h8", e2_8.get(k))
            R8 = e2 / e4 if e2 else None
            p8 = math.log2(R8 - 1) if R8 and R8 > 1 else None
            out.append("| %d | %.3e | %s | %s | %s |" % (k, e4, g(e2, "%.3e"), g(R8, "%.3f"), g(p8, "%.2f")))
    return out


def main():
    L = ["# E31 Stage 0 — references and comparators, S family (lane DS)", "",
         "Source: `results/DS/entries/*.json` (driver `code/DS/e31_ds.py`, chain `code/DS/ds_job.slurm`, ORCD L40S, "
         "mit_preemptable). Same f for every entry: E26's linear upwind-5 reconstruction (d = 0.1, 0.6, 0.3), HLLC, "
         "positivity limiters on, κ = κ0 T³, float64, no clipping, `--xla_gpu_deterministic_ops=true` set before jax "
         "import. Walls device-synced, compile and warm-up excluded, error evaluation excluded. Errors in the scheme "
         "norm (field scales of the reference state) at the stated time, measured against RK3 at Δt_RK3/4. "
         "Times are multiples of Δt_RK3 from t0. Reconstruction is in brackets after every case name ([upwind-5] = "
         "E26 LinState; [WENO5-Z] = the lane states' own setup via lane K's weno5z_switch(), Amendment 1); never mixed "
         "within a comparison: every [WENO5-Z] error is against the [WENO5-Z] reference.", ""]
    L += ["## 0. Findings, deviations, ledger", "",
          "- **Reuse (ORDERS J2):** none. E30 references cover 400 Δt_RK3 only and have no states at t_s ± M; E17's "
          "Taylor–Green 128³ reference covers 400 only and ran without the deterministic flag; E26's Taylor–Green 64³ ran "
          "without the flag. All references were rerun. KHm_64 [upwind-5] reproduces E30's RK3 and RK3H errors to 4 "
          "digits at 50–400 Δt_RK3.",
          "- **Saved states (oracle starts, spec §3 v2.2):** `/orcd/pool/005/sanaamz/E31/DS/ref/<case>/h4_%06d.npy`. "
          "The index is the multiple of Δt_RK3 from t0, and the t0 state is included. The 64³ cases have every index up "
          "to the extended window. Taylor–Green 128³ has 0, 2, 5, every 10 to 1200, and 95, 98, 102, 105. Every ladder "
          "rung, t_s = 100 and t_s ± M are present, verified by each case's T0 entry (bitwise u0, missing list empty). A "
          "later bisection rung gets its state from a short Δt_RK3/4 resume from the nearest earlier saved state.",
          "- **KH WENO5-Z arm (Amendment 1):** selected only through `code/K/k_comp.py` (weno5z_switch, recon_info_wz). "
          "The stored Kelvin–Helmholtz lane f IS the WENO5-Z f: f(u0) matches the stored f_C with relative difference 0.0 "
          "on both states, against 8.8e-2 for the linear f. Finding: with WENO5-Z (ε = 1e-30), RK3 does not converge at "
          "its order on these states beyond ~100 Δt_RK3. R ≈ 1.8–2.4, p ≤ 0.83 at 400; against Δt_RK3/8, KHr_64_wz keeps "
          "p₈ ≤ 0.5 from 100 on, and KHm_64_wz gives p₈ ≈ 1.2–1.5 (both far from 3). The linear twins give p = 2.90 (KHr) and 1.97 / 2.83 (KHm at 400 / 1200). **Sanaa's ruling "
          "(2026-10-13): the WENO5-Z Kelvin–Helmholtz arms are robustness-only for now.** Their Δt_RK3/8 references "
          "exist (REF8: KHr_64_wz to 400, KHm_64_wz to 1200; states h8_%06d.npy every 10 Δt_RK3), so an error bar "
          "e(h/4 vs h/8) is available: KHr_64_wz 1.32e-8 at 100, 4.49e-9 at 400; KHm_64_wz 1.18e-8 at 100, 3.69e-8 at "
          "400, 5.52e-8 at 1200 (full tables in §1).",
          "- **Slab:** p ≤ 0.5 persists with Δt_RK3/8 → robustness-only (spec §3). RK3 errors at 400 are not monotone "
          "in M: 1.47e-5 at M = 1, 1.05e-5 at 1.25. This is explained by the reference itself: e(h/4 vs h/8) = 3.2e-6 at "
          "400, the same size, so these are differences of unconverged solutions. Every other case is monotone in M "
          "for RK3 (h/2, 1, 1.25, 2) and for the split ladder at the order-window end.",
          "- **KHm_64 [upwind-5]:** reference-check p dips to 1.7–2.0 between 100 and 400 Δt_RK3 (2.72 at 50, 2.83 at "
          "1200). The same happens in E30. The e_ref formula then gives a conservative (larger) bar.",
          "- **Jobs:** e31_DS 25665264 (mit_preemptable, 5.5 h guard). The preemptable successor 25671789 starved for "
          "5 h and was cancelled once empty. The last 8 entries ran in e31_DSn 25700560 (mit_normal_gpu, L40S, per the "
          "coordinator), with entry claims.",
          "- **Interpretations (declared):** non-divisor rungs run floor(window/M) steps, with the error at floor(window/M)·M. "
          "The RK3 ladder runs on the extended window, with errors also read at the order-window end on the way. The split "
          "ladder refuses a rung whose M Δt_RK3 exceeds the split's acoustic step at t0 (E26 rule); its own largest step "
          "is the acoustic CFL 0.9 step recomputed every step (SPLF). One-step split cell = one Strang step of M Δt_RK3 "
          "from u(t_s), refused above the acoustic step at u(t_s).",
          "- **Incident:** importing k_comp replaced `e26_gpu.checkpoints`, so seven WENO5-Z split cells recorded a "
          "KeyError. Fixed, the entries were quarantined (not deleted) and rerun; see docs/INCIDENT_LOG.md 2026-10-12 "
          "20:55.",
          "- **Ledger of variants:** none. Every entry is the E26 RK3 / corrected split on the stated f; the only "
          "additions are references (h/4, h/2, h/8) and state saving.", ""]
    # ---------------------------------------------------------------- reference checks
    L += ["## 1. Reference checks (spec §3)", "",
          "R = e(Δt_RK3)/e(Δt_RK3/2), p = log2(R−1), e_ref = e(Δt_RK3/2)/(2^p−1); both errors against the Δt_RK3/4 run. "
          "Expected p ≈ 3 (RK3).", "",
          "| case | Δt_RK3 | time (×Δt_RK3) | e(Δt_RK3) | e(Δt_RK3/2) | R | p | e_ref | ref states |", "|---|---|---|---|---|---|---|---|---|"]
    CHK = {}
    for c in ORDER:
        name, h, K, KX, lad = CASES[c]
        rf = row("REF|%s" % c)
        states = ("%d files, %s" % (len(rf.get("points") or []), "ok" if rf.get("status") == "ok" else rf.get("status"))) if rf else "pending"
        for k in sorted({K, KX}):
            ck = refcheck(c, k)
            CHK[(c, k)] = ck
            if ck:
                L.append("| %s | %.3e | %d | %.3e | %.3e | %.3f | %.2f | %.2e | %s |" % (
                    name, h, k, ck["e_h"], ck["e_h2"], ck["R"], ck["p"], ck["e_ref"], states))
            else:
                L.append("| %s | %.3e | %d | — | — | — | — | — | %s |" % (name, h, k, states))
    for c8 in ("SLABprm_64", "KHr_64_wz", "KHm_64_wz", "SLABprm_64_wz"):
        L += h8_section(c8)
    # (old single-case slab block retired)
    r8 = None
    if r8:
        L += ["", "Slab, RK3 at Δt_RK3/8 (status %s): distance of the Δt_RK3/4 reference from the Δt_RK3/8 run, and the "
              "check (Δt_RK3/2, Δt_RK3/4 against Δt_RK3/8):" % r8.get("status"), "",
              "| time | e(h/4 vs h/8) | e(h/2 vs h/8) | R₈ = e(h/2)/e(h/4) | p₈ = log2(R₈−1) |", "|---|---|---|---|---|"]
        rh = row("RK3H|SLABprm_64") or {}
        e2_8 = {r["c"]: r.get("err_vs_h8") for r in rh.get("rows") or [] if r.get("err_vs_h8") is not None}
        for rr in r8.get("rows") or []:
            k = rr["c"]
            if k in (100, 200, 300, 400) and rr.get("err_h4_vs_h8") is not None:
                e4 = rr["err_h4_vs_h8"]
                e2 = e2_8.get(k)
                R8 = e2 / e4 if e2 else None
                p8 = math.log2(R8 - 1) if R8 and R8 > 1 else None
                L.append("| %d | %.3e | %s | %s | %s |" % (k, e4, g(e2, "%.3e"), g(R8, "%.3f"), g(p8, "%.2f")))
    # ---------------------------------------------------------------- Table A
    L += ["", "## 2. Table A — largest admissible Δt, comparators", "",
          "RK3 ladder M ∈ {1, 1.25, 1.5, 2, 3} (+ bisection) over the extended window; instability = non-finite or error "
          "above 10× the reference norm. Split: the case ladder over the extended window (a rung is refused when M Δt_RK3 "
          "exceeds the split's acoustic step 0.9 Δx/(c+|u|)max at t0) plus its own largest stable step (SPLF).", "",
          "| case | method | largest completed M (Δt) | smallest failed M | clause | acoustic CFL at ceiling | steps in window |",
          "|---|---|---|---|---|---|---|"]
    for c in ORDER:
        name, h, K, KX, lad = CASES[c]
        ok, bad = [], []
        for M in RK3L:
            r = row("RK3L|%s|x%s" % (c, mt(M)))
            if not r:
                continue
            (ok if r.get("completed") and r.get("n_steps_done", 0) >= 5 else bad).append((M, r))
        if ok or bad:
            mo = max(ok, key=lambda x: x[0]) if ok else None
            mb = min([b for b in bad if not mo or b[0] > mo[0]], key=lambda x: x[0], default=None)
            L.append("| %s | RK3 | %s | %s | %s | %s | %s |" % (
                name, ("%g (%.3e)" % (mo[0], mo[0] * h)) if mo else "none",
                ("%g" % mb[0]) if mb else "not reached (lower bound)", mb[1].get("status") if mb else "—",
                g(mo[1].get("acoustic_cfl_max"), "%.3f") if mo else "—", mo[1].get("n_steps_done") if mo else "—"))
        ok, bad = [], []
        for M in lad:
            r = row("SPL|%s|x%d" % (c, M))
            if not r:
                continue
            (ok if r.get("completed") and r.get("n_intervals", 0) >= 5 else bad).append((M, r))
        if ok or bad:
            mo = max(ok, key=lambda x: x[0]) if ok else None
            mb = min([b for b in bad if not mo or b[0] > mo[0]], key=lambda x: x[0], default=None)
            cl = mb[1].get("status") if mb else "—"
            if mb and mb[1].get("dt_max_at_t0_over_h"):
                cl += " (split max at t0 = %.2f Δt_RK3)" % mb[1]["dt_max_at_t0_over_h"]
            L.append("| %s | split | %s | %s | %s | %s | %s |" % (
                name, ("%d (%.3e)" % (mo[0], mo[0] * h)) if mo else "none",
                ("%d" % mb[0]) if mb else "not reached (lower bound)", cl,
                g(mo[1].get("acoustic_cfl_t0"), "%.3f") if mo else "—", mo[1].get("n_intervals") if mo else "—"))
        for k in sorted({K, KX}):
            r = row("SPLF|%s|K%d" % (c, k))
            if r:
                L.append("| %s | split own max (to %d) | mean %.2f Δt_RK3 (min %s, max %s) | — | acoustic CFL 0.9 per step (%s) | 0.9 | %s |" % (
                    name, k, r.get("mean_dt_over_h") or float("nan"), g(r.get("dt_over_h_min"), "%.2f"),
                    g(r.get("dt_over_h_max"), "%.2f"), r.get("status"), r.get("n_steps")))
    # ---------------------------------------------------------------- every rung (spec 2.2: acoustic CFL of every rung)
    L += ["", "### 2a. Every comparator rung (status, steps, acoustic CFL (c+|u|)max Δt/Δx)", "",
          "| case | method | M | Δt | status | steps done / planned | acoustic CFL at t0 | max over the march |",
          "|---|---|---|---|---|---|---|---|"]
    for c in ORDER:
        name, h, K, KX, lad = CASES[c]
        for M in RK3L:
            r = row("RK3L|%s|x%s" % (c, mt(M)))
            if r:
                L.append("| %s | RK3 | %g | %.3e | %s | %s / %s | %s | %s |" % (
                    name, M, M * h, r.get("status"), r.get("n_steps_done"), r.get("n_steps_planned"),
                    g(r.get("acoustic_cfl_t0"), "%.3f"), g(r.get("acoustic_cfl_max"), "%.3f")))
        for M in lad:
            r = row("SPL|%s|x%d" % (c, M))
            if r:
                L.append("| %s | split | %d | %.3e | %s | %s / %s | %s | — |" % (
                    name, M, M * h, r.get("status"), len(r.get("rows") or []), r.get("n_intervals", "—"),
                    g(r.get("acoustic_cfl_t0"), "%.3f")))
    # ---------------------------------------------------------------- Table B
    L += ["", "## 3. Table B — order at Δt_RK3, comparators", "",
          "Pair order log[e(M₂)/e(M₁)]/log(M₂/M₁) at the common end time (J1 for non-factor-2 pairs); errors against "
          "RK3 at Δt_RK3/4; e_ref beside.", "",
          "| case | time | method | pair | e(M₁) | e(M₂) | order | e_ref |", "|---|---|---|---|---|---|---|---|"]
    for c in ORDER:
        name, h, K, KX, lad = CASES[c]
        for k in sorted({K, KX}):
            ck = CHK.get((c, k))
            er = ck["e_ref"] if ck else None
            pairs = [("RK3", 0.5, 1, row("RK3H|%s" % c), row("RK3L|%s|x1" % c)),
                     ("RK3", 1, 2, row("RK3L|%s|x1" % c), row("RK3L|%s|x2" % c))]
            for a, b in ((1, 2), (2, 5), (5, 10)):
                pairs.append(("split", a, b, row("SPL|%s|x%d" % (c, a)), row("SPL|%s|x%d" % (c, b))))
            if lad[0] != 1:
                pairs = pairs[:2] + [("split", a, b, row("SPL|%s|x%d" % (c, a)), row("SPL|%s|x%d" % (c, b)))
                                     for a, b in ((2, 5), (5, 10), (10, 20))]
            for meth, a, b, ra, rb in pairs:
                ea, eb = err_at(ra, k), err_at(rb, k)
                o = math.log(eb / ea) / math.log(b / a) if ea and eb else None
                note = "" if (ea and eb) else " (no common end time / not run)"
                L.append("| %s | %d | %s | %g→%g%s | %s | %s | %s | %s |" % (name, k, meth, a, b, note, g(ea, "%.3e"),
                                                                       g(eb, "%.3e"), g(o, "%.2f"), g(er, "%.2e")))
    # ---------------------------------------------------------------- Table C data
    L += ["", "## 4. Table C data — comparator cost and error (whole simulation, t0 to the window end)", "",
          "f = RHS calls; f_heat = heat-flux calls (split); f-equiv = f + f_heat × t(f_heat)/t(f) (measured, same "
          "process) + κ evaluations × t(κ)/t(f) (E26 accounting); walls device-synced.", "",
          "| case | window | method | M | steps | f | f_heat | t(f_heat)/t(f) | f-equiv | wall s | error | e_ref |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in ORDER:
        name, h, K, KX, lad = CASES[c]
        for k in sorted({K, KX}):
            ck = CHK.get((c, k))
            er = ck["e_ref"] if ck else None
            for M in [0.5] + RK3L:
                r = row("RK3H|%s" % c) if M == 0.5 else row("RK3L|%s|x%s" % (c, mt(M)))
                if not r:
                    continue
                rr = [x for x in r.get("rows") or [] if x.get("c") == k and "err" in x]
                if not rr:
                    continue
                x = rr[0]
                L.append("| %s | %d | RK3 | %g | %d | %d | 0 | — | %d | %.2f | %.3e | %s |" % (
                    name, k, M, x["j"], x["f_calls_cum"], x["f_calls_cum"], x["wall_cum_s"], x["err"], g(er, "%.2e")))
            for M in lad:
                r = row("SPL|%s|x%d" % (c, M))
                if not r or not r.get("rows"):
                    continue
                rs = [x for x in r["rows"] if x["c"] <= k]
                last = rs[-1] if rs else None
                if not last or last["c"] != k or "err" not in last:
                    continue
                f = sum(x["raw"]["f_calls"] for x in rs)
                fh = sum(x["raw"]["fheat_calls"] for x in rs)
                fe = sum(x["fcount_equiv"] for x in rs)
                w = sum(x["wall_s"] for x in rs)
                L.append("| %s | %d | split | %d | %d | %d | %d | %.4f | %.1f | %.2f | %.3e | %s |" % (
                    name, k, M, len(rs), f, fh, r.get("t_fheat_over_t_f_measured") or float("nan"), fe, w,
                    last["err"], g(er, "%.2e")))
            r = row("SPLF|%s|K%d" % (c, k))
            if r and r.get("totals"):
                t = r["totals"]
                L.append("| %s | %d | split own max | %.2f | %d | %d | %d | %.4f | %.1f | %.2f | %s | %s |" % (
                    name, k, r.get("mean_dt_over_h") or float("nan"), r.get("n_steps"), t["f_calls"], t["fheat_calls"],
                    r.get("t_fheat_over_t_f_measured") or float("nan"), t["fcount_equiv"], t["wall_total_s"],
                    g(r.get("err_T_end"), "%.3e"), g(er, "%.2e")))
    # ---------------------------------------------------------------- one-step cells
    L += ["", "## 5. Table C3 data — one-step comparator cells from t_s = t0 + 100 Δt_RK3", "",
          "From the saved Δt_RK3/4 state at t_s to t_s + M Δt_RK3, against the saved state there. RK3: M substeps of "
          "Δt_RK3. Split: one Strang step of M Δt_RK3 (refused above its acoustic step).", "",
          "| case | M | RK3 error | RK3 f | split error | split f / f_heat | split clause |", "|---|---|---|---|---|---|---|"]
    for c in ORDER:
        r = row("ONE|%s" % c)
        if not r:
            continue
        for cell in r.get("cells") or []:
            rk, sp = cell.get("rk3") or {}, cell.get("split") or {}
            raw = sp.get("raw") or {}
            L.append("| %s | %d | %s | %s | %s | %s | %s |" % (
                CASES[c][0], cell["M"], g(rk.get("err"), "%.3e"), rk.get("f_calls", "—"), g(sp.get("err"), "%.3e"),
                ("%d / %d" % (raw["f_calls"], raw["fheat_calls"])) if raw else "—",
                sp.get("status", cell.get("status")) + ((" (max %.2f Δt_RK3)" % sp["dt_max_over_h"]) if sp.get("dt_max_over_h") else "")))
    # ---------------------------------------------------------------- consistency + status
    L += ["", "## 6. Consistency checks", ""]
    bad = []
    for c in ORDER:
        for M in RK3L + [0.5]:
            r = row("RK3H|%s" % c) if M == 0.5 else row("RK3L|%s|x%s" % (c, mt(M)))
            if r and r.get("rows"):
                if r.get("f_calls_total") != r.get("n_steps_done", 0) * 3:
                    bad.append("%s RK3 x%g: f_total %s != 3 x steps %s" % (c, M, r.get("f_calls_total"), r.get("n_steps_done")))
                if r.get("deterministic_flag") is not True:
                    bad.append("%s RK3 x%g: deterministic flag not recorded" % (c, M))
        for k, ck in [(k, v) for (cc, k), v in CHK.items() if cc == c and v]:
            if not (2.5 <= ck["p"] <= 3.5):
                bad.append("%s at %d: reference-check p = %.2f outside [2.5, 3.5]" % (c, k, ck["p"]))
    L += ["- " + b for b in bad] if bad else ["- all checks pass (RK3 f = 3 × steps; deterministic flag; p in [2.5, 3.5])."]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("wrote %s (%d lines)" % (OUT, len(L)))


if __name__ == "__main__":
    main()
