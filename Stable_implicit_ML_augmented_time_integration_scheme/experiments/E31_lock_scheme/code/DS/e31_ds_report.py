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
    if _c in ("KHr_64", "KHm_64"):
        CASES[_c + "_wz"] = (_n + " [WENO5-Z]", _h, _K, _KX, _l)
ORDER = ["TGV128", "TGV64", "TGVm_64", "KHr_64", "KHm_64", "SLABprm_64", "KHr_64_wz", "KHm_64_wz"]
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
    for c8 in ("SLABprm_64", "KHr_64_wz", "KHm_64_wz"):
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
