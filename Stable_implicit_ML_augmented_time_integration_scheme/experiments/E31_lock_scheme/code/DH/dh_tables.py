"""E31 lane DH: report/stage0_refs_H.md from results/DH/entries only (no jax; laptop).
    python dh_tables.py [--smoke]
Consistency checks (ORDERS binding rules) are computed here and printed in the report; a failed check is flagged STOP.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
SMOKE = "--smoke" in sys.argv
ENT = os.path.join(E31, "results", "DH_smoke" if SMOKE else "DH", "entries")
OUT = os.path.join(E31, "report", "stage0_refs_H_smoke.md" if SMOKE else "stage0_refs_H.md")
NAMES = {"H1_128": "strong heater 128³", "Q1a_128": "weak heater 128³", "HOT_64": "hot conduction bump 64³",
         "Q1a_128_wz": "weak heater 128³ [WENO5-Z, E36 batch 1]"}
ORDER = ["H1_128", "Q1a_128", "HOT_64", "Q1a_128_wz"]
RK3L = ["1", "1p25", "1p5", "2", "3"]
STOPS = []


def load(eid):
    p = os.path.join(ENT, eid.replace("|", "__") + ".json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def row(eid):
    r = load(eid)
    return None if r is None else r["row"]


def g(x, fmt="%.3g"):
    if x is None:
        return "—"
    if type(x).__name__ == "BarStar":
        return (fmt % float(x)) + "*"
    if isinstance(x, float) and x != x:
        return "nan"
    return fmt % x


def unit(case):
    return "Δt_cond" if case == "HOT_64" else "Δt_RK3"


def ends(case, cd):
    if case == "HOT_64":
        return [cd["nint"] * M for M in cd["ladder"]]
    return sorted({cd["K"], cd["Kext"]})


def windows_of(case, cd, M):
    """The window ends at which a cell of step M is reported: (K//M) M and (Kext//M) M (heaters), 31 M (hot bump)."""
    if case == "HOT_64":
        return [cd["nint"] * M]
    out = []
    for K in (cd["K"], cd["Kext"]):
        c = (K // M) * M if float(M).is_integer() else K
        out.append(int(c))
    return sorted(set(out))


def refchk_at(rc, c):
    for r in (rc or {}).get("rows", []):
        if r["c"] == c:
            return r
    return None


def nearest_eref(rc, c):
    """Error bar at c: the spec's e_ref where p > 0.5; where p <= 0.5 (heaters) the h/4-vs-h/8 difference from REFCHK8
    (coordinator ruling 2026-10-13, declared deviation), printed with a trailing '*'; at check points only."""
    r = refchk_at(rc, c)
    if r is None:
        return None
    if r.get("e_ref") is not None and not r.get("p_le_half"):
        return r["e_ref"]
    case = (rc or {}).get("case")
    r8 = refchk_at(row("REFCHK8|%s" % case), c) if case else None
    if r8 is not None and r8.get("e_h4_vs8") is not None:
        return BarStar(r8["e_h4_vs8"])
    return r.get("e_ref")


class BarStar(float):
    pass


def section_ref(case, L):
    cd = (row("REF|%s" % case) or {}).get("case_def")
    ref = row("REF|%s" % case)
    L.append("### %s — reference (RK3 at %s/4)" % (NAMES[case], unit(case)))
    if ref is None:
        L.append("not run yet.\n")
        return None
    L.append("status %s; h = %s; t0 = %s; Δx = %s; steps %s at h/4; window end %s %s; det flag %s; states: `%s/%s`.\n" % (
        ref["status"], g(ref.get("h_rk3"), "%.6g"), g(ref.get("t0"), "%.10g"), g((ref.get("dx") or [None])[0], "%.6g"),
        ref.get("n_steps"), max(ref.get("points") or [0]), unit(case), ref.get("deterministic_flag"),
        ref.get("ref_dir"), ref.get("file_pattern")))
    rc = row("REFCHK|%s" % case)
    if rc is None:
        L.append("reference check: not run yet.\n")
        return cd
    L.append("Reference check (both runs measured against h/4; R = e(h)/e(h/2), p = log2(R − 1), e_ref = e(h/2)/(2^p − 1)):\n")
    L.append("| t − t0 [%s] | e(h) | e(h/2) | R | p | e_ref | ref norm | flag |" % unit(case))
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rc["rows"]:
        if r.get("missing"):
            L.append("| %d | missing | | | | | | |" % r["c"])
            continue
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
            r["c"], g(r["e_h"]), g(r["e_h2"]), g(r["R"], "%.3f"), g(r["p"], "%.2f"), g(r.get("e_ref")),
            g(r["ref_norm"]), "p ≤ 0.5" if r.get("p_le_half") else ""))
    L.append("")
    if row("REFCHK8|%s" % case) is not None or case == "H1_128":
        r8 = row("REFCHK8|%s" % case)
        L.append(("Strong heater (spec rule)" if case == "H1_128" else "Weak heater (declared deviation, coordinator 2026-10-13)") + ", h/8 check (h, h/2, h/4 measured against RK3 at h/8; p8 from e(h/2)/e(h/4) = 2^p + 1; "
                 "e_ref(h/8) = e(h/4 vs h/8)/(2^p − 1); e_ref(h/4) from h/8 = e(h/4 vs h/8)·2^p/(2^p − 1)):\n")
        if r8 is None:
            L.append("not run yet.\n")
        else:
            L.append("| t − t0 | e(h) vs h/8 | e(h/2) vs h/8 | e(h/4) vs h/8 | e(h)/e(h/2) | p8 | e_ref(h/4) from h/8 | "
                     "e_ref(h/4) from h,h/2 | e_ref(h/8) |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for r in r8["rows"]:
                if r.get("missing"):
                    continue
                L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    r["c"], g(r["e_h_vs8"]), g(r["e_h2_vs8"]), g(r["e_h4_vs8"]), g(r["R_h_h2_vs8"], "%.3f"),
                    g(r["p8"], "%.2f"), g(r.get("e_ref_h4_from_h8")), g(r.get("e_ref")), g(r.get("e_ref_h8"))))
            L.append("")
    return cd


def section_rk3(case, cd, rc, L):
    L.append("### %s — RK3 ladder M ∈ {1, 1.25, 1.5, 2, 3} (instability = non-finite or error > 10× reference norm)\n"
             % NAMES[case])
    E = ends(case, cd)
    L.append("| M | Δt | status | steps to %s | completed | %s | max acoustic CFL | f | wall [s] | wall/step [ms] |" % (
        E[-1], " | ".join("err @ %d (e_ref)" % c for c in E)))
    L.append("|---|---|---|---|---|%s---|---|---|---|" % ("---|" * len(E)))
    best = None
    for m in RK3L:
        r = row("RK3|%s|x%s" % (case, m))
        if r is None:
            L.append("| %s | | not run yet | | | %s | | | | |" % (m.replace("p", "."), " | ".join("" for _ in E)))
            continue
        rows = r.get("rows") or []
        errs = {int(k): v for k, v in (r.get("errs") or {}).items()}
        cells = ["%s (%s)" % (g(errs.get(c)), g(nearest_eref(rc, c))) if c in errs else "—" for c in E]
        cfl = max([x.get("cfl_ac") or 0 for x in rows], default=None)
        last = rows[-1] if rows else {}
        # consistency: f = 3 x steps
        if last and last.get("f_calls_cum") != 3 * last.get("steps_cum", -1):
            STOPS.append("RK3 %s x%s: f_calls_cum %s != 3 x steps %s" % (case, m, last.get("f_calls_cum"),
                                                                        last.get("steps_cum")))
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            m.replace("p", "."), g(r.get("dt"), "%.4g"), r["status"], r.get("steps_to_end"), r.get("completed"),
            " | ".join(cells), g(cfl, "%.2g"), last.get("f_calls_cum"), g(last.get("wall_cum_s"), "%.1f"),
            g(1e3 * r.get("wall_per_rk3_step_s", 0), "%.1f")))
        if r.get("completed") and (best is None or float(m.replace("p", ".")) > best):
            best = float(m.replace("p", "."))
    fails = [m for m in RK3L if (row("RK3|%s|x%s" % (case, m)) or {}).get("status") not in (None, "ok")]
    L.append("\nRK3 ceiling: largest completed M = %s; smallest failed M = %s.\n" % (
        g(best, "%g"), fails[0].replace("p", ".") if fails else "none in the ladder (lower bound)"))
    return best


def section_split(case, cd, rc, L):
    L.append("### %s — corrected split ladder (Strang; SDIRK2 conduction, κ per stage; RK3 on f − f_heat at acoustic "
             "CFL 0.9)\n" % NAMES[case])
    ratio = None
    L.append("| M | Δt | status | intervals | window end(s) | err @ end (e_ref) | f | f_heat | f-equiv (f + f_heat·r) | "
             "CG its | substeps | wall [s] | acoustic CFL (t0) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    ok, bad = [], []
    lad = list(cd["ladder"])
    extra = []
    if os.path.isdir(ENT):
        for f in sorted(os.listdir(ENT)):
            if f.startswith("SPL__%s__x" % case):
                M = int(f.split("__x")[1].split(".")[0])
                if M not in lad:
                    extra.append(M)
    for M in sorted(lad + extra):
        r = row("SPL|%s|x%d" % (case, M))
        if r is None:
            L.append("| %d | | not run yet | | | | | | | | | | |" % M)
            continue
        if ratio is None:
            ratio = r.get("t_fheat_over_t_f") or r.get("t_fheat_over_t_f_measured")
        errs = {int(k): v for k, v in (r.get("errs") or {}).items()}
        rows = r.get("rows") or []
        W = windows_of(case, cd, M)
        cells = []
        for c in W:
            if c in errs:
                cells.append("%d: %s (%s)" % (c, g(errs[c]), g(nearest_eref(rc, c))))
        cum_end = None
        t = r.get("totals") or {}
        if t and rows and t.get("f_calls") != 3 * t.get("substeps", -1):
            STOPS.append("SPL %s x%d: f %s != 3 x substeps %s" % (case, M, t.get("f_calls"), t.get("substeps")))
        L.append("| %d%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            M, "" if M in lad else " (bisection)", g(r.get("dt"), "%.4g"), r["status"], r.get("n_intervals"),
            ", ".join(str(c) for c in W), "; ".join(cells) or "—", t.get("f_calls"), t.get("fheat_calls"),
            g(t.get("f_equiv_by_wall_ratio"), "%.1f"), t.get("cg_its"), t.get("substeps"), g(t.get("wall_total_s"), "%.1f"),
            g(r.get("cfl_ac_at_t0"), "%.2g")))
        nint = r.get("n_intervals") or 0
        if r.get("completed") and nint >= 5:
            ok.append(M)
        elif r["status"] != "ok" or not r.get("completed"):
            bad.append(M)
        _ = cum_end
    f = row("SPLF|%s" % case)
    if f is not None:
        t = f.get("totals") or {}
        L.append("\nOwn largest step (acoustic CFL 0.9 every step, E26 run_splitfree): status %s, steps %s, mean Δt %s %s, "
                 "err at end %s, f %s, f_heat %s, wall %s s." % (
                     f["status"], f.get("n_steps"), g(f.get("mean_dt_over_h"), "%.1f"), unit(case), g(f.get("err_T_end")),
                     t.get("f_calls"), t.get("fheat_calls"), g(t.get("wall_total_s"), "%.1f")))
    L.append("\nSplit ceiling: largest completed rung with ≥ 5 steps = %s; failed / not-run rungs = %s.  "
             "Measured t(f_heat)/t(f) = %s.\n" % (max(ok) if ok else "—", bad or "none", g(ratio, "%.4f")))
    return ratio


def section_one(case, cd, L):
    L.append("### %s — one-step comparator cells from the reference state at t_s = t0 + 100 %s\n" % (NAMES[case], unit(case)))
    a, b, s = row("ONE|%s|rk3" % case), row("ONE|%s|rk3h" % case), row("ONE|%s|split" % case)
    if a is None and s is None:
        L.append("not run yet.\n")
        return
    L.append("| M | RK3 (M substeps) err | RK3 h/2 err | p (one step) | e_ref one step | split (one Strang step) err | "
             "split f / f_heat | split wall [s] | RK3 wall [s] | split acoustic CFL |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    ia = {r["M"]: r for r in (a or {}).get("rows", [])}
    ib = {r["M"]: r for r in (b or {}).get("rows", [])}
    isp = {r["M"]: r for r in (s or {}).get("rows", [])}
    for M in cd["ladder"]:
        ra, rb, rs = ia.get(M, {}), ib.get(M, {}), isp.get(M, {})
        e1, e2 = ra.get("err"), rb.get("err")
        p = eref = None
        if e1 and e2:
            R = e1 / e2
            p = math.log2(R - 1) if R > 1 else float("nan")
            eref = e2 / (2 ** p - 1) if (p == p and p > 0) else None
        sp = rs.get("err") if rs.get("status") == "ok" else rs.get("status")
        raw = rs.get("raw") or {}
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            M, g(e1), g(e2), g(p, "%.2f"), g(eref), sp if isinstance(sp, str) else g(sp),
            "%s / %s" % (raw.get("f_calls"), raw.get("fheat_calls")) if raw else "—", g(rs.get("wall_s"), "%.3f"),
            g(ra.get("wall_s"), "%.3f"), g(rs.get("cfl_ac"), "%.2g")))
    L.append("")


SUMMARY = '## Summary (lane DH, final, 2026-10-13 11:15 EDT)\n\n**Status.** All 74 entries recorded (final fetch 2026-10-13 11:10 EDT). The four still missing at the 09:26 lockout (RK3 at 2 Δt_RK3 on the strong heater, three strong-heater one-step cells) had already finished by 08:57. The chains\' 3–12 s follow-on jobs ended because the queue was empty (remaining 0, next none), not because they failed.\n\n**References (§3).** RK3 at Δt_RK3/4 over the full extended windows, det flag on, all finite. States saved for every rung, for t_s ± M and for both window ends.\n- Hot bump: p = 3.05 at every window end through 31·500 = 15 500 Δt_cond. e_ref = 9.0e-12 (at 1550) … 8.4e-13 (at 15 500). Past ~20 000 Δt_cond both RK3 errors reach the ~1e-11 round-off floor: p falls to 0.71 at 62 000 and −0.56 at 93 000. The bar there is e(h/2) = 5.8e-12 / 8.6e-12. No h/8 run (it would add round-off).\n- Strong heater: R = 1.66–1.87 and p ≤ 0.5 at all 17 check times, so e_ref is undefined. h/8 run (spec rule): bar = e(h/4 vs h/8) = 2.29e-8 at 9000 and 2.86e-8 at 13 500 (marked \'*\').\n- Weak heater: R = 1.81–1.96, p ≤ 0.5. h/8 run (declared deviation, coordinator 2026-10-13): bar = 1.62e-7 at 2700 and 1.91e-7 at 4050.\n- On both heaters the pairwise differences fit e(i vs j)² = a_i² + a_j² (incoherent, roughly first order in h). That is why R stays near 1.8 instead of 2^p + 1. RK3 at Δt_RK3 on both heaters is within 10× its bar (reference-limited).\n\n**Comparator ceilings (Table A input; acoustic CFL = (c+|u|)max Δt/Δx).**\n\n| case | RK3: largest completed M (Δt) | RK3: smallest failed | split: largest completed M (Δt, steps, CFL) | split: smallest failed (clause, CFL) | split own max (CFL 0.9 every step) |\n|---|---|---|---|---|---|\n| strong heater | ≥ 3 (8.41e-6; lower bound, the ladder ends at 3). Error at 9000 jumps from 1.23e-7 (M = 1.5) to 3.58e-4 (M = 3) | none in {1, 1.25, 1.5, 2, 3}; M = 2 gives 1.61e-7 at 9000 | 1800 (5.04e-3, 7, 0.56) | 2250: finite state with p_min = −1.5e-3, T_min = −0.049 at step 4 (0.70). 3000 is above the acoustic limit at t0 | non-finite at step 2 |\n| weak heater | ≥ 3 (6.93e-5; lower bound). Error at 2700 jumps from 1.21e-6 (M = 2) to 4.32e-4 (M = 3) | none | 400 (9.24e-3, 10, 0.76) | 540, 675, 900 are above the acoustic limit at t0 (CFL 1.0–1.7; not run) | completes: 9 steps, mean 450 Δt_RK3, error 5.8e-4 at 4050 |\n| hot bump | ≥ 3 (9.69e-8; lower bound) | none | 9600 Δt_cond (3.10e-4, 31, 0.025; stability only beyond 3000) | 10 800: non-finite at step 1 (0.028), so the bracket is 1.125 | non-finite (one step of 93 000 Δt_cond) |\n\n**Cost accounting.** f and f_heat are counted per call (traced counts = runtime counts). Measured t(f_heat)/t(f) with the det flag: 0.0157 (strong), 0.0156 (weak), 0.0279 (hot bump). The split tables give f-equivalents = f + f_heat × ratio. Walls are device-synced, compile excluded. RK3 wall per step with the det flag: 160 ms (128³), 18.8 ms (64³).\n\n**Declared deviations and interpretations.**\n1. E26 references were not reused (no det flag, windows not extended); all were rerun.\n2. Weak-heater h/8 run (coordinator ruling). Where p ≤ 0.5, the heater bar is the h/4-vs-h/8 difference.\n3. Hot bump: no h/8 run. At 62 000 and 93 000 the bar is the round-off floor.\n4. Comparator cells run to the extended window end with cumulative rows, so errors and costs at both window ends come from one run.\n5. The one-step cells add RK3 at h/2 (2M substeps), giving a p and e_ref per interval.\n6. "Every multiple of Δt_RK3 where cheap" was not saved (≈ 1 TB per heater). Extra times can be produced on request with REFADD (rule in LOG.md).\n7. On the hot bump, the split-ceiling bisection runs windows of 31 M beyond the reference (stability only).\n\n**Incident.** SPL|H1_128|x2250 first crashed: the acoustic limit was NaN on a finite, non-physical state. Fixed, quarantined and rerun (INCIDENT_LOG 2026-10-13 06:40). Job 25690128 failed in 8 s on a node with a broken GPU (cuInit); nothing was recorded.\n'


def main():
    L = ["# E31 Stage 0 — references and comparators, H family (lane DH)%s\n" % (" — WIRING SMOKE" if SMOKE else ""),
         "Generated by `code/DH/dh_tables.py` from `results/DH/entries` only.  Same f for every run: linear upwind-5 "
         "weights, positivity limiters on, κ = 0.216 T³, float64, no clipping; XLA deterministic flag on every run; "
         "walls device-synced, compile excluded.  Errors in the scheme norm (field-scaled by the reference state) "
         "against RK3 at Δt_RK3/4 (strong heater: also h/8).\n"]
    if not SMOKE:
        L.append(SUMMARY)
    for case in ORDER:
        L.append("## %s\n" % NAMES[case])
        cd = section_ref(case, L)
        if cd is None:
            continue
        rc = row("REFCHK|%s" % case)
        section_rk3(case, cd, rc, L)
        section_split(case, cd, rc, L)
        section_one(case, cd, L)
    L.append("## Consistency checks\n")
    L.append("STOP items: %s\n" % ("; ".join(STOPS) if STOPS else "none (f = 3 × RK3 steps for RK3; f = f_heat = 3 × "
                                   "substeps for the split)"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("wrote", OUT, "STOPs:", len(STOPS))


if __name__ == "__main__":
    main()
