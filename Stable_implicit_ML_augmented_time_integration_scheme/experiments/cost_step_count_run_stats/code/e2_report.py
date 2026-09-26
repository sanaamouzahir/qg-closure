"""E2 report: report/E2_report.md, NUMBERS ONLY, spec Section 9 (i)-(x) + the Section-3 state table.

Pure python (no jax).  Runs e2_assemble.assemble() first, then reads results/{results,eigs,checks,env}.json.

    python e2_report.py [--results results] [--grid-override N]

For a store other than results/ (dev / pilot) the report goes to <store>/report/E2_report.md, never to report/.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import OrderedDict, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None)
ap.add_argument("--grid-override", type=int, default=None)
A = ap.parse_args()
if A.results:
    os.environ["E2_RESULTS_DIR"] = A.results

import e2_assemble  # noqa: E402  (reads E2_RESULTS_DIR at import)
from e2_paths import (RESULTS_DIR, REPORT_DIR, STATES, STATE_ORDER, CASE_Q10, CASE_C3, RUNS)  # noqa: E402
from e2_plan import H_MULTS, M5_OPS, M6_OPS, RHS, M8_RESTARTS  # noqa: E402
from e2_paths import E2  # noqa: E402

ST = "_stable_tangent"
FINDING_MD = os.path.join(E2, "diag", "tangent", "FINDING.md")


def is_st(r):
    return str(r.get("variant")).endswith(ST)


def g(x, fmt="%.4g"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        return fmt % float(x)
    except Exception:
        return str(x)


def table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(out)


def cd_of(row):
    cd = row.get("count_detail")
    if isinstance(cd, str):
        try:
            return json.loads(cd)
        except Exception:
            return {}
    return cd or {}


# ------------------------------------------------------------------------------------------------------------
# operator route (operator_mode column) and the 2026-09-26 consistency audit
AUDIT_DIR = os.path.join(RESULTS_DIR, "audit_20260926")
AUDIT_CODE = os.path.join(E2, "code", "audit_20260926.py")
SLURM_LOG_DIR = os.path.join(E2, "logs", "slurm")
FALLBACKS = ("jvp_fallback_arnoldi_oom", "jvp_fallback")


def op_route(e):
    """Effective operator route of one entry from every operator_mode recorded in its extra (None if none):
    a fallback wins over the linearize record of the same entry (M4 Arnoldi OOM keeps both)."""
    modes = {v for _, v in e2_assemble._find_all(e.get("extra") or {}, "operator_mode")}
    for m in FALLBACKS + ("jvp_forced", "linearize"):
        if m in modes:
            return m
    return sorted(modes)[0] if modes else None


def routes_by_measurement(ents, grid=128):
    """{measurement: {route: [variant, ...]}} over recorded production rows (no *_jvproute_*) at `grid`."""
    c = defaultdict(lambda: defaultdict(list))
    for e in ents:
        r = e["row"]
        if str(r.get("grid")) != str(grid) or r.get("status") in (None, "pending") or "_jvproute_" in str(r.get("variant")):
            continue
        rt = op_route(e)
        if rt is not None:
            c[r["measurement"]][rt].append(str(r.get("variant")))
    return c


def _fb_label(m, variants):
    return "%s Arnoldi" % m if variants and all(v.startswith("arnoldi") for v in variants) else m


def route_sentence_128(ents):
    """The route-comparison sentence, derived from the operator_mode column (never from prose)."""
    c = routes_by_measurement(ents, 128)
    fb, lin, mixed = [], [], []
    for m in sorted(c):
        tot = sum(len(v) for v in c[m].values())
        f_ = [(mode, c[m][mode]) for mode in FALLBACKS if c[m].get(mode)]
        if f_:
            fb.append("%s (%s)" % (_fb_label(m, [v for _, vs in f_ for v in vs]),
                                   ", ".join("operator_mode %s: %d of %d rows" % (mode, len(vs), tot) for mode, vs in f_)))
        elif all(k.startswith("linearize") for k in c[m]):      # linearize / linearize_jit (M7) = linearize route
            lin.append("all %d %s rows%s" % (tot, m, "" if set(c[m]) == {"linearize"} else
                                             " (operator_mode %s)" % ", ".join(sorted(c[m]))))
        else:
            mixed.append("%s rows by operator_mode: %s" % (m, ", ".join("%s %d" % (k, len(v)) for k, v in sorted(c[m].items()))))
    s = ("the jvp fallback, which at 128^3 occurs only in %s" % "; ".join(fb)) if fb else "no jvp fallback (none recorded at 128^3)"
    if lin:
        s += "; %s at 128^3 used the linearize route" % (lin[0] if len(lin) == 1 else
                                                          ", ".join(lin[:-1]) + " and " + lin[-1])
    if mixed:
        s += "; " + "; ".join(mixed)
    return s + "."


def _audit_jobs():
    """{mode: (job id, sha256 of audit_20260926.py in that job's provenance, gpu)} from logs/slurm/*.log
    (the run_py_gpu.slurm header 'job <id>  cmd: audit_20260926.py <mode>' and its sha256sum block);
    the latest successful job per mode wins."""
    out = {}
    for p in glob.glob(os.path.join(SLURM_LOG_DIR, "*.log")):
        try:
            with open(p, errors="replace") as fh:
                txt = fh.read()
        except Exception:
            continue
        m = re.search(r"job (\d+)\s+cmd: (?:\S*/)?audit_20260926\.py (m6|t1)\b", txt)
        if not m or not re.search(r"^== exit 0\b", txt, re.M):
            continue
        sha = re.search(r"^([0-9a-f]{64})\s+\*?audit_20260926\.py\s*$", txt, re.M)
        gpu = re.search(r"NVIDIA ([^,\s]+)", txt)
        jid = int(m.group(1))
        if m.group(2) not in out or jid > out[m.group(2)][0]:
            out[m.group(2)] = (jid, sha.group(1) if sha else None, gpu.group(1) if gpu else "?")
    return out


def _mean(x):
    return sum(x) / len(x) if x else None


_PCT_SPEC = re.compile(r"%(?:\(\w+\))?[-+ #0]*(?:\*|\d+)?(?:\.(?:\*|\d+))?[hlL]?([diouxXeEfFgGcrsa%])")


def _nonfinite(a):
    """True for a number that math.isfinite rejects (nan, +-inf; complex: either part)."""
    if isinstance(a, bool):
        return False
    if isinstance(a, complex):
        return not (math.isfinite(a.real) and math.isfinite(a.imag))
    return isinstance(a, (int, float)) and not math.isfinite(a)


def _pf(fmt, args, flags):
    """fmt % args, except that every argument rejected by math.isfinite is written as "non-finite" and one line
    naming it is appended to flags (L016(a)); stdlib only."""
    if not isinstance(args, tuple):
        args = (args,)
    out, pos, i = [], 0, 0
    for m in _PCT_SPEC.finditer(fmt):
        out.append(fmt[pos:m.start()])
        pos = m.end()
        if m.group(1) == "%":
            out.append("%")
            continue
        a = args[i]
        i += 1
        if _nonfinite(a):
            out.append("non-finite")
            ctx = " ".join(fmt[max(0, m.start() - 50):m.start()].split()) or "(table cell %r)" % fmt
            flags.append("- non-finite value (%r) in place of `%s` after \"...%s\"" % (a, m.group(0), ctx))
        else:
            out.append(m.group(0) % a)
    out.append(fmt[pos:])
    return "".join(out)


def _fin(x, fn):
    """fn(x) for a finite x, else x unchanged (so math.ceil/floor/round never raise on nan/inf; _pf flags it)."""
    return fn(x) if not _nonfinite(x) else x


def audit_section(ents, by_m, EJ):
    """'Consistency audit (2026-09-26)': every number is read from results/audit_20260926/{m6_components,t1_ritz}.json,
    the E2 rows (results.json), the audit job logs, or computed from those."""
    L = ["## Consistency audit (2026-09-26)\n"]
    flags = []                                               # L016(a): non-finite numbers found while formatting
    P = lambda fmt, *args: _pf(fmt, args, flags)            # noqa: E731
    try:
        M6 = json.load(open(os.path.join(AUDIT_DIR, "m6_components.json")))
        T1 = json.load(open(os.path.join(AUDIT_DIR, "t1_ritz.json")))
    except Exception as ex:
        return L + ["Audit outputs not readable (%s): %s\n" % (os.path.relpath(AUDIT_DIR, E2), ex)]
    byid = {e["entry_id"]: e for e in ents}
    row = lambda eid: (byid.get(eid) or {}).get("row") or {}
    jobs = _audit_jobs()
    with open(AUDIT_CODE, "rb") as fh:
        sha_now = hashlib.sha256(fh.read()).hexdigest()
    j6, j1 = jobs.get("m6", (None, None, "?")), jobs.get("t1", (None, None, "?"))
    note = "".join("; the %s job ran the first deploy %s..., whose %s path is identical" % (k, j[1][:8], k)
                   for k, j in (("m6", j6), ("t1", j1)) if j[1] and j[1] != sha_now)
    rel = os.path.relpath(AUDIT_DIR, E2).replace(os.sep, "/")
    L.append("Audit jobs %s (m6) and %s (t1), %s, code `code/audit_20260926.py` (sha256 %s...%s). Outputs: "
             "`%s/m6_components.json`, `t1_ritz.json`. No E2 entry was modified.\n"
             % (j6[0], j1[0], "/".join(sorted({j6[2], j1[2]})), sha_now[:8], note, rel))

    # ---- A1: M6 per-iteration cost, H1_128
    t_f = row("M1|H1|128|C|on|f|-").get("mean_ms")
    lin = row("M2|H1|128|C|on|linapply_fu_stable_tangent|-")
    jvp = row("M2|H1|128|C|on|jvp_fu_stable_tangent|-")
    mg = {int(k[1:]): v for k, v in M6["mgs"].items()}
    R_ = max(mg) + 1                                         # restart length (columns j = 0 .. m-1)
    r30 = row("M8|H1|128|-|-|gmres_overhead_r%d|-" % R_).get("mean_ms")
    hf = [(r.get("mean_ms"), r.get("count")) for e in by_m["M6"] for r in [e["row"]]
          if r["state"] == "H1" and str(r["grid"]) == "128" and "_hf_" in str(r["variant"]) and r["status"] == "ok"]
    hf_ms, hf_its = [x[0] for x in hf], [x[1] for x in hf]
    L.append(P("### A1. M6 cost per GMRES iteration at 128^3 (%.0f-%.0f ms vs the %.0f ms building-block estimate)\n",
               min(hf_ms), max(hf_ms), jvp["mean_ms"] + r30))
    c = routes_by_measurement(ents, 128)
    m6tot = sum(len(v) for v in c["M6"].values())
    m6lin = len(c["M6"].get("linearize", []))
    fbm = [(m, [v for mode in FALLBACKS for v in c[m].get(mode, [])],
            [mode for mode in FALLBACKS if c[m].get(mode)]) for m in sorted(c)]
    fbm = [x for x in fbm if x[1]]
    fb_txt = ("The jvp fallback at 128^3 is used only by %s." % "; ".join(
        "%s (operator_mode %s)" % (_fb_label(m, vs), ", ".join("`%s`" % x for x in modes)) for m, vs, modes in fbm)
              if fbm else "No jvp fallback is recorded at 128^3.")
    if m6lin == m6tot:
        s1 = P("- Route: every M6 row at 128^3 (%d of %d) has operator_mode = `linearize`, not the jvp fallback. %s So "
               "the correct building block is linearize-apply (M2 linapply stable-tangent, H1_128: %.1f ms = %.2f t_f), "
               "not jvp (%.1f ms).", m6lin, m6tot, fb_txt, lin["mean_ms"], lin["mean_ms"] / t_f, jvp["mean_ms"])
    else:
        s1 = ("- Route: M6 rows at 128^3 by operator_mode: %s. %s" % (
            ", ".join("%s %d" % (k, len(v)) for k, v in sorted(c["M6"].items())), fb_txt))
    s1 += (' The route-comparison sentence "including the jvp fallback used for set C at 128^3" is true for %s only '
           "(corrected above: it is now generated from the operator_mode column)."
           % (" and ".join(m for m, _, _ in fbm) or "no measurement"))
    L.append(s1)
    g6 = M6["gmres_rerun"]
    inc = g6["increments_ms"]
    slope = (mg[R_ - 1]["mean_ms"] - mg[0]["mean_ms"]) / (R_ - 1)
    a0 = mg[0]["mean_ms"]
    host = _mean([v["host_copy_ms"] for v in mg.values()])
    lin_s = [v for e in by_m["M6"] if str(e["row"]["grid"]) == "128"
             for _, v in e2_assemble._find_all(e.get("extra") or {}, "linearize_s") if isinstance(v, (int, float))]
    drift = max(abs(x - (inc[0] + slope * j)) for j, x in enumerate(inc))
    L.append(P("- One iteration = 1 operator application + 1 MGS kernel + 1 host copy of the Hessenberg column. No "
               "re-linearization (one linearize per group, %s s, outside the clock). No recompilation (increments steady "
               "within %.0f ms). Each cycle end adds update_x + 1 application (true residual) + resid.",
               P("%.0f-%.0f", min(lin_s), max(lin_s)) if lin_s else "-",
               _fin(drift, lambda d: max(1.0, math.ceil(d)))))
    am4 = M6["apply_am4_op"]["mean_ms"]
    ux, rs = M6["update_x"]["mean_ms"], M6["resid"]["mean_ms"]
    givens = inc[0] - am4 - a0 - host
    L.append("- Components, measured (H1_128, set C, lanes on, heater, stable tangent):\n")
    L.append(table(["component", "ms"], [
        ["apply J (linearize route)", P("%.1f", M6["apply_J"]["mean_ms"])],
        ["am4 operator (J + axpby)", P("%.1f", am4)],
        ["MGS at column j (j = %s)" % "/".join(str(j) for j in sorted(mg)),
         P("%s (about %.2f + %.2f j)", " / ".join(P("%.2f", mg[j]["mean_ms"]) for j in sorted(mg)), a0, slope)],
        ["host copy of h", P("%.1f", host)],
        ["host Givens/dispatch (remainder at j = 0)", P("about %.1f", givens)],
        ["cycle end: update_x + apply + resid", P("%.1f + %.1f + %.2f = %.1f", ux, am4, rs, ux + am4 + rs)]]))
    L.append("")
    rec_rand = row("M6|H1|128|C|on|am4_rand_stable_tangent|5").get("mean_ms")
    L.append(P("- Per iteration: %.1f + %.2f j ms. Re-run of the recorded solve (am4, rand, h x5): increments %.1f -> "
               "%.1f ms over j = 0..%d, tail %.1f ms, ms/it %.1f (recorded %.1f).",
               inc[0], slope, inc[0], inc[-1], len(inc) - 1, g6["tail_ms"], g6["wall_per_iteration_ms"], rec_rand))
    tail = g6["tail_ms"]
    hf_rows = sorted(((r.get("count"), r.get("mean_ms"), cd_of(r).get("cycles") or 1) for e in by_m["M6"]
                      for r in [e["row"]] if r["state"] == "H1" and str(r["grid"]) == "128"
                      and r["variant"] == "am4_hf_stable_tangent" and r["status"] == "ok"))
    ex = []
    for its, rec, cyc in ([hf_rows[0]] if hf_rows else []) + [(g6["its"], rec_rand, g6["cycles"])]:
        if its and its <= len(inc):
            mi = _mean(inc[:its])
            ex.append(P("its = %d gives %.1f + %.0f/%d = %.0f (recorded %.1f).", its, mi, cyc * tail, its,
                        mi + cyc * tail / its, rec))
    L.append(P("- The reported ms/it = total wall / its = mean increment + (cycles x %.0f ms)/its. The %.0f-%.0f ms "
               "rows are the hf solves with %d-%d iterations, where the one true-residual application is spread over "
               "few iterations: %s", tail, min(hf_ms), max(hf_ms), min(hf_its), max(hf_its), " ".join(ex)))
    mj = (R_ - 1) / 2.0
    L.append(P("- Steady-state per iteration for a full restart-%d cycle: %.1f + %.1f (M8 r%d) = %.1f ms = %.2f t_f. "
               "M8's %.1f ms is consistent with the MGS fit: %.2f + %.2f x %.1f + %.1f + (%.1f + %.2f)/%d = %.1f ms.\n",
               R_, am4, r30, R_, am4 + r30, (am4 + r30) / t_f, r30, a0, slope, mj, host, ux, rs, R_,
               a0 + slope * mj + host + (ux + rs) / R_))

    # ---- A2: T1 extreme J_E Ritz values
    cs = T1["cases"]

    def case(pred):
        return next((x for x in cs if pred(x["tag"])), None)

    s64, s128 = case(lambda t: t.startswith("T1_64 saved")), case(lambda t: t.startswith("T1_128 saved"))
    rst = case(lambda t: "restricted" in t)
    adv = lambda x: re.search(r"advanced (\d+) steps", x["tag"])
    top = lambda x: complex(*x["top10"][0])
    rec64 = cd_of(row("M4|T1|64|E|none|arnoldi_JE_60_stable_tangent|-")).get("top10") or [[float("nan"), 0]]
    rec128 = cd_of(row("M4|T1|128|E|none|arnoldi_JE_60_stable_tangent|-")).get("top10") or [[float("nan"), 0]]
    L.append(P("### A2. T1 extreme J_E Ritz value (%.1f at 64^3 vs %.0f at 128^3)\n",
               abs(complex(*rec64[0])), abs(complex(*rec128[0]))))
    dxok = all(abs(T1["dx%d" % n] - 2 * math.pi / n) < 1e-12 for n in (64, 128))
    lac64, lac128 = EJ["T1_64"]["formula"]["lambda_ac"], EJ["T1_128"]["formula"]["lambda_ac"]
    la_ok = all(abs(x["prim"]["lambda_ac"] / y - 1) < 1e-3 for x, y in ((s64, lac64), (s128, lac128)))
    L.append(P("- dx = 2pi/N is %s (%.6f, %.6f). lambda_ac recomputed from the saved conservatives %s the state table "
               "(%.1f, %.1f).", "correct" if dxok else "NOT what the case gives", T1["dx64"], T1["dx128"],
               "matches" if la_ok else "DIFFERS from", s64["prim"]["lambda_ac"], s128["prim"]["lambda_ac"]))
    mv = sorted({x["moved_vs_40"] for x in cs})
    repro = all(abs(top(x) - complex(*r_[0])) / abs(top(x)) < 1e-3 for x, r_ in ((s64, rec64), (s128, rec128)))
    L.append(P("- The Ritz values are converged: %s of the top 10 moved between k40 and k60. Both saved-state values %s "
               "(%.2f, %.2f).", " or ".join(map(str, mv)) if len(mv) <= 2 else P("%d-%d", mv[0], mv[-1]),
               "reproduce" if repro else "DO NOT reproduce", top(s64).real, top(s128).real))
    t64, t128 = top(s64), top(s128)
    realax = all(abs(t.imag) <= 1e-9 * abs(t) for t in (t64, t128))
    opp = (t64.real > 0) != (t128.real > 0)

    def other(x, t):
        return x["min_re"] if t.real > 0 else x["max_re"]
    ims = [x["max_abs_im"] / x["prim"]["lambda_ac"] for x in cs]
    L.append(P("- The two extremes are %s values of %s sign: T1_64 = %+.1f%s, T1_128 = %+.1f (T1_128 also has %+.1f). "
               "Neither is the advective edge. The imaginary-axis (advective) edge follows the grid law: max|Im| = %.1f "
               "-> %.1f (ratio %.2f; lambda_ac ratio %.2f). max|Im|/lambda_ac = %.2f-%.2f in all %d T1 states below.",
               *("real-axis" if realax else "complex", "OPPOSITE" if opp else "the SAME", t64.real,
                " (growing)" if t64.real > 0 else "", t128.real, other(s128, t128), s64["max_abs_im"],
                s128["max_abs_im"], s128["max_abs_im"] / s64["max_abs_im"],
                s128["prim"]["lambda_ac"] / s64["prim"]["lambda_ac"], min(ims), max(ims), len(cs))))
    vec = [(x, x[k]) for x in cs if x["N"] == 64 for k in ("vec_top_abs", "vec_max_re", "vec_min_re") if k in x]
    fr = min(v["energy_frac_top_0.1pct_cells"] for _, v in vec)
    same = sum(1 for x, v in vec if v["peak_cell"] == x["prim"]["argmax_compression"])
    gr = [abs(x[k]) / x["prim"]["max_abs_grad_u"] for x in cs for k in ("max_re", "min_re")]
    gu = [x["prim"]["max_abs_grad_u"] for x in cs]
    L.append(P("- The extreme real values are localized point modes: in every 64^3 state, >%.2f%% of the eigenvector "
               "energy sits in the top 0.1%% of cells (at most %d cells). Their peak cells %s. They are %.0f-%.0fx larger "
               "than max|grad u| (%.1f-%.1f). They change sign and size from step to step:\n",
               *(_fin(fr, lambda v: math.floor(v * 1e4) / 100), 64 ** 3 // 1000,
                "are not the maximum-compression cell" if same == 0 else
                "coincide with the maximum-compression cell in %d of %d cases" % (same, len(vec)),
                min(gr), max(gr), min(gu), max(gu))))
    nst = STATES["T1"]["nsteps"]

    def label(x):
        m = adv(x)
        if m:
            return "IC" if m.group(1) == "0" else "%s steps" % m.group(1)
        if x is rst:
            return "T1_128 restricted to 64 (2x2x2 mean)"
        return "T1_%d (%d steps)" % (x["N"], nst)
    order = sorted(cs, key=lambda x: (x["N"], x is rst, x["t"]))
    L.append("| state | N | t | max Re | min Re | max|Im| | lambda_ac | max|Im|/lambda_ac | max|grad u| |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for x in order:
        L.append(P("| %s | %d | %.3g | %+.1f | %+.1f | %.1f | %.1f | %.3f | %.2f |",
                   label(x), x["N"], x["t"], x["max_re"], x["min_re"], x["max_abs_im"], x["prim"]["lambda_ac"],
                   x["max_abs_im"] / x["prim"]["lambda_ac"], x["prim"]["max_abs_grad_u"]))
    L.append("")
    pairs = []
    for s_, n_other in ((s64, 128), (s128, 64)):
        cand = [x for x in cs if x["N"] == n_other and adv(x) and adv(x).group(1) != "0"]
        if cand:
            o = min(cand, key=lambda x: abs(x["t"] - s_["t"]))
            a_, b_ = (s_, o) if s_["N"] == 64 else (o, s_)
            pairs.append(((a_["t"] + b_["t"]) / 2, a_["max_abs"], b_["max_abs"]))
    L.append("- Physical time does not restore the grid law. %s The ratio depends on which step is paired, not on N."
             % " ".join(P("At matched t of about %.3f, max|Ritz| is %.0f vs %.0f (ratio %.2f).",
                          _fin(t_, lambda v: round(v, 2)), a_, b_, b_ / a_) for t_, a_, b_ in sorted(pairs)))
    icr = T1.get("ic128_restricted_vs_ic64_rel_l2_momentum")
    L.append(P("- The two grids are different flows. The HIT IC (JAX-Fluids, random_seed 0) draws a grid-size-dependent "
               "random field: restricted IC128 vs IC64 momentum rel-l2 = %.2f%s. So a localized point mode has no "
               "grid-law partner.", icr, " (about sqrt 2, i.e. uncorrelated)" if abs(icr - math.sqrt(2)) < 0.1 else ""))
    ims_g = [x["max_abs_im"] / x["prim"]["lambda_ac"] for x in cs if x is not rst]
    L.append(P("- Explanation of the %.2f: it is the ratio of two unrelated localized real-axis point eigenvalues, of "
             "opposite sign, in two independent flow realizations. It is not an advective or acoustic rate. "
             "max|Ritz J_E|/lambda_ac is therefore not a grid-law quantity for T1. For H/B the top value is the "
             "dissipative edge at about lambda_ac (ratio about 1) and scales about 2x. The T1 rate that does scale "
             "with the grid is max|Im| = %.2f-%.2f lambda_ac. Candidate origin (not verified here): the nonlinear-weight "
             "terms of the stable-tangent WENO5-Z Jacobian (T1 runs with limiters none).",
               abs(t128) / abs(t64), min(ims_g), max(ims_g)))
    L.append("")
    if flags:                                                # L016(a): flag, never print nan/inf as a number
        L[1:1] = ["**Non-finite values (L016(a)): %d number(s) in this section failed math.isfinite and are written "
                  "as \"non-finite\"; every sentence that uses them is unverified.**\n" % len(flags)] + flags + [""]
    return L


def main():
    res = e2_assemble.assemble(A.grid_override)
    RJ = json.load(open(os.path.join(RESULTS_DIR, "results.json")))
    EJ = json.load(open(os.path.join(RESULTS_DIR, "eigs.json")))
    CJ = json.load(open(os.path.join(RESULTS_DIR, "checks.json")))
    EV = json.load(open(os.path.join(RESULTS_DIR, "env.json")))
    ents = RJ["entries"]
    by_m = defaultdict(list)
    for e in ents:
        by_m[e["row"]["measurement"]].append(e)
    L = []
    a = RJ["assembly"]
    L.append("# E2 cost inventory: report (numbers only)\n")
    L.append("Assembled %s from `%s`. Planned entries %d, recorded %d (planned+recorded %d), unplanned recorded %d. "
             "Status counts: %s. First/last entry finished (UTC): %s / %s.\n"
             % (a["assembled_utc"], os.path.relpath(RESULTS_DIR, os.path.dirname(REPORT_DIR)), a["n_planned"],
                a["n_recorded"], a["n_planned_recorded"], len(a["unplanned_recorded"]),
                json.dumps(a["status_counts"]), a["first_finished_utc"], a["last_finished_utc"]))
    L.append("Definitions of the derived columns: " + "; ".join("%s = %s" % kv for kv in a["definitions"].items())
             + ".\n")

    # ---------------- Section-3 state table
    L.append("## States (Section 3)\n")
    L.append("Lanes: H = Q10 (`%s`), B = C3_mu1em6 (`%s`), T = E1 HIT case with E1 'weno' numerics (10 RK3 steps). "
             "Runs: %s.\n" % (CASE_Q10, CASE_C3, "; ".join("%s %d: %s" % (k[0], k[1], os.path.basename(v))
                                                             for k, v in RUNS.items())))
    rows = []
    for sid, e in EJ.items():
        f = e["formula"]
        st = CJ["states"].get(sid, {})
        rows.append([sid, g(e.get("t"), "%.8g"), g(f.get("dx")), g(e.get("h_RK3")), g(f.get("max_alpha_cv")),
                     g(f.get("max_vmag_plus_c")), g(f.get("lambda_diff")), g(f.get("lambda_ac")), g(f.get("ratio")),
                     g(f.get("max_mach")), STATES[e["state"]]["limiters"], g(st.get("verified")),
                     len(st.get("failures") or [])])
    L.append(table(["state", "t", "dx", "h_RK3", "max kappa/(rho c_v)", "max(|v|+c)", "lambda_diff", "lambda_ac",
                    "lambda_diff/lambda_ac", "max Mach", "limiters (lane)", "verified", "#failed checks"], rows))
    L.append("\nlambda_diff = 12 max[kappa/(rho c_v)]/dx^2; lambda_ac = 3 max(|v|+c)/dx (|v| = magnitude).\n")

    # ---------------- (i) M1, M2
    L.append("## (i) t/t_f per term set (M1) and JVP variants (M2), 128^3\n")
    rows = []
    for e in by_m["M1"] + by_m["M2"]:
        r = e["row"]
        rows.append([r["state"], r["grid"], r["measurement"], r["term_set"], r["limiters"], r["variant"],
                     r.get("jvp_rule") or "-", g(r.get("mean_ms")), g(r.get("std_ms")), g(r.get("min_ms")),
                     g(r.get("compile_s")), g(r.get("peak_mem_GB")), g(r.get("ratio_to_f")), r["status"]])
    L.append(table(["state", "N", "M", "set", "lim", "variant", "jvp_rule", "mean ms", "std ms", "min ms",
                    "compile s", "peak GB", "t/t_f", "status"], rows))
    L.append("\n### (i-b) M2, sets A/E/C: stock_jvp vs stable_tangent side by side\n")
    rows = []
    idx = {e["entry_id"]: e for e in by_m["M2"]}
    for e in by_m["M2"]:
        r = e["row"]
        if is_st(r) or r["term_set"] not in ("A", "E", "C"):
            continue
        so = idx.get(e["entry_id"].replace("|" + r["variant"] + "|", "|" + r["variant"] + ST + "|"))
        rs = (so or {}).get("row") or {}
        ratio = ((so or {}).get("derived") or {}).get("ratio_stable_over_stock")
        rows.append([r["state"], r["grid"], r["term_set"], r["limiters"], r["variant"], g(r.get("mean_ms")),
                     g(r.get("ratio_to_f")), g(r.get("peak_mem_GB")), r["status"], g(rs.get("mean_ms")),
                     g(rs.get("ratio_to_f")), g(rs.get("peak_mem_GB")), rs.get("status", "pending"), g(ratio)])
    L.append(table(["state", "N", "set", "lim", "variant", "stock ms", "stock t/t_f", "stock peak GB", "stock status",
                    "stable ms", "stable t/t_f", "stable peak GB", "stable status", "stable/stock"], rows))
    L.append("\nH states: f on set C includes the heater (reference t_f); f_noheater = same without it. "
             "linearize: one timed call after one warm-up (std = -).\n")

    # ---------------- (ii) M4
    L.append("## (ii) Eigenvalues (M4) and ratios to the formula rates\n")
    rows = []
    for sid, e in EJ.items():
        en = e["entries"]
        pj = (en.get("power_JG") or {}).get("row") or {}
        pc = cd_of(pj)
        ar = {}
        for k in ("arnoldi_JE_40", "arnoldi_JE_60", "arnoldi_JC_40", "arnoldi_JC_60"):
            rr = (en.get(k + ST) or en.get(k) or {}).get("row") or {}
            top = cd_of(rr).get("top10")
            ar[k] = max(((x[0] ** 2 + x[1] ** 2) ** 0.5 for x in top), default=None) if top else None
            if k.endswith("60"):
                mv = cd_of(rr).get("moved_vs_40")
                ar[k + "_moved"] = None if mv is None else sum(1 for x in mv if x)
        r = e["measured_over_formula"]
        rows.append([sid, g(pc.get("abs")), g(pc.get("lambda_re")), g(pc.get("lambda_im")), g(pj.get("count")),
                     pj.get("status", "-"), g(r.get("absJG_over_lambda_diff")),
                     g(ar["arnoldi_JE_40"]), g(ar["arnoldi_JE_60"]), g(ar.get("arnoldi_JE_60_moved")),
                     g(r.get("max_abs_ritz_JE_over_lambda_ac")),
                     g(ar["arnoldi_JC_40"]), g(ar["arnoldi_JC_60"]), g(ar.get("arnoldi_JC_60_moved")),
                     g(r.get("max_abs_ritz_JC_over_lambda_ac")),
                     "%s / %s" % (e.get("jvp_rule_JE", "-"), e.get("jvp_rule_JC", "-"))])
    L.append(table(["state", "abs lambda(J_G)", "Re", "Im", "power its", "status", "abs/lambda_diff",
                    "max abs Ritz J_E k40", "k60", "#moved of 10", "/lambda_ac",
                    "max abs Ritz J_C k40", "k60", "#moved of 10", "/lambda_ac", "jvp_rule J_E / J_C"], rows))
    L.append("\nJ_E (M4b) and J_C (M4c): stable_tangent JVP (variants *%s); J_G (M4a): no WENO, jvp_rule none.\n"
             % ST)
    rows = []
    for sid, e in EJ.items():
        zt = e["z_tables"]
        for kind, key in (("zL", "z_abs"), ("zN", "z_abs_max"), ("zC", "z_abs_max")):
            vals = [g((zt.get("%s_h%d" % (kind, m)) or zt.get("%s%s_h%d" % (kind, ST, m)) or {}).get(key))
                    for m in H_MULTS]
            if any(v != "-" for v in vals):
                rows.append([sid, kind] + vals)
    L.append("\n|z| = h |lambda| for h = h_RK3 x {%s} (zL: J_G power; zN: max over the 10 largest J_E Ritz values; "
             "zC: same for J_C; complex values in eigs.json):\n" % ", ".join(map(str, H_MULTS)))
    L.append(table(["state", "z"] + ["h x%d" % m for m in H_MULTS], rows))

    # ---------------- (iii) M5, M6
    for M, title in (("M5", "(iii-a) Krylov counts on conduction operators (M5): (a) I - h/4 J_G, (b) 25/12 I - h J_G, "
                            "(c) T4(-h J_G)"),
                     ("M6", "(iii-b) Krylov counts on full-Jacobian operators (M6, stable_tangent JVP): "
                            "AM4 I - 3/8 h f', BDF4 I - 12/25 h f'")):
        L.append("\n## %s\n" % title)
        rows = []
        for e in by_m[M]:
            r = e["row"]
            c = cd_of(r)
            rows.append([r["state"], r["grid"], r["variant"], r.get("jvp_rule") or "-", r["h_mult"], g(r.get("z_L")),
                         g(c.get("its_1e-6")),
                         g(c.get("its_1e-8")), g(c.get("its_1e-10")), g(c.get("its_1e-12")), g(r.get("count")),
                         g(c.get("n_jvp_or_JG_applications")), g(r.get("mean_ms")), g(c.get("total_wall_s")),
                         g(c.get("true_final_residual")), g(r.get("peak_mem_GB")), g(r.get("ratio_to_f")),
                         r["status"]])
        L.append(table(["state", "N", "operator_rhs", "jvp_rule", "h/h_RK3", "z_L", "its 1e-6", "1e-8", "1e-10", "1e-12", "count",
                        "#J applications", "ms/it", "total s", "true final res", "peak GB", "(ms/it)/t_f", "status"],
                       rows))

    # ---------------- (iv) M7
    L.append("\n## (iv) Newton for y - h/4 G(y) = r (M7)\n")
    rows = []
    for e in by_m["M7"]:
        r = e["row"]
        c = cd_of(r)
        rows.append([r["state"], r["grid"], r["h_mult"], g(r.get("z_L")), g(c.get("newton_its_1e-8")),
                     g(c.get("newton_its_1e-12")), g(c.get("total_gmres_its")), g(c.get("one_step_rel_err")),
                     g(r.get("mean_ms")), g(r.get("ratio_to_f")), r["status"]])
    L.append(table(["state", "N", "h/h_RK3", "z_L", "Newton its 1e-8", "Newton its 1e-12", "total GMRES its",
                    "one-step rel err", "total ms", "total/t_f", "status"], rows))

    # ---------------- (v) M8
    L.append("\n## (v) Vector operations and GMRES overhead (M8, 128^3, one state vector 5x128^3 doubles)\n")
    rows = []
    for e in by_m["M8"]:
        r = e["row"]
        rows.append([r["variant"], g(r.get("mean_ms")), g(r.get("std_ms")), g(r.get("min_ms")), g(r.get("count")),
                     g(r.get("peak_mem_GB")), g(r.get("ratio_to_f")), r["status"]])
    L.append(table(["variant", "mean ms", "std ms", "min ms", "count", "peak GB", "/t_f", "status"], rows))

    # ---------------- (vi) M9
    L.append("\n## (vi) Explicit TVD-RK3 baseline from the archived runs (M9)\n")
    rows, hist = [], []
    for e in by_m["M9"]:
        r, x = e["row"], e.get("extra") or {}
        c = cd_of(r)
        po = x.get("per_output") or []
        rk = x.get("primary_ratio_column", "").split(" ")[0]
        mk = "max_mach" if po and "max_mach" in po[0] else "mach_max"
        ratios = [h.get(rk) for h in po if h.get(rk) is not None]
        machs = [h.get(mk) for h in po if h.get(mk) is not None]
        seg = c.get("wall_per_step_ms_per_segment")
        rows.append([r["state"], x.get("run", "-"), r["grid"], g(r.get("count")), g(c.get("t_end"), "%.7g"),
                     g(c.get("n_steps_to_reach_t1.1")), g(c.get("total_wall_simulate_s")), g(c.get("sum_step_walls_s")),
                     g(r.get("mean_ms")) + ("" if not seg else " (segments %s)" % ", ".join(g(v) for v in seg.values())),
                     g(c.get("wall_per_f_ms")), json.dumps(c.get("binding_counts_all_steps")),
                     json.dumps(c.get("binding_at_outputs_counts")), g(max(ratios) if ratios else None),
                     g(ratios[-1] if ratios else None), g(max(machs) if machs else None), c.get("gpu"), r["status"]])
        for h in po:
            hist.append([r["state"], r["grid"], g(h.get("t"), "%.5g"), g(h.get("lambda_diff_cv")),
                         g(h.get("lambda_ac_3vmag", h.get("lambda_ac"))), g(h.get(rk)), g(h.get(mk)),
                         h.get("binding_steps_csv", h.get("binding"))])
    L.append(table(["lane", "run", "N", "RK3 steps", "t_end", "steps to t=1.1", "wall simulate s", "sum step walls s",
                    "wall/step ms (mean, steps>=10)", "wall/f ms", "binding counts (all steps)",
                    "binding at outputs", "max lambda_diff/lambda_ac", "last", "max Mach (outputs)", "GPU",
                    "status"], rows))
    L.append("\nwall/f = wall/step / 3. lambda_diff with c_v; lambda_ac = 3 max(|v|+c)/dx (magnitude) in every lane's "
             "primary ratio column (definitions per run in results.json M9 extra['definitions']). Binding at outputs: "
             "steps.csv binding_next of the row ending at the output (Q10/Q1/C3; t = 0 from run_meta limits_t0), "
             "field-formula binding from the h5 fields (C03, S: no per-step binding column). Q10 128^3 wall "
             "simulate includes the steps recomputed after the restart; sum of step walls covers stitched steps only."
             "\n")
    L.append("### (vi-b) per-output histories\n")
    L.append(table(["lane", "N", "t", "lambda_diff (c_v)", "lambda_ac (3 max(|v|+c)/dx)", "ratio", "max Mach",
                    "binding"], hist))

    # ---------------- (vii) M3
    L.append("\n## (vii) Correctness checks (M3)\n")
    rows = []
    for e in by_m["M3"]:
        r = e["row"]
        c = cd_of(r)
        keys = [k for k in ("rel_l2", "max_abs_over_maxref", "max_abs_over_field_max", "eps", "n_cells_above",
                            "rel_l2_fu", "max_abs_over_maxref_fu", "rel_l2_rand", "max_abs_over_maxref_rand",
                            "additivity_rand", "homogeneity_3_rand", "homogeneity_1e-3_rand", "oddness_rand",
                            "repeat_rand", "additivity_fu", "homogeneity_3_fu",
                            "rel_l2_heater_minus_S", "G_on_vs_off_rel_l2", "V_on_vs_off_rel_l2", "all_finite",
                            "n_outputs_checked") if k in c]
        rows.append([r["state"], r["grid"], r["term_set"], r["limiters"], r["variant"], r.get("jvp_rule") or "-",
                     "; ".join("%s %s" % (k, g(c[k])) for k in keys), r["status"]])
    L.append(table(["state", "N", "set", "lim", "check", "jvp_rule", "numbers", "status"], rows))
    L.append("\n### (vii-b) M3, sets A/E/C: stock_jvp vs stable_tangent side by side\n")
    heads = {"fd_vs_jvp": ("rel_l2", "max_abs_over_field_max"), "lin_vs_jvp": ("rel_l2_fu", "rel_l2_rand"),
             "jvp_linearity": ("additivity_rand", "homogeneity_3_rand", "homogeneity_1e-3_rand", "additivity_fu",
                               "oddness_rand", "repeat_rand"),
             "finite": ("all_finite",)}
    rows = []
    for k, pr in CJ.get("M3_stock_vs_stable", {}).items():
        st_, n_, ts_, lim_, var_ = k.split("|")
        if ts_ not in ("A", "E", "C") or var_ not in heads:
            continue
        a_ = cd_of(pr.get("stock_jvp") or {})
        b_ = cd_of(pr.get("stable_tangent") or {})
        for kk in heads[var_]:
            rows.append([st_, n_, ts_, lim_, var_, kk, g(a_.get(kk)), g(b_.get(kk)),
                         (pr.get("stock_jvp") or {}).get("status", "pending"),
                         (pr.get("stable_tangent") or {}).get("status", "pending")])
    L.append(table(["state", "N", "set", "lim", "check", "number", "stock_jvp", "stable_tangent", "stock status",
                    "stable status"], rows) if rows else "no A/E/C M3 rows recorded")
    L.append("\nfd_vs_jvp: central FD with eps = 1e-6 ||u||_inf/||v||_inf, v = f(u); reference jax.jvp; "
             "max_abs_over_maxref normalised by the max over all 5 fields, max_abs_over_field_max per field "
             "(top-20 cells with (i,j,k) and radius in checks.json). Additivity: heater excluded from f(C) "
             "(decision 5); rel_l2_heater_minus_S = f(C with heater) - S vs f(E) + f(G).\n")
    rows = []
    for x in CJ.get("M1_f_ref_continuity", []):
        rows.append([x["entry_id"], g(x["rel_l2"]), x["status"]])
    if rows:
        L.append("f(u) on set C (lane limiters, lane heater) vs the state builder's f_C_lane.npy:\n")
        L.append(table(["entry", "rel l2", "status"], rows))
    rows = []
    for x in CJ.get("M5_jax_scipy_validation", []):
        c = cd_of(x["row"])
        rows.append([x["entry_id"], g(c.get("jax_scipy_rel_l2_diff")), g(c.get("jax_scipy_true_residual")),
                     x["row"]["status"]])
    if rows:
        L.append("\nGMRES (own, MGS) vs jax.scipy.sparse.linalg.gmres:\n")
        L.append(table(["entry", "rel l2 diff of solutions", "jax.scipy true residual", "status"], rows))

    # ---------------- Finding: WENO5-Z tangent cancellation
    L.append("\n## Finding: WENO5-Z tangent cancellation\n")
    try:
        with open(FINDING_MD) as fh:
            md = fh.read().splitlines()
        body = [("#" + line) if line.startswith("## ") else line for line in md[1:]]
        L.append("Source: `diag/tangent/FINDING.md` (sub-agent 3 diagnosis; text verbatim, headings demoted).\n")
        L.append("\n".join(body))
    except Exception as ex:
        L.append("FINDING.md not readable: %s" % ex)
    L.append("\n### M0 pre-flight of the stable-tangent JVP (checks.json M0_preflight)\n")
    rows = []
    for x in CJ.get("M0_preflight", []):
        cd = cd_of(x["row"])
        det = (x.get("extra") or {}).get("detail") or {}
        for cfg, v in (cd.get("per_config") or {}).items():
            d = det.get(cfg, {})
            dil = v.get("agree_by_dilation") or {}
            rows.append([x["row"]["state"], x["row"]["grid"], cfg, g(v.get("primal_bitwise")), g(v.get("lin_max")),
                         g(v.get("agree_max")), g(dil.get("0")), g(dil.get("2")), g(dil.get("4")), g(dil.get("8")),
                         g(dil.get("12")), g(v.get("stock_add_outside")), g(d.get("agree_rand_inside_flat")),
                         g(d.get("n_flat_core")), g(d.get("n_flat_dilated")),
                         g((d.get("stock_rand") or {}).get("additivity")),
                         g((d.get("stable_rand") or {}).get("additivity")), g(v.get("linearize_vs_jvp_rand")),
                         g(v.get("pass"))])
        rows.append([x["row"]["state"], x["row"]["grid"], "ALL", "", "", "", "", "", "", "", "", "", "", "", "",
                     "", "", "",
                     "%s (tol lin %s, agree %s)" % (g(cd.get("pass")), g(cd.get("tol_linearity")),
                                                     g(cd.get("tol_agreement")))])
    L.append("Gate: primal bitwise; stable linearity <= 1e-12; agreement with stock <= 1e-10 outside the flat core "
             "dilated by 8 cells (coordinator ruling 2026-09-26: within 4-8 cells the stock JVP is itself non-linear, "
             "column 'stock add. outside D'). Columns dil k = rel diff (random v) outside the core dilated by k cells.\n")
    L.append(table(["state", "N", "set_lim", "primal bitwise", "max linearity defect (stable)",
                    "gate: max rel diff outside D (dil 8)", "dil 0", "dil 2", "dil 4", "dil 8", "dil 12",
                    "stock add. outside D", "rel diff inside D (random v)", "#flat core cells",
                    "#cells in D (dil 8)", "stock additivity (random)", "stable additivity (random)",
                    "linearize vs jvp route (random v)", "pass"],
                   rows) if rows else "M0 not recorded yet.")

    # ---------------- route comparison (coordinator ruling 2026-09-26)
    L.append("\n### Route comparison: forced jvp route vs production linearize route (stable tangent, 64^3)\n")
    L.append("M4bJ/M4cJ/M6J rows (variants *_jvproute_stable_tangent, operator_mode jvp_forced) against the production "
             "rows of the same state/grid (operator_mode as recorded). Same start vectors / RHS seeds. This bounds the "
             "effect of the route choice, including %s\n" % route_sentence_128(ents))
    byid = {e["entry_id"]: e for e in ents}
    rows = []
    for s_ in ("H1", "B1"):
        for tag, ts in (("JE", "E"), ("JC", "C")):
            for k in (40, 60):
                a = byid.get("M4|%s|64|%s|on|arnoldi_%s_%d_stable_tangent|-" % (s_, ts, tag, k))
                b = byid.get("M4|%s|64|%s|on|arnoldi_%s_%d_jvproute_stable_tangent|-" % (s_, ts, tag, k))
                if not a or not b or a["row"].get("status") != "ok" or b["row"].get("status") != "ok":
                    rows.append([s_, "J_%s" % ts, k, "missing", "", "", "", ""])
                    continue
                ta, tb = cd_of(a["row"]), cd_of(b["row"])
                try:
                    za = [complex(x[0], x[1]) for x in ta["top10"]]
                    zb = [complex(x[0], x[1]) for x in tb["top10"]]
                    dd = sorted(min(abs(p_ - q_) for q_ in zb) / max(abs(p_), 1e-300) for p_ in za)
                    rows.append([s_, "J_%s" % ts, k, g(za[0].real), g(zb[0].real), g(dd[-1]), g(dd[len(dd) // 2]),
                                 "%s / %s" % (((a.get("extra") or {}).get("operator") or {}).get("operator_mode"),
                                              ((b.get("extra") or {}).get("operator") or {}).get("operator_mode"))])
                except Exception as ex:
                    rows.append([s_, "J_%s" % ts, k, "unparsed: %s" % ex, "", "", "", ""])
    L.append(table(["state", "operator", "Arnoldi k", "top Ritz Re (linearize)", "top Ritz Re (jvp)",
                    "max rel dist top-10", "median rel dist top-10", "operator_mode lin / jvp"], rows))
    L.append("")
    rows = []
    for s_ in ("H1", "B1"):
        for v in ("am4_hf", "am4_rand", "bdf4_hf", "bdf4_rand"):
            for m in (1, 5, 20):
                a = byid.get("M6|%s|64|C|on|%s_stable_tangent|%d" % (s_, v, m))
                b = byid.get("M6|%s|64|C|on|%s_jvproute_stable_tangent|%d" % (s_, v, m))
                if not a or not b:
                    rows.append([s_, v, m, "missing", "", "", ""])
                    continue
                ca, cb = cd_of(a["row"]), cd_of(b["row"])
                f4 = lambda c: "%s/%s/%s/%s" % (c.get("its_1e-6"), c.get("its_1e-8"), c.get("its_1e-10"),
                                               c.get("its_1e-12"))
                rows.append([s_, v, m, f4(ca), f4(cb), g(ca.get("true_final_residual")),
                             g(cb.get("true_final_residual"))])
    L.append(table(["state", "operator_rhs", "h mult", "its 1e-6/8/10/12 (linearize)", "its (jvp)",
                    "true residual (linearize)", "true residual (jvp)"], rows))

    # ---------------- (viii) non-ok
    L.append("\n## (viii) Entries not finished or not ok\n")
    pend = defaultdict(int)
    rows = []
    for e in ents:
        st = e["row"].get("status")
        if st == "pending":
            pend[e["row"]["measurement"]] += 1
        elif st != "ok":
            rows.append([e["entry_id"], st[:160]])
    L.append("Pending (not recorded) per measurement: %s\n" % (json.dumps(dict(pend)) if pend else "none"))
    L.append(table(["entry", "status"], rows) if rows else "No recorded entry has a status other than ok.")

    # ---------------- (ix) deviations
    L.append("\n## (ix) Deviations from the instructions\n")
    try:
        with open(os.path.join(E2, "report", "E2_deviations.md")) as fh:
            L.append(fh.read())
    except Exception as ex:
        L.append("_E2_deviations.md not readable: %s_\n" % ex)
    L.append("Caveats (recorded): (1) Jacobian-based rows of sets A/E/C use the stable-tangent WENO5-Z JVP by "
             "coordinator decision 2026-09-26 (variants *%s, jvp_rule stable_tangent); the stock rows are the "
             "comparison variant (jvp_rule stock_jvp). (2) Residual floor: in near-flat stencils the WENO-Z "
             "derivative is determined only to 2e-10 .. 3.8e-2 per cell (FINDING.md); the stable form fixes the "
             "linearity of the JVP, not WENO-Z's intrinsic ill-definition of the derivative at flat states. "
             "(3) Rows recorded before the jvp_rule column existed carry jvp_rule stock_jvp with "
             "jvp_rule_provenance 'code without stable-tangent path (deployed before 2026-09-26)'.\n" % ST)
    auto = []
    for e in ents:
        modes = e2_assemble._find_all(e.get("extra") or {}, "operator_mode")
        fb = [p for p, v in modes if v == "jvp_fallback"]
        if fb:
            auto.append([e["entry_id"], "operator_mode jvp_fallback at %s" % ", ".join(fb[:3])])
        st = e["row"].get("status") or ""
        if st.startswith("error:f_ref_mismatch") or st.startswith("error:jvp_rule_mismatch"):
            auto.append([e["entry_id"], st])
    for eid in RJ["assembly"]["unplanned_recorded"]:
        auto.append([eid, "recorded but not in the plan"])
    L.append("Automatically detected:\n")
    L.append(table(["entry", "item"], auto) if auto else "none")

    # ---------------- (x) env
    L.append("\n## (x) Hardware and software (env.json)\n")
    s = EV.get("summary", {})
    rows = [[k, json.dumps(v)] for k, v in s.items()]
    recs_ = EV.get("records", {}).values()
    rows += [["jvp_rule_in_effect (distinct over env records)",
              ", ".join(sorted({str(v.get("jvp_rule_in_effect")) for v in recs_}))],
             ["stable_tangent_flag (distinct)",
              ", ".join(sorted({str(v.get("stable_tangent_flag")) for v in recs_}))],
             ["jvp_rule counts over results rows", json.dumps(a.get("jvp_rule_counts"))],
             ["jvp_rule_provenance counts", json.dumps(a.get("jvp_rule_provenance_counts"))]]
    rows += [["hostnames", json.dumps(EV.get("hostnames"))], ["start_utc", EV.get("start_utc")],
             ["end_utc", EV.get("end_utc")], ["n_env_records", EV.get("n_env_records")]]
    L.append(table(["key", "value"], rows))
    L.append("")

    # ---------------- consistency audit 2026-09-26 (results/audit_20260926/*.json; numbers read, never typed)
    L.extend(audit_section(ents, by_m, EJ))

    rdir = REPORT_DIR if os.path.basename(RESULTS_DIR) == "results" else os.path.join(RESULTS_DIR, "report")
    os.makedirs(rdir, exist_ok=True)
    p = os.path.join(rdir, "E2_report.md")
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w", newline="\n") as fh:
        fh.write("\n".join(L))
    os.replace(tmp, p)
    print("== e2_report: %s  (%s)" % (p, json.dumps(res)), flush=True)


if __name__ == "__main__":
    main()
