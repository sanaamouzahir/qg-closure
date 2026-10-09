"""E25 tables (stdlib only): guarded E1 + item 2 off, cell by cell, against E15 (heaters arm c, blasts arm b) and
E16 / E21 (hot bump).
    python e25_tables.py <E25 results> <E15 results> <E16 results> <out tables.md> <out STATUS.md>
Empty populations print '-', never crash.  Every reported scalar passes a finiteness check (lesson L016).
Population of every error: the scheme norm over every cell of the box (no mask), at the E15 / E16 checkpoints."""
import json
import math
import os
import sys
from datetime import datetime

R25, R15, R16, OUT, STATUS = sys.argv[1:6]
CASES = {"Q1a_128": ("weak heater 128^3", 1 / 128, [10, 20, 50, 90, 100, 300], [20, 90], "g", "c"),
         "H1_128": ("strong heater 128^3", 1 / 128, [10, 20, 50, 90, 450, 1000], [450], "g", "c"),
         "B2_128": ("blast 128^3", 1 / 128, [1, 2], [2], "gb", "b"),
         "B2_64": ("blast 64^3", 1 / 64, [1, 2], [], "gb", "b")}
HOT_MS = [50, 100, 200, 500, 1000, 3000]
HOT_ARMS = ["i5g", "ii5g"]
HOT_CMP = [("i", "E16 arm i (predictor, item 2 on, no guard)"), ("i5", "E21 arm i5 (predictor, item 2 off, no guard)"),
           ("ii", "E16 arm ii (u0 = u_n, item 2 on, no guard)")]
HOT_H = 3.2304790146553213e-08


def ld(res, eid):
    try:
        return json.load(open(os.path.join(res, "entries", eid.replace("|", "__") + ".json")))
    except Exception:
        return None


def row(res, eid):
    d = ld(res, eid)
    return (d or {}).get("row")


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def g(x, f="%.3g"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f % x if math.isfinite(x) else str(x)
    return str(x)


def mx(xs):
    xs = [x for x in xs if fin(x)]
    return max(xs) if xs else None


def mn(xs):
    xs = [x for x in xs if fin(x)]
    return min(xs) if xs else None


def sm(xs):
    xs = [x for x in xs if fin(x)]
    return sum(xs) if xs else None


def stops(ss):
    d = {}
    for s in ss:
        d[s.get("stop_fired")] = d.get(s.get("stop_fired"), 0) + 1
    return ", ".join("%s %d" % (k, v) for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) or "-"


def costs(r):
    """Measured costs of a march: counted f calls (start interval RK3 + history + every step's n_f), f-equivalents
    (E15 column), wall seconds (start interval + steps, diagnostics excluded; entry wall listed separately)."""
    ss = r.get("steps") or []
    st = r.get("start") or {}
    nf = sm([s.get("n_f") for s in ss])
    f_start = (st.get("f_calls_rk3") or 0) + (st.get("f_calls_hist") or 0)
    return {"nf_steps": nf, "nf_total": (nf or 0) + f_start if nf is not None else None,
            "feq_total": (sm([s.get("fcount") for s in ss]) or 0) + (st.get("fcount_start") or 0),
            "wall_steps": sm([s.get("wall_s") for s in ss]),
            "wall_total": (sm([s.get("wall_s") for s in ss]) or 0) + (st.get("wall_rk3_s") or 0) + (st.get("wall_hist_s") or 0),
            "entry_wall": r.get("entry_wall_s")}


def err_end(ss):
    e = [(s["j"], s["err"]) for s in ss if fin(s.get("err"))]
    return e[-1] if e else (None, None)


def compare(ss, ss0):
    """Step-by-step against the comparison arm: steps whose clause or pass count differ, max |err/err0 - 1| over the
    common checkpoints, max relative |G_final - G0_final|."""
    m0 = {s["j"]: s for s in ss0}
    ndiff, dev, gdev, ncommon = 0, [], [], 0
    for s in ss:
        s0 = m0.get(s["j"])
        if s0 is None:
            continue
        ncommon += 1
        if s.get("stop_fired") != s0.get("stop_fired") or s.get("passes") != s0.get("passes"):
            ndiff += 1
        if fin(s.get("err")) and fin(s0.get("err")) and s0["err"] > 0:
            dev.append(abs(s["err"] / s0["err"] - 1.0))
        a, b = s.get("G_final_over_G0"), s0.get("G_final_over_G0")
        if fin(a) and fin(b) and b > 0:
            gdev.append(abs(a / b - 1.0))
    return {"n_common": ncommon, "n_clause_or_pass_diff": ndiff, "err_dev_max": mx(dev), "G_dev_max": mx(gdev),
            "n_err_common": len(dev)}


def refused_list(ss):
    out = []
    for s in ss:
        for r in (s.get("e1_guard") or {}).get("refused") or []:
            out.append((s.get("j"), r.get("pass"), r.get("theta"), r.get("G_over_G0"), r.get("reason"),
                        s.get("stop_fired"), s.get("passes")))
    return out


L = []
P = L.append
rows_for_table = []
now = datetime.now().strftime("%Y-%m-%d %H:%M")
P("# E25 tables: the E1 guard with reuse item 2 off\n")
P(("Built %s by code/e25_tables.py. " % now) + "Guard (Sanaa ruling 2026-10-09): E1 accepts at pass k only if theta_k < 1 and "
  "|G_k| <= c |G0| (c = 1e-3 heaters, hot bump; 1e-2 blasts, provisional). Ruled fail-safe unchanged. Errors: scheme "
  "norm, every cell of the box, against the stored reference (heaters and blasts: E12 RK3 at h/4; hot bump: E16 RK3 at "
  "dt_cond, E25's own files at 50 / 100 dt_cond). Costs measured: counted f calls (n_f, plus the RK3 start interval and "
  "3 history calls), E15's f-equivalent column, wall seconds on one L40S (start interval + steps, diagnostics "
  "excluded).\n")

problems = []
# ---------------------------------------------------------------- reference checks
P("## 0. Reference checks\n")
P("| case | status | detail |\n|---|---|---|")
for c in CASES:
    r = row(R25, "REFCHK|%s" % c)
    P("| %s | %s | %s files re-hashed against E15's manifest; missing %s, mismatched %s |" % (
        CASES[c][0], g((r or {}).get("status")), g((r or {}).get("n_files")), len((r or {}).get("missing") or []),
        len((r or {}).get("mismatch") or [])))
r = row(R25, "REF|HOT_64")
ov = (r or {}).get("e16_overlap_check") or {}
P("| hot bump 64^3 | %s | own RK3 at dt_cond, points j x 50 and j x 100 (j <= 31); %d points also in E16's reference: "
  "bitwise equal %d, max rel diff %s |" % (g((r or {}).get("status")), len(ov), sum(1 for v in ov.values() if v.get("bitwise_equal")),
                                          g(mx([v.get("max_rel_diff") for v in ov.values()]))))
P("")

# ---------------------------------------------------------------- marches
P("## 1. Marches: heaters (E1 + guard, items 1+3+5) vs E15 arm c; blasts (E1 + guard c = 1e-2) vs E15 arm b\n")
P("| case | M x h_RK3 | dt | dx | t0 -> T (steps done / planned) | status | stop clauses | guard refusals | max theta at accept | "
  "max G/G0 at accept | error at T (j) | E15 error at T | max abs(err/err_E15 - 1) | steps with other clause or passes | "
  "f calls (E25 / E15) | f-equiv (E25 / E15) | wall s (E25 / E15) |")
P("|" + "---|" * 17)
for c, (lab, dx, lad, lock, arm, arm0) in CASES.items():
    for M in lad:
        eid = "NEW|%s|x%d|%s" % (c, M, arm)
        r = row(R25, eid)
        r0 = row(R15, "NEW|%s|x%d|%s" % (c, M, arm0))
        if not r or "steps" not in r:
            P("| %s | %d | - | - | - | %s | - | - | - | - | - | - | - | - | - | - | - |" % (lab, M, g((r or {}).get("status", "not run"))))
            problems.append("%s: no record (%s)" % (eid, (r or {}).get("status", "not run")))
            continue
        ss, ss0 = r["steps"], (r0 or {}).get("steps") or []
        cp, cp0 = costs(r), costs(r0 or {})
        cm = compare(ss, ss0)
        je, ee = err_end(ss)
        je0, ee0 = err_end(ss0)
        nref = sum(s.get("guard_refusals") or 0 for s in ss)
        th = mx([s.get("theta_at_accept") for s in ss if s.get("stop_fired") == "E1"])
        gg = mx([s.get("G_over_G0_at_accept") for s in ss])
        T = r["t0"] + r["n_intervals"] * r["dt"]
        P("| %s | %d | %s | 1/%d | %s -> %s (%d / %d) | %s | %s | %d | %s | %s | %s (%s) | %s | %s | %d of %d | %s / %s | %s / %s | %s / %s |" % (
            lab, M, g(r["dt"], "%.4e"), round(1 / dx), g(r["t0"], "%.7f"), g(T, "%.7f"), len(ss), r["n_steps_planned"],
            r["status"], stops(ss), nref, g(th), g(gg), g(ee), je, g(ee0), g(cm["err_dev_max"]),
            cm["n_clause_or_pass_diff"], cm["n_common"], g(cp["nf_total"], "%.0f"), g(cp0.get("nf_total"), "%.0f"),
            g(cp["feq_total"], "%.0f"), g(cp0.get("feq_total"), "%.0f"), g(cp["wall_total"], "%.0f"),
            g(cp0.get("wall_total"), "%.0f")))
        rows_for_table.append(("march", lab, dx, M, dict(r, arm=arm, guard_c=r.get("guard_c") or (1e-3 if arm == "g" else 1e-2)), cp, nref, ee, ee0, cm))
        if arm == "g" and nref:
            problems.append("%s: %d guard refusal(s) on a heater (expected 0)" % (eid, nref))
        if arm == "g" and (cm["n_clause_or_pass_diff"] or (cm["err_dev_max"] or 0) > 1e-9):
            problems.append("%s: differs from E15 arm c (%d steps other clause/passes, max err dev %s) -- STOP and reconcile"
                            % (eid, cm["n_clause_or_pass_diff"], g(cm["err_dev_max"])))
P("")
P("Guard refusals in detail (step j, pass, theta, G/G0, reason, final clause of the step, passes of the step):\n")
anyref = False
for c, (lab, dx, lad, lock, arm, arm0) in CASES.items():
    for M in lad:
        r = row(R25, "NEW|%s|x%d|%s" % (c, M, arm))
        for t in refused_list((r or {}).get("steps") or []):
            anyref = True
            P("- %s at %d h_RK3: step %s pass %s, theta %s, G/G0 %s (%s) -> step ended %s after %s passes" % (
                lab, M, t[0], t[1], g(t[2]), g(t[3]), t[4], t[5], t[6]))
if not anyref:
    P("- none")
P("")

# ---------------------------------------------------------------- answer checks
P("## 2. Answer checks (E15 Run D design: 10 lockstep steps against the E14 tight solve; pass = |u - u_tight| <= 0.1 x "
  "one-step error)\n")
P("| case | M x h_RK3 | steps passing (E25 / E15 comparison arm) | ratio min / median / max (E25) | ratio max (E15) | "
  "guard refusals | stop clauses (E25) | tight spread max / judgeable |")
P("|---|---|---|---|---|---|---|---|")
for c, (lab, dx, lad, lock, arm, arm0) in CASES.items():
    for M in lock:
        r = row(R25, "LOCK|%s|x%d|%s" % (c, M, arm))
        r0 = row(R15, "LOCK|%s|x%d" % (c, M) + ("|c" if arm == "g" else ""))
        if not r or "steps" not in r:
            P("| %s | %d | %s | - | - | - | - | - |" % (lab, M, g((r or {}).get("status", "not run"))))
            problems.append("LOCK %s x%d: no record" % (c, M))
            continue
        fc = [s.get("final_config") or {} for s in r["steps"]]
        nref = sum(s.get("guard_refusals") or 0 for s in fc)
        P("| %s | %d | %s / %s | %s / %s / %s | %s | %d | %s | %s / %s |" % (
            lab, M, r.get("n_pass"), g((r0 or {}).get("n_pass")), g(r.get("ratio_min")), g(r.get("ratio_median")),
            g(r.get("ratio_max")), g((r0 or {}).get("ratio_max")), nref, stops(fc), g(r.get("tight_spread_max")),
            g(r.get("judgeable"))))
        rows_for_table.append(("lock", lab, dx, M, r, None, nref, None, None, None))
        if r0 and r.get("n_pass") != r0.get("n_pass"):
            problems.append("LOCK %s x%d: %s passing vs E15 %s -- STOP and reconcile" % (c, M, r.get("n_pass"), r0.get("n_pass")))
P("")

# ---------------------------------------------------------------- hot bump
P("## 3. Hot conduction bump 64^3 (dt_cond = 3.2305e-8, 30 steps), E1 + guard c = 1e-3, items 1+3+5\n")
P("| arm | M x dt_cond | dt | status | steps done / 30 | stop clauses | guard refusals | failed at step | why | passes of the "
  "failing step | theta per pass (failing step) | G/G0 per pass (failing step) | first positivity loss | error at last step | "
  "f calls | wall s | E16 arm i / E21 arm i5 / E16 arm ii: steps done, clauses |")
P("|" + "---|" * 17)
for M in HOT_MS:
    for a in HOT_ARMS:
        eid = "NEW|HOT_64|x%d|%s" % (M, a)
        r = row(R25, eid)
        if not r or "steps" not in r:
            P("| %s | %d | - | %s |" % (a, M, g((r or {}).get("status", "not run"))) + " - |" * 13)
            continue
        ss = r["steps"]
        bad = next((s for s in ss if s.get("failed")), None)
        nref = sum(s.get("guard_refusals") or 0 for s in ss)
        lg = (bad or {}).get("e1_log") or []
        thetas = ", ".join(g(x.get("rho"), "%.3g") for x in lg[1:]) or "-"
        ggs = ", ".join(g(x.get("G_over_G0"), "%.2g") for x in lg[1:]) or "-"
        fl = ((bad or {}).get("e16") or {}).get("first_positivity_loss")
        je, ee = err_end(ss)
        cp = costs(r)
        cmp_ = []
        for a0, _ in HOT_CMP:
            r0 = row(R16, "NEW|HOT_64|x%d|%s" % (M, a0))
            cmp_.append("%s: %s" % (a0, "%d, %s" % (len(r0["steps"]), stops(r0["steps"])) if r0 and "steps" in r0 else "-"))
        P("| %s | %d | %s | %s | %d | %s | %d | %s | %s | %s | %s | %s | %s | %s (j %s) | %s | %s | %s |" % (
            a, M, g(r["dt"], "%.4e"), r["status"], len(ss), stops(ss), nref, g((bad or {}).get("j")),
            g((bad or {}).get("fail_reason")), g((bad or {}).get("passes")), thetas, ggs,
            g(fl and "%s at %s, %s" % (fl.get("field"), fl.get("cell"), fl.get("stage"))), g(ee), je,
            g(cp["nf_total"], "%.0f"), g(cp["wall_total"], "%.0f"), "; ".join(cmp_)))
        rows_for_table.append(("hot", "hot conduction bump 64^3", 1 / 64, M, r, cp, nref, ee, None, None))
P("")
P("Guard refusals on the hot bump (step j, pass, theta, G/G0, reason, final clause, passes):\n")
anyref = False
for M in HOT_MS:
    for a in HOT_ARMS:
        r = row(R25, "NEW|HOT_64|x%d|%s" % (M, a))
        for t in refused_list((r or {}).get("steps") or []):
            anyref = True
            P("- %s at %d dt_cond: step %s pass %s, theta %s, G/G0 %s (%s) -> %s after %s passes" % (
                a, M, t[0], t[1], g(t[2]), g(t[3]), t[4], t[5], t[6]))
if not anyref:
    P("- none")
P("")
P("## 3b. Replicas of the strong heater at 1000 h_RK3 (same configuration, fresh process each; GPU run-to-run "
  "non-determinism)\n")
P("| run | status | steps done / 8 | stop clauses | guard refusals | step-2 G0 | step-2 G/G0 per pass | failed at | error at last "
  "checkpoint (j) | f calls | wall s |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for lab_, eid_, res_ in [("E15 arm c (no guard)", "NEW|H1_128|x1000|c", R15), ("E25 ladder cell", "NEW|H1_128|x1000|g", R25)] + \
        [("E25 replica %s" % k, "REP|H1_128|x1000|g|%s" % k, R25) for k in ("r2", "r3", "r4")]:
    r = row(res_, eid_)
    if not r or "steps" not in r:
        P("| %s | %s |" % (lab_, g((r or {}).get("status", "not run"))) + " - |" * 9)
        continue
    ss = r["steps"]
    s2 = ss[0] if ss else {}
    je, ee = err_end(ss)
    cp = costs(r)
    P("| %s | %s | %d | %s | %d | %s | %s | %s | %s (%s) | %s | %s |" % (
        lab_, r["status"], len(ss), stops(ss), sum(s.get("guard_refusals") or 0 for s in ss), g(s2.get("G0"), "%.12g"),
        ", ".join("%.3g" % (x / s2["G0"]) for x in (s2.get("G_norms_true") or [])[1:]) if s2.get("G0") else "-",
        g(r.get("failed_at_interval")), g(ee), je, g(cp["nf_total"], "%.0f"), g(cp["wall_total"], "%.0f")))
P("")
P("## 4. Items to reconcile (generated)\n")
P("\n".join("- " + p for p in problems) if problems else "- none")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- one line per run for the master table
RR = []
for kind, lab, dx, M, r, cp, nref, ee, ee0, cm in rows_for_table:
    if kind == "march":
        T = r["t0"] + r["n_intervals"] * r["dt"]
        RR.append("| E25 | 10-09 | E1 guard, item 2 off | %s (1/%d) | new scheme, E15 configuration, items %s, E1 + guard c = %s, "
                  "ruled fail-safe | %d h_RK3; %.4e | %.7f -> %.7f; %d of %d steps | E15 arm %s (same cell, no guard); "
                  "E12 RK3 h/4 reference | ruling 2026-10-09: guard E1 acceptances | march with the guard | zero refusals, "
                  "identical to E15 | %s; error at T %s (E15 %s); refusals %d; %d of %d steps differ from E15 | %s | %s s | %s |" % (
                      lab, round(1 / dx), "1+3+5" if r.get("arm") == "g" else "1", g(r.get("guard_c")), M, r["dt"],
                      r["t0"], T, len(r["steps"]), r["n_steps_planned"], "c" if r.get("arm") == "g" else "b",
                      stops(r["steps"]), g(ee), g(ee0), nref, cm["n_clause_or_pass_diff"], cm["n_common"],
                      g(cp["nf_total"], "%.0f"), g(cp["wall_total"], "%.0f"),
                      "as E15" if (nref == 0 and not cm["n_clause_or_pass_diff"]) else "differs: see E25 tables"))
    elif kind == "lock":
        RR.append("| E25 | 10-09 | E1 guard, item 2 off: answer check | %s (1/%d) | as the march row | %d h_RK3; %.4e | 10 lockstep "
                  "steps | E14 tight solve | answer check with the guard | lockstep | ratio <= 0.1 | %s of 10 pass; ratios %s / %s / %s; "
                  "refusals %d | - | %s s | - |" % (lab, round(1 / dx), M, r["dt"], r.get("n_pass"), g(r.get("ratio_min")),
                                                    g(r.get("ratio_median")), g(r.get("ratio_max")), nref,
                                                    g(r.get("entry_wall_s"), "%.0f")))
    else:
        ss = r["steps"]
        RR.append("| E25 | 10-09 | E1 guard, item 2 off: hot bump | %s (1/64) | new scheme, items 1+3+5, E1 + guard c = 1e-3, %s | "
                  "%d dt_cond; %.4e | t0 = 0; %d of 30 steps | E16 RK3 at dt_cond | where does the guarded step fail | march | "
                  "record failure point | %s; %s; refusals %d | %s | %s s | - |" % (
                      lab, "predictor start" if r.get("arm") == "i5g" else "u0 = u_n", M, r["dt"], len(ss), r["status"],
                      stops(ss), nref, g(cp["nf_total"], "%.0f"), g(cp["wall_total"], "%.0f")))
open(os.path.join(os.path.dirname(OUT), "E25_run_rows.md"), "w", encoding="utf-8").write("\n".join(RR) + "\n")

st = ["# E25 status (%s)" % now, "", "Problems / reconcile items: %d" % len(problems)] + ["- " + p for p in problems]
open(STATUS, "w", encoding="utf-8").write("\n".join(st) + "\n")
print("tables written: %s (%d problems)" % (OUT, len(problems)))
