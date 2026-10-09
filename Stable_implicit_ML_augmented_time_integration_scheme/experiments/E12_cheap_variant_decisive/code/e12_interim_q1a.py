"""Interim weak-heater 128^3 tables from the entries recorded before the measured-count order (laptop, no jax).
RK3 and split: wall seconds MEASURED (block_until_ready-synced, after warm-up); their f-call counts here come from the
code structure (RK3: 3 f per step; split: 3 f + 3 f_heat per flow step) and the CG iterations returned by the CG --
the instrumented re-runs (RK3c, SPLc, SPLFc) are queued behind smoke3.  New scheme: every count from its own counters.
    python e12_interim_q1a.py results_dir out_md
"""
import json
import math
import os
import sys

RES, OUT = sys.argv[1], sys.argv[2]
CASE = "Q1a_128"


def L_(eid):
    return json.load(open(os.path.join(RES, "entries", eid.replace("|", "__") + ".json")))


def g(x, f="%.3g"):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f % x if math.isfinite(x) else str(x)
    return str(x)


def nfc(s):
    return s["n_f"] + 0.055 * s["n_L"] + 0.012 * s["n_Lk"]


def interp(pts, xq):
    pts = sorted(p for p in pts if p[0] > 0 and p[1] > 0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= xq <= x1 and x1 > x0:
            t = (math.log(xq) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0)))
    return None


pl = json.load(open(os.path.join(RES, "plan_%s.json" % CASE)))
K = pl["K"]
rk = L_("RK3|%s" % CASE)
rkr = rk["row"]
tf = rkr["t_f_ms"]
h = rkr["h_rk3"]
rb = {r["c"]: r for r in rkr["rows"]}
tfG = rkr["unit"]["t_fG_ms"] / tf
O = ["# Weak heater 128³ — interim tables (E12)", ""]
O.append("- h_RK3 = %.6g, t₀ = %.7g, T_end = t₀ + %d h_RK3 = t₀ + %.6g. M used: %s (M_obs = %s from the probe). "
         "Job %s (L40S, %s); t_f in that job %.2f ms; t_fheat/t_f %.3f." % (
             h, rkr["unit"]["t_state"], K, K * h, pl["Ms_all"], pl["M_obs"]["a"], rk["job_id"], rk["node"], tf, tfG))
rkw = rb[K]["wall_cum_s"] / K
O.append("- RK3 at h_RK3: measured wall per step %.4f s = %.2f t_f (block_until_ready-synced, after warm-up)." % (rkw, rkw * 1e3 / tf))
O.append("- Error norm: scheme norm vs the RK3 h/4 reference, field scales of the reference at that time, all cells, "
         "5 fields, no mask. Errors are sampled at ≤ 50 intervals per M plus the last; costs are summed over every interval.")
O.append("- Cost columns: f-count (new scheme: counted n_f + 0.055 n_L + 0.012 n_Lκ; RK3: 3 per step; split: 3 f + 3 f_heat×%.3f per flow step + 0.012 n_Lκ from the CG's own iteration counts) and wall seconds (measured)." % tfG)
O.append("- INTERIM: the RK3/split f-counts here follow the code structure; instrumented re-runs are queued.")
O += ["", "## Probe (20 steps; pass = ≥ 18 by 1e-6 and no failed step, ruled stop rule)", "",
      "| M | result | steps | by 1e-6 | failed at | f-count per step | wall s per step | inner-cap hits |", "|---|---|---|---|---|---|---|---|"]
pr = L_("PROBE|%s|a" % CASE)["row"]
for M, v in sorted(pr["tried"].items(), key=lambda kv: int(kv[0])):
    O.append("| %s | %s | %d | %d | %s | %s | %s | %s |" % (M, "PASS" if v["pass"] else "fail", v["n_steps"], v["n_1e6"],
                                                         v.get("failed_at_interval"), g(v["fcount_mean"], "%.1f"),
                                                         g(v["wall_mean_s"], "%.2f"), v["inner_cap_hits"]))
O.append("")
O.append("M_obs = %s (probe f-counts include the predictor energy-row products only from v2.2 on; these probes ran before)." % pr["M_obs"])
O += ["", "## Reference certificate (observed order)", "",
      "| t/h_RK3 | ‖u_{h/2}−u_{h/4}‖ | ‖u_h−u_{h/2}‖ | p | e_ref | RK3 error | margin e_ref/RK3 error |", "|---|---|---|---|---|---|---|"]
for c in pl["C"]:
    r = rb.get(c, {})
    if r.get("err") is None:
        continue
    O.append("| %d | %s | %s | %s | %s | %s | %s |" % (c, g(r["d1"]), g(r["d2"]), g(r.get("p_obs"), "%.2f"), g(r["ref_err_est"]),
                                                     g(r["err"]), g(r["ref_err_est"] / r["err"], "%.2f")))
curves = {"RK3": [(3.0 * K, rb[K]["wall_cum_s"], rb[K]["err"], 1)], "split": [], "new": []}
summary = []
for M in pl["Ms_all"]:
    nw = L_("NEW|%s|x%d|a" % (CASE, M))["row"]
    sp = L_("SPL|%s|x%d" % (CASE, M))["row"]
    st = nw["steps"]
    sby = {s["j"]: s for s in st}
    spr = {r["j"]: r for r in sp["rows"]}
    stt = nw["start"]
    n1 = sum(1 for s in st if s["stop_fired"] == "S0_rel1e-6")
    nfl = sum(1 for s in st if s["stop_fired"] == "S0_floor_passes")
    O += ["", "## %d× h_RK3 (Δt = %.6g)" % (M, M * h), "",
          "- New scheme (cheap + κ′, items 1+2+3+5, τ_in 3e-2): %s; %d of %d steps; %d by 1e-6, %d accepted on the floor; "
          "failed at interval %s (%s); capped %d." % (nw["status"], len(st), nw["n_steps_planned"], n1, nfl,
                                                     nw.get("failed_at_interval"), nw.get("fail_reason"), nw["n_capped"]),
          "- Split: own max step at t₀ = %.1f h_RK3, so x = %.3f per interval (1 substep)." % (
              sp["dt_max_at_t0_over_h"], M / sp["dt_max_at_t0_over_h"]), "",
          "| j | t/h | new error | new f-count | new wall s | RK3 error | RK3 f-count | RK3 wall s | split error | split f-count | split wall s | e_ref | RL |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cum = {"new": [stt.get("fcount_start", 3 * M + 3), stt["wall_rk3_s"] + stt["wall_hist_s"]], "split": [0.0, 0.0]}
    for j in range(1, K // M + 1):
        c = j * M
        rr = rb.get(c, {})
        rkwi = rr.get("wall_cum_s", 0) - rb.get(c - M, {}).get("wall_cum_s", 0)
        if j == 1:
            ne, nc, nwl = stt.get("err"), stt.get("fcount_start", 3 * M + 3), stt["wall_rk3_s"] + stt["wall_hist_s"]
        else:
            s = sby.get(j)
            ne, nc, nwl = (s.get("err"), nfc(s), s["wall_s"]) if s else (None, None, None)
            if s:
                cum["new"][0] += nc
                cum["new"][1] += nwl
        so = spr.get(j, {})
        sfc = (3.0 * so["n_substeps"] + 3.0 * so["n_substeps"] * tfG + 0.012 * sum(i + 1 for i in so["cg_its"])) if so else None
        if so:
            cum["split"][0] += sfc
            cum["split"][1] += so["wall_s"]
        if ne is None and so.get("err") is None and j != 1:
            continue
        ee = rr.get("ref_err_est")
        rl = [nm for nm, e_ in (("new", ne), ("RK3", rr.get("err")), ("split", so.get("err"))) if e_ and ee and ee > 0.1 * e_]
        O.append("| %d | %d | %s | %s | %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
            j, c, g(ne), g(nc, "%.1f"), g(nwl, "%.2f"), g(rr.get("err")), 3 * M, g(rkwi, "%.2f"), g(so.get("err")),
            g(sfc, "%.2f"), g(so.get("wall_s"), "%.3f"), g(ee), ", ".join(rl)))
    if st and not st[-1]["failed"] and st[-1]["j"] == K // M:
        curves["new"].append((cum["new"][0], cum["new"][1], st[-1]["err"], M))
        new_end = st[-1]["err"]
    else:
        new_end = None
    curves["split"].append((cum["split"][0], cum["split"][1], spr[K // M]["err"], M))
    summary.append((M, nw["status"], nw.get("failed_at_interval"), new_end, cum["new"][0], cum["new"][1],
                    spr[K // M]["err"], cum["split"][0], cum["split"][1]))
sf = L_("SPLF|%s" % CASE)["row"]
sffc = sum(3.0 + 3.0 * tfG + 0.012 * sum(i + 1 for i in (r.get("cg_its") or [])) for r in sf["rows"]) if "cg_its" in sf["rows"][0] else \
    sum(r["fcount"] + 3.0 * tfG for r in sf["rows"])
curves["split"].append((sffc, sf["wall_total_s"], sf["err_T_end"], "own max"))
O += ["", "## Totals to T_end and the equal-error / equal-cost readouts", "",
      "| method | M | status | error at T_end | f-count to T_end | wall s to T_end |", "|---|---|---|---|---|---|"]
O.append("| RK3 at h_RK3 | 1 | ok | %s | %.0f | %.1f |" % (g(rb[K]["err"]), 3.0 * K, rb[K]["wall_cum_s"]))
for M, stn, fa, ne, nfc_, nw_, se, sfc, sw in summary:
    O.append("| new scheme | %d | %s%s | %s | %.0f%s | %.1f%s |" % (M, stn, (" at interval %s" % fa) if fa else "", g(ne), nfc_,
                                                               " (to the failed step)" if fa else "", nw_, " (to the failed step)" if fa else ""))
for M, stn, fa, ne, nfc_, nw_, se, sfc, sw in summary:
    O.append("| split | %d | ok | %s | %.0f | %.1f |" % (M, g(se), sfc, sw))
O.append("| split at own max step (%d steps) | – | ok | %s | %.0f | %.2f |" % (sf["n_steps"], g(sf["err_T_end"]), sffc, sf["wall_total_s"]))
O += ["", "| new-scheme point | split f-count at equal error | split wall s at equal error | split error at equal f-count | split error at equal wall | RK3: f-count ratio new/RK3 | wall ratio | error ratio |",
      "|---|---|---|---|---|---|---|---|"]
spc = curves["split"]
for fc, w, e_, M in curves["new"]:
    O.append("| %d× (error %s, f %.0f, wall %.1f s) | %s | %s | %s | %s | %.3f | %.3f | %s |" % (
        M, g(e_), fc, w, g(interp([(q[2], q[0]) for q in spc], e_), "%.0f"), g(interp([(q[2], q[1]) for q in spc], e_), "%.2f"),
        g(interp([(q[0], q[2]) for q in spc], fc)), g(interp([(q[1], q[2]) for q in spc], w)), fc / (3.0 * K),
        w / rb[K]["wall_cum_s"], g(e_ / rb[K]["err"])))
O.append("")
O.append("'–' = outside the split curve (its points span errors %s – %s)." % (g(min(q[2] for q in spc)), g(max(q[2] for q in spc))))
t6 = L_("TEST6|%s" % CASE)["row"]
O += ["", "## Heater preconditioner test arms at %d× (%s)" % (t6["M"], t6["M_choice"]), "",
      "| step | arm | stop | passes | inner its | f-count | wall s | one-step error | answer ratio |", "|---|---|---|---|---|---|---|---|---|"]
for s in t6["steps"]:
    for a, rr in s["arms"].items():
        O.append("| %d | %s | %s | %d | %s | %.1f | %.2f | %s | %s |" % (s["step"], a, rr["stop_fired"], rr["passes"],
                 ",".join(str(x) for x in rr["inner_its_per_pass"]), rr["fcount"], rr["wall_s"], g(rr.get("one_step_err")),
                 g(rr.get("answer_ratio"))))
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(O) + "\n")
print("wrote", OUT)
