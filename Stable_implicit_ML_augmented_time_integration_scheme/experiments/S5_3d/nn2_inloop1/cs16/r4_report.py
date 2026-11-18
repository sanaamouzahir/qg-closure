"""r4_report.py -- the rules4 job's tables (Sanaa 18 Nov), no jax.  Reads each tree's report/runs_all.csv (the unchanged
chain cs_report5c -> wp_report5b: V2 cost, the net at the MEASURED price + projection = C_measured_nn, HEADLINE) and the
run folders.  Every row is ONE (arm, case, N) against the baseline run of the SAME cell (never pooled):
  A1 vs the sweep's HERMES (floor-only, RUN/solver)      A2 vs the E11 HERMES+Eref (RUN/eref/solver)
  A3 vs the sweep's HERM   (floor-only)                  A4 vs the E11 HERM+Eref
Writes R4/report/:
  r4_cells.csv / .md        per arm x cell: passes, cost V2 (headline), eps at T both norms, full steps and pieces
                            accepted / attempted per level (dt, dt/2, dt/4, ...), new and baseline side by side
  r4_caps.csv               A1 / A2: every solve where the cap closed the gate (passes.csv g1_net_skipped) and its outcome
                            (plain Picard converged = the solve ended ok), per cell
  r4_first_update.csv       first update / floor (pass 0: D / (floor nu)) median / max per member, arm vs the sweep's HERM
  r4_exit.csv               A3 / A4: pass_budget rejects, passes and cost saved, eps effect, per cell
  r4_envelope.csv / .md     cost at equal error on the Pareto lower envelope (wp_report6.front / envelope), both norms,
                            half decades 1e-3 .. 1e-10: HERMES / HERM (A1 / A3, A2 / A4) and arm / baseline
  r4_price_guard.csv        per run: the in-job time per f-eq (wall / V2 cost) vs the V2 f time; > 2x -> flagged, never
                            headline; the net per-call price (the case's V2 table, measured + projection, as the sweep) vs 0.287 (TGV) / 0.290 (KH), > 3 % flagged
  r4_watch.md               TGV kappa0 0.8 N 73 / 92 dt/2 pieces accepted / attempted
    python -B r4_report.py --run RUN --r4 R4"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(CODE), "wp16"))
import wp_report6 as W6  # noqa: E402

csv.field_size_limit(2 ** 31 - 1)
ARMS = {"A1": ("HERMES", "B_floor"), "A2": ("HERMES", "B_eref"), "A3": ("HERM", "B_floor"), "A4": ("HERM", "B_eref")}
ARM_WORDS = {"A1": "HERMES rules fixed, floor pieces", "A2": "HERMES rules fixed, Eref pieces",
             "A3": "HERM + exit rule, floor pieces", "A4": "HERM + exit rule, Eref pieces"}
BASE_WORDS = {"B_floor": "sweep floor-only", "B_eref": "E11 Eref"}
NORMS = (("eps_scheme", "scheme norm"), ("eps_rel_l2", "relative l2"))
GRID = [10 ** (-j / 2.0) for j in range(6, 21)]
NET_PRICE = {"TGV": 0.287, "KH": 0.290}
FLOOR = 3e-10


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def rcsv(p):
    try:
        return list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    except OSError:
        return []


def wcsv(p, rows, cols=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if cols is None:
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def runs_of(tree):
    out = {}
    for r in rcsv(os.path.join(tree, "report", "runs_all.csv")):
        if r.get("arm") in ("HERM", "HERMES"):
            out[(r["arm"], r["case"], int(float(r["N"])))] = r
    return out


def level(h_over_dt):
    x = fnum(h_over_dt)
    if not x:
        return None
    return "dt" if x >= 0.999 else "dt/%d" % int(round(1.0 / x))


def run_stats(d):
    """from solves.csv / passes.csv of one run folder (None if absent)"""
    if not d or not os.path.isfile(os.path.join(d, "solves.csv")):
        return None
    S = rcsv(os.path.join(d, "solves.csv"))
    lev = {}
    for s in S:
        L = "dt" if s["kind"] == "full" else level(s.get("h_over_dt"))
        e = lev.setdefault(L, [0, 0])
        e[1] += 1
        e[0] += int(str(s.get("ok")) == "True")
    sm = json.load(open(os.path.join(d, "summary.json")))
    full_acc = sum(1 for s in S if s["kind"] == "full" and str(s.get("ok")) == "True")
    caps, first = [], {"full": [], "piece": []}
    P = rcsv(os.path.join(d, "passes.csv"))
    by = {}
    for p in P:
        by.setdefault((p["step"], p["solve"]), []).append(p)
        if p.get("k") == "0":
            v = fnum(p.get("D_over_nu"))
            if v is not None:
                first["full" if p["kind"] == "full" else "piece"].append(v / FLOOR)
    sol = {(s["step"], s["solve"]): s for s in S}
    for key, rows in by.items():
        n_hi = sum(1 for r in rows if str(r.get("g1_net_skipped")) in ("1", "True"))
        if n_hi:
            s = sol.get(key, {})
            caps.append(dict(step=int(key[0]), solve=int(key[1]), member=rows[0]["kind"], level=(
                "dt" if rows[0]["kind"] == "full" else level(rows[0].get("h_over_dt"))), cap_closed_passes=n_hi,
                npass=len(rows), ok=str(s.get("ok")) == "True", reason=s.get("reason") or s.get("stop_kind"),
                plain_after_cap_converged=str(s.get("ok")) == "True"))
    rr = {}
    try:
        rr = json.load(open(os.path.join(d, "r4_run.json")))
    except (OSError, ValueError):
        pass
    ev = rcsv(os.path.join(d, "r4_events.csv"))
    return dict(levels=lev, full_acc=full_acc, full_att=lev.get("dt", [0, 0])[1], passes=sm.get("passes_total"),
                steps=sm.get("n_steps"), caps=caps, first=first, r4=rr, events=ev,
                pass_budget=sum(1 for e in ev if e.get("ev") == "pass_budget"),
                rate_changed=sum(1 for e in ev if e.get("ev") == "rate_fix"),
                wall=fnum(sm.get("wall_process_run_s")) or None)


def lv_str(lev):
    if not lev:
        return "-"
    order = sorted(lev, key=lambda L: 1 if L == "dt" else int(L.split("/")[1]))
    return "; ".join("%s %d/%d" % (L, lev[L][0], lev[L][1]) for L in order)


def g(x, f="%.3g"):
    return "-" if x is None else (f % x if isinstance(x, (int, float)) else str(x))


def ratio(a, b):
    a, b = fnum(a), fnum(b)
    return (a / b) if (a is not None and b) else None


def flow(case):
    return "KH" if case.startswith("KH") else "TGV"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--r4", required=True)
    a = ap.parse_args(argv)
    C = json.load(open(os.path.join(CODE, "r4_cells.json")))
    R = os.path.join(a.r4, "report")
    os.makedirs(R, exist_ok=True)
    trees = {t: runs_of(os.path.join(a.r4, t)) for t in list(ARMS) + ["B_floor", "B_eref"]}
    vtab = {}
    for c in C["cases"]:
        try:
            vtab[c] = json.load(open(os.path.join(a.run, "tables", "%s__main.json" % c)))["summary"]["keys"]["f"]["s"]["mean"]
        except (OSError, ValueError, KeyError):
            vtab[c] = None
    cells, caps, first, exitr, guard = [], [], [], [], []
    herm_first = {}
    for arm, (who, base) in ARMS.items():
        for c, x in C["cases"].items():
            for N in x["N"]:
                rn, rb = trees[arm].get((who, c, N)), trees[base].get((who, c, N))
                sn = run_stats((rn or {}).get("dir"))
                sb = run_stats((rb or {}).get("dir"))
                row = dict(arm=arm, arm_words=ARM_WORDS[arm], baseline=BASE_WORDS[base], case=c, N=N,
                           new_completed=(rn or {}).get("completed"), base_completed=(rb or {}).get("completed"),
                           new_passes=(sn or {}).get("passes"), base_passes=(sb or {}).get("passes"),
                           new_cost=fnum((rn or {}).get("C_measured_nn")), base_cost=fnum((rb or {}).get("C_measured_nn")),
                           new_eps_scheme=fnum((rn or {}).get("eps_scheme")), base_eps_scheme=fnum((rb or {}).get("eps_scheme")),
                           new_eps_rel_l2=fnum((rn or {}).get("eps_rel_l2")), base_eps_rel_l2=fnum((rb or {}).get("eps_rel_l2")),
                           new_levels=lv_str((sn or {}).get("levels")), base_levels=lv_str((sb or {}).get("levels")),
                           new_net_calls=(rn or {}).get("net_calls"), base_net_calls=(rb or {}).get("net_calls"),
                           new_flags=(rn or {}).get("flags"), base_missing=(rb is None or not rb.get("completed")))
                row["cost_ratio"] = ratio(row["new_cost"], row["base_cost"])
                row["passes_ratio"] = ratio(row["new_passes"], row["base_passes"])
                cells.append(row)
                if sn and who == "HERMES":
                    for cp in sn["caps"]:
                        caps.append(dict(arm=arm, case=c, N=N, **cp))
                    if not (sn["r4"].get("counters") or [{}])[0]:
                        pass
                    row["rate_fix_decisions_changed"] = sn["rate_changed"]
                    row["cap_closed_solves"] = len(sn["caps"])
                    row["cap_closed_solves_converged"] = sum(1 for cp in sn["caps"] if cp["ok"])
                if sn and who == "HERM":
                    saved_p = (sb["passes"] - sn["passes"]) if (sb and sn["passes"] is not None and sb["passes"] is not None) else None
                    exitr.append(dict(arm=arm, case=c, N=N, pass_budget_rejects=sn["pass_budget"],
                                      exit_tests=((sn["r4"].get("counters") or [{}])[0] or {}).get("r4_exit_tests"),
                                      passes_new=sn["passes"], passes_base=(sb or {}).get("passes"),
                                      passes_saved=saved_p,
                                      cost_saved=((row["base_cost"] - row["new_cost"]) if (row["base_cost"] is not None
                                                                                          and row["new_cost"] is not None) else None),
                                      eps_scheme_ratio=ratio(row["new_eps_scheme"], row["base_eps_scheme"]),
                                      eps_rel_l2_ratio=ratio(row["new_eps_rel_l2"], row["base_eps_rel_l2"])))
                    row["pass_budget_rejects"] = sn["pass_budget"]
                # first update / floor: the arm vs the sweep's HERM of the same cell
                if sn and who == "HERMES":
                    if (c, N) not in herm_first:
                        hb = trees["B_floor"].get(("HERM", c, N))
                        herm_first[(c, N)] = (run_stats((hb or {}).get("dir")) or {}).get("first")
                    hf = herm_first[(c, N)] or {"full": [], "piece": []}
                    for m in ("full", "piece"):
                        A, B = sn["first"][m], hf[m]
                        first.append(dict(arm=arm, case=c, N=N, member=m, n_arm=len(A), n_herm=len(B),
                                          arm_median=(statistics.median(A) if A else None), arm_max=max(A, default=None),
                                          herm_median=(statistics.median(B) if B else None), herm_max=max(B, default=None)))
                if rn and sn:
                    cv2 = fnum(rn.get("C_v2"))
                    fs = (sn["wall"] / cv2) if (sn["wall"] and cv2) else None
                    nn, cn = fnum(rn.get("net_calls")), fnum(rn.get("C_nn_measured"))
                    per = (cn / nn) if (nn and cn is not None) else None
                    gr = dict(arm=arm, case=c, N=N, injob_s_per_feq=fs, v2_f_s=vtab.get(c),
                              injob_over_v2=(fs / vtab[c]) if (fs and vtab.get(c)) else None,
                              net_per_call_feq=per, net_price_expected=NET_PRICE[flow(c)] if who == "HERMES" else None)
                    gr["injob_flag"] = bool(gr["injob_over_v2"] and gr["injob_over_v2"] > 2.0)
                    gr["injob_headline"] = False
                    gr["net_price_flag"] = bool(per is not None and abs(per / NET_PRICE[flow(c)] - 1.0) > 0.03)
                    guard.append(gr)
    wcsv(os.path.join(R, "r4_cells.csv"), cells)
    wcsv(os.path.join(R, "r4_caps.csv"), caps, ["arm", "case", "N", "step", "solve", "member", "level",
                                               "cap_closed_passes", "npass", "ok", "reason", "plain_after_cap_converged"])
    wcsv(os.path.join(R, "r4_first_update.csv"), first)
    wcsv(os.path.join(R, "r4_exit.csv"), exitr)
    wcsv(os.path.join(R, "r4_price_guard.csv"), guard)
    # equal error on the Pareto lower envelope
    series = {}
    for arm, (who, base) in ARMS.items():
        series[arm] = [r for k, r in trees[arm].items() if k[0] == who]
    for base in ("B_floor", "B_eref"):
        for who in ("HERM", "HERMES"):
            series["%s %s" % (base, who)] = [r for k, r in trees[base].items() if k[0] == who]
    RAT = (("A1", "A3", "HERMES / HERM (new, floor pieces)"), ("A2", "A4", "HERMES / HERM (new, Eref pieces)"),
           ("B_floor HERMES", "B_floor HERM", "HERMES / HERM (sweep floor-only)"),
           ("B_eref HERMES", "B_eref HERM", "HERMES / HERM (E11 Eref)"),
           ("A1", "B_floor HERMES", "A1 / sweep HERMES"), ("A2", "B_eref HERMES", "A2 / E11 HERMES"),
           ("A3", "B_floor HERM", "A3 / sweep HERM"), ("A4", "B_eref HERM", "A4 / E11 HERM"))
    env = []
    for c in C["cases"]:
        for ek, en in NORMS:
            fr = {s: W6.front([r for r in rows if r["case"] == c], ek, "C_measured_nn") for s, rows in series.items()}
            for eps in GRID:
                cell = {s: W6.envelope(*fr[s], eps) for s in series}
                rec = dict(case=c, norm=en, eps=eps)
                for s in series:
                    rec["C " + s] = cell[s][0]
                for x, y, lab in RAT:
                    rec[lab] = ratio(cell[x][0], cell[y][0])
                env.append(rec)
    wcsv(os.path.join(R, "r4_envelope.csv"), env)
    # markdown
    md = ["# rules4: 4 arms vs the sweep's runs of the same cells", "",
          "Cost = V2 component table of each case (f-eq; start, bookkeeping, feature builds excluded), net forward at the "
          "MEASURED price + projection (C_measured_nn, HEADLINE). In-job timings are shared-GPU: never headline "
          "(r4_price_guard.csv). Levels: accepted/attempted per solve level (dt = full steps, dt/2 ... = pieces).",
          "Exit rule (A3/A4) acts on FULL steps only (assumption: Sanaa's text does not cover pieces).", ""]
    for arm in ARMS:
        md += ["## %s -- %s vs %s" % (arm, ARM_WORDS[arm], BASE_WORDS[ARMS[arm][1]]), "",
               "| case | N | passes new / base | cost new / base (ratio) | eps scheme new / base | eps rel l2 new / base |"
               " levels new | levels base |" + (" cap-closed solves (converged) | rate-fix changes |" if ARMS[arm][0] == "HERMES"
                                                 else " pass_budget rejects |"),
               "|" + "---|" * (10 if ARMS[arm][0] == "HERMES" else 9)]
        for r in cells:
            if r["arm"] != arm:
                continue
            tail = (" %s (%s) | %s |" % (g(r.get("cap_closed_solves")), g(r.get("cap_closed_solves_converged")),
                                          g(r.get("rate_fix_decisions_changed")))) if ARMS[arm][0] == "HERMES" else \
                " %s |" % g(r.get("pass_budget_rejects"))
            md.append("| %s | %d | %s / %s | %s / %s (%s) | %s / %s | %s / %s | %s | %s |%s" % (
                r["case"], r["N"], g(r["new_passes"]), g(r["base_passes"]), g(r["new_cost"]), g(r["base_cost"]),
                g(r["cost_ratio"], "%.3f"), g(r["new_eps_scheme"]), g(r["base_eps_scheme"]), g(r["new_eps_rel_l2"]),
                g(r["base_eps_rel_l2"]), r["new_levels"], r["base_levels"], tail))
        md.append("")
    md += ["## Equal error (Pareto lower envelope, measured net price)", "", "| case | norm | eps | " +
           " | ".join(l for _x, _y, l in RAT) + " |", "|" + "---|" * (3 + len(RAT))]
    for e in env:
        if any(e[l] is not None for _x, _y, l in RAT):
            md.append("| %s | %s | %.0e | %s |" % (e["case"], e["norm"], e["eps"],
                                                  " | ".join(g(e[l], "%.3f") for _x, _y, l in RAT)))
    md += ["", "## Pricing guard", "",
           "%d runs: in-job time per f-eq > 2x the V2 f time on %d (flagged, never headline); net per-call price off the "
           "measured 0.287 / 0.290 by > 3%% (the per-case table value is used, as in the sweep: TGV 0.8 = 0.294) on %d." % (len(guard), sum(1 for x in guard if x["injob_flag"]),
                                                     sum(1 for x in guard if x["net_price_flag"]))]
    with open(os.path.join(R, "r4_cells.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    w = ["# Watch: TGV kappa0 0.8, N 73 and 92 -- dt/2 pieces accepted / attempted", "",
         "| arm | N | new levels | baseline levels |", "|---|---|---|---|"]
    for wc in C.get("watch", []):
        for r in cells:
            if r["case"] == wc["case"] and r["N"] == wc["N"]:
                w.append("| %s | %d | %s | %s (%s) |" % (r["arm"], r["N"], r["new_levels"], r["base_levels"], r["baseline"]))
    with open(os.path.join(R, "r4_watch.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(w) + "\n")
    print("[r4_report] %d cell rows, %d cap-closed solves, %d envelope rows -> %s" % (len(cells), len(caps), len(env), R),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
