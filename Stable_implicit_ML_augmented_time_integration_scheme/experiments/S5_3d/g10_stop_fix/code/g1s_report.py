"""g1s_report.py -- the g10 unified-stop tables (no jax).  Per case x rung x norm, never pooled.
  1. every rung: the new arm g10s_plain (one stop rule for full steps and pieces) against the control (the lean jobs'
     production g10_plain row of the same case and N, read from the stage snapshot): errors at T in both norms, cost
     (f-eq at the locked L40S prices; start excluded headline, the start in its own column, the total) and the cost
     increase, passes, fallbacks, skipped attempts, full-step stop kinds, piece stops (relative = theta / floor), e_ref
     source of the pieces, piece rejects, halvings, leaf sizes, wall;
  2. orders against dt per arm, both norms: adjacent pairs + a least-squares fit (completed rows only);
  3. equal error against the STORED comparator runs only (RK3, RK4, ARK3, ARK4 cold; no comparator was run by this job):
     N* = the smallest stored N that meets the error with N* - 1 stored and missing (or broken); otherwise 'not
     bracketed' (a missing comparator is a table entry, never a failure: the lean high-q report returned rc 1 only
     because foc_report counts 144 'RK4 not searched' lines as check failures);
  4. the record-only fingerprint / flux d checks, the stage manifest summary.
Writes OUT/md/G10_STOP_FIX.md and OUT/csv/g1s_rows.csv, g1s_pieces.csv, g1s_orders.csv, g1s_eqerr.csv.
    python -B g1s.py report --out OUT --price-root-hq P --price-root-lq PL [--final] [--toy-case TGV16 --toy-control-out O]"""
import argparse
import csv
import glob
import json
import math
import os

import g1s as G

F, H, B = G.F, G.H, G.F.B
CAMP = G.CAMP


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def g(x, f="%.3g"):
    return (f % x) if fin(x) else ("-" if x is None else str(x))


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def rows_of(root, arm):
    """{(case, N): row} of the arm's folders (arm, arm__T<w>) under a json/<camp> root"""
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "runs", arm + "*", "*_N*.json"))):
        if p.endswith(G.SKIP_SUFFIX) or not G._json_ok(p):
            continue
        r = load(p)
        if str(r.get("arm_id", "")).split("__")[0] != arm:
            continue
        r["_path"] = p
        out[(r.get("case"), int(r["N"]))] = r
    return out


def stored_cmp(snap_j, case, window):
    """{scheme: {N: row}} of the stored comparator runs of the case (cold), read from the stage snapshot"""
    out = {}
    for s in G.COMPS:
        if s == "ark3":
            d = os.path.join(snap_j, "ark3", case if int(window) == H.WINDOW else "%s__T%d" % (case, int(window)))
        else:
            d = os.path.join(snap_j, "cmp", s, "%s__T%d" % (case, int(window)))
        runs = {}
        for p in sorted(glob.glob(os.path.join(d, "N*.json"))):
            b = os.path.basename(p)[1:-5]
            if b.isdigit() and G._json_ok(p):
                runs[int(b)] = load(p)
        out[s] = runs
    return out


def eq_search(runs, e, ek):
    """the exact bracket in the STORED runs: N* meets (completed, err <= e), N* - 1 stored and misses / broke"""
    def meets(r):
        return bool(r.get("completed")) and fin(r.get(ek)) and r[ek] <= e
    cand = sorted(N for N, r in runs.items() if meets(r) and (N - 1) in runs and not meets(runs[N - 1]))
    if cand:
        N = cand[0]
        nm = [n for n, r in runs.items() if (n < N - 1 and meets(r))]
        return dict(status="bracketed", N_star=N, err_N_star=runs[N].get(ek), N_star_minus_1=N - 1,
                    err_N_star_minus_1=runs[N - 1].get(ek), broke_N_star_minus_1=not runs[N - 1].get("completed"),
                    non_monotone_below=sorted(nm), row=runs[N])
    up = sorted(N for N, r in runs.items() if meets(r))
    lo = sorted(N for N, r in runs.items() if not meets(r))
    lo_below = [n for n in lo if not up or n < up[0]]
    return dict(status="not bracketed", nearest_meet_N=up[0] if up else None,
                nearest_miss_below_N=lo_below[-1] if lo_below else None, n_stored=len(runs), row=None)


def piece_records(r, R3):
    """per piece: stop that fired / reject rule, passes, leaf size, depth, cap-blocked passes (record only, derived
    from the stored pass series: theta test met, F(q)|D| <= theta e_piece, but min(1, q)|D| > cap nu)"""
    out = []
    pf = (r.get("floor_knobs") or {}).get("piece_floor") or 1e-9
    cap = (r.get("piece_rule") or {}).get("cap")
    hr = float(r.get("h_rk3") or 1.0)
    for s in r.get("steps_detail") or []:
        for j, pc in enumerate(s.get("pieces") or []):
            sv = pc.get("stop_value") or []
            nu = (sv[3] / pf) if len(sv) == 4 and sv[3] else None
            thr = sv[1] if len(sv) == 4 else None
            fu = pc.get("stop_rule") == "unified"
            D, rt = pc.get("D") or [], pc.get("rates") or []
            cb = 0
            if nu and thr is not None and cap is not None:
                for k in range(1, len(D)):
                    if k - 1 < len(rt) and R3.fac_g7(rt[k - 1]) * D[k] <= thr and min(1.0, rt[k - 1]) * D[k] > cap * nu:
                        cb += 1
            out.append(dict(case=r.get("case"), N=r.get("N"), step=s.get("i"), piece=j, h_over_hrk3=pc["h"] / hr,
                            depth=pc.get("depth"), npass=pc.get("npass"), ok=pc.get("ok"), unified=fu,
                            e_ref_src=pc.get("e_ref_src"), e_ref=pc.get("e_ref"), e_piece=pc.get("e_piece"),
                            q_last=(rt[-1] if rt else None),
                            stop=(pc.get("stop_kind") or ("abs" if pc.get("ok") else None)) if pc.get("ok") else
                            "reject:%s" % pc.get("rule"),
                            D_last_over_nu=(D[-1] / nu) if (D and nu) else None,
                            FqD_over_nu=(sv[0] / nu) if (len(sv) == 4 and nu) else None, cap_blocked_passes=cb))
    return out


def summary(r, R3, price_root):
    if r is None:
        return None
    try:
        tot, cs, head, status, _fr = B.price_row(r, price_root)
    except Exception as ex:                              # noqa: BLE001  a record: the cost cannot be priced
        tot, cs, head, status = None, None, None, "price error %s: %s" % (type(ex).__name__, str(ex)[:120])
    pcs = piece_records(r, R3)
    sk = {}
    for s in r.get("steps_detail") or []:
        sk[str(s.get("stop"))] = sk.get(str(s.get("stop")), 0) + 1
    pk = {}
    for p in pcs:
        pk[p["stop"]] = pk.get(p["stop"], 0) + 1
    cn = r.get("counters") or {}
    return dict(N=r.get("N"), dt_over_h=r.get("dt_over_h_rk3"), completed=r.get("completed"),
                status=r.get("status"), broke=r.get("broke_reason"), e_rel=r.get("err_T_rel_l2"),
                e_sch=r.get("err_T_scheme_norm"), errors_rel_l2_grid=r.get("errors_rel_l2"), errors_scheme_grid=r.get("errors"),
                cost_head=head, cost_start=cs, cost_total=tot, cost_status=status, n_pass=cn.get("n_pass"),
                n_corr=cn.get("n_corr"), nsubfb=r.get("nsubfb"), nsteps=r.get("nsteps"),
                skipped=(r.get("skip_counts") or {}).get("n_skipped"), step_stops=sk, piece_stops=pk,
                piece_stop_counts=r.get("piece_stop_counts"), cap_counts=r.get("piece_cap_counts"),
                cap_blocked_passes=sum(p["cap_blocked_passes"] for p in pcs), halvings=r.get("halve_counts"),
                leaves=r.get("leaf_hist_dt_over_h"), wall=r.get("wall_single_s"), floor_knobs=r.get("floor_knobs"),
                pieces=pcs, ledger=r.get("ledger"))


def orders(series, key):
    """adjacent-pair orders and the least-squares fit of log err vs log dt (completed rows with a finite error)"""
    pts = sorted((s["dt_over_h"], s[key]) for s in series if s and s.get("completed") and fin(s.get(key))
                 and fin(s.get("dt_over_h")) and s[key] > 0)
    adj = [dict(dt_a=a[0], dt_b=b[0], p=math.log(b[1] / a[1]) / math.log(b[0] / a[0]))
           for a, b in zip(pts, pts[1:]) if b[0] != a[0]]
    fit = None
    if len(pts) >= 2:
        xs, ys = [math.log(p[0]) for p in pts], [math.log(p[1]) for p in pts]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        fit = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else None
    return adj, fit, len(pts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root-hq", required=True)
    ap.add_argument("--price-root-lq", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--toy-case", default=None, help="dry run only: an extra case whose control rows are in this OUT")
    a = ap.parse_args(argv)
    from integrators.scheme import rhem3 as R3
    new = rows_of(G.jroot(a.out), G.ARM)
    new.update(rows_of(G.n2sf_rows_root(), G.ARM))       # KH / TGV: written by the retrain's gen --phase out (same arm)
    md = ["# g10 stop fix: one arm (g10s_plain) against the production g10_plain rows", "",
          "Arm: plain Picard + halves, rhem3 preset `%s` = one stop rule for full steps and pieces, F(q) |D_k| <= 0.1 e_ref "
          "or F(q) |D_k| <= 1e-10 (1 + |u^P|), e_ref from accepted full-step estimates only (spec v2.1). "
          "Control: "
          "the lean jobs' g10_plain rows (old floor 1e-9, no F(q)), not rerun. Costs: f-eq at the locked L40S unit "
          "prices, start excluded (headline). Equal error: STORED comparator runs only (no comparator was run). Every "
          "number per case x rung x norm; nothing pooled. %s" % (G.PRESET,
                                                                 "FINAL" if a.final else "(interim)"), ""]
    csv_rows, csv_pc, csv_ord, csv_eq = [], [], [], []
    cases = dict(G.CASES)
    if a.toy_case:
        cases[a.toy_case] = dict(run=None, job="2", toy=True)
    for c, d in cases.items():
        run = d["run"]
        snap_j = G.jroot(a.out) if d.get("toy") else os.path.join(G.snap_root(a.out, run), "json", CAMP)
        ctl = rows_of(snap_j, G.CONTROL_ARM)
        pr = a.price_root_hq if d["job"] == "2" else a.price_root_lq
        Ns = sorted({N for (cc, N) in list(new) + list(ctl) if cc == c}, reverse=True)
        md += ["## %s (control: %s)" % (c, run), ""]
        if not Ns:
            md += ["no rows yet", ""]
            continue
        md += ["| N | dt/h_RK3 | rel l2 new | rel l2 ctrl | scheme new | scheme ctrl | f-eq new | f-eq ctrl | cost x | "
               "passes new / ctrl | fallbacks new / ctrl | skipped | piece stops new | piece stops ctrl | cap-blocked "
               "passes | halvings | leaves (h/h_RK3: n) | full-step stops new | wall new / ctrl s |",
               "|" + "---|" * 19]
        sn, sc = [], []
        win = None
        for N in Ns:
            rn, rc = new.get((c, N)), ctl.get((c, N))
            win = win or int((rn or rc).get("window_h_rk3") or H.WINDOW)
            a_, b_ = summary(rn, R3, pr), summary(rc, R3, pr)
            sn.append(a_)
            sc.append(b_)
            x = (a_ or {})
            y = (b_ or {})
            ratio = (x["cost_head"] / y["cost_head"]) if (x and y and fin(x.get("cost_head")) and fin(y.get("cost_head"))
                                                          and y["cost_head"] > 0) else None
            md.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s | %s | %s | %s | %s | %s "
                      "| %s / %s |" % (
                          N, g((x or y).get("dt_over_h"), "%.4g"), g(x.get("e_rel")), g(y.get("e_rel")),
                          g(x.get("e_sch")), g(y.get("e_sch")), g(x.get("cost_head"), "%.4g"),
                          g(y.get("cost_head"), "%.4g"), g(ratio, "%.3f"), g(x.get("n_pass")), g(y.get("n_pass")),
                          g(x.get("nsubfb")), g(y.get("nsubfb")), g(x.get("skipped")), x.get("piece_stops", "-"),
                          y.get("piece_stops", "-"), g(x.get("cap_blocked_passes")), x.get("halvings", "-"),
                          x.get("leaves", "-"), x.get("step_stops", "-"), g(x.get("wall"), "%.0f"),
                          g(y.get("wall"), "%.0f")) + ("" if (not x or x.get("completed")) else
                                                       " BROKE: %s" % str(x.get("broke"))[:80]))
            csv_rows.append(dict(case=c, N=N, dt_over_h=(x or y).get("dt_over_h"), completed_new=x.get("completed"),
                                 e_rel_new=x.get("e_rel"), e_rel_ctrl=y.get("e_rel"), e_sch_new=x.get("e_sch"),
                                 e_sch_ctrl=y.get("e_sch"), feq_head_new=x.get("cost_head"),
                                 feq_head_ctrl=y.get("cost_head"), cost_ratio=ratio, feq_start_new=x.get("cost_start"),
                                 feq_total_new=x.get("cost_total"), cost_status_new=x.get("cost_status"),
                                 passes_new=x.get("n_pass"), passes_ctrl=y.get("n_pass"), fallbacks_new=x.get("nsubfb"),
                                 fallbacks_ctrl=y.get("nsubfb"), skipped_new=x.get("skipped"),
                                 piece_stops_new=json.dumps(x.get("piece_stops")),
                                 piece_stops_ctrl=json.dumps(y.get("piece_stops")),
                                 cap_blocked_passes_new=x.get("cap_blocked_passes"),
                                 halvings_new=json.dumps(x.get("halvings")), leaves_new=json.dumps(x.get("leaves")),
                                 step_stops_new=json.dumps(x.get("step_stops")), wall_new=x.get("wall"),
                                 wall_ctrl=y.get("wall"), errors_rel_l2_grid_new=json.dumps(x.get("errors_rel_l2_grid")),
                                 errors_scheme_grid_new=json.dumps(x.get("errors_scheme_grid")),
                                 floor_knobs_new=json.dumps(x.get("floor_knobs"))))
            for p in (x.get("pieces") or []):
                csv_pc.append(p)
        md += ["", "Orders (completed rows; dt in h_RK3):", "",
               "| norm | arm | fitted | adjacent pairs (dt_a -> dt_b: p) | n |", "|---|---|---|---|---|"]
        for nm, key in (("rel_l2", "e_rel"), ("scheme", "e_sch")):
            for lab, ser in (("g10s_plain (new)", sn), ("g10_plain (control)", sc)):
                adj, fit, n = orders(ser, key)
                md.append("| %s | %s | %s | %s | %d |" % (nm, lab, g(fit, "%.2f"), ", ".join(
                    "%.4g->%.4g: %.2f" % (q["dt_a"], q["dt_b"], q["p"]) for q in adj), n))
                csv_ord.append(dict(case=c, norm=nm, arm=lab, fitted=fit, n=n, adjacent=json.dumps(adj)))
        st = stored_cmp(snap_j, c, win or H.WINDOW)
        md += ["", "Equal error against the STORED comparator runs (cold; N* = smallest stored N that meets with N* - 1 "
               "stored and missing; cost ratio = new f-eq / comparator f-eq, start excluded). Stored runs: %s" % (
                   {s: len(v) for s, v in st.items()}), "",
               "| N | norm | e new | " + " | ".join("%s N* (err) / N*-1 (err) / cost x" % s.upper() for s in G.COMPS)
               + " |", "|" + "---|" * (3 + len(G.COMPS))]
        for N in Ns:
            rn = new.get((c, N))
            if not (rn and rn.get("completed")):
                continue
            x = next((s for s in sn if s and s["N"] == N), None)
            for nm, ek in G.NORMS:
                e = rn.get(ek)
                if not fin(e):
                    continue
                cells = []
                for s in G.COMPS:
                    m = eq_search(st[s], e, ek)
                    if m["status"] == "bracketed":
                        cs_ = summary(m["row"], R3, pr)
                        cr = (x["cost_head"] / cs_["cost_head"]) if (x and fin(x.get("cost_head")) and cs_ and
                                                                     fin(cs_.get("cost_head")) and cs_["cost_head"] > 0) else None
                        cells.append("%d (%s) / %d (%s%s) / %s%s" % (
                            m["N_star"], g(m["err_N_star"]), m["N_star_minus_1"], g(m["err_N_star_minus_1"]),
                            ", broke" if m["broke_N_star_minus_1"] else "", g(cr, "%.3f"),
                            " NON-MONOTONE below" if m["non_monotone_below"] else ""))
                        csv_eq.append(dict(case=c, N=N, norm=nm, e_new=e, comparator=s, status=m["status"],
                                           N_star=m["N_star"], err_N_star=m["err_N_star"],
                                           N_star_minus_1=m["N_star_minus_1"], err_N_star_minus_1=m["err_N_star_minus_1"],
                                           feq_head_comparator=cs_.get("cost_head") if cs_ else None, cost_ratio=cr))
                    else:
                        cells.append("not bracketed (stored meet >= %s, miss <= %s, %d runs)" % (
                            m["nearest_meet_N"], m["nearest_miss_below_N"], m["n_stored"]))
                        csv_eq.append(dict(case=c, N=N, norm=nm, e_new=e, comparator=s, status=m["status"],
                                           nearest_meet_N=m["nearest_meet_N"],
                                           nearest_miss_below_N=m["nearest_miss_below_N"]))
                md.append("| %d | %s | %s | %s |" % (N, nm, g(e), " | ".join(cells)))
        md.append("")
    print("[g1s report] a missing stored comparator is a 'not bracketed' table entry, never a check failure", flush=True)
    md += ["## Record-only checks", "", "| case | fingerprint / flux d | detail |", "|---|---|---|"]
    for c in G.CASES:
        p = os.path.join(G.jroot(a.out), "g1s_fpcheck", "%s.json" % c)
        if os.path.exists(p):
            r = load(p)
            lab = r.get("verdict")
            md.append("| %s | %s | %s |" % (c, ("**!!! %s !!!**" % lab) if lab != "PASS" else lab,
                                            r.get("checks") or r.get("error")))
        else:
            md.append("| %s | not run | - |" % c)
    stg = sorted(glob.glob(os.path.join(G.jroot(a.out), "g1s_stage", "STAGE_*.json")))
    if stg:
        m = load(stg[-1])
        md += ["", "Stage (last of %d): %d items, %.1f MB copied, snapshot files %s, refused %d (%s)" % (
            len(stg), m["n_items"], m["bytes_copied_total"] / 1e6, m["snapshot_files"], len(m["refused"]),
            os.path.basename(stg[-1]))]
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    with open(os.path.join(a.out, "md", "G10_STOP_FIX.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    for name, rows in (("g1s_rows", csv_rows), ("g1s_pieces", csv_pc), ("g1s_orders", csv_ord), ("g1s_eqerr", csv_eq)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(a.out, "csv", "%s.csv" % name), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys or ["empty"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print("[g1s report] md/G10_STOP_FIX.md: %d rung rows, %d pieces, %d order rows, %d equal-error cells" % (
        len(csv_rows), len(csv_pc), len(csv_ord), len(csv_eq)), flush=True)
    return 0
