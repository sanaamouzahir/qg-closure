"""bn_report.py -- the night campaign's tables (no jax).  Per (case, window, arm, N), never pooled:
  - the error at T in BOTH norms (relative l2 over all 5 N^3 entries; the scheme norm), CFL max, completed;
  - the cost in f-eq (counts x L40S unit prices of job 27564772, hfa_report's code path): HEADLINE = total minus the
    start ramp (Sanaa's convention), the start ramp in its own column, the total beside;
  - fallbacks / steps, kept steps, E^-1 actions per formula step (start excluded);
  - the exact ARK3 pairs (integer N*, N* - 1 both measured; no interpolation) for each norm and each ARK3 variant
    (cold = as stored; warm = warm-started stage solves), and ratio = our headline / ARK3's f-eq at N*;
  - the pre-registered acceptance (PLAN.md section 4): ACCEPT iff completed, exact pair in BOTH norms (cold ARK3), ratio
    < 1 in both; the warm-ARK3 verdict beside (the headline variant is Sanaa's open decision);
  - lever 5: the order between consecutive rungs of each arm, in both norms and per field / |k| band (record);
  - the fused-solve probe and the winner pick, verbatim.
Writes OUT/md/BEAT_ARK3_NIGHT.md and OUT/csv/bn_rows.csv, bn_orders.csv.
    python -B bn_report.py --out OUT --price-root P
Exit 0; 1 when a check failed (listed in the md)."""
import argparse
import csv
import glob
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import bn as B  # noqa: E402

H = B.H
C = B.C


def fin(x):
    return H.fin(x)


def g(x, f="%.3g"):
    return (f % float(x)) if fin(x) else "-"


def ark3_rows(out):
    """{(case, window, variant, N): row}"""
    res = {}
    for p in glob.glob(os.path.join(B.jroot(out), "ark3", "*", "N*.json")):
        if not B._complete_json(p):
            continue
        sub = os.path.basename(os.path.dirname(p))
        parts = sub.split("__")
        case, w, var = parts[0], H.WINDOW, "cold"
        for x in parts[1:]:
            if x.startswith("T") and x[1:].isdigit():
                w = int(x[1:])
            else:
                var = x
        r = C.load(p)
        res[(case, w, var, int(r["N"]))] = r
    return res


def match_rows(out):
    """{(arm_id, case, N, norm, variant): match record}"""
    res = {}
    for p in glob.glob(os.path.join(B.jroot(out), "match*", "*", "*.json")):
        if not B._complete_json(p):
            continue
        f = os.path.basename(os.path.dirname(os.path.dirname(p)))
        norm = "scheme" if f.startswith("match_scheme") else "rel_l2"
        var = f.split("__")[1] if "__" in f else "cold"
        m = C.load(p)
        res[(m["arm_id"], m["case"], int(m["N_arm"]), norm, var)] = m
    return res


def report(a):
    rho = B.install_pair_price(a.out)
    R = B._rep()
    bad = []
    runs = B.load_runs(a.out)
    ark = ark3_rows(a.out)
    mt = match_rows(a.out)
    pr_cache = {}

    def ark_feq(case, w, var, N):
        k = (case, w, var, N)
        if k not in pr_cache:
            r = ark.get(k)
            pr_cache[k] = B.price_row(r, a.price_root)[0] if r is not None else None
        return pr_cache[k]
    rows = []
    for r in runs:
        tot, cs, head, status, fr = B.price_row(r, a.price_root)
        if status != "ok":
            bad.append("%s %s N %s: cost %s" % (r["case"], r["arm_id"], r["N"], status))
        pc_ = r.get("pair_counts") or {}
        if pc_.get("n_pair") and pc_.get("mode_vmap", 0) != pc_.get("n_pair"):     # priced at the vmap probe's ratio only
            bad.append("%s %s N %s: fused solves not all in vmap mode (%s)" % (r["case"], r["arm_id"], r["N"], pc_))
        sd = r.get("steps_detail") or []
        nform = len(sd)
        led = {}
        for s_ in sd:
            for k, n in (s_.get("ledger") or {}).items():
                led[k] = led.get(k, 0) + n
        nact = int((r.get("counters") or {}).get("n_actions") or 0)
        st_act = sum(n for k, n in ((r.get("ledger_by_comp") or {}).get("start") or {}).items() if k == "solve_r")
        x = dict(case=r["case"], window=r["_window"], arm_id=r["arm_id"], arm=r.get("arm"), N=int(r["N"]), dt=r.get("dt"),
                 dt_over_h_rk3=r.get("dt_over_h_rk3"), cfl_max=r.get("acoustic_cfl_max"), completed=r.get("completed"),
                 status=r.get("status"), broke_reason=r.get("broke_reason"), eps_rel_l2=r.get("err_T_rel_l2"),
                 eps_scheme=r.get("err_T_scheme_norm"), feq_headline=head, feq_start=cs, feq_total=tot,
                 cost_status=status, fallbacks=r.get("nsubfb"), formula_steps=nform,
                 kept=sum(1 for s_ in sd if not s_.get("fell_back") and not s_.get("failed")),
                 actions_per_step=((nact - st_act) / nform) if nform else None,   # start = its solve_r count (E3 members, if
        #                                                                       any, are not in n_actions: record only)
                 gmres_it_pair=sum(n for k, n in led.items() if k.endswith("gmres_it_pair")),
                 est_bound_steps=(r.get("counters") or {}).get("n_est_bound"),
                 options=json.dumps(r.get("arm_options") or {}, sort_keys=True), code_commit=r.get("code_commit"),
                 job=r.get("job"), imported=bool(str(r.get("job")) != str(os.environ.get("SLURM_JOB_ID"))))
        for norm, ek in (("rel_l2", "eps_rel_l2"), ("scheme", "eps_scheme")):
            for var in ("cold", "warm"):
                m = mt.get((r["arm_id"], r["case"], int(r["N"]), norm, var))
                tag = "%s_%s" % (norm, var)
                if m is None:
                    x["ark3_%s_verdict" % tag] = "not searched"
                    continue
                Ns = m.get("N_star")
                exact = m.get("verdict", "").startswith("exact") and not m.get("non_monotone")
                fa = ark_feq(r["case"], r["_window"], var, int(Ns)) if Ns else None
                x["ark3_%s_N_star" % tag] = Ns
                x["ark3_%s_err_N_star" % tag] = m.get("err_N_star")
                x["ark3_%s_N_star_minus_1" % tag] = m.get("N_star_minus_1")
                x["ark3_%s_err_N_star_minus_1" % tag] = m.get("err_N_star_minus_1")
                x["ark3_%s_feq_N_star" % tag] = fa
                x["ark3_%s_exact" % tag] = bool(exact)
                x["ark3_%s_verdict" % tag] = m.get("verdict")
                x["ratio_%s" % tag] = (head / fa) if (fin(head) and fin(fa) and fa > 0) else None
                if exact and Ns and fin(x[ek]) and fin(m.get("err_N_star")) and float(m["err_N_star"]) > float(x[ek]):
                    bad.append("%s %s N %s %s: ARK3 N* err %.4g > ours %.4g" % (r["case"], r["arm_id"], r["N"], tag,
                                                                               m["err_N_star"], x[ek]))
        x["accept_cold"] = bool(x["completed"] and x.get("ark3_rel_l2_cold_exact") and x.get("ark3_scheme_cold_exact")
                                and fin(x.get("ratio_rel_l2_cold")) and fin(x.get("ratio_scheme_cold"))
                                and x["ratio_rel_l2_cold"] < 1 and x["ratio_scheme_cold"] < 1)
        x["accept_warm"] = bool(x["completed"] and x.get("ark3_rel_l2_warm_exact") and x.get("ark3_scheme_warm_exact")
                                and fin(x.get("ratio_rel_l2_warm")) and fin(x.get("ratio_scheme_warm"))
                                and x["ratio_rel_l2_warm"] < 1 and x["ratio_scheme_warm"] < 1)
        fb = r.get("err_T_fields_bands") or {}
        x["fields_bands"] = json.dumps(fb.get("per_field") or {}, sort_keys=True)
        rows.append(x)
    rows.sort(key=lambda x: (x["case"], x["window"], x["arm_id"], -x["N"]))
    # orders between consecutive rungs (same case, window, arm), both norms and per field / band
    orders = []
    grp = {}
    for x in rows:
        if x["completed"]:
            grp.setdefault((x["case"], x["window"], x["arm_id"]), []).append(x)
    for k, L in grp.items():
        L = sorted(L, key=lambda x: x["dt"])
        for i in range(1, len(L)):
            lo, hi = L[i - 1], L[i]
            o = dict(case=k[0], window=k[1], arm_id=k[2], N_small_dt=lo["N"], N_large_dt=hi["N"])
            lr = math.log(hi["dt"] / lo["dt"])
            for nm in ("eps_rel_l2", "eps_scheme"):
                a_, b_ = lo[nm], hi[nm]
                o["order_" + nm] = (math.log(b_ / a_) / lr) if (fin(a_) and fin(b_) and a_ > 0 and b_ > 0) else None
            fa_, fb_ = json.loads(lo["fields_bands"] or "{}"), json.loads(hi["fields_bands"] or "{}")
            for fld in fa_:
                if fld not in fb_:
                    continue
                e1, e2 = fa_[fld].get("rel"), fb_[fld].get("rel")
                o["order_%s" % fld] = (math.log(e2 / e1) / lr) if (fin(e1) and fin(e2) and e1 > 0 and e2 > 0) else None
                for j, (b1, b2) in enumerate(zip(fa_[fld].get("bands") or [], fb_[fld].get("bands") or [])):
                    o["order_%s_band%d" % (fld, j)] = (math.log(b2 / b1) / lr) if (fin(b1) and fin(b2) and b1 > 0
                                                                                   and b2 > 0) else None
            orders.append(o)
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    for nm, L in (("bn_rows.csv", rows), ("bn_orders.csv", orders)):
        keys = []
        for x in L:
            for k in x:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(a.out, "csv", nm), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval="not recorded")
            w.writeheader()
            for x in L:
                w.writerow(x)
    md(a.out, rows, orders, bad, rho)
    print("[bn_report] %d rows, %d order pairs, %d check failure(s)" % (len(rows), len(orders), len(bad)))
    return 1 if bad else 0


def md(out, rows, orders, bad, rho):
    L = ["# Night campaign: NN2 + halves against ARK3 at exact equal error (3-D, 64³)", "",
         "Every row is one (case, window, arm, N). Cost = counts × L40S unit prices (job 27564772); feature build and "
         "bookkeeping excluded; rejected attempts paid. **Headline f-eq excludes the start ramp**; the ramp is its own "
         "column. ARK3 has no start ramp. Equal error = exact integer search (N* meets, N* − 1 measured and misses), "
         "no interpolation, in each norm separately. 'cold' = ARK3 as stored (cold 1e-12 stage solves); 'warm' = ARK3 "
         "with warm-started stage solves (fairness variant; which one is the headline is Sanaa's open decision).", ""]
    pp = os.path.join(B.jroot(out), "pair_probe.json")
    if os.path.exists(pp):
        pr = C.load(pp)
        L.append("Fused-solve probe: gate **%s**; measured pair / complex iteration price ratio %s%s." % (
            pr.get("gate"), json.dumps(pr.get("rho")), (" (error: %s)" % pr.get("error")) if pr.get("error") else ""))
    else:
        L.append("Fused-solve probe: not run.")
    wp = H.bn_win_opts_path(out)
    if os.path.exists(wp):
        L.append("Winner pick (pre-registered rule): %s." % (", ".join(C.load(wp).get("picked") or []) or "none"))
    L.append("")
    for case in ("KHr_64", "TGVL_64"):
        for w in (400, 2000):
            S = [x for x in rows if x["case"] == case and x["window"] == w]
            if not S:
                continue
            L += ["## %s, window %d h_RK3" % (case, w), "",
                  "| arm | N | Δt/h_RK3 | CFL max | status | ε rel l2 / scheme | f-eq headline (start excl.) | start ramp | "
                  "total | fallbacks / steps | E⁻¹ actions per step | ARK3 cold rel l2: N* (ε), N*−1 (ε), f-eq, ratio | "
                  "ARK3 cold scheme: N*, ratio | ARK3 warm rel l2: N*, ratio | ARK3 warm scheme: N*, ratio | accept "
                  "(cold / warm) |", "|" + "---|" * 16]
            for x in S:
                def cell(tag):
                    if x.get("ark3_%s_verdict" % tag) in (None, "not searched"):
                        return "not searched"
                    if not x.get("ark3_%s_exact" % tag):
                        return "no exact pair (%s)" % (x.get("ark3_%s_verdict" % tag) or "")[:60]
                    return "%s, %s" % (x.get("ark3_%s_N_star" % tag), g(x.get("ratio_%s" % tag)))
                c0 = "no exact pair (%s)" % (x.get("ark3_rel_l2_cold_verdict") or "")[:60]
                if x.get("ark3_rel_l2_cold_exact"):
                    c0 = "%s (%s), %s (%s), %s, **%s**" % (x["ark3_rel_l2_cold_N_star"], g(x["ark3_rel_l2_cold_err_N_star"]),
                                                       x["ark3_rel_l2_cold_N_star_minus_1"],
                                                       g(x["ark3_rel_l2_cold_err_N_star_minus_1"]),
                                                       g(x["ark3_rel_l2_cold_feq_N_star"], "%.0f"),
                                                       g(x.get("ratio_rel_l2_cold")))
                elif x.get("ark3_rel_l2_cold_verdict") == "not searched":
                    c0 = "not searched"
                L.append("| %s | %d | %s | %s | %s | %s / %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s | %s |" % (
                    x["arm_id"], x["N"], g(x["dt_over_h_rk3"], "%.4g"), g(x["cfl_max"]),
                    "ok" if x["completed"] else "BROKE: %s" % (x.get("broke_reason") or "")[:50],
                    g(x["eps_rel_l2"]), g(x["eps_scheme"]), g(x["feq_headline"], "%.0f"), g(x["feq_start"], "%.0f"),
                    g(x["feq_total"], "%.0f"), x["fallbacks"], x["formula_steps"], g(x["actions_per_step"]), c0,
                    cell("scheme_cold"), cell("rel_l2_warm"), cell("scheme_warm"),
                    "%s / %s" % ("ACCEPT" if x["accept_cold"] else "no", "ACCEPT" if x["accept_warm"] else "no")))
            L.append("")
    L += ["## Observed order between consecutive rungs (lever 5)", "",
          "| case | window | arm | N (small Δt) → N (large Δt) | order rel l2 | order scheme | order E field | order E, |k| "
          "≥ 24 band |", "|---|---|---|---|---|---|---|---|"]
    for o in sorted(orders, key=lambda o: (o["case"], o["window"], o["arm_id"], o["N_small_dt"])):
        L.append("| %s | %d | %s | %d → %d | %s | %s | %s | %s |" % (
            o["case"], o["window"], o["arm_id"], o["N_small_dt"], o["N_large_dt"], g(o.get("order_eps_rel_l2"), "%.2f"),
            g(o.get("order_eps_scheme"), "%.2f"), g(o.get("order_E"), "%.2f"), g(o.get("order_E_band4"), "%.2f")))
    L += ["", "Every field and band order is in csv/bn_orders.csv; the per-field / per-band errors at T in csv/bn_rows.csv "
          "(column fields_bands).", "", "## Checks", ""]
    L += ["- %s" % b for b in bad] if bad else ["- 0 check failures."]
    with open(os.path.join(out, "md", "BEAT_ARK3_NIGHT.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    a = ap.parse_args(argv)
    return report(a)


if __name__ == "__main__":
    sys.exit(main())
