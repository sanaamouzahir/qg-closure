"""lowq_report.py -- the low-q g10 tables (no jax).  Per (case, dt), never pooled: hot bump, strong heater, weak heater;
arms (a) g10 plain Picard, (b) g10 + NN2 net 66884ca4, (c) g10 + NN2 piece-data net 97f70692:
  - dt, dt/h_RK3, the acoustic CFL max and the HEAT CFL max (the limiting one: r = dt kappa_max sum 1/dx^2, kappa =
    lambda/(rho c_p); the c_v form beside), status, error at T in both norms, net calls, identical-to-plain flag;
  - cost in f-eq (g10_report's path: bn.price_row -> hfa_report.flat_run, L40S tables of job 27564772): headline = total
    minus the start, the start and the total beside;
  - each net / plain at the same dt; each arm vs RK3 (with its measured stability limit) and vs ARK3 cold and warm, each
    norm, exact integer pairs only;
  - the g10 records (leaf sizes, stop-error sums, inexact counts, per-field errors, fallbacks / steps, E^-1 actions);
  - checks: g10_report.checks_of on every row, dt = the spec's, completeness, identity PASS, exact N* never worse.
Writes OUT/md/LOWQ_G10.md, OUT/csv/lowq_rows.csv, lowq_pairs.csv.
    python -B lowq_report.py --out OUT --price-root P [--final]
Exit 0; 1 when a check failed (listed in the md)."""
import argparse
import csv
import glob
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
for _d in (CODE, os.path.join(S5, "g10_fullrun", "code"), os.path.join(S5, "beat_ark3_night", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import lowq as Q  # noqa: E402
import g10_report as GR  # noqa: E402  (checks_of, the LOCKED values)
import bn_report as BR  # noqa: E402

B, H, C = GR.B, Q.H, Q.C
ARM_LABEL = {"g10_plain": "(a) plain Picard", "g10_net__w66884ca4": "(b) Picard + NN2, net 66884ca4",
             "g10_net__w97f70692": "(c) Picard + NN2, piece-data net 97f70692"}
ARM_ORDER = list(ARM_LABEL)
PLAIN = "g10_plain"
FIELDS = GR.FIELDS
g, fin = GR.g, GR.fin


def base_aid(aid, case):
    s = "__T%d" % Q.CASES[case]["window"]
    return aid[:-len(s)] if aid.endswith(s) else aid


def rk3_tables(out):
    runs, mt, stab = {}, {}, {}
    for p in glob.glob(os.path.join(Q.jroot(out), Q.RK3_SUB, "*__T*", "N*.json")):
        if B._complete_json(p):
            r = C.load(p)
            runs[(r["case"], int(r["N"]))] = r
    for f, norm in (("rk3match", "rel_l2"), ("rk3match_scheme", "scheme")):
        for p in glob.glob(os.path.join(Q.jroot(out), f, "*", "*.json")):
            if B._complete_json(p):
                m = C.load(p)
                mt[(m["arm_id"], m["case"], int(m["N_arm"]), norm)] = m
    for c in Q.CASES:
        p = Q.rk3_stab_path(out, c)
        if os.path.exists(p):
            stab[c] = C.load(p)
    return runs, mt, stab


def _exact(m):
    return bool(m and m.get("N_star") and fin(m.get("err_N_star")) and not m.get("non_monotone") and (
        str(m.get("verdict", "")).startswith("exact") or m.get("broke_N_star_minus_1")))


def report(a):
    from integrators.scheme import rhem3 as R3
    B._rep()
    bad = list(Q.check_plan())
    wins = {d["window"]: c for c, d in Q.CASES.items()}
    runs = [r for r in B.load_runs(a.out) if str(r.get("arm_id", "")).startswith("g10_") and r["_window"] in wins
            and r.get("case") == wins[r["_window"]]]
    ark = BR.ark3_rows(a.out)
    mt = BR.match_rows(a.out)
    rk_runs, rk_mt, rk_stab = rk3_tables(a.out)
    pc = {}

    def feq(key, r):
        if key not in pc:
            pc[key] = B.price_row(r, a.price_root)[0] if r is not None else None
        return pc[key]
    rows = []
    for r in runs:
        case = r["case"]
        aid = base_aid(r["arm_id"], case)
        tot, cs, head, status, _fr = B.price_row(r, a.price_root)
        if status != "ok":
            bad.append("%s %s N %s: cost %s" % (case, aid, r["N"], status))
        if aid not in ARM_LABEL:
            bad.append("%s: arm id %s is not one of the 3 arms" % (case, r["arm_id"]))
        for b_ in GR.checks_of(r, R3):
            bad.append("%s %s N %s: %s" % (case, aid, r["N"], b_))
        k_ = list(Q.CASES[case]["rungs"]).index(int(r["N"])) if int(r["N"]) in Q.CASES[case]["rungs"] else None
        if k_ is None or not fin(r.get("dt")) or abs(float(r["dt"]) - Q.CASES[case]["dt"][k_]) > 6e-4 * Q.CASES[case]["dt"][k_]:
            bad.append("%s %s N %s: dt %s is not a spec dt" % (case, aid, r["N"], r.get("dt")))
        sd = r.get("steps_detail") or []
        cn = r.get("counters") or {}
        nact = int(cn.get("n_actions") or 0)
        st_act = sum(n for k, n in ((r.get("ledger_by_comp") or {}).get("start") or {}).items() if k == "solve_r")
        ss = r.get("stop_error_sum") or {}
        fb = (r.get("err_T_fields_bands") or {}).get("per_field") or {}
        x = dict(case=case, words=Q.CASES[case]["words"], arm_id=aid, arm=ARM_LABEL.get(aid, aid), N=int(r["N"]),
                 dt=r.get("dt"), dt_over_h_rk3=r.get("dt_over_h_rk3"), acoustic_cfl_max=r.get("acoustic_cfl_max"),
                 heat_cfl_max=r.get("heat_cfl_max"), heat_cfl_cv_max=r.get("heat_cfl_cv_max"),
                 completed=r.get("completed"), status=r.get("status"), broke_reason=r.get("broke_reason"),
                 eps_rel_l2=r.get("err_T_rel_l2"), eps_scheme=r.get("err_T_scheme_norm"), feq_headline=head,
                 feq_start=cs, feq_total=tot, cost_status=status, net_calls=cn.get("n_NN"),
                 net_pass_calls=cn.get("n_net_pass"), gate_off=cn.get("n_gate_off"), fallbacks=r.get("nsubfb"),
                 formula_steps=len(sd), actions_per_step_approx=((nact - st_act) / len(sd)) if sd else None,
                 est_bound_steps=cn.get("n_est_bound"), skip_counts=json.dumps(r.get("skip_counts") or {}, sort_keys=True),
                 leaf_hist=json.dumps(r.get("leaf_hist_dt_over_h") or {}), leaf_sum_h5=r.get("leaf_sum_h5"),
                 stop_sum_total=ss.get("total"), stop_sum_start=ss.get("start"), stop_sum_pieces=ss.get("pieces"),
                 stop_sum_formula=ss.get("formula"), n_solves_inexact=r.get("n_solves_inexact"),
                 inexact_tol_min=r.get("inexact_tol_min"), inexact_tol_max=r.get("inexact_tol_max"),
                 halve_counts=json.dumps(r.get("halve_counts") or {}),
                 rule_preset=json.dumps((r.get("rule_preset") or {}).get("switches_effective"), sort_keys=True),
                 net_sha=(r.get("net") or {}).get("sha256"), code_commit=r.get("code_commit"), job=r.get("job"),
                 ref_own_error_T=json.dumps(r.get("e_ref_T") or {}))
        for f_ in FIELDS:
            x["eps_field_%s" % f_] = (fb.get(f_) or {}).get("rel")
        for norm, ek in (("rel_l2", "eps_rel_l2"), ("scheme", "eps_scheme")):
            for var in ("cold", "warm"):
                m = mt.get((r["arm_id"], case, int(r["N"]), norm, var))
                tag = "ark3_%s_%s" % (norm, var)
                _fill(x, tag, m, feq((case, "ark3", var, (m or {}).get("N_star")),
                                     ark.get((case, r["_window"], var, int(m["N_star"]))) if (m and m.get("N_star")) else None),
                      head, ek, bad, r)
            m = rk_mt.get((r["arm_id"], case, int(r["N"]), norm))
            _fill(x, "rk3_%s" % norm, m, feq((case, "rk3", (m or {}).get("N_star")),
                                             rk_runs.get((case, int(m["N_star"]))) if (m and m.get("N_star")) else None),
                  head, ek, bad, r)
        rows.append(x)
    rows.sort(key=lambda x: (list(Q.CASES).index(x["case"]), -x["N"], ARM_ORDER.index(x["arm_id"])
                             if x["arm_id"] in ARM_ORDER else 9))
    byk = {(x["case"], x["N"], x["arm_id"]): x for x in rows}
    pairs = []
    for x in rows:
        if x["arm_id"] == PLAIN:
            continue
        p = byk.get((x["case"], x["N"], PLAIN))
        q = dict(case=x["case"], N=x["N"], dt=x["dt"], arm_id=x["arm_id"], arm=x["arm"], net_calls=x["net_calls"])
        for nm, k in (("cost", "feq_headline"), ("err_rel_l2", "eps_rel_l2"), ("err_scheme", "eps_scheme"),
                      ("cost_total", "feq_total")):
            a_, b_ = x.get(k), (p or {}).get(k)
            q["%s_ratio" % nm] = (float(a_) / float(b_)) if (p and fin(a_) and fin(b_) and float(b_) > 0) else None
        q["identical_to_plain"] = bool(p and x["net_calls"] == 0 and fin(x["eps_rel_l2"]) and fin(p["eps_rel_l2"]) and
                                       repr(float(x["eps_rel_l2"])) == repr(float(p["eps_rel_l2"])) and
                                       repr(float(x["eps_scheme"])) == repr(float(p["eps_scheme"])) and
                                       x["feq_total"] == p["feq_total"])
        x["identical_to_plain"] = q["identical_to_plain"]
        pairs.append(q)
    have = {(x["arm_id"], x["case"], x["N"]) for x in rows}
    for aid in ARM_ORDER:
        for case, d in Q.CASES.items():
            for N in d["rungs"]:
                if (aid, case, N) not in have:
                    bad.append("%s %s N %d: MISSING row" % (case, aid, N))
    for c in Q.CASES:
        if c not in rk_stab:
            bad.append("%s: no RK3 stability record" % c)
    if getattr(a, "final", False):
        for x in rows:
            if x["completed"]:
                for tag in ("ark3_rel_l2_cold", "ark3_scheme_cold", "ark3_rel_l2_warm", "ark3_scheme_warm", "rk3_rel_l2",
                            "rk3_scheme"):
                    if x.get("%s_verdict" % tag) == "not searched":
                        bad.append("%s %s N %d: %s not searched" % (x["case"], x["arm_id"], x["N"], tag))
    idr = [C.load(p) for p in sorted(glob.glob(os.path.join(Q.jroot(a.out), "identity", "*.json")))]
    for r in idr:
        if r.get("verdict") != "PASS":
            bad.append("identity %s N %s: %s" % (r.get("case"), r.get("N"), r.get("verdict")))
    if not idr:
        bad.append("no identity record")
    commits = {r.get("code_commit") for r in idr}
    for x in rows:
        if idr and x.get("code_commit") not in commits:
            bad.append("%s %s N %d: commit %s is not the identity tree" % (x["case"], x["arm_id"], x["N"],
                                                                           x.get("code_commit")))
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    for nm, L in (("lowq_rows.csv", rows), ("lowq_pairs.csv", pairs)):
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
    md(a.out, rows, pairs, idr, rk_stab, bad)
    print("[lowq_report] %d rows, %d pairs, %d identity record(s), %d check failure(s)" % (
        len(rows), len(pairs), len(idr), len(bad)))
    return 1 if bad else 0


def _fill(x, tag, m, fa, head, ek, bad, r):
    if m is None:
        x["%s_verdict" % tag] = "not searched"
        return
    ex = _exact(m)
    x.update({"%s_N_star" % tag: m.get("N_star"), "%s_err_N_star" % tag: m.get("err_N_star"),
              "%s_N_star_minus_1" % tag: m.get("N_star_minus_1"),
              "%s_err_N_star_minus_1" % tag: m.get("err_N_star_minus_1"),
              "%s_broke_N_star_minus_1" % tag: m.get("broke_N_star_minus_1"), "%s_feq_N_star" % tag: fa,
              "%s_exact" % tag: ex, "%s_verdict" % tag: m.get("verdict"),
              "%s_max_N_probed" % tag: max([p["N"] for p in m.get("probes") or []] or [None]) if m.get("probes") else None,
              "ratio_%s" % tag: (head / fa) if (ex and fin(head) and fin(fa) and fa > 0) else None})
    if ex and fin(x.get(ek)) and float(m["err_N_star"]) > float(x[ek]):
        bad.append("%s %s N %s %s: N* err %.4g > ours %.4g" % (x["case"], x["arm_id"], x["N"], tag, m["err_N_star"],
                                                               x[ek]))


def _cmp(x, tag):
    v = x.get("%s_verdict" % tag)
    if v in (None, "not searched"):
        return "not searched"
    if not x.get("%s_exact" % tag):
        return "no exact pair (%s)" % (v or "")[:80]
    m1 = "broke" if x.get("%s_broke_N_star_minus_1" % tag) else "ε %s" % g(x["%s_err_N_star_minus_1" % tag])
    return "N* %s (ε %s), N*−1 %s (%s), f-eq %s, **ratio %s**" % (
        x["%s_N_star" % tag], g(x["%s_err_N_star" % tag]), x["%s_N_star_minus_1" % tag], m1,
        g(x["%s_feq_N_star" % tag], "%.0f"), g(x.get("ratio_%s" % tag)))


def md(out, rows, pairs, idr, stab, bad):
    L = ["# Low-q cells under g10: plain Picard and Picard + NN2 against RK3 and ARK3 at exact equal error (64³)", "",
         "Spec LOWQ_G10_RERUN v1. Every arm runs the LOCKED g10 rules (rhem3 preset 'g10'). Cost = counts × L40S unit "
         "prices (job 27564772), f-eq; feature builds and bookkeeping excluded; the net forward at its arithmetic price; "
         "rejected attempts paid. **Headline excludes the start**; start and total beside. RK3 and ARK3 have no start. "
         "Equal error = exact integer search (N* meets, N* − 1 measured: misses or breaks), no interpolation, each norm "
         "on its own. Heat CFL r = Δt·κ_max·(1/Δx² + 1/Δy² + 1/Δz²), κ = λ(T)/(ρ c_p), max over the field, over every "
         "observed state, at the formula Δt (the c_v form = the code's energy-equation diffusivity, in the csv). Per "
         "(case, Δt); nothing pooled.", "", "## Identity stage", ""]
    for r in idr:
        L.append("- %s N %s vs job 27564772: **%s** (errors bit-equal %s; differences %s; allowed %s)" % (
            r.get("case"), r.get("N"), r.get("verdict"), r.get("errors_bit_equal"), r.get("diffs") or "none",
            r.get("allowed_option_differences")))
    L += ["", "## RK3 stability limit (measured, exact pair)", ""]
    for c, s in stab.items():
        L.append("- %s: N_lim %s (Δt %s, Δt/h_RK3 %s, heat CFL max %s): %s" % (
            Q.CASES[c]["words"], s.get("N_star"), g(s.get("dt_lim"), "%.4g"), g(s.get("dt_lim_over_h_rk3"), "%.4g"),
            g(s.get("heat_cfl_max_at_lim")), s.get("verdict")))
    for case in Q.CASES:
        S = [x for x in rows if x["case"] == case]
        if not S:
            continue
        L += ["", "## %s (%s)" % (Q.CASES[case]["words"], case), "", "### Runs", "",
              "| N | Δt | Δt/h_RK3 | heat CFL max | acoustic CFL max | arm | status | ε rel l2 / scheme | f-eq headline | "
              "start | total | net calls | = plain | fallbacks / steps | E⁻¹ actions per step (approx.) |",
              "|" + "---|" * 15]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s | %s / %s | %s |" % (
                x["N"], g(x["dt"], "%.4g"), g(x["dt_over_h_rk3"], "%.4g"), g(x["heat_cfl_max"]),
                g(x["acoustic_cfl_max"]), x["arm"], "ok" if x["completed"] else "BROKE: %s" % str(
                    x.get("broke_reason") or "")[:50], g(x["eps_rel_l2"]), g(x["eps_scheme"]), g(x["feq_headline"], "%.0f"),
                g(x["feq_start"], "%.0f"), g(x["feq_total"], "%.0f"), x["net_calls"],
                "-" if x["arm_id"] == PLAIN else ("yes" if x.get("identical_to_plain") else "no"), x["fallbacks"],
                x["formula_steps"], g(x["actions_per_step_approx"])))
        L += ["", "### Each net ÷ plain at the same Δt", "",
              "| N | arm | net calls | identical to plain | cost ratio | error ratio rel l2 | error ratio scheme | "
              "cost ratio (total) |", "|---|---|---|---|---|---|---|---|"]
        for q in [q for q in pairs if q["case"] == case]:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                q["N"], q["arm"], q["net_calls"], "yes" if q["identical_to_plain"] else "no", g(q["cost_ratio"]),
                g(q["err_rel_l2_ratio"]), g(q["err_scheme_ratio"]), g(q["cost_total_ratio"])))
        L += ["", "### vs RK3 (explicit) at exact equal error (ratio = our headline ÷ RK3 f-eq at N*)", "",
              "| N | Δt | heat CFL max | arm | rel l2 | scheme norm |", "|---|---|---|---|---|---|"]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s |" % (x["N"], g(x["dt"], "%.4g"), g(x["heat_cfl_max"]), x["arm"],
                                                        _cmp(x, "rk3_rel_l2"), _cmp(x, "rk3_scheme")))
        L += ["", "### vs ARK3 at exact equal error, cold (as stored) and warm", "",
              "| N | Δt | heat CFL max | arm | cold, rel l2 | cold, scheme | warm, rel l2 | warm, scheme |",
              "|---|---|---|---|---|---|---|---|"]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                x["N"], g(x["dt"], "%.4g"), g(x["heat_cfl_max"]), x["arm"], _cmp(x, "ark3_rel_l2_cold"),
                _cmp(x, "ark3_scheme_cold"), _cmp(x, "ark3_rel_l2_warm"), _cmp(x, "ark3_scheme_warm")))
        L += ["", "### Records", "",
              "| N | arm | leaf sizes (Δt/h_RK3: count) | Σ h⁵ | stop-error sums start / pieces / formula | inexact solves "
              "(min / max tol) | bound-estimate steps | skips | ε at T per field (ρ, ρu, ρv, ρw, E) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for x in S:
            L.append("| %d | %s | %s | %s | %s / %s / %s | %s (%s / %s) | %s | %s | %s |" % (
                x["N"], x["arm"], x["leaf_hist"], g(x["leaf_sum_h5"]), g(x["stop_sum_start"]), g(x["stop_sum_pieces"]),
                g(x["stop_sum_formula"]), x["n_solves_inexact"], g(x["inexact_tol_min"]), g(x["inexact_tol_max"]),
                x["est_bound_steps"], x["skip_counts"], ", ".join(g(x["eps_field_%s" % f_]) for f_ in FIELDS)))
    L += ["", "Every column (incl. the c_v heat CFL, start errors, the preset record) is in csv/lowq_rows.csv.", "",
          "## Checks", ""]
    L += ["- %s" % b for b in bad] if bad else ["- 0 check failures."]
    with open(os.path.join(out, "md", "LOWQ_G10.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--final", action="store_true")
    return report(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
