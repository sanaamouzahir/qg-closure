"""g10_report.py -- the g10 full-run tables (no jax).  Per (case, dt), never pooled, the 4 arms side by side:
  (a) g10 + the current net 66884ca4, (b) g10 + the retrained net 14ac168d, (c) g10 + the piece-data net 97f70692,
  (d) g10 plain Picard (no net);
  - the error at T in BOTH norms (relative l2 over all 5 N^3 entries; the scheme norm), CFL max, status;
  - the cost in f-eq (counts x L40S unit prices of job 27564772, the night job's code path bn.price_row ->
    hfa_report.flat_run): HEADLINE = total minus the start ramp (LOCKED convention), the start in its own column, the
    total beside;
  - each net / plain at the same dt: headline cost ratio and error ratio (both norms);
  - each arm vs ARK3 at exact equal error (integer N*, N* - 1 both measured, no interpolation), cold (as stored) and warm
    (warm-started stage solves), each in both norms; ratio = our headline / ARK3's f-eq at N*;
  - the records of jobs 27818706 / 27843588: fallbacks, leaf-size histogram + sum h^5, stop-error sums, the start column,
    inexact solve counts + tolerance range, action-free estimate steps, skips, per-field errors at T;
  - checks: every g10 row carries the preset record with the LOCKED switches and the locked floor knobs; costs priced;
    an exact ARK3 N* never has a larger error than ours; the identity stage verdicts.
Writes OUT/md/G10_FULLRUN.md and OUT/csv/g10_rows.csv, g10_pairs.csv.
    python -B g10_report.py --out OUT --price-root P
Exit 0; 1 when a check failed (listed in the md)."""
import argparse
import csv
import glob
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
for _d in (CODE, os.path.join(S5, "beat_ark3_night", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import g10 as G  # noqa: E402
import bn_report as BR  # noqa: E402  (ark3_rows / match_rows: the night job's readers)

B, H, C = G.B, G.H, G.C
WINDOW = 2000
ARM_LABEL = {"g10_net__w66884ca4": "(a) current net 66884ca4", "g10_net__w14ac168d": "(b) retrained net 14ac168d",
             "g10_net__w97f70692": "(c) piece-data net 97f70692", "g10_plain": "(d) plain Picard"}
ARM_ORDER = list(ARM_LABEL)
PLAIN = "g10_plain"
# the LOCKED values every g10 row must carry (spec v1 'g10 = g7 + ...' and 'Unchanged from g7'), from the live scheme
LOCKED_KNOBS = {"theta": 0.1, "newton_tol": 1e-9, "start_tol": 1e-7, "piece_abs_tol": 1e-7, "piece_floor": 1e-9,
                "piece_theta": 0.1, "inexact_floor": 1e-12, "inexact_cap": 1e-6, "inexact_eta": 0.1,
                "piece_eref": "capped", "piece_stop_cap": 1e-7, "jf": "fd", "jf_est": "same", "start_exact": "off"}
LOCKED_OPTS = {"rules": "g7", "picard_rate": 0.98, "max_slow": 3, "pass_gate": 0.2, "fallback_schedule": "halves",
               "piece_halve": "on", "member_only": "off", "L_mode": "heat", "L_refresh": "iterate", "pass_accel": "off",
               "einv_pair": "off", "solve_tol": None, "preset": "g10", "preset_override": None}
EXPECT_N = {"KHr_64": (100, 80, 65, 50, 40, 33, 25, 20), "TGVL_64": (80, 65, 50, 40, 33, 25, 20)}   # g10.slurm ladders
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")


def fin(x):
    return H.fin(x)


def g(x, f="%.3g"):
    return (f % float(x)) if fin(x) else "-"


def checks_of(r, R3):
    """the preset / locked-value checks of one g10 row: a list of failure strings"""
    bad = []
    rp = r.get("rule_preset") or {}
    want = dict(R3.PRESETS["g10"])
    if rp.get("name") != "g10" or rp.get("switches_effective") != want or rp.get("override") not in ({}, None):
        bad.append("rule preset record %s != g10 %s" % (json.dumps(rp.get("switches_effective"), sort_keys=True),
                                                        json.dumps(want, sort_keys=True)))
    fk = r.get("floor_knobs") or {}
    for k, v in LOCKED_KNOBS.items():
        x = fk.get(k)
        if (isinstance(v, float) and not (fin(x) and abs(float(x) - v) <= 1e-15 * v)) or (
                not isinstance(v, float) and x != v):
            bad.append("floor knob %s = %r, locked %r" % (k, x, v))
    so = r.get("scheme_options") or {}
    for k, v in LOCKED_OPTS.items():
        if so.get(k) != v:
            bad.append("option %s = %r, locked %r" % (k, so.get(k), v))
    if str(r.get("solve_tol")) not in ("1e-12", "1.0e-12"):
        bad.append("S5_SOLVE_TOL %r, locked 1e-12" % r.get("solve_tol"))
    return bad


def report(a):
    from integrators.scheme import rhem3 as R3
    B._rep()
    bad = []
    runs = [r for r in B.load_runs(a.out, WINDOW) if str(r.get("arm_id", "")).startswith("g10_")]
    ark = BR.ark3_rows(a.out)
    mt = BR.match_rows(a.out)
    pr_cache = {}

    def ark_feq(case, var, N):
        k = (case, var, N)
        if k not in pr_cache:
            r = ark.get((case, WINDOW, var, N))
            pr_cache[k] = B.price_row(r, a.price_root)[0] if r is not None else None
        return pr_cache[k]
    rows = []
    for r in runs:
        tot, cs, head, status, _fr = B.price_row(r, a.price_root)
        if status != "ok":
            bad.append("%s %s N %s: cost %s" % (r["case"], r["arm_id"], r["N"], status))
        if r["arm_id"] not in ARM_LABEL:
            bad.append("%s: arm id %s is not one of the 4 arms" % (r["case"], r["arm_id"]))
        for b_ in checks_of(r, R3):
            bad.append("%s %s N %s: %s" % (r["case"], r["arm_id"], r["N"], b_))
        sd = r.get("steps_detail") or []
        cn = r.get("counters") or {}
        nact = int(cn.get("n_actions") or 0)
        st_act = sum(n for k, n in ((r.get("ledger_by_comp") or {}).get("start") or {}).items() if k == "solve_r")
        ss = r.get("stop_error_sum") or {}
        fb = (r.get("err_T_fields_bands") or {}).get("per_field") or {}
        x = dict(case=r["case"], arm_id=r["arm_id"], arm=ARM_LABEL.get(r["arm_id"], r["arm_id"]), N=int(r["N"]),
                 dt=r.get("dt"), dt_over_h_rk3=r.get("dt_over_h_rk3"), cfl_max=r.get("acoustic_cfl_max"),
                 completed=r.get("completed"), status=r.get("status"), broke_reason=r.get("broke_reason"),
                 eps_rel_l2=r.get("err_T_rel_l2"), eps_scheme=r.get("err_T_scheme_norm"), feq_headline=head,
                 feq_start=cs, feq_total=tot, cost_status=status, fallbacks=r.get("nsubfb"), formula_steps=len(sd),
                 kept=sum(1 for s_ in sd if not s_.get("fell_back") and not s_.get("failed")),
                 actions_per_step_approx=((nact - st_act) / len(sd)) if sd else None,   # n_actions minus the start's
                 #                                         solve_r count: approximate (review), a record only
                 est_bound_steps=cn.get("n_est_bound"), skip_counts=json.dumps(r.get("skip_counts") or {}, sort_keys=True),
                 leaf_hist=json.dumps(r.get("leaf_hist_dt_over_h") or {}), leaf_sum_h5=r.get("leaf_sum_h5"),
                 n_leaves=r.get("n_leaves"), stop_sum_total=ss.get("total"), stop_sum_start=ss.get("start"),
                 stop_sum_pieces=ss.get("pieces"), stop_sum_formula=ss.get("formula"),
                 n_solves_inexact=r.get("n_solves_inexact"), inexact_tol_min=r.get("inexact_tol_min"),
                 inexact_tol_max=r.get("inexact_tol_max"), halve_counts=json.dumps(r.get("halve_counts") or {}),
                 piece_stop_counts=json.dumps(r.get("piece_stop_counts") or {}, sort_keys=True),
                 piece_cap_counts=json.dumps(r.get("piece_cap_counts") or {}, sort_keys=True),
                 fd_jv=json.dumps(r.get("fd_jv") or {}, sort_keys=True),
                 start_errors=json.dumps(r.get("start_errors") or {}),
                 rule_preset=json.dumps((r.get("rule_preset") or {}).get("switches_effective"), sort_keys=True),
                 net_sha=(r.get("net") or {}).get("sha256"), code_commit=r.get("code_commit"), job=r.get("job"))
        for f_ in FIELDS:
            x["eps_field_%s" % f_] = (fb.get(f_) or {}).get("rel")
        for norm, ek in (("rel_l2", "eps_rel_l2"), ("scheme", "eps_scheme")):
            for var in ("cold", "warm"):
                m = mt.get((r["arm_id"], r["case"], int(r["N"]), norm, var))
                tag = "%s_%s" % (norm, var)
                if m is None:
                    x["ark3_%s_verdict" % tag] = "not searched"
                    continue
                Ns = m.get("N_star")
                exact = (str(m.get("verdict", "")).startswith("exact") or (       # review: N* meets, N*-1 measured
                    m.get("broke_N_star_minus_1") and m.get("N_star") and fin(m.get("err_N_star")))) and                     not m.get("non_monotone")                                    # and broke = an exact pair too
                fa = ark_feq(r["case"], var, int(Ns)) if Ns else None
                x.update({"ark3_%s_N_star" % tag: Ns, "ark3_%s_err_N_star" % tag: m.get("err_N_star"),
                          "ark3_%s_N_star_minus_1" % tag: m.get("N_star_minus_1"),
                          "ark3_%s_err_N_star_minus_1" % tag: m.get("err_N_star_minus_1"),
                          "ark3_%s_feq_N_star" % tag: fa, "ark3_%s_exact" % tag: bool(exact),
                          "ark3_%s_verdict" % tag: m.get("verdict"),
                          "ratio_%s" % tag: (head / fa) if (fin(head) and fin(fa) and fa > 0) else None})
                if exact and Ns and fin(x[ek]) and fin(m.get("err_N_star")) and float(m["err_N_star"]) > float(x[ek]):
                    bad.append("%s %s N %s %s: ARK3 N* err %.4g > ours %.4g" % (r["case"], r["arm_id"], r["N"], tag,
                                                                               m["err_N_star"], x[ek]))
        rows.append(x)
    rows.sort(key=lambda x: (x["case"], -x["N"], ARM_ORDER.index(x["arm_id"]) if x["arm_id"] in ARM_ORDER else 9))
    # each net / plain at the same (case, N)
    pairs = []
    byk = {(x["case"], x["N"], x["arm_id"]): x for x in rows}
    for x in rows:
        if x["arm_id"] == PLAIN:
            continue
        p = byk.get((x["case"], x["N"], PLAIN))
        q = dict(case=x["case"], N=x["N"], dt=x["dt"], dt_over_h_rk3=x["dt_over_h_rk3"], arm_id=x["arm_id"],
                 arm=x["arm"], both_completed=bool(p and p["completed"] and x["completed"]))
        for nm, k in (("cost", "feq_headline"), ("err_rel_l2", "eps_rel_l2"), ("err_scheme", "eps_scheme"),
                      ("cost_total", "feq_total")):
            a_, b_ = x.get(k), (p or {}).get(k)
            q["%s_ratio" % nm] = (float(a_) / float(b_)) if (p and fin(a_) and fin(b_) and float(b_) > 0) else None
        pairs.append(q)
    # review 4 Nov: completeness -- every (arm, case, N) of the job must have a row; after the warm stage (--final) every
    # completed row must have been searched in all 4 (norm, variant) slots
    have = {(x["arm_id"], x["case"], x["N"]) for x in rows}
    for aid in ARM_ORDER:
        for case, Ns in EXPECT_N.items():
            for N in Ns:
                if (aid, case, N) not in have:
                    err_ = glob.glob(os.path.join(G.jroot(a.out), "runs", aid, "%s_N%04d.error.json" % (case, N)))
                    bad.append("%s %s N %d: MISSING row%s" % (case, aid, N, " (an .error.json exists)" if err_ else ""))
    if getattr(a, "final", False):
        for x in rows:
            if x["completed"]:
                for tag in ("rel_l2_cold", "scheme_cold", "rel_l2_warm", "scheme_warm"):
                    if x.get("ark3_%s_verdict" % tag) == "not searched":
                        bad.append("%s %s N %d: ARK3 %s not searched" % (x["case"], x["arm_id"], x["N"], tag))
    idr = []
    for p in sorted(glob.glob(os.path.join(G.jroot(a.out), "identity", "*.json"))):
        r = C.load(p)
        idr.append(r)
        if r.get("verdict") != "PASS":
            bad.append("identity %s N %s: %s" % (r.get("case"), r.get("N"), r.get("verdict")))
    if not idr:
        bad.append("no identity record")
    commits = {r.get("code_commit") for r in idr}
    for x in rows:                                       # review 4 Nov: every row from the tree the identity proved
        if idr and x.get("code_commit") not in commits:
            bad.append("%s %s N %d: code commit %s is not the identity tree %s" % (x["case"], x["arm_id"], x["N"],
                                                                                 x.get("code_commit"), sorted(commits)))
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    for nm, L in (("g10_rows.csv", rows), ("g10_pairs.csv", pairs)):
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
    md(a.out, rows, pairs, idr, bad)
    print("[g10_report] %d rows, %d net/plain pairs, %d identity record(s), %d check failure(s)" % (
        len(rows), len(pairs), len(idr), len(bad)))
    return 1 if bad else 0


def _ark(x, tag):
    v = x.get("ark3_%s_verdict" % tag)
    if v in (None, "not searched"):
        return "not searched"
    if not x.get("ark3_%s_exact" % tag):
        return "no exact pair (%s)" % (v or "")[:70]
    return "N* %s (ε %s), N*−1 %s (ε %s), ARK3 f-eq %s, **ratio %s**" % (
        x["ark3_%s_N_star" % tag], g(x["ark3_%s_err_N_star" % tag]), x["ark3_%s_N_star_minus_1" % tag],
        g(x["ark3_%s_err_N_star_minus_1" % tag]), g(x["ark3_%s_feq_N_star" % tag], "%.0f"), g(x.get("ratio_%s" % tag)))


def md(out, rows, pairs, idr, bad):
    L = ["# g10 full runs: 4 arms against ARK3 at exact equal error (3-D, 64³, window 2000 h_RK3)", "",
         "Spec G10_LOCK_AND_FULLRUN v1. Every arm runs the LOCKED g10 rule set (rhem3 preset 'g10' = g7 + 7 switches). "
         "Cost = counts × L40S unit prices (job 27564772), in f-eq; feature builds and bookkeeping excluded; the net "
         "forward at its arithmetic price; rejected attempts paid. **Headline f-eq excludes the start ramp**; the start is "
         "its own column and the total is beside it. ARK3 has no start ramp. Equal error = exact integer search (N* "
         "meets, N* − 1 measured and misses), no interpolation, each norm on its own. 'cold' = ARK3 as stored (cold "
         "1e-12 stage solves); 'warm' = ARK3 with warm-started stage solves (which one is the headline is Sanaa's "
         "ruling). Every number is per (case, Δt); nothing is pooled.", "", "## Identity stage", ""]
    for r in idr:
        L.append("- %s N %s: **%s** (errors bit-equal %s, %d differing field(s), options equal %s, new zero counter keys "
                 "%s; vs job %s row %s)" % (r.get("case"), r.get("N"), r.get("verdict"), r.get("errors_bit_equal"),
                                           len(r.get("diffs") or []), (r.get("options_compared") or {}).get("equal"),
                                           r.get("new_zero_counter_keys_dropped"), r.get("stored_job"),
                                           r.get("stored_arm_id")))
    if not idr:
        L.append("- no identity record")
    L.append("")
    for case in ("KHr_64", "TGVL_64"):
        S = [x for x in rows if x["case"] == case]
        if not S:
            continue
        L += ["## %s" % case, "", "### Runs: error at T and cost, every arm", "",
              "| N | Δt | Δt/h_RK3 | arm | CFL max | status | ε rel l2 / scheme | f-eq headline (start excl.) | start | "
              "total | fallbacks / steps | E⁻¹ actions per step (approx.) |", "|" + "---|" * 12]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s / %s | %s |" % (
                x["N"], g(x["dt"], "%.4g"), g(x["dt_over_h_rk3"], "%.4g"), x["arm"], g(x["cfl_max"]),
                "ok" if x["completed"] else "BROKE: %s" % (x.get("broke_reason") or "")[:50], g(x["eps_rel_l2"]),
                g(x["eps_scheme"]), g(x["feq_headline"], "%.0f"), g(x["feq_start"], "%.0f"), g(x["feq_total"], "%.0f"),
                x["fallbacks"], x["formula_steps"], g(x["actions_per_step_approx"])))
        L += ["", "### Each net ÷ plain Picard at the same Δt", "",
              "| N | Δt/h_RK3 | arm | cost ratio (headline) | error ratio rel l2 | error ratio scheme | cost ratio (total) |",
              "|---|---|---|---|---|---|---|"]
        for q in [q for q in pairs if q["case"] == case]:
            L.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                q["N"], g(q["dt_over_h_rk3"], "%.4g"), q["arm"], g(q["cost_ratio"]), g(q["err_rel_l2_ratio"]),
                g(q["err_scheme_ratio"]), g(q["cost_total_ratio"])))
        L += ["", "### Each arm vs ARK3 at exact equal error (ratio = our headline ÷ ARK3 f-eq at N*)", "",
              "| N | Δt/h_RK3 | arm | cold, rel l2 | cold, scheme norm | warm, rel l2 | warm, scheme norm |",
              "|---|---|---|---|---|---|---|"]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                x["N"], g(x["dt_over_h_rk3"], "%.4g"), x["arm"], _ark(x, "rel_l2_cold"), _ark(x, "scheme_cold"),
                _ark(x, "rel_l2_warm"), _ark(x, "scheme_warm")))
        L += ["", "### Records (as jobs 27818706 / 27843588)", "",
              "| N | arm | leaf sizes (Δt/h_RK3: count) | Σ h⁵ | stop-error sums start / pieces / formula | inexact solves "
              "(min / max tol) | bound-estimate steps | skips | ε at T per field (ρ, ρu, ρv, ρw, E) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for x in S:
            L.append("| %d | %s | %s | %s | %s / %s / %s | %s (%s / %s) | %s | %s | %s |" % (
                x["N"], x["arm"], x["leaf_hist"], g(x["leaf_sum_h5"]), g(x["stop_sum_start"]), g(x["stop_sum_pieces"]),
                g(x["stop_sum_formula"]), x["n_solves_inexact"], g(x["inexact_tol_min"]), g(x["inexact_tol_max"]),
                x["est_bound_steps"], x["skip_counts"], ", ".join(g(x["eps_field_%s" % f_]) for f_ in FIELDS)))
        L.append("")
    L += ["Every column of every row (incl. start errors, halvings, piece stops, FD J·f counts, the preset record) is in "
          "csv/g10_rows.csv; the net ÷ plain pairs in csv/g10_pairs.csv.", "", "## Checks", ""]
    L += ["- %s" % b for b in bad] if bad else ["- 0 check failures."]
    with open(os.path.join(out, "md", "G10_FULLRUN.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--final", action="store_true", help="after the warm ARK3 stage: flag every unsearched slot")
    a = ap.parse_args(argv)
    return report(a)


if __name__ == "__main__":
    sys.exit(main())
