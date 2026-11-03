"""hfr_report.py -- the tables of the FD J.f + relative piece stop + quintic predictor job (spec
experiments/S5_3d/spec/HALVES_FD_RELSTOP_spec.md v1).  No jax.

Step 1: the full hfa report (../../halves_fullT_vs_ark3/code/hfa_report.py) over OUT -- every arm, reused and new, priced
from ledger COUNTS x the same L40S unit-price table (job 27564772; the finite-difference f calls are counted apart, keys
f_fd / f_fd_base, and priced as f).  Step 2 (this file): per (case, dt) every arm side by side; new arm / plain and new
arm / NN2 at the same dt (f-eq, error, wall); the step-by-step split on identical accepted piece lists; the new arms vs
the STORED ARK3 runs (exact pair only when two stored runs bracket, else 'no stored ARK3 run brackets this error' + the
nearest stored runs); the identity checks of the reused arms; the reuse manifest; checks (FD everywhere, e_piece and the
stop rule recomputed on every piece).  Per (case, dt), never pooled.
    python -B hfr_report.py --out OUT --price-root P [--old-fullt OLDF] [--no-plots]
Exit 0 ok; 1 a check failure (listed in md/HFR_RESULTS.md) or the hfa report failed."""
import argparse
import csv
import glob
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
HFA_CODE = os.path.join(S5, "halves_fullT_vs_ark3", "code")
for _d in (os.path.join(S5, "ark3_comparator", "code"), HFA_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hfa_report as HR  # noqa: E402
import hfr as R  # noqa: E402

H = HR.H
CAMP = H.CAMPAIGN
fin, g, ratio = HR.fin, HR.g, HR.ratio
PLAIN, NN2 = "plain_halves", "nn2_halves__w%s" % R.NET_SHA_CURRENT[:8]


def raw_f(ck):
    """ordinary f + finite-difference f calls of a 'comp|key' ledger diff"""
    n = 0
    for s, v in (ck or {}).items():
        if s.split("|", 1)[-1] in ("f",) + HR.FD_F_KEYS:
            n += int(v)
    return n


def piece_checks(r):
    """every fallback piece of a relative-stop row: e_piece = e_ref (h / dt_ref)^5 recomputed, and the stop that ended an
    ok piece holds (theta: F(q)|D| <= theta e_piece; floor: |D| <= 1e-12 (1 + |u^P|)); returns (n checked, failures)"""
    bad, n = [], 0
    rhem3 = __import__("integrators.scheme.rhem3", fromlist=["x"])
    for s in r.get("steps_detail") or []:
        for pc in s.get("pieces") or []:
            if pc.get("stop_rule") != "relative":
                continue
            n += 1
            want = float(pc["e_ref"]) * (float(pc["h"]) / float(pc["dt_ref"])) ** rhem3.PIECE_EST_POWER
            if abs(want - float(pc["e_piece"])) > 1e-12 * abs(want):
                bad.append("step %s piece t0 %s: e_piece %r != e_ref (h/dt_ref)^5 %r" % (s["i"], pc["t0"], pc["e_piece"],
                                                                                     want))
            sv = pc.get("stop_value") or []
            if pc.get("ok") and len(sv) == 4:
                if abs(sv[1] - rhem3.PIECE_THETA * float(pc["e_piece"])) > 1e-12 * abs(sv[1]):
                    bad.append("step %s piece t0 %s: threshold %r != theta e_piece" % (s["i"], pc["t0"], sv[1]))
                k = pc.get("stop_kind")
                if k == "theta" and not sv[0] <= sv[1]:
                    bad.append("step %s piece t0 %s: theta stop with F(q)|D| %r > %r" % (s["i"], pc["t0"], sv[0], sv[1]))
                if k == "floor" and not sv[2] <= sv[3]:
                    bad.append("step %s piece t0 %s: floor stop with |D| %r > %r" % (s["i"], pc["t0"], sv[2], sv[3]))
                if k not in ("theta", "floor"):
                    bad.append("step %s piece t0 %s: ok relative piece with stop kind %r" % (s["i"], pc["t0"], k))
    return n, bad


def matched_split(rx, ry, pr):
    """step by step (same step index): identical accepted piece list (fractions of dt, and both fell back or both not)
    -> matched; f-eq and raw f summed on each side"""
    sx = {s["i"]: s for s in rx.get("steps_detail") or []}
    sy = {s["i"]: s for s in ry.get("steps_detail") or []}

    def plist(s):
        ok = sorted([p for p in s.get("pieces") or [] if p.get("ok")], key=lambda p: p["t0"])
        return (bool(s.get("fell_back")), tuple(round(float(p["h"]) / float(s["dt"]), 9) for p in ok))
    out = {"matched": [0, 0.0, 0.0, 0, 0], "unmatched": [0, 0.0, 0.0, 0, 0]}
    for i in sorted(set(sx) & set(sy)):
        k = "matched" if plist(sx[i]) == plist(sy[i]) else "unmatched"
        o = out[k]
        o[0] += 1
        o[1] += HR.price_ckeys(sx[i].get("ledger"), rx, pr)
        o[2] += HR.price_ckeys(sy[i].get("ledger"), ry, pr)
        o[3] += raw_f(sx[i].get("ledger"))
        o[4] += raw_f(sy[i].get("ledger"))
    return out


def report(a):
    out, pr = a.out, a.price_root
    rc0 = HR.report(argparse.Namespace(out=out, price_root=pr, old_fullt=a.old_fullt, no_plots=a.no_plots))
    bad = []
    if rc0 != 0:
        bad.append("the hfa report found check failures (md/HFA_RESULTS.md)")
    rows = HR.load_rows(out, "runs")
    by = {(r["case"], r["arm_id"], int(r["N"])): r for r in rows}
    refs = {}
    for p in glob.glob(os.path.join(out, "json", CAMP, "reference", "*.json")):
        refs[os.path.basename(p)[:-5]] = json.load(open(p, encoding="utf-8"))
    flat = {(x["case"], x["arm_id"], int(x["N"])): x for x in (HR.flat_run(r, pr, refs.get(r["case"])) for r in rows)}
    steps = {}
    for r in rows:
        s, _p = HR.step_rows(r, pr)
        steps[(r["case"], r["arm_id"], int(r["N"]))] = s
    side, mrows, arows, chk = [], [], [], []
    for k, r in sorted(by.items()):
        x, ss = flat[k], steps[k]
        pcs = [pc for s in r.get("steps_detail") or [] for pc in s.get("pieces") or []]
        kinds = {}
        for pc in pcs:
            if pc.get("ok"):
                kinds[pc.get("stop_kind") or "abs"] = kinds.get(pc.get("stop_kind") or "abs", 0) + 1
        sk_i = {s["i"] for s in r.get("steps_detail") or [] if int((s.get("skip_counts") or {}).get("n_skipped", 0))}
        nskip = len(sk_i)
        preds = {}
        for s in r.get("steps_detail") or []:
            if "predictor" in s and s["i"] not in sk_i and s.get("predictor") is not None:   # skipped: no predictor
                preds[str(s["predictor"])] = preds.get(str(s["predictor"]), 0) + 1
        att_ = [s for s in ss if s["step"] not in sk_i]
        side.append(dict(case=k[0], arm_id=k[1], N=k[2], dt=x["dt"], dt_over_h_rk3=x["dt_over_h_rk3"],
                         completed=x["completed"], err_T_rel_l2=x["err_T_rel_l2"], err_T_scheme_norm=x["err_T_scheme_norm"],
                         feq=x["feq"], n_f=x["n_f"], n_f_fd=x["n_f_fd"], n_f_fd_base=x["n_f_fd_base"],
                         n_Jf_exact=x["n_Jf_exact"], n_Jf_fd=x["n_Jf_fd"], n_Einv_actions=x["n_Einv_actions"],
                         n_krylov=x["n_krylov"], n_net_calls=x["n_net_calls"],
                         passes_per_step=ratio(sum(s["passes_attempts"] + s["passes_pieces"] for s in ss), len(ss)),
                         fallback_frac=ratio(sum(1 for s in ss if s["fell_back"]), len(ss)), n_pieces=len(pcs),
                         steps_skipped=nskip, fallback_frac_of_attempted=ratio(
                             sum(1 for s in att_ if s["fell_back"]), len(att_)),
                         piece_stop_kinds=json.dumps(dict(sorted(kinds.items()))),
                         predictor_branches=json.dumps(dict(sorted(preds.items()))) if preds else "",
                         arm_options=json.dumps(r.get("arm_options") or {}), wall_single_s=x["wall_single_s"],
                         code_commit=r.get("code_commit"), reused=k[1] in R.REUSED,
                         reference_key=json.dumps(r.get("reference_key")) if r.get("reference_key") else ""))
        opts = r.get("arm_options") or {}
        nhv = sum(int(n) for d in (r.get("ledger_by_comp") or {}).values() for kk, n in d.items() if kk == "hv")
        if opts.get("jf") == "fd" and (x["n_Jf_exact"] or nhv):
            chk.append("%s %s N %s: %d exact J.f / %d Hessian products in a finite-difference arm" % (
                k[0], k[1], k[2], x["n_Jf_exact"], nhv))
        if opts.get("piece_stop") == "relative":
            n_, b_ = piece_checks(r)
            chk += ["%s %s N %s: %s" % (k[0], k[1], k[2], b) for b in b_[:20]]
        if k[1] not in R.REUSED and r.get("code_commit") in (None, "commit"):
            chk.append("%s %s N %s: code_commit %r is not a commit" % (k[0], k[1], k[2], r.get("code_commit")))
    # pairs at the same dt (new arms against plain and NN2; NN2 against plain)
    new_ids = sorted({k[1] for k in by if k[1] not in R.REUSED})
    pairs = [(n_, PLAIN) for n_ in new_ids] + [(n_, NN2) for n_ in new_ids] + [(NN2, PLAIN)]
    cur = R.NET_SHA_CURRENT[:8]                          # arm 4 (other weights, same changes) / arm 3 (ruled weights)
    pairs += [(x_, y_) for x_ in new_ids for y_ in new_ids if x_ != y_ and y_.endswith("__w" + cur) and
              x_.split("__w")[0] == y_.split("__w")[0]]
    for (cs, aid, N), r in sorted(by.items()):
        for (X, Y) in pairs:
            if aid != X or (cs, Y, N) not in by:
                continue
            ry = by[(cs, Y, N)]
            fx, fy = flat[(cs, X, N)], flat[(cs, Y, N)]
            ms = matched_split(r, ry, pr)
            mrows.append(dict(case=cs, N=N, dt=fx["dt"], X=X, Y=Y, feq_ratio=ratio(fx["feq"], fy["feq"]),
                              err_ratio=ratio(fx["err_T_rel_l2"], fy["err_T_rel_l2"]),
                              wall_ratio=ratio(fx["wall_single_s"], fy["wall_single_s"]),
                              matched_steps=ms["matched"][0], matched_feq_X=ms["matched"][1], matched_feq_Y=ms["matched"][2],
                              matched_feq_ratio=ratio(ms["matched"][1], ms["matched"][2]),
                              matched_rawf_ratio=ratio(ms["matched"][3], ms["matched"][4]),
                              unmatched_steps=ms["unmatched"][0], unmatched_feq_ratio=ratio(ms["unmatched"][1],
                                                                                            ms["unmatched"][2]),
                              unmatched_rawf_ratio=ratio(ms["unmatched"][3], ms["unmatched"][4]),
                              both_completed=bool(fx["completed"] and fy["completed"])))
    ark = {}
    for r in HR.load_rows(out, "ark3"):
        ark[(r["case"], int(r["N"]))] = r
    afl = {k: HR.flat_run(r, pr, refs.get(k[0])) for k, r in ark.items()}
    for p in sorted(glob.glob(os.path.join(out, "json", CAMP, "match_stored", "*", "*.json"))):
        m = json.load(open(p, encoding="utf-8"))
        x = flat.get((m["case"], m["arm_id"], int(m["N_arm"])), {})

        def af(N):
            return afl.get((m["case"], int(N)), {}) if N else {}
        row = dict(case=m["case"], arm_id=m["arm_id"], N=m["N_arm"], dt=x.get("dt"), e_arm=m["e_arm_rel_l2"],
                   feq_arm=x.get("feq"), verdict=m["verdict"], exact=m.get("exact"), non_monotone=m.get("non_monotone"))
        if m.get("exact"):
            a1, a0 = af(m["N_star"]), af(m["N_star_minus_1"])
            row.update(N_star=m["N_star"], err_N_star=m["err_N_star"], feq_N_star=a1.get("feq"), dt_N_star=a1.get("dt"),
                       N_star_minus_1=m["N_star_minus_1"], err_N_star_minus_1=m["err_N_star_minus_1"],
                       feq_ratio_equal_error=ratio(x.get("feq"), a1.get("feq")),
                       wall_ratio_equal_error=ratio(x.get("wall_single_s"), a1.get("wall_single_s")))
        else:
            nm, nl = m.get("nearest_meet") or {}, m.get("nearest_miss") or {}
            row.update(nearest_meet_N=nm.get("N"), nearest_meet_err=nm.get("err"), nearest_meet_feq=af(nm.get("N")).get(
                "feq"), nearest_miss_N=nl.get("N"), nearest_miss_err=nl.get("err"))
        ae = m.get("ark3_equal_dt") or {}
        row.update(ark3_equal_dt_completed=ae.get("completed"), ark3_equal_dt_err=ae.get("err"))
        arows.append(row)
    idn = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(out, "json", CAMP, "identity",
                                                                                         "*.json")))]
    for i in idn:
        if i.get("verdict") != "PASS":
            chk.append("identity %s %s: %s (the arm's stored rows are not reused as is; see reuse_failed/)" % (
                i.get("case"), i.get("arm_id"), i.get("verdict")))
    man = None
    try:
        man = R.load_manifest(out)
    except R.Refused as ex:
        chk.append(str(ex))
    for c in sorted({k[0] for k in by}):                 # stored ARK3 files unchanged, none added
        try:
            R.stored_ark3(out, c)
        except R.Refused as ex:
            chk.append(str(ex))
    bad += chk
    os.makedirs(os.path.join(out, "csv"), exist_ok=True)
    for nm, L in (("hfr_side_by_side.csv", side), ("hfr_pairs_same_dt.csv", mrows), ("hfr_ark3_stored.csv", arows)):
        HR._wcsv(os.path.join(out, "csv", nm), L)
    md(out, side, mrows, arows, idn, man, bad)
    print("[hfr_report] %d runs, %d same-dt pairs, %d stored-ARK3 matches, %d identity checks; %d check failure(s)" % (
        len(side), len(mrows), len(arows), len(idn), len(bad)))
    return 1 if bad else 0


def md(out, side, mrows, arows, idn, man, bad):
    aw = HR._aw
    L = ["# Finite-difference J·f + relative piece stop + quintic predictor (halves): full runs (spec HALVES_FD_RELSTOP v1)",
         "", "Base job %s (commit %s). Window T − t0 = %d·h_RK3. f-eq = ledger counts × the L40S unit prices of job "
         "27564772; the finite-difference f calls are counted apart and priced as f. Per (case, Δt), never pooled. "
         "The full per-run tables of every arm are in md/HFA_RESULTS.md." % (R.BASE_JOB, R.BASE_COMMIT[:8], H.WINDOW), ""]
    if bad:
        L += ["## Consistency check failures (STOP: reconcile before any verdict)", ""] + ["- " + b for b in bad] + [""]
    L += ["## Reuse and identity", "", "Reused stored rows (byte-identical copies): %s." % (
        (man or {}).get("counts")), "", "| case | arm | rung N | verdict | errors bit-equal | worst relative error "
        "difference | differing fields |", "|---|---|---|---|---|---|---|"]
    for i in idn:
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (HR.CASE_WORDS.get(i.get("case"), i.get("case")),
                                                       aw(i.get("arm_id", "")), i.get("N"), i.get("verdict"),
                                                       i.get("errors_bit_equal"), g(i.get("worst_rel_error_diff")),
                                                       len(i.get("diffs") or [])))
    for cs in sorted({x["case"] for x in side}):
        L += ["", "## %s" % HR.CASE_WORDS.get(cs, cs), "", "### Every arm side by side", "",
              "| Δt/h_RK3 | arm | completed | error at T rel l2 / scheme | f-eq | f (ordinary / FD) | J·f exact / FD | "
              "E⁻¹ actions | Krylov | net calls | passes / step | fallback fraction (all steps / attempted steps; "
              "attempts skipped) | pieces | piece stops | predictor branches | wall s |", "|" + "---|" * 16]
        for x in sorted([x for x in side if x["case"] == cs], key=lambda x: (-float(x["dt"] or 0), x["arm_id"])):
            L.append("| %s | %s | %s | %s / %s | %s | %s / %s | %s / %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                g(x["dt_over_h_rk3"], "%.4g"), aw(x["arm_id"]), x["completed"], g(x["err_T_rel_l2"]),
                g(x["err_T_scheme_norm"]), g(x["feq"], "%.5g"), x["n_f"], x["n_f_fd"], x["n_Jf_exact"], x["n_Jf_fd"],
                x["n_Einv_actions"], x["n_krylov"], x["n_net_calls"], g(x["passes_per_step"], "%.3g"),
                "%s / %s; %s" % (g(x["fallback_frac"], "%.2f"), g(x["fallback_frac_of_attempted"], "%.2f"),
                                 x["steps_skipped"]), x["n_pieces"], x["piece_stop_kinds"], x["predictor_branches"] or "-",
                g(x["wall_single_s"])))
        L += ["", "### Ratios at the same Δt, and the split on identical accepted piece lists (same step index)", "",
              "| Δt/h_RK3 | X ÷ Y | f-eq | error | wall | matched steps | matched f-eq ratio | matched raw f ratio | "
              "unmatched steps | unmatched f-eq ratio | unmatched raw f ratio |", "|" + "---|" * 11]
        for m in sorted([m for m in mrows if m["case"] == cs], key=lambda m: (m["X"], m["Y"], -float(m["dt"] or 0))):
            L.append("| %s | %s ÷ %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                g(H.WINDOW / float(m["N"]), "%.4g"), aw(m["X"]), aw(m["Y"]), g(m["feq_ratio"]), g(m["err_ratio"]),
                g(m["wall_ratio"]), m["matched_steps"], g(m["matched_feq_ratio"]), g(m["matched_rawf_ratio"]),
                m["unmatched_steps"], g(m["unmatched_feq_ratio"]), g(m["unmatched_rawf_ratio"])))
        L += ["", "### New arms vs the stored ARK3 runs (job %s; no ARK3 run started here, no interpolation)" % R.BASE_JOB,
              "", "| Δt | arm | e_arm | f-eq | verdict | ARK3 N* − 1 (error) | ARK3 N* (error, f-eq) | f-eq ratio at equal "
              "error | nearest stored meet (N, error, f-eq) | nearest stored miss (N, error) | ARK3 at equal Δt | "
              "non-monotone stored runs |", "|" + "---|" * 12]
        for m in sorted([m for m in arows if m["case"] == cs], key=lambda m: (m["arm_id"], -float(m["dt"] or 0))):
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                g(m["dt"], "%.4g"), aw(m["arm_id"]), g(m["e_arm"]), g(m["feq_arm"], "%.5g"), m["verdict"],
                ("N %s (%s)" % (m["N_star_minus_1"], g(m["err_N_star_minus_1"]))) if m.get("exact") else "-",
                ("N %s (%s, %s)" % (m["N_star"], g(m["err_N_star"]), g(m["feq_N_star"], "%.5g"))) if m.get("exact")
                else "-", g(m.get("feq_ratio_equal_error")) if m.get("exact") else "-",
                ("N %s, %s, %s" % (m.get("nearest_meet_N"), g(m.get("nearest_meet_err")),
                                   g(m.get("nearest_meet_feq"), "%.5g"))) if not m.get("exact") else "-",
                ("N %s, %s" % (m.get("nearest_miss_N"), g(m.get("nearest_miss_err")))) if not m.get("exact") else "-",
                ("breaks" if m["ark3_equal_dt_completed"] is False else g(m["ark3_equal_dt_err"])),
                ("YES" if m.get("non_monotone") else "no")))
    L += ["", "Raw csv: csv/hfr_side_by_side.csv, csv/hfr_pairs_same_dt.csv, csv/hfr_ark3_stored.csv (+ the hfa csv files)."]
    p = os.path.join(out, "md", "HFR_RESULTS.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--old-fullt", default=None)
    ap.add_argument("--no-plots", action="store_true")
    return report(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
