"""foc_report.py -- the fourth-order comparator tables (no jax).  Per case, never pooled (spec FOURTH_ORDER_COMPARATORS
v2): low q (hot bump, strong heater, weak heater; plain Picard) and high q (KH, TGV; plain Picard + NN2 66884ca4 + NN2
14ac168d), against RK3, RK4, ARK3 cold / warm, ARK4 cold / warm.
  1. runs of our arms: dt (absolute and / h_RK3), heat CFL r (the limiting one) and acoustic CFL maxima, errors at T in
     both norms + per field, costs (f-eq, start excluded headline; start; total), q (pass rates, median / max, attempts
     and pieces apart), passes, fallbacks / steps, leaf sizes, inexact solves, stop-error sums, net calls, wall + its
     condition (shared GPU / alone), the last field (sha);
  2. stability limits of RK3 and RK4 (measured exact pairs);
  3. order of accuracy against dt per method, both norms: adjacent-pair orders (measured / not recorded) and a fitted
     order (least squares on log err vs log dt over the measured runs; explicit runs past the stability record excluded);
  4. cost at equal error keyed by the error level eps = the Pareto front of our runs (per case, per norm): for each
     comparator the exact N* (meets) / N* - 1 (misses or breaks), both measured, its f-eq, the ratios ours / comparator
     (start excluded and start included); a bracket + the cap when the comparator does not reach eps; the
     cheapest-qualifying check over every measured run of that comparator;
  5. every arm row vs every comparator (the full table, both norms);
  6. reuse vs new (imports of job 27911326), identity, retimes, the low-q RK3 cross-check
     against job 27564772's stored RK3 cells at the same step count;
  7. checks.
Writes OUT/md/FOURTH_ORDER_CMP.md, OUT/csv/foc_rows.csv, foc_eps.csv, foc_order.csv, foc_cmp_runs.csv.
    python -B foc_report.py --out OUT --price-root P [--old-rk3 DIR] [--final]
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
import foc as F  # noqa: E402
import g10_report as GR  # noqa: E402
import bn_report as BR  # noqa: E402

B, H, C, Q = F.B, F.H, F.C, F.Q
g, fin = GR.g, GR.fin
FIELDS = GR.FIELDS
ARM_LABEL = {"g10_plain": "plain Picard", "g10_net__w66884ca4": "Picard + NN2, net 66884ca4",
             "g10_net__w14ac168d": "Picard + NN2, retrained net 14ac168d"}
COMPS = [("rk3", "cold"), ("rk4", "cold"), ("ark3", "cold"), ("ark3", "warm"), ("ark4", "cold"), ("ark4", "warm")]
NORMS = (("rel_l2", "err_T_rel_l2"), ("scheme", "err_T_scheme_norm"))


def clabel(s, v):
    return s.upper() + (" warm" if v == "warm" else (" cold" if F.SCHEMES[s]["kind"] == "imex" else ""))


def base_aid(aid, case):
    s = "__T%d" % F.win_of(case)
    return aid[:-len(s)] if aid.endswith(s) else aid


def stats(v):
    v = sorted(x for x in v if fin(x))
    if not v:
        return None, None
    n = len(v)
    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    return med, v[-1]


def load_cmp(out):
    """{(scheme, variant, case, N): row} for every comparator run (ark3: hfa's folders, incl. job 27911326's imported
    KH / TGV runs)"""
    runs = {}
    for p in glob.glob(os.path.join(F.jroot(out), "cmp", "*", "*__T*", "N*.json")):
        if B._complete_json(p):
            r = C.load(p)
            runs[(r.get("comparator"), r.get("variant") or "cold", r["case"], int(r["N"]))] = r
    for (case, w, var, N), r in BR.ark3_rows(out).items():
        if case in F.ALL and w == F.win_of(case):
            runs[("ark3", var, case, N)] = r
    return runs


def load_matches(out):
    mt = {}
    for k, m in BR.match_rows(out).items():
        aid, case, N, norm, var = k
        mt[("ark3", var, norm, aid, case, N)] = m
    for p in glob.glob(os.path.join(F.jroot(out), "cmpmatch", "*", "*", "*.json")):
        if B._complete_json(p):
            m = C.load(p)
            mt[(m["comparator"], m.get("variant") or "cold", m["norm"], m["arm_id"], m["case"], int(m["N_arm"]))] = m
    return mt


def exact(m):
    return bool(m and m.get("N_star") and fin(m.get("err_N_star")) and not m.get("non_monotone") and (
        str(m.get("verdict", "")).startswith("exact") or m.get("broke_N_star_minus_1")))


def lf_ok(r):
    lf = (r or {}).get("last_field") or {}
    return lf if lf.get("saved") else None


def no_state(r):
    """a run that broke by an exception has no final state to save (recorded, not a failure)"""
    lf = (r or {}).get("last_field") or {}
    return str((r or {}).get("status", "")).startswith("broke:exception") and "no final state" in str(lf.get("reason"))


def reused(r):
    """a row of job 27911326 reused as is (KH / TGV arms and ARK3): no last field by Sanaa's ruling (5 Nov)"""
    return str((r or {}).get("job")) == F.G10_JOB or ("last_field" not in (r or {}) and (r or {}).get("case") in F.HIGHQ)


def order_rows(series):
    """series: [(dt, err)] measured (completed, finite) -> (adjacent pairs [(dt1, dt2, p)], fitted p, n)"""
    s = sorted(((float(d), float(e)) for d, e in series if fin(d) and fin(e) and float(e) > 0), reverse=True)
    pairs = []
    for (d1, e1), (d2, e2) in zip(s, s[1:]):
        if d1 != d2:
            pairs.append((d1, d2, math.log(e1 / e2) / math.log(d1 / d2)))
    if len(s) >= 2 and len({d for d, _ in s}) >= 2:
        x = [math.log(d) for d, _ in s]
        y = [math.log(e) for _, e in s]
        mx, my = sum(x) / len(x), sum(y) / len(y)
        sxx = sum((a - mx) ** 2 for a in x)
        fit = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx if sxx > 0 else None
    else:
        fit = None
    return pairs, fit, len(s)


def main_report(a):
    from integrators.scheme import rhem3 as R3
    R = B._rep()
    bad = list(Q.check_plan())
    runs = load_cmp(a.out)
    mt = load_matches(a.out)
    pc = {}

    def price(r, key):
        if key not in pc:
            pc[key] = B.price_row(r, a.price_root) if r is not None else (None, None, None, "no run", None)
        return pc[key]

    # ---- our arm rows
    rows = []
    for r in B.load_runs(a.out):
        case = r.get("case")
        if case not in F.ALL or r["_window"] != F.win_of(case):
            continue
        aid = base_aid(r["arm_id"], case)
        if aid not in F.ARMS[F.PART_OF[case]]:
            continue
        tot, cs, head, status, _fr = price(r, ("arm", r["arm_id"], case, int(r["N"])))
        if status != "ok":
            bad.append("%s %s N %s: cost %s" % (case, aid, r["N"], status))
        for b_ in GR.checks_of(r, R3):
            bad.append("%s %s N %s: %s" % (case, aid, r["N"], b_))
        if case in F.LOWQ:
            k_ = list(Q.CASES[case]["rungs"]).index(int(r["N"])) if int(r["N"]) in Q.CASES[case]["rungs"] else None
            if k_ is None or not fin(r.get("dt")) or abs(float(r["dt"]) - Q.CASES[case]["dt"][k_]) > 6e-4 * Q.CASES[case]["dt"][k_]:
                bad.append("%s %s N %s: dt %s is not a spec dt" % (case, aid, r["N"], r.get("dt")))
        _s, passes = R.step_rows(r, a.price_root)
        qa = [p["q_k"] for p in passes if p["where"] == "attempt"]
        qp = [p["q_k"] for p in passes if p["where"] == "piece"]
        qa_med, qa_max = stats(qa)
        qp_med, qp_max = stats(qp)
        sd = r.get("steps_detail") or []
        cn = r.get("counters") or {}
        ss = r.get("stop_error_sum") or {}
        fb = (r.get("err_T_fields_bands") or {}).get("per_field") or {}
        lf = lf_ok(r)
        if not lf and not reused(r) and not no_state(r):
            bad.append("%s %s N %s: no last field (%s)" % (case, aid, r["N"], (r.get("last_field") or {}).get("reason")))
        x = dict(case=case, part=F.PART_OF[case], words=F.ALL[case]["words"], arm_id=aid, arm=ARM_LABEL.get(aid, aid),
                 N=int(r["N"]), dt=r.get("dt"), dt_over_h_rk3=r.get("dt_over_h_rk3"), heat_cfl_max=r.get("heat_cfl_max"),
                 heat_cfl_cv_max=r.get("heat_cfl_cv_max"), acoustic_cfl_max=r.get("acoustic_cfl_max"),
                 completed=r.get("completed"), broke_reason=r.get("broke_reason"),
                 eps_rel_l2=r.get("err_T_rel_l2"), eps_scheme=r.get("err_T_scheme_norm"),
                 feq_headline=head, feq_start=cs, feq_total=tot, cost_status=status,
                 q_attempts_median=qa_med, q_attempts_max=qa_max, q_pieces_median=qp_med, q_pieces_max=qp_max,
                 n_q_attempts=len([q for q in qa if fin(q)]), n_q_pieces=len([q for q in qp if fin(q)]),
                 passes_total=sum(int(p or 0) for p in r.get("passes_per_step") or []),
                 passes_per_step=json.dumps(r.get("passes_per_step")), fallbacks=r.get("nsubfb"), formula_steps=len(sd),
                 leaf_hist=json.dumps(r.get("leaf_hist_dt_over_h") or {}), leaf_sum_h5=r.get("leaf_sum_h5"),
                 n_solves_inexact=r.get("n_solves_inexact"), inexact_tol_min=r.get("inexact_tol_min"),
                 inexact_tol_max=r.get("inexact_tol_max"), stop_sum_total=ss.get("total"), stop_sum_start=ss.get("start"),
                 stop_sum_pieces=ss.get("pieces"), stop_sum_formula=ss.get("formula"), net_calls=cn.get("n_NN"),
                 net_pass_calls=cn.get("n_net_pass"), gate_off=cn.get("n_gate_off"),
                 wall_s=r.get("wall_single_s"), wall_condition=r.get("wall_condition") or (
                     "alone (job %s, one process)" % r.get("job") if reused(r) else "not recorded"),
                 reused_from_job=F.G10_JOB if reused(r) else None,
                 ledger=json.dumps(r.get("ledger") or {}, sort_keys=True),
                 last_field_sha256=(lf or {}).get("sha256") or ("not saved (reused row)" if reused(r) else None),
                 last_field_path=(lf or {}).get("path"),
                 code_commit=r.get("code_commit"), job=r.get("job"))
        for f_ in FIELDS:
            x["eps_field_%s" % f_] = (fb.get(f_) or {}).get("rel")
        for norm, ek in NORMS:
            for s_, v_ in COMPS:
                tag = "%s_%s_%s" % (s_, v_, norm)
                m = mt.get((s_, v_, norm, r["arm_id"], case, int(r["N"])))
                ks = (s_, v_, case, int(m["N_star"])) if (m and m.get("N_star")) else None
                fill(x, tag, m, runs.get(ks) if ks else None, price, ek, bad, r, key=ks)
        rows.append(x)
    order_ = {c: i for i, c in enumerate(F.ALL)}
    rows.sort(key=lambda x: (order_[x["case"]], -x["N"], x["arm_id"]))
    have = {(x["arm_id"], x["case"], x["N"]) for x in rows}
    for case, d in F.ALL.items():
        for aid in F.ARMS[F.PART_OF[case]]:
            for N in d["rungs"]:
                if (aid, case, int(N)) not in have:
                    bad.append("%s %s N %d: MISSING row" % (case, aid, N))
    if getattr(a, "final", False):
        for x in rows:
            if x["completed"]:
                for norm, _ek in NORMS:
                    if not fin(x["eps_rel_l2" if norm == "rel_l2" else "eps_scheme"]):
                        continue                         # no finite error in this norm: nothing to search
                    for s_, v_ in COMPS:
                        if x.get("%s_%s_%s_verdict" % (s_, v_, norm)) == "not searched":
                            bad.append("%s %s N %d: %s %s not searched" % (x["case"], x["arm_id"], x["N"],
                                                                           clabel(s_, v_), norm))
    # ---- comparator runs: records, ledger checks, last fields (decisive ones for imported ARK3)
    cmp_rows = []
    decisive = set()
    for k, m in mt.items():
        for kk in ("N_star", "N_star_minus_1"):
            if m.get(kk):
                decisive.add((k[0], k[1], k[4], int(m[kk])))
    for (s_, v_, case, N), r in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1], kv[0][3])):
        if case not in F.ALL:
            continue
        tot, _cs, _h, status, _fr = price(r, (s_, v_, case, N))
        lc = r.get("ledger_check") or {}
        lf = lf_ok(r)
        dec = (s_, v_, case, N) in decisive
        if s_ in ("rk4", "ark4") and lc.get("ok") is False:
            bad.append("%s %s N %d: ledger per step != stage count %s" % (case, clabel(s_, v_), N, lc))
        if not lf and not reused(r) and not no_state(r):
            bad.append("%s %s N %d: no last field%s" % (case, clabel(s_, v_), N, " (decisive N* / N*-1 run)" if dec else ""))
        cmp_rows.append(dict(case=case, method=clabel(s_, v_), scheme=s_, variant=v_, N=N, dt=r.get("dt"),
                             dt_over_h_rk3=r.get("dt_over_h_rk3"), completed=r.get("completed"),
                             eps_rel_l2=r.get("err_T_rel_l2"), eps_scheme=r.get("err_T_scheme_norm"), feq=tot,
                             cost_status=status, heat_cfl_max=r.get("heat_cfl_max"),
                             acoustic_cfl_max=r.get("acoustic_cfl_max"), steps=r.get("steps"),
                             ledger=json.dumps(r.get("ledger") or {}, sort_keys=True), ledger_check=json.dumps(lc),
                             wall_s=r.get("wall_single_s"), wall_condition=r.get("wall_condition") or (
                                 "alone (job %s, one process)" % r.get("job")), decisive=dec,
                             reused_from_job=F.G10_JOB if reused(r) else None,
                             last_field_sha256=(lf or {}).get("sha256") or ("not saved (reused run)" if reused(r) else None),
                             job=r.get("job"), code_commit=r.get("code_commit")))
    # ---- stability limits
    stab = {}
    for case in F.ALL:
        for s_ in ("rk3", "rk4"):
            p = F.stab_path(a.out, s_, case)
            if os.path.exists(p):
                stab[(case, s_)] = C.load(p)
            else:
                bad.append("%s: no %s stability record" % (case, s_.upper()))
    # ---- order tables
    orows = []
    for case in F.ALL:
        series = {}

        def above_floor(r):
            """the run's scheme-norm error at T is > 10 x the reference's own |h4 - h8| at T (when recorded): a run at
            the reference floor measures the floor, not the scheme (excluded from the order table, counted)"""
            er = r.get("e_ref_T") if isinstance(r.get("e_ref_T"), dict) else {}
            fl = er.get("e_h4_vs_h8")
            return not (fin(fl) and fin(r.get("err_T_scheme_norm")) and float(r["err_T_scheme_norm"]) <= 10 * float(fl))
        floor_out = {}
        for r in B.load_runs(a.out):
            if r.get("case") != case:
                continue
            x = next((y for y in rows if y["case"] == case and y["N"] == int(r["N"]) and y["arm_id"] == base_aid(
                r["arm_id"], case)), None)
            if x is None or not x["completed"]:
                continue
            if above_floor(r):
                series.setdefault(x["arm"], []).append(x)
            else:
                floor_out[x["arm"]] = floor_out.get(x["arm"], 0) + 1
        for (s_, v_, c_, N), r in runs.items():
            if c_ != case or not r.get("completed"):
                continue
            if F.SCHEMES[s_]["kind"] == "explicit" and not (fin(r.get("err_T_rel_l2")) and
                                                           float(r["err_T_rel_l2"]) <= F.STAB_ERR):
                continue
            if not above_floor(r):
                floor_out[clabel(s_, v_)] = floor_out.get(clabel(s_, v_), 0) + 1
                continue
            series.setdefault(clabel(s_, v_), []).append(dict(dt=r.get("dt"), eps_rel_l2=r.get("err_T_rel_l2"),
                                                              eps_scheme=r.get("err_T_scheme_norm")))
        for meth, L in series.items():
            for norm, k in (("rel_l2", "eps_rel_l2"), ("scheme", "eps_scheme")):
                pairs, fit, n = order_rows([(x["dt"], x[k]) for x in L])
                orows.append(dict(case=case, method=meth, norm=norm, n_runs=n,
                                  n_at_reference_floor=floor_out.get(meth, 0), fitted_order=fit,
                                  fitted_status="measured" if fit is not None else "not recorded",
                                  pairs=json.dumps([[d1, d2, p] for d1, d2, p in pairs])))
    # ---- eps-keyed equal error (Pareto front of our runs, per case, per norm)
    eps_rows = []
    for case in F.ALL:
        for norm, ek in (("rel_l2", "eps_rel_l2"), ("scheme", "eps_scheme")):
            ours = sorted([x for x in rows if x["case"] == case and x["completed"] and fin(x[ek]) and
                           fin(x["feq_headline"])], key=lambda x: (x["feq_headline"], x[ek]))
            front, best = [], float("inf")
            for x in ours:
                if float(x[ek]) < best:
                    front.append(x)
                    best = float(x[ek])
            for x in front:
                e = float(x[ek])
                y = dict(case=case, norm=norm, eps=e, arm=x["arm"], N=x["N"], dt=x["dt"], feq_headline=x["feq_headline"],
                         feq_start=x["feq_start"], feq_total=x["feq_total"])
                for s_, v_ in COMPS:
                    tag = "%s_%s" % (s_, v_)
                    t2 = "%s_%s_%s" % (s_, v_, norm)
                    y["%s_text" % tag] = cmp_text(x, t2)
                    fa = x.get("%s_feq_N_star" % t2)
                    y["%s_N_star" % tag] = x.get("%s_N_star" % t2)
                    y["%s_feq" % tag] = fa
                    y["%s_ratio_headline" % tag] = x.get("ratio_%s" % t2)
                    y["%s_ratio_total" % tag] = (x["feq_total"] / fa) if (x.get("%s_exact" % t2) and fin(fa) and
                                                                          fin(x["feq_total"]) and fa > 0) else None
                    cq = [(price(r, (s_, v_, case, N))[0], N, r) for (s__, v__, c__, N), r in runs.items()
                          if (s__, v__, c__) == (s_, v_, case) and r.get("completed") and fin(r.get(
                              "err_T_rel_l2" if norm == "rel_l2" else "err_T_scheme_norm")) and
                          float(r["err_T_rel_l2" if norm == "rel_l2" else "err_T_scheme_norm"]) <= e]
                    cq = [z for z in cq if fin(z[0])]
                    if cq:
                        f0, N0, _r = min(cq, key=lambda z: (z[0], z[1]))
                        y["%s_cheapest_qualifying_N" % tag] = N0
                        y["%s_cheapest_qualifying_feq" % tag] = f0
                        Ns = y["%s_N_star" % tag]
                        if Ns and N0 != int(Ns):
                            bad.append("%s %s eps %.3g: %s cheapest qualifying measured run N %d differs from N* %s "
                                       "(non-monotone err(N))" % (case, norm, e, clabel(s_, v_), N0, Ns))
                eps_rows.append(y)
    # ---- reuse / identity / rowcheck / retime / old RK3 cross-check
    idr = [C.load(p) for p in sorted(glob.glob(os.path.join(F.jroot(a.out), "identity", "*.json")))]
    for r in idr:
        if r.get("verdict") != "PASS":
            bad.append("identity %s N %s: %s" % (r.get("case"), r.get("N"), r.get("verdict")))
    if not idr:
        bad.append("no identity record")
    man_p = os.path.join(F.jroot(a.out), "import", "IMPORT.json")
    man = C.load(man_p) if os.path.exists(man_p) else {"items": []}
    rt = [C.load(p) for p in sorted(glob.glob(os.path.join(F.jroot(a.out), "retime", "*", "*.json")))]
    xold = []
    if a.old_rk3 and os.path.isdir(a.old_rk3):
        for p in sorted(glob.glob(os.path.join(a.old_rk3, "*.json"))):
            o = C.load(p)
            c_ = o.get("case") or os.path.basename(p).split("_M")[0]
            if c_ not in F.LOWQ:
                continue
            r = runs.get(("rk3", "cold", c_, int(o.get("Nt") or 0)))
            xold.append(dict(case=c_, N=o.get("Nt"), stored_err_rel_l2=o.get("err_T_rel_l2"), stored_err_scheme=o.get(
                "err_T"), ours_err_rel_l2=(r or {}).get("err_T_rel_l2"), ours_err_scheme=(r or {}).get("err_T_scheme_norm"),
                bit_equal=bool(r) and repr(o.get("err_T_rel_l2")) == repr(r.get("err_T_rel_l2")) and
                repr(o.get("err_T")) == repr(r.get("err_T_scheme_norm")), measured=bool(r)))
    # ---- write
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    for nm, L in (("foc_rows.csv", rows), ("foc_eps.csv", eps_rows), ("foc_order.csv", orows),
                  ("foc_cmp_runs.csv", cmp_rows)):
        keys = []
        for x in L:
            for k in x:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(a.out, "csv", nm), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys or ["empty"], restval="not recorded")
            w.writeheader()
            for x in L:
                w.writerow(x)
    md(a.out, rows, eps_rows, orows, stab, idr, man, rt, xold, cmp_rows, bad)
    print("[foc_report] %d arm rows, %d comparator runs, %d eps levels, %d identity record(s), %d check failure(s)" % (
        len(rows), len(cmp_rows), len(eps_rows), len(idr), len(bad)))
    return 1 if bad else 0


def fill(x, tag, m, run, price, ek, bad, r, key=None):
    if m is None:
        x["%s_verdict" % tag] = "not searched"
        return
    ex = exact(m)
    fa = price(run, key)[0] if run is not None else None
    x.update({"%s_N_star" % tag: m.get("N_star"), "%s_err_N_star" % tag: m.get("err_N_star"),
              "%s_N_star_minus_1" % tag: m.get("N_star_minus_1"),
              "%s_err_N_star_minus_1" % tag: m.get("err_N_star_minus_1"),
              "%s_broke_N_star_minus_1" % tag: m.get("broke_N_star_minus_1"), "%s_feq_N_star" % tag: fa,
              "%s_exact" % tag: ex, "%s_verdict" % tag: m.get("verdict"),
              "%s_cap" % tag: m.get("nmax"),
              "%s_max_N_probed" % tag: max([p["N"] for p in m.get("probes") or []] or [None]) if m.get("probes") else None,
              "ratio_%s" % tag: (x["feq_headline"] / fa) if (ex and fin(x["feq_headline"]) and fin(fa) and fa > 0)
              else None})
    if ex and fin(x.get(ek)) and float(m["err_N_star"]) > float(x[ek]):
        bad.append("%s %s N %s %s: N* err %.4g > ours %.4g" % (x["case"], x["arm_id"], x["N"], tag, m["err_N_star"],
                                                               x[ek]))


def cmp_text(x, tag):
    v = x.get("%s_verdict" % tag)
    if v in (None, "not searched"):
        return "not searched"
    if not x.get("%s_exact" % tag):
        if x.get("%s_N_star" % tag) is None:
            return "does not reach ε within the cap N = %s (largest N probed %s)" % (x.get("%s_cap" % tag) or "4·window",
                                                                                   x.get("%s_max_N_probed" % tag))
        return "no exact pair (%s)" % (v or "")[:80]
    m1 = "broke" if x.get("%s_broke_N_star_minus_1" % tag) else "ε %s" % g(x["%s_err_N_star_minus_1" % tag])
    return "N* %s (ε %s), N*−1 %s (%s), f-eq %s, **ours ÷ it %s**" % (
        x["%s_N_star" % tag], g(x["%s_err_N_star" % tag]), x["%s_N_star_minus_1" % tag], m1,
        g(x["%s_feq_N_star" % tag], "%.0f"), g(x.get("ratio_%s" % tag)))


def md(out, rows, eps_rows, orows, stab, idr, man, rt, xold, cmp_rows, bad):
    L = ["# Fourth-order comparators (RK4, ARK4) against g10 Picard at full T (64³, upwind-5)", "",
         "Spec FOURTH_ORDER_COMPARATORS v2. Our arms run the LOCKED g10 rules (rhem3 preset 'g10'). Cost = counts × L40S "
         "unit prices (job 27564772), f-eq; feature builds and bookkeeping excluded; the net forward at its arithmetic "
         "price; rejected attempts paid. **Headline excludes the start**; start and total beside. The comparators have "
         "no start. Equal error = exact integer search (N* meets, N* − 1 measured: misses or breaks), no interpolation, "
         "each norm on its own. Heat CFL r = Δt·κ_max·(1/Δx² + 1/Δy² + 1/Δz²), κ = λ(T)/(ρ c_p). Walls: 'shared GPU' "
         "= up to 4 processes on one L40S (never a cost); the retime table gives one rung per case and method alone. "
         "Per case; nothing pooled.", "", "## Reuse vs new", ""]
    nk = {}
    for it in man.get("items") or []:
        k_ = it["rel"].split("/")[0]
        nk[k_] = nk.get(k_, 0) + 1
    L.append("- Imported byte-identical from job 27911326 (KH, TGV): %s." % (", ".join("%s %d" % kv for kv in
                                                                                      sorted(nk.items())) or "none"))
    L.append("- Reused as they are (Sanaa 5 Nov): job 27911326's KH / TGV arm rows (plain Picard, NN2 66884ca4, NN2 "
             "14ac168d) and its ARK3 cold / warm runs and exact searches, both norms; no last field for them.")
    nn = sum(1 for x in cmp_rows if not x.get("reused_from_job"))
    L.append("- New in this job: the low-q plain Picard ladder, every low-q comparator run, and RK3 / RK4 / ARK4 on KH / "
             "TGV: %d comparator runs, each with its last field." % nn)
    if xold:
        L.append("- Low-q RK3 cross-check with job 27564772's stored RK3 cells at the same step count (same reference): "
                 + "; ".join("%s N %s %s" % (z["case"], z["N"], ("bit-equal" if z["bit_equal"] else
                                                                  ("DIFFERENT" if z["measured"] else "not run here")))
                             for z in xold) + ".")
    L += ["", "## Identity stage", ""]
    for r in idr:
        L.append("- %s N %s: **%s** (errors bit-equal %s)" % (r.get("case"), r.get("N"), r.get("verdict"),
                                                              r.get("errors_bit_equal")))
    L += ["", "## Stability limits of the explicit methods (measured exact pairs; finite at T with rel l2 ≤ %g)" %
          F.STAB_ERR, "", "| case | method | N_lim | Δt | Δt/h_RK3 | heat CFL max | acoustic CFL max | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    for (case, s_), s in sorted(stab.items()):
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            F.ALL[case]["words"], s_.upper(), s.get("N_star"), g(s.get("dt_lim"), "%.4g"),
            g(s.get("dt_lim_over_h_rk3"), "%.4g"), g(s.get("heat_cfl_max_at_lim")), g(s.get("acoustic_cfl_max_at_lim")),
            str(s.get("verdict"))[:100]))
    for case in F.ALL:
        S = [x for x in rows if x["case"] == case]
        L += ["", "## %s (%s, window %d h_RK3)" % (F.ALL[case]["words"], case, F.win_of(case)), "", "### Our runs", "",
              "| N | Δt | Δt/h_RK3 | heat CFL max | acoustic CFL max | arm | status | ε rel l2 / scheme | f-eq headline | "
              "start | total | q attempts med / max | q pieces med / max | passes | fallbacks / steps | net calls | "
              "wall (s, condition) |", "|" + "---|" * 17]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s / %s | %s / %s | %s | %s / %s | "
                     "%s | %s (%s) |" % (
                         x["N"], g(x["dt"], "%.4g"), g(x["dt_over_h_rk3"], "%.4g"), g(x["heat_cfl_max"]),
                         g(x["acoustic_cfl_max"]), x["arm"], "ok" if x["completed"] else "BROKE: %s" % str(
                             x.get("broke_reason") or "")[:40], g(x["eps_rel_l2"]), g(x["eps_scheme"]),
                         g(x["feq_headline"], "%.0f"), g(x["feq_start"], "%.0f"), g(x["feq_total"], "%.0f"),
                         g(x["q_attempts_median"]), g(x["q_attempts_max"]), g(x["q_pieces_median"]), g(x["q_pieces_max"]),
                         x["passes_total"], x["fallbacks"], x["formula_steps"], x["net_calls"], g(x["wall_s"], "%.0f"),
                         x["wall_condition"]))
        L += ["", "### Order of accuracy against Δt (both norms; measured runs only)", "",
              "| method | norm | runs | runs at the reference floor (excluded) | fitted order | adjacent pairs (Δt₁ → "
              "Δt₂: order) |", "|---|---|---|---|---|---|"]
        for o in [o for o in orows if o["case"] == case]:
            pr = json.loads(o["pairs"])
            L.append("| %s | %s | %d | %d | %s (%s) | %s |" % (
                o["method"], o["norm"], o["n_runs"], o["n_at_reference_floor"], g(o["fitted_order"], "%.2f"),
                o["fitted_status"],
                "; ".join("%.3g→%.3g: %.2f" % (d1, d2, p) for d1, d2, p in pr[:12]) + (" …" if len(pr) > 12 else "")
                or "not recorded"))
        for norm in ("rel_l2", "scheme"):
            E = [y for y in eps_rows if y["case"] == case and y["norm"] == norm]
            L += ["", "### Cost at equal error, keyed by ε = the Pareto front of our runs (%s)" % (
                "rel l2" if norm == "rel_l2" else "scheme norm"), "",
                "| ε | our run (arm, N) | ours f-eq headline / total | " + " | ".join(clabel(s_, v_) for s_, v_ in COMPS)
                + " |", "|" + "---|" * (3 + len(COMPS))]
            for y in E:
                cells = []
                for s_, v_ in COMPS:
                    tag = "%s_%s" % (s_, v_)
                    t = y["%s_text" % tag]
                    if fin(y.get("%s_ratio_total" % tag)):
                        t += "; incl. start %s" % g(y["%s_ratio_total" % tag])
                    cells.append(t)
                L.append("| %s | %s N %d | %s / %s | %s |" % (g(y["eps"]), y["arm"], y["N"], g(y["feq_headline"], "%.0f"),
                                                             g(y["feq_total"], "%.0f"), " | ".join(cells)))
        L += ["", "### Every run vs every comparator (rel l2 | scheme norm)", "",
              "| N | arm | " + " | ".join(clabel(s_, v_) for s_, v_ in COMPS) + " |", "|" + "---|" * (2 + len(COMPS))]
        for x in S:
            L.append("| %d | %s | %s |" % (x["N"], x["arm"], " | ".join(
                "%s ‖ %s" % (cmp_text(x, "%s_%s_rel_l2" % (s_, v_)), cmp_text(x, "%s_%s_scheme" % (s_, v_)))
                for s_, v_ in COMPS)))
        L += ["", "### Records", "",
              "| N | arm | leaf sizes | Σ h⁵ | stop-error sums start / pieces / formula | inexact solves (min / max tol) | "
              "ε at T per field (ρ, ρu, ρv, ρw, E) | last field sha256 |", "|---|---|---|---|---|---|---|---|"]
        for x in S:
            L.append("| %d | %s | %s | %s | %s / %s / %s | %s (%s / %s) | %s | %s |" % (
                x["N"], x["arm"], x["leaf_hist"], g(x["leaf_sum_h5"]), g(x["stop_sum_start"]), g(x["stop_sum_pieces"]),
                g(x["stop_sum_formula"]), x["n_solves_inexact"], g(x["inexact_tol_min"]), g(x["inexact_tol_max"]),
                ", ".join(g(x["eps_field_%s" % f_]) for f_ in FIELDS), (x["last_field_sha256"] or "MISSING")[:16]))
    L += ["", "## Walls alone (retime: one rung per case and method, after every stream finished)", "",
          "| case | method | N | wall alone (s) | wall shared (s) | errors equal to the campaign run |", "|---|---|---|---|---|---|"]
    for r in rt:
        L.append("| %s | %s | %s | %s | %s | %s |" % (r.get("case"), r.get("method"), r.get("N"),
                                                      g(r.get("wall_alone_s"), "%.1f"), g(r.get("wall_shared_s"), "%.1f"),
                                                      r.get("errors_equal_to_campaign_run", r.get("note"))))
    L += ["", "Every column (comparator runs with their ledgers and ledger checks, order pairs, ε rows, the c_v heat "
          "CFL, start errors) is in csv/.", "", "## Checks", ""]
    L += ["- %s" % b for b in bad] if bad else ["- 0 check failures."]
    with open(os.path.join(out, "md", "FOURTH_ORDER_CMP.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--old-rk3", default=None)
    ap.add_argument("--final", action="store_true")
    return main_report(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
