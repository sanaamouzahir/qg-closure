"""hl_price10i.py -- the sweep under the lock priced by LANE DECISION 13 (20 Nov, main under the autonomy order; option
(i) of the diag10 report).  No jax; READ ONLY on the run folders; writes HL10/price10_ld13/ only.
Finding (job 29786902): in 71 accepted runs some full-step attempts reach a NaN right side BEFORE a shifted solve; GMRES
raises (numpy lstsq LinAlgError), the lock rejects the attempt and redoes the step in halves.  The ledger charged that
solve on entry (solve_r + 1) but neither its record (solves_k.csv) nor its GMRES iterations (raised before the charge).
Rule (13): the run's per-solve record is accepted when it falls short of the ledger ONLY by such solves -- per family,
fewer records than ledger solves with identical iteration totals, the start's records exact -- and each unrecorded
solve is counted as a charged solve with 0 recorded iterations (priced a + 0 by the per-solve fit; no warm residual).
Columns n_unrecorded_rejected_solves and cost_is_lower_bound (true where > 0; "GMRES iterations inside the raised call
are not in the ledger") are written per run; such runs are never labelled exact.
Per-step costs: the solves are matched to steps in execution order as hl_job8.step_costs; an unrecorded solve can only
be the LAST solve of a REJECTED attempt or of a REJECTED piece (the raise ends it; job 29790401: 11 runs had it in pieces): the matcher inserts one zero-iteration solve there
when, and only when, the attempt's own ledger then matches (count, sum k == gmres_it - warm_resid, sum nA_r0 ==
warm_resid); the number inserted must equal the run's shortfall.  Steps sum to the run's per-solve total (checked).
Headline = wp C_v2 per solve (ruling 11a), second column = wp C_v2_kbar.
    python -B hl_price10i.py --hl HL10 --dry             (the matcher over every accepted run; MATCH_OK / MATCH_FAIL.json)
    python -B hl_price10i.py --hl HL10 [--out NAME]      (pricing)"""
import argparse
import csv
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402
import hl_job10 as J10  # noqa: E402

OUT = "price10_ld13"
_ST_SHORT = {}                    # the start ramp's shortfall per family of the run gap_of read last (recorded only)
NOTE = "GMRES iterations inside the raised call are not in the ledger"


def gap_of(run_dir):
    """(records or None, shortfall per family, why): the run's solve records accepted under rule 13"""
    wp = os.path.join(J.S5, "nn2_inloop1", "wp16")
    if wp not in sys.path:
        sys.path.insert(0, wp)
    import wp_solvek as SK
    try:
        chk = json.load(open(os.path.join(run_dir, "solves_k_check.json")))
    except (OSError, ValueError):
        return None, {}, "no solves_k_check.json"
    if not os.path.exists(os.path.join(run_dir, "solves_k.csv")):
        return None, {}, "no solves_k.csv"
    short, short_start = {}, {}
    for g, it in (chk.get("items") or {}).items():
        if it.get("ok"):
            short[g], short_start[g] = 0, 0
            continue
        # the start ramp has rejected attempts too (job 29789484: 27 runs): its records may fall short the same way;
        # the start is excluded from the cost, so only the run-phase shortfall gets zero-iteration solves
        s_all = int(it["n_ledger"] - it["n_records"])
        s_st = int(it.get("n_start_ledger", 0) - it.get("n_start_records", 0))
        if (it["its_records"] != it["its_ledger"] or it.get("its_start_records") != it.get("its_start_ledger")
                or s_all <= 0 or s_st < 0 or s_all < s_st):
            return None, {}, "record mismatch of another kind (%s: %s)" % (g, it)
        short[g], short_start[g] = s_all - s_st, s_st
    _ST_SHORT.clear()
    _ST_SHORT.update(short_start)
    return SK.read(run_dir), short, ("exact" if not any(short.values()) and not any(short_start.values()) else
                                     "short by unrecorded solves")


def step_costs_gap(rd, P, run, short):
    """hl_job8.step_costs with the zero-iteration solve inserted at the end of a rejected attempt when needed"""
    import hl_v2price as V
    import hl_tables as T
    q = {g: sorted((r for r in P.solves if r["phase"] != "start" and r["g"] == g and not r.get("_zero")),
                   key=lambda r: int(r["i"])) for g in ("r", "c")}
    pos = {"r": 0, "c": 0}
    inserted = {"r": 0, "c": 0}
    bad = []

    def fits(f, g, part):
        return (sum(r["k"] for r in part) == int(f.get("gmres_it_" + g, 0) or 0) - int(f.get("warm_resid_" + g, 0) or 0)
                and sum(r["nA_r0"] for r in part) == int(f.get("warm_resid_" + g, 0) or 0))

    def take(led, where, rejected):
        f = V.flat(led)
        seg = []
        for g in ("r", "c"):
            n = int(f.get("solve_" + g, 0) or 0)
            part = q[g][pos[g]:pos[g] + n]
            if len(part) == n and fits(f, g, part):
                pos[g] += n
            else:
                alt = q[g][pos[g]:pos[g] + n - 1] if n else []
                if rejected and n and len(alt) == n - 1 and fits(f, g, alt) and inserted[g] < short.get(g, 0):
                    pos[g] += n - 1
                    inserted[g] += 1
                    part = alt + [dict(g=g, phase="run", k=0, nA_r0=0, i=-1, _zero=True)]
                else:
                    pos[g] += n
                    bad.append((where, g, n, len(part)))
            seg += part
        return seg

    def price(led, seg):
        return P._price(led, None, seg) if led else 0.0
    rows = []
    for st in rd.steps:
        atts = st["atts"] or []
        comps = []
        for x, a_ in enumerate(atts):
            acc = st["outcome"] == "full" and x == len(atts) - 1
            comps.append(("acc" if acc else "rej", a_["ledger"],
                          take(a_["ledger"], (st["step"], "attempt %d" % x), not acc)))
        for p in st["pieces"]:
            # a piece whose own attempt raised is a REJECTED piece (it is halved again): the raised solve ends it
            comps.append(("pcs", p["ledger"], take(p["ledger"], (st["step"], "piece %s" % p.get("id")),
                                                   p.get("outcome") != "accepted")))
        rest = dict(st["ledger"])
        for _k, led, _s in comps:
            rest = T._sub(rest, led)
        fr = V.flat(rest)
        if any(int(fr.get(k, 0) or 0) for k in ("solve_r", "solve_c", "gmres_it_r", "gmres_it_c")):
            bad.append((st["step"], "remainder holds solves"))
        seg_all = [r for _k, _l, s in comps for r in s]
        c = price(st["ledger"], seg_all)
        ca = sum(price(l_, s) for k, l_, s in comps if k == "acc")
        cr = sum(price(l_, s) for k, l_, s in comps if k == "rej")
        cp = sum(price(l_, s) for k, l_, s in comps if k == "pcs")
        n = V.split_nn(st["ledger"])[1]
        rows.append(dict(run=run, step=st["step"], t=st.get("t"), outcome=st["outcome"], C_step=c, C_accepted_attempt=ca,
                         C_rejected_attempts=cr, C_fallback_pieces=cp, C_other=c - ca - cr - cp, net_calls=n,
                         C_net=n * P.net_price))
    left = {g: len(q[g]) - pos[g] for g in q}
    if any(left.values()):
        bad.append(("run", "records not attributed", left))
    if inserted != {g: short.get(g, 0) for g in inserted}:
        bad.append(("run", "inserted %s != shortfall %s" % (inserted, short)))
    return rows, dict(ok=not bad, bad=bad[:10], inserted=inserted)


def one(hl, case, arm, N, d, out):
    import hl_tables as T
    import hl_job7 as J7
    import hl_driver as D
    from integrators.scheme import hermlocked as HL
    j = J.rjson(os.path.join(d, "hl_records", "hl_rec.json"))
    rd = T.RecData(j["rec"])
    na, why = J.nof_accept(d, None)
    P = J8.price8(hl, case, N, None)                         # unbound; records attached below under rule 13
    recs, short, how = gap_of(d)
    n_un = sum(short.values()) if recs is not None else None
    n_un_start = sum(_ST_SHORT.values()) if recs is not None else None
    if recs is not None:
        P.solves = recs + [dict(g=g, phase="run", k=0, nA_r0=0, i=-1, _zero=True)
                           for g, n in short.items() for _ in range(n)]
    tabs = T.build(rd, j["meta"], P)
    s10 = J7.section10_7(tabs["checks"], tabs["runs"][0], tabs["steps"], HL.FLAGSETS[D.ARMS7[arm][1]])
    C = tabs["runs"][0]["C"]
    total, start = dict(rd.total_ledger), (rd.start or {}).get("ledger") or {}
    C_kbar = P._price(total, start, None)
    if recs is not None:
        sc, att = step_costs_gap(rd, P, j["meta"]["run"], short)
        C_ind = P._price(total, start, [r for r in P.solves if r["phase"] != "start"])
        ssum = sum(r["C_step"] for r in sc)
        ident = abs(ssum - C_ind) <= 1e-9 * max(1.0, abs(C_ind)) and abs(C_ind - C) <= 1e-9 * max(1.0, abs(C))
    else:
        sc, att, C_ind, ssum, ident = [], dict(ok=False, why=how), None, None, False
    os.makedirs(out, exist_ok=True)
    J8.write_step_costs(out, sc)
    J.wjson(os.path.join(out, "step_costs_check.json"), dict(
        record=how, shortfall=short, attribution=att, sum_C_step=ssum, C_per_solve_independent=C_ind, C_headline=C,
        identity=ident, n_unrecorded_rejected_solves=n_un, n_unrecorded_start_solves=n_un_start,
        cost_is_lower_bound=bool(n_un), note=(NOTE if n_un else None)))
    J.wjson(os.path.join(out, "section10.json"), dict(nof_accepted=na, nof=why, checks=s10))
    r0 = tabs["runs"][0]
    return dict(arm=arm, case=case, N=N, dt=r0.get("dt"), nof_accepted=na, nof=why, record=how,
                n_unrecorded_rejected_solves=n_un, n_unrecorded_start_solves=n_un_start, cost_is_lower_bound=bool(n_un),
                note=(NOTE if n_un else ("unrecorded solves in the start only (start excluded from the cost)"
                                         if n_un_start else "")),
                C=C, C_other_convention=C_kbar, solves_attributed=att.get("ok"), step_sum_equals_run_C=ident,
                sum_C_step=ssum, section10_ok=all(s10.values()),
                section10_failed=";".join(k for k, v in s10.items() if not v),
                err_rel_l2=r0.get("err_rel_l2"), err_scheme_norm=r0.get("err_scheme_norm"),
                passes_total=r0.get("passes_total"), counted_steps=r0.get("counted_steps"),
                steps_fell_back=r0.get("steps_fell_back"), net_calls=r0.get("net_calls"),
                net_fire_share=r0.get("net_fire_share"), steps_stopped_pass0=r0.get("steps_stopped_pass0"),
                C_net=r0.get("C_net"))


COLS = ("arm", "case", "N", "dt", "nof_accepted", "record", "n_unrecorded_rejected_solves", "n_unrecorded_start_solves",
        "cost_is_lower_bound",
        "note", "C", "C_other_convention", "solves_attributed", "step_sum_equals_run_C", "sum_C_step", "section10_ok",
        "section10_failed", "err_rel_l2", "err_scheme_norm", "passes_total", "counted_steps", "steps_fell_back",
        "net_calls", "net_fire_share", "steps_stopped_pass0", "C_net", "nof")


def dry_one(hl, case, arm, N, d):
    """matching only, nothing written: (ok, shape) for one accepted run"""
    import hl_tables as T
    j = J.rjson(os.path.join(d, "hl_records", "hl_rec.json"))
    rd = T.RecData(j["rec"])
    P = J8.price8(hl, case, N, None)
    recs, short, how = gap_of(d)
    if recs is None:
        return False, dict(shape="record", why=how)
    P.solves = recs + [dict(g=g, phase="run", k=0, nA_r0=0, i=-1, _zero=True)
                       for g, n in short.items() for _ in range(n)]
    sc, att = step_costs_gap(rd, P, j["meta"]["run"], short)
    if not att["ok"]:
        first = att["bad"][0] if att["bad"] else None
        return False, dict(shape="attribution", first=first, bad=att["bad"][:5], inserted=att.get("inserted"),
                           shortfall=short, start_shortfall=dict(_ST_SHORT))
    total, start = dict(rd.total_ledger), (rd.start or {}).get("ledger") or {}
    C_ind = P._price(total, start, [r for r in P.solves if r["phase"] != "start"])
    ssum = sum(r["C_step"] for r in sc)
    if abs(ssum - C_ind) > 1e-9 * max(1.0, abs(C_ind)):
        return False, dict(shape="sum", sum_C_step=ssum, C_per_solve=C_ind)
    return True, dict(record=how, run_short=sum(short.values()), start_short=sum(_ST_SHORT.values()))


def dry(a):
    """DRY mode (second-occurrence machine check, 20 Nov): the matcher over EVERY accepted run, no table written;
    HL/MATCH_FAIL.json (each failing run + its failure shape) and rc 3 on any failure, else HL/MATCH_OK.json"""
    import hl_driver as D
    root = os.path.join(a.hl, "runs10")
    fails, oks = [], []
    for r in J10.plan_rows10(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        if not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")) or not J.nof_accept(d, None)[0]:
            continue
        try:
            ok, info = dry_one(a.hl, r["case"], r["arm"], r["rung"], d)
        except Exception as ex:                                     # noqa: BLE001
            ok, info = False, dict(shape="exception", why="%s: %s" % (type(ex).__name__, str(ex)[:300]))
        (oks if ok else fails).append(dict(arm=r["arm"], case=r["case"], N=r["rung"], **info))
    split = dict(complete=sum(1 for x in oks if not x["run_short"] and not x["start_short"]),
                 run_only=sum(1 for x in oks if x["run_short"] and not x["start_short"]),
                 start_only=sum(1 for x in oks if x["start_short"] and not x["run_short"]),
                 both=sum(1 for x in oks if x["run_short"] and x["start_short"]))
    res = dict(tree_commit=J.tree(), n_accepted_checked=len(oks) + len(fails), n_ok=len(oks), n_fail=len(fails),
               split=split, fails=fails)
    J.wjson(os.path.join(a.hl, "MATCH_FAIL.json" if fails else "MATCH_OK.json"), res)
    J.say("price10 ld13 DRY %s: %d accepted runs, %d match, %d fail; split %s" % (
        "OK" if not fails else "MATCH_FAIL", len(oks) + len(fails), len(oks), len(fails), split))
    return 0 if not fails else 3


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--hl", required=True)
    ap.add_argument("--dry", action="store_true", help="matching + checks only over every accepted run, no tables")
    ap.add_argument("--out", default=None, help="output folder name under HL (default %s)" % OUT)
    a = ap.parse_args(argv)
    if a.out:
        OUT = a.out
    if a.dry:
        return dry(a)
    import hl_driver as D
    import hl_tables as T
    root = os.path.join(a.hl, "runs10")
    rows, errs = [], []
    for r in J10.plan_rows10(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        if not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
            errs.append(dict(run=d, error="no records"))
            continue
        try:
            rows.append(one(a.hl, r["case"], r["arm"], r["rung"], d,
                            os.path.join(a.hl, OUT, r["arm"], r["case"], "N%04d" % r["rung"])))
        except Exception as ex:                                     # noqa: BLE001  recorded
            errs.append(dict(run=d, error="%s: %s" % (type(ex).__name__, str(ex)[:300])))
    os.makedirs(os.path.join(a.hl, OUT), exist_ok=True)
    with open(os.path.join(a.hl, OUT, "runs10_ld13.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for r in rows:
            w.writerow([T._f(r.get(c)) for c in COLS])
    acc = [r for r in rows if r["nof_accepted"]]
    bad = [r for r in acc if not (r["section10_ok"] and r["solves_attributed"] and r["step_sum_equals_run_C"])]
    res = dict(tree_commit=J.tree(), n=len(rows), n_accepted=len(acc), n_errors=len(errs), errors=errs,
               n_lower_bound=sum(1 for r in acc if r["cost_is_lower_bound"]),
               n_not_completed=sum(1 for r in rows if not r["nof_accepted"]),
               check_failed=[(r["arm"], r["case"], r["N"], r["record"], r["section10_failed"], r["solves_attributed"],
                              r["step_sum_equals_run_C"]) for r in bad], ok=not errs and not bad)
    J.wjson(os.path.join(a.hl, OUT, "done.json"), res)
    J.say("price10 ld13 %s: %d runs (%d accepted, %d lower bound, %d not completed), %d errors, %d check failures %s" % (
        "OK" if res["ok"] else "STOP", len(rows), len(acc), res["n_lower_bound"], res["n_not_completed"], len(errs),
        len(bad), res["check_failed"][:5]))
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
