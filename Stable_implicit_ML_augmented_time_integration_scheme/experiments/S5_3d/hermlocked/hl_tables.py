"""hl_tables.py -- Section 9 tables of ONE hermLOCKED 3-D run from the scheme's record-only recorder
(integrators/scheme/hermlocked_rec.py, sch.hl_rec).  Backend-free (no jax): the toy test drives it on the laptop.
Counts come from the step / pass / piece records only (never summary.json).  Costs: ledger counts x a price function
price(counts {(component, key): n}) -> f-equivalents (linear; the driver supplies the V2 table's, the test a toy one)."""
import csv
import json
import math
import os
import statistics

import section9 as S9

HERE = os.path.dirname(os.path.abspath(__file__))


# stop labels: 'floor' / 'theta' (rhem3's _v3_decide), and HERMES's rhem3 pre-test on the plain d_k before the net
# (rhem3.py ~3054: 'phi_pre_floor' = |d_k| <= floor nu; 'phi_pre_theta' = full steps with e_ref only, floor not met)
FLOOR_KINDS = ("floor", "phi_pre_floor")
THETA_KINDS = ("theta", "phi_pre_theta")


def _sub(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) - v
        if out[k] == 0:
            del out[k]
    return out


def _add(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def _only(d, pred):
    return {k: v for k, v in d.items() if pred(k)}


def _is_L(k):
    return str(k[1]).startswith("L_form")


def _js(d):
    return json.dumps({"%s|%s" % k if isinstance(k, tuple) else str(k): v for k, v in sorted(d.items(), key=str)},
                      sort_keys=True)


def _f(x):
    if x is None:
        return ""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return x


def reject_reason(step):
    """the reason a fallback step's full attempt was rejected, from the attempt records"""
    atts = step["atts"]
    if not atts:
        return "other", None
    a = atts[-1]
    if a["ok"]:
        return "inadmissible", None
    vr = a.get("v3_reason")
    if vr in ("rate_gt1",):
        return "rate", _last_k(a)
    if vr == "pass_budget":
        return "exit_rule", _last_k(a)
    if vr in ("rate_nonfinite", "diverged"):
        return "nonfinite", _last_k(a)
    if vr == "pass_cap":
        return "pass_cap", _last_k(a)
    return "solver_failure", None


def _last_k(a):
    return a["passes"][-1]["k"] if a["passes"] else None


# ---------------------------------------------------------------------------------------------------- serialisation
def _ck(d):
    return {"%s|%s" % k: int(v) for k, v in (d or {}).items()}


def _unck(d):
    return {tuple(k.split("|", 1)): int(v) for k, v in (d or {}).items()}


def export(rec):
    """the recorder of one run as JSON-able data (ledger keys 'component|key'); load() reverses it"""
    def lg(x, keys):
        x = dict(x)
        for k in keys:
            if k in x and isinstance(x[k], dict):
                x[k] = _ck(x[k])
        return x
    atts = [lg(a, ("ledger", "L_pred", "L_passes")) for a in rec.attempts]
    aid = {id(a): i for i, a in enumerate(rec.attempts)}
    one = [lg(o, ("ledger",)) for o in rec.onestep]
    oid = {id(o): i for i, o in enumerate(rec.onestep)}
    steps = []
    for st in rec.steps:
        x = {k: v for k, v in st.items() if k not in ("atts", "pieces", "ledger")}
        x.update(ledger=_ck(st["ledger"]), atts=[aid[id(a)] for a in st["atts"]], pieces=[oid[id(p)] for p in st["pieces"]])
        steps.append(x)
    for a in atts:
        a["exits"] = {str(k): v for k, v in a.get("exits", {}).items()}
    return dict(version=1, steps=steps, attempts=atts, onestep=one, exit_tests=list(rec.exit_tests),
                start=(lg(rec.start, ("ledger",)) if rec.start else None),
                newton_tol=float(rec.sch.o["newton_tol"]), total_ledger=_ck(rec.sch.led.counts))


class RecData(object):
    """a recorder-like object from export() data: what build() reads"""

    def __init__(self, d):
        def lg(x, keys):
            x = dict(x)
            for k in keys:
                if k in x and x[k] is not None:
                    x[k] = _unck(x[k])
            return x
        self.attempts = [lg(a, ("ledger", "L_pred", "L_passes")) for a in d["attempts"]]
        for a in self.attempts:
            a["exits"] = {int(k): v for k, v in (a.get("exits") or {}).items()}
        self.onestep = [lg(o, ("ledger",)) for o in d["onestep"]]
        self.steps = []
        for st in d["steps"]:
            x = dict(st)
            x.update(ledger=_unck(st["ledger"]), atts=[self.attempts[i] for i in st["atts"]],
                     pieces=[self.onestep[i] for i in st["pieces"]])
            self.steps.append(x)
        self.exit_tests = list(d["exit_tests"])
        self.start = lg(d["start"], ("ledger",)) if d.get("start") else None
        self.newton_tol = float(d["newton_tol"])
        self.total_ledger = _unck(d["total_ledger"])


def build(rec, meta, price):
    """-> {file: [row dict]} for runs / steps / passes / pieces / start, plus 'ledger' (the per-step ledgers) and
    'checks' (record-internal consistency of Section 10 that need no run table)"""
    run = meta["run"]
    if price is None:                                    # unpriced pass (the V2 pricing is a separate no-jax step)
        def price(_c):
            return None
        price.linear = None
    steps, passes, pieces, start = [], [], [], []
    hist = dict.fromkeys(("1", "2", "3", "4", "5_9", "10_20", "gt20"), 0)
    rej = dict.fromkeys(("rate", "exit_rule", "nonfinite", "solver_failure", "inadmissible", "pass_cap", "other"), 0)
    pa, pac, prj = {}, {}, {}
    C = dict(pred={}, passes={}, L={}, est={}, rej={}, pieces={}, other={})
    n_acc = n_fb = n_theta = n_floor = guard = no_eref = 0
    p_acc = p_rej = p_pieces = p_start = 0
    max_att = 0
    rates = []
    step_ledgers = {}
    for st in rec.steps:
        i = st["step"]
        step_ledgers[i] = st["ledger"]
        att = st["atts"][-1] if st["atts"] else None
        pcs = st["pieces"]
        guard += int(bool(st.get("guard_fired")))
        row = dict(run=run, step=i, t=st.get("t"), outcome=st["outcome"], passes=(len(att["passes"]) if att else 0),
                   eref_before=st.get("eref_before"), eref_after=st.get("eref_after"), est_bound=st.get("est_bound"),
                   est_exact=st.get("est_exact"), carried_rate=None, predictor=st.get("predictor"),
                   guard_fired=st.get("guard_fired"), pieces=len(pcs),
                   deepest_level=(max(p["depth"] for p in pcs) if pcs else None),
                   passes_pieces=sum(p["passes"] for p in pcs))
        att_led = {}
        for a in st["atts"]:
            att_led = _add(att_led, a["ledger"])
            npass = len(a["passes"])
            max_att = max(max_att, npass)
            rates += [p["raw_rate"] for p in a["passes"] if p.get("raw_rate") is not None]
            no_eref += int(a.get("e_ref") is None)
        if att is not None and att["passes"]:
            p0, pl = att["passes"][0], att["passes"][-1]
            nu = (pl["D"] / pl["D_over_nu"]) if pl.get("D_over_nu") else None
            row.update(d0_norm=p0.get("D"), d_stop=pl.get("D"), q_stop=pl.get("raw_rate"),
                       tau_nu=(_newton_tol(rec) * nu if nu else None), theta_eref=att.get("thr"),
                       eref_exists=att.get("e_ref") is not None)
        if st["outcome"] == "full":
            n_acc += 1
            k = len(att["passes"])
            p_acc += k
            kind = att["passes"][-1]["test"]
            n_theta += int(kind in THETA_KINDS)               # rhem3's plain-d pre-test stops (HERMES) are the same tests
            n_floor += int(kind in FLOOR_KINDS)
            row.update(stop_kind=kind, stop_pass=att["passes"][-1]["k"])
            hist["1" if k == 1 else "2" if k == 2 else "3" if k == 3 else "4" if k == 4 else "5_9" if k <= 9 else
                 "10_20" if k <= 20 else "gt20"] += 1
            L_all = _add(att["L_pred"] or {}, att["L_passes"] or {})
            C["L"] = _add(C["L"], _only(L_all, _is_L))
            C["pred"] = _add(C["pred"], _only(att["L_pred"] or {}, lambda x: not _is_L(x)))
            C["passes"] = _add(C["passes"], _only(att["L_passes"] or {}, lambda x: not _is_L(x)))
            C["est"] = _add(C["est"], _sub(_sub(att["ledger"], att["L_pred"] or {}), att["L_passes"] or {}))
            for a in st["atts"][:-1]:
                C["rej"] = _add(C["rej"], a["ledger"])
                p_rej += len(a["passes"])
        else:
            if st["outcome"] == "fallback":
                n_fb += 1
                why, kk = reject_reason(st)
                rej[why] += 1
                row.update(reject_reason=why, reject_pass=kk)
            for a in st["atts"]:
                C["rej"] = _add(C["rej"], a["ledger"])
                p_rej += len(a["passes"])
        pled = {}
        for p in pcs:
            pled = _add(pled, p["ledger"])
            p_pieces += p["passes"]
            d = str(p["depth"])
            pa[d] = pa.get(d, 0) + 1
            if p["outcome"] == "accepted":
                pac[d] = pac.get(d, 0) + 1
            else:
                prj[d] = prj.get(d, 0) + 1
            pieces.append(dict(run=run, step=i, piece_id=p["id"], t0=p["t0"], size=p["h"], depth=p["depth"],
                               passes=p["passes"], outcome=p["outcome"], reason=(p["reason"] if p["outcome"] != "accepted"
                                                                                 else None), cost=price(p["ledger"])))
        C["pieces"] = _add(C["pieces"], pled)
        C["other"] = _add(C["other"], _sub(_sub(st["ledger"], att_led), pled))
        steps.append(row)
        # pass rows: the full attempt(s)
        for a in st["atts"]:
            for j, p in enumerate(a["passes"]):
                g = a["gcalls"][j] if j < len(a["gcalls"]) else {}
                x = a["exits"].get(p["k"])
                passes.append(_pass_row(run, i, "full", None, None, a["h"], p["k"], p.get("D"), p.get("raw_rate"),
                                        _decision(p.get("test")), x, g))
        for p in pcs:
            passes += _one_rows(run, i, "piece", p)
    for s in rec.onestep:
        if s["kind"] != "start":
            continue
        p_start += s["passes"]
        start.append(dict(run=run, sub_id=s["id"], t0=s["t0"], size=s["h"], depth=s["depth"], passes=s["passes"],
                          outcome=s["outcome"], reason=(s["reason"] if s["outcome"] != "accepted" else None),
                          cost=price(s["ledger"]), tol=s["tol"]))
        passes += _one_rows(run, None, "start", s)
    total_led = dict(rec.total_ledger) if hasattr(rec, "total_ledger") else dict(rec.sch.led.counts)
    steps_sum = {}
    for v in step_ledgers.values():
        steps_sum = _add(steps_sum, v)
    start_led = (rec.start or {}).get("ledger") or {}
    Cs = {k: price(v) for k, v in C.items()}
    if hasattr(price, "run_cost"):                       # V2: the report's own convention, run ledger minus start
        c_total = price.run_cost(total_led, start_led)
    else:
        c_total = price(steps_sum)
    ok_sum = _add(steps_sum, start_led) == {k: v for k, v in total_led.items() if v}
    cnt = len(rec.steps)
    nbar = (p_acc + p_rej + p_pieces) / float(meta["counted_steps"]) if meta.get("counted_steps") else None
    runs = dict(meta.get("run_fields") or {})
    runs.update(run=run, counted_steps=meta.get("counted_steps"),
                short=(meta.get("counted_steps") is not None and meta["counted_steps"] < 10),
                full_steps_accepted=n_acc, steps_fell_back=n_fb,
                pieces_attempted_by_depth=json.dumps(pa, sort_keys=True),
                pieces_accepted_by_depth=json.dumps(pac, sort_keys=True),
                pieces_rejected_by_depth=json.dumps(prj, sort_keys=True),
                deepest_level=(max(int(d) for d in pa) if pa else None),
                passes_total=p_acc + p_rej + p_pieces + p_start, passes_accepted_full=p_acc,
                passes_rejected_attempts=p_rej, passes_pieces=p_pieces, passes_start=p_start,
                steps_ended_theta=n_theta, steps_ended_threshold=n_floor, max_passes_full_attempt=max_att,
                Nbar_k=nbar, q_k=(statistics.median(rates) if rates else None),
                exit_tests=sum(1 for x in rec.exit_tests if x["exit_rule_on"]),
                exit_rejects=sum(1 for x in rec.exit_tests if x["acted"]), guard_events=guard, steps_no_eref=no_eref,
                C=c_total, C_start=price(start_led), C_predictor=Cs["pred"], C_passes=Cs["passes"],
                C_L_formation=Cs["L"], C_estimate=Cs["est"], C_rejected_attempts=Cs["rej"], C_pieces=Cs["pieces"],
                C_other=Cs["other"], C_estimate_Einv_1d=None, ledger_counts=_js(total_led),
                steps_stopped_pass0=sum(1 for st in rec.steps if st["outcome"] == "full" and st["atts"] and
                                        st["atts"][-1]["passes"] and st["atts"][-1]["passes"][-1]["k"] == 0))
    nn_run = sum(v for k, v in total_led.items() if str(k[1]).startswith("nn["))
    nn_start = sum(v for k, v in start_led.items() if str(k[1]).startswith("nn["))
    p_after = p_acc + p_rej + p_pieces
    runs.update(net_calls=nn_run - nn_start, net_fire_share=((nn_run - nn_start) / float(p_after)) if p_after else None,
                C_net=(price.net_cost({("run", "nn[]"): nn_run - nn_start}) if hasattr(price, "net_cost") else None))
    for k, v in rej.items():
        runs["full_rejected_" + k] = v
    for k, v in hist.items():
        runs["hist_passes_" + k] = v
    checks = dict(
        steps_records=cnt, counted_steps=meta.get("counted_steps"),
        steps_equal_counted=(meta.get("counted_steps") is None or cnt == meta["counted_steps"] or runs.get("status") != "completed"),
        ledger_steps_plus_start_equal_run=ok_sum,
        # the parts sum to C only under a LINEAR price (counts x prices); the V2 quadratic solve model prices a ledger
        # through its mean iterations per solve, so it is not additive over parts (recorded, not checked)
        cost_parts_sum=("unpriced" if c_total is None else
                        (abs(sum(Cs.values()) - c_total) <= 1e-9 * max(1.0, abs(c_total))
                         if getattr(price, "linear", True) else "not additive (V2 quadratic solve model)")),
        accepted_plus_fellback_equal_steps=(n_acc + n_fb + sum(1 for s in rec.steps if s["outcome"] == "failed") == cnt),
        rejects_sum_to_fellback=(sum(rej.values()) == n_fb),
        piece_rows_equal_pieces=(len(pieces) == sum(pa.values())),
        one_dt=len(set(s["dt"] for s in rec.steps)) <= 1,
        max_full_attempt_le_20=max_att <= 20,
        exit_rejects_k_ge_2_and_k_plus_j_gt_B=all(x["k"] >= 2 and (x["k_plus_j"] is None or x["k_plus_j"] > x["budget"])
                                                  for x in rec.exit_tests if x["acted"]),
        exit_budget=sorted(set(x["budget"] for x in rec.exit_tests)),
        exit_tests_full_steps_only=True,                 # by construction: recorded only inside _passes_v3 (full)
        eref_unchanged_by_fallback=all(s["eref_before"] == s["eref_after"] for s in rec.steps if s["outcome"] == "fallback"),
        no_eref_stops_on_threshold=all(s["atts"][-1]["passes"][-1]["test"] in FLOOR_KINDS for s in rec.steps
                                       if s["outcome"] == "full" and s["atts"][-1].get("e_ref") is None),
        start_tol=sorted(set(s["tol"] for s in rec.onestep if s["kind"] == "start")))
    return dict(runs=[runs], steps=steps, passes=passes, pieces=pieces, start=start,
                ledger=dict(steps={str(k): _js(v) for k, v in step_ledgers.items()}, start=_js(start_led),
                            run=_js(total_led)), checks=checks)


def _newton_tol(rec):
    return float(rec.newton_tol) if hasattr(rec, "newton_tol") else float(rec.sch.o["newton_tol"])


def _decision(test):
    from integrators.scheme import hermlocked_rec as HR
    return HR.decision_of(test)


def _pass_row(run, step, kind, pid, depth, h, k, nd, q, decision, x, g):
    from integrators.scheme import hermlocked_rec as HR
    tol = None
    if g:
        if g.get("tol_min") is not None:
            tol = ("%.6g" % g["tol_min"]) if g["tol_min"] == g["tol_max"] else "%.6g..%.6g" % (g["tol_min"], g["tol_max"])
            if g.get("n_tol_default"):
                tol += "+default"
        elif g.get("n_solve_r") or g.get("n_solve_c"):
            tol = "default"
    return dict(run=run, step=step, kind=kind, piece_id=pid, depth=depth, h=h, k=k, d_norm=nd, q=q,
                Fq_d=(HR.fac_d(q, nd) if (q is not None and nd is not None) else None), decision=decision,
                exit_T=(x or {}).get("T"), exit_j=(("inf" if x["j"] is None else x["j"]) if x else None),
                exit_k_plus_j=(("inf" if x["k_plus_j"] is None else x["k_plus_j"]) if x else None),
                L_reformed=(g.get("L_reformed") if g else None), piece_reformations=None,
                gmres_its_real=(g.get("gmres_its_r") if g else None), gmres_its_complex=(g.get("gmres_its_c") if g else None),
                gmres_tol=tol, gmres_warm_used=("%d/%d" % (g["warm_used"], g["warm_tried"]) if g else None),
                gmres_at_cap=(g.get("at_cap") if g else None))


def _one_rows(run, step, kind, s):
    rows, prev = [], None
    n = s["passes"]
    for k in range(n):
        g = s["gcalls"][k]
        nd = g["d_norm"]
        q = (nd / prev) if (k > 0 and prev and prev > 0) else None
        prev = nd
        if k < n - 1:
            dec = "continue"
        elif s["ok"]:
            dec = "stop"
        else:
            dec = "reject:" + (s["reason"] or "")[:60]
        rows.append(_pass_row(run, step, kind, s["id"], s["depth"], s["h"], k, nd, q, dec, None, g))
    return rows


def write(folder, tables, extra_json=None):
    """the five CSVs (exact Section 9 columns), ledger_by_step.json, checks.json, README.md"""
    os.makedirs(folder, exist_ok=True)
    for f, cols in S9.FILES.items():
        key = f[:-4]
        with open(os.path.join(folder, f), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(S9.names(cols))
            for r in tables[key]:
                w.writerow([_f(r.get(c)) for c in S9.names(cols)])
    with open(os.path.join(folder, "ledger_by_step.json"), "w", encoding="utf-8") as fh:
        json.dump(tables["ledger"], fh, indent=1, sort_keys=True)
    with open(os.path.join(folder, "checks.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(tables["checks"], **(extra_json or {})), fh, indent=1, sort_keys=True, default=str)
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(S9.readme("hermLOCKED 3-D run records (campaigns spec v2 Section 9)") +
                 "\n## ledger_by_step.json\n\n{steps: {step: ledger JSON}, start: ledger JSON, run: ledger JSON}; ledger "
                 "JSON = {component|key: count}.\n\n## checks.json\n\nThe record-internal checks of Section 10 that need "
                 "no run table (true = passed).\n")
    return folder
