"""hfa_report.py -- tables, all-columns csv and the cost-vs-error plots of the halves vs ARK3 job (spec
experiments/S5_3d/spec/HALVES_FULLT_VS_ARK3_spec.md v1.4).  No jax.

Costing reused, never re-derived (L009): every run and every step = ledger COUNTS x the existing unit-price table (the
full-T job 27564772's L40S table, cost3d.cost_fields through ft3d.cost_of / ft3d.reclass / ft3d.nn_specs: f-eq with the
feature builds and bookkeeping excluded, the net forward at its arithmetic price MAC/pt x points).  Pass-series metrics
from a3c_metrics (secants, stats).  Every table is per (case, dt), never pooled (rule 18).

    python -B hfa_report.py --out OUT --price-root P [--old-fullt OLDF] [--no-plots]
Exit 0 ok; 1 a row without an ok cost or a failed consistency check (listed in the md)."""
import argparse
import csv
import glob
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
for _d in (os.path.join(S5, "ark3_comparator", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hfa as H  # noqa: E402
import a3c_metrics as MT  # noqa: E402
import ft3d as F  # noqa: E402

CAMP = H.CAMPAIGN
CASE_WORDS = {"KHr_64": "Kelvin-Helmholtz 64³", "TGVL_64": "Taylor-Green 64³"}
ARM_WORDS = {"nn2_halves": "(a) Picard + NN2, halves", "plain_halves": "(c) plain Picard, halves", "ark3": "ARK3",
             "nn2_halves_all": "(new) Picard + NN2, halves, all changes",
             "nn2_halves_inx": "(3d) Picard + NN2, halves, inexact inner solves only",
             "nn2_halves_skip": "(3e) Picard + NN2, halves, no full-Δt attempt after a fallback only",
             "nn2_halves_warm": "(3f) Picard + NN2, halves, warm-started shifted solves only",
             "nn2_halves_fd": "(3a) Picard + NN2, halves, finite-difference J·f only",
             "nn2_halves_rel": "(3b) Picard + NN2, halves, relative piece stop only",
             "nn2_halves_q": "(3c) Picard + NN2, halves, quintic predictor only"}
# HALVES_FD_RELSTOP: the finite-difference J.f's f calls carry their own ledger keys (counted apart from ordinary f) and
# are PRICED as f (the same unit price: they are f evaluations)
FD_F_KEYS = ("f_fd", "f_fd_base")


def _install_fd_norm_prices():
    """the FD J.f's norms (ledger key 'fdnorm[n=..]', part of the operator, review D1) are priced at the measured
    norm[n=..] price of the same table; every other key unchanged (arms 1-2 have no such key)"""
    from integrators.tools import cost3d as CO
    if getattr(CO.load_prices, "_hfr_fdnorm", False):
        return
    base = CO.load_prices

    def load_prices(*a, **k):
        P = dict(base(*a, **k))
        for kk, v in list(P.items()):
            if str(kk).startswith("norm["):
                P["fd" + kk] = v
        return P
    load_prices._hfr_fdnorm = True
    CO.load_prices = load_prices


_install_fd_norm_prices()


def fd_as_f(ck):
    """a ledger mapping with the FD f keys renamed to 'f' (for pricing only); works on {key: n}, {'comp|key': n} and
    {comp: {key: n}}"""
    out = {}
    for k, n in (ck or {}).items():
        if isinstance(n, dict):
            out[k] = fd_as_f(n)
            continue
        if "|" in str(k):
            c_, k_ = str(k).split("|", 1)
            k2 = "%s|%s" % (c_, "f" if k_ in FD_F_KEYS else k_)
        else:
            k2 = "f" if k in FD_F_KEYS else k
        out[k2] = out.get(k2, 0) + n
    return out


def priced_row(row):
    """the row as the price tables see it (FD f keys -> f); the original row is never changed"""
    if not any(k in FD_F_KEYS for k in (row.get("ledger") or {})) and not any(
            k in FD_F_KEYS for d in (row.get("ledger_by_comp") or {}).values() for k in d):
        return row
    r2 = dict(row)
    r2["ledger"] = fd_as_f(row.get("ledger"))
    r2["ledger_by_comp"] = fd_as_f(row.get("ledger_by_comp"))
    return r2
NOT_RECORDED = [
    "timed repeats: every run was executed ONCE (spec v1.4); the single wall includes the JIT compile and is a "
    "by-product only, never a cost; no median / min / max wall",
    "per-pass cost and wall (per step and per piece: counts and f-eq yes; walls per step from the scheme record)",
    "true contraction against a Newton root (secants only, never the true contraction)",
    "the root-vs-reference error of a piece (piece end errors are not measured in a full run)",
    "error between grid points: the common grid is every %d h_RK3 plus T; runs whose step times miss a grid point have "
    "no error there" % H.GRID_EVERY,
    "ARK3 per-stage passes / q (ARK3 has no iteration; its counts and Krylov vectors are recorded)",
    "RK3: no new runs (spec 3); job 27564772's RK3 rows end at T = t0 + 400 h_RK3, not at this job's T = t0 + %d h_RK3, "
    "so none brackets any error here" % H.WINDOW]


def fin(x):
    return MT.fin(x)


def g(x, f="%.3g"):
    return (f % float(x)) if fin(x) else "-"


def ratio(a, b):
    return float(a) / float(b) if (fin(a) and fin(b) and float(b) != 0) else float("nan")


def load_rows(out, sub):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "json", CAMP, sub, "*", "*.json"))):
        if p.endswith((".error.json", ".attempts.json", ".tmp")) or ".tmp." in p:
            continue
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        r["_file"] = p
        rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------ pricing (counts)
_PR = {}


def _prices(row, price_root):
    from integrators.tools import cost3d as CO
    k = (row["case"], row.get("device"))
    if k not in _PR:
        tab = CO.find_table(price_root, row["case"], CO.grid_of(row["case"]), row.get("device"))
        _PR[k] = (tab, CO.load_prices(tab))
    return _PR[k]


def price_ckeys(ck, row, price_root):
    """f-eq of a 'comp|key' ledger diff (a step's, a piece's) by the run's own booking (ft3d.reclass + cost_fields)"""
    from integrators.tools import cost3d as CO
    byc = {}
    for s, n in fd_as_f(ck).items():
        c_, k_ = s.split("|", 1)
        byc.setdefault(c_, {})[k_] = int(n)
    cnt = F.reclass(CO.counts_of({"ledger_by_comp": byc}))
    if not cnt:
        return 0.0
    _tab, prices = _prices(row, price_root)
    return float(CO.cost_fields(cnt, prices, wall=None, nn_specs=F.nn_specs(row, cnt))["Cmeas"])


def counts(row):
    """the COUNTS of the run (spec v1.4): f, J.f, E^-1 actions / shifted solves, Krylov vectors, L refreshes / L forms,
    net forward calls and their arithmetic count"""
    from integrators.tools import cost3d as CO
    led = {}
    for (_c, k), n in CO.counts_of(row).items():
        led[k] = led.get(k, 0) + int(n)
    cn = row.get("counters") or {}
    ncalls = sum(n for k, n in led.items() if k.startswith("nn["))
    ni = row.get("net") or {}
    pts = CO.grid_of(row["case"]) ** 3
    return dict(n_f=led.get("f", 0), n_Jf=led.get("jv", 0) + led.get("f_fd", 0), n_Jf_exact=led.get("jv", 0),
                n_Jf_fd=led.get("f_fd", 0), n_f_fd=led.get("f_fd", 0) + led.get("f_fd_base", 0),
                n_f_fd_base=led.get("f_fd_base", 0), n_solve_real=led.get("solve_r", 0),
                n_solve_complex=led.get("solve_c", 0),
                n_Einv_actions=cn.get("n_actions") if row.get("arm") != "ark3" else led.get("solve_r", 0),
                Einv_actions_rule=("rhem3 action counter n_actions" if row.get("arm") != "ark3" else
                                   "ARK3 implicit stage solves (ledger solve_r)"),
                n_krylov=led.get("gmres_it_r", 0) + led.get("gmres_it_c", 0), n_Lform=led.get("L_form[3d]", 0),
                n_Lrefresh=cn.get("n_Lrefresh"), n_net_calls=ncalls,
                net_MACs=(int(ni["macs_per_point"]) * pts * ncalls) if ni.get("macs_per_point") else 0)


# ------------------------------------------------------------------------------------------------ per step / pass
def pass_q(att):
    """one attempt: q_k = |D_k| / |D_(k-1)| (the tested rate; the rejecting pass included), plain |d_k| / |d_(k-1)|"""
    ps = att.get("passes") or []
    q = [p.get("rate_tested", p.get("q_D")) for p in ps if int(p.get("k") or 0) >= 1]
    return q, MT.secants([p.get("d") for p in ps])


def step_rows(row, price_root):
    out, passes = [], []
    cfl = {round(float(t), 9): c for t, c in (row.get("cfl_series") or [])}
    for s in row.get("steps_detail") or []:
        atts, pcs = s.get("attempts") or [], s.get("pieces") or []
        qa, qap = [], []
        for j, at in enumerate(atts):
            q, qp = pass_q(at)
            qa += q
            qap += qp
            for p in at.get("passes") or []:
                passes.append(dict(case=row["case"], arm_id=row["arm_id"], N=row["N"], step=s["i"], where="attempt",
                                   index=j, attempt=at.get("attempt"), k=p.get("k"), d=p.get("d"), D=p.get("D"),
                                   q_k=p.get("rate_tested", p.get("q_D")) if int(p.get("k") or 0) >= 1 else None,
                                   q_phi=p.get("q_phi_uncapped"), net_on=p.get("net_on"),
                                   c_over_d=ratio(p.get("c"), p.get("d")) if p.get("net_on") and p.get("c") else None,
                                   reject=p.get("reject"), stop=p.get("stop")))
        qp_, qpp = [], []
        for j, pc in enumerate(pcs):
            m = MT.piece_metrics(pc)
            qp_ += m["q"]
            qpp += m["q_plain"]
            gate = {int(x[0]): x for x in (pc.get("gate") or [])}
            for k, (dd, DD) in enumerate(zip(pc.get("d") or [], pc.get("D") or [])):
                cod = (pc.get("c_over_d") or [None] * (k + 1))
                passes.append(dict(case=row["case"], arm_id=row["arm_id"], N=row["N"], step=s["i"], where="piece",
                                   index=j, attempt=None, k=k, d=dd, D=DD, q_k=m["q"][k - 1] if k >= 1 else None,
                                   q_phi=gate[k][1] if k in gate else None,
                                   net_on=(k in (pc.get("net_passes") or [])), c_over_d=cod[k] if k < len(cod) else None,
                                   reject=None if pc.get("ok") else pc.get("rule"), stop=None))
        f_step = price_ckeys(s.get("ledger"), row, price_root)
        f_pcs = sum(price_ckeys(pc.get("ledger"), row, price_root) for pc in pcs)
        al = s.get("attempt_ledgers") or []                 # item 1: every full-step attempt's own ledger, priced
        f_att = [price_ckeys(x.get("ledger"), row, price_root) for x in al]
        f_rej = sum(f for f, x in zip(f_att, al) if not x.get("accepted"))
        f_acc = sum(f for f, x in zip(f_att, al) if x.get("accepted"))
        last = (atts[-1].get("passes") or [{}])[-1] if atts and atts[-1].get("passes") else {}
        ok_p = [pc for pc in pcs if pc.get("ok")]
        cn = s.get("counters") or {}
        out.append(dict(
            case=row["case"], arm_id=row["arm_id"], N=row["N"], dt=row.get("dt"), step=s["i"], t=s["t"], kind=s["kind"],
            acoustic_cfl=cfl.get(round(float(s["t"]), 9)), fell_back=s["fell_back"],
            attempt_reasons="; ".join(str(at.get("reason")) for at in atts if at.get("reason")),
            rejecting_pass=(last.get("k") if s["fell_back"] else None),
            rejecting_rate=(last.get("rate_tested") if s["fell_back"] else None),
            n_attempts=len(atts), passes_attempts=sum(len(at.get("passes") or []) for at in atts),
            passes_pieces=sum(int(pc.get("npass", 0)) for pc in pcs), n_pieces=len(pcs),
            halvings=sum(1 for pc in pcs if not pc.get("ok")), depth_max=max([int(pc.get("depth", 0)) for pc in pcs],
                                                                            default=0),
            depths=json.dumps(sorted(int(pc.get("depth", 0)) for pc in ok_p)),
            pieces=json.dumps([round(float(pc["h"]) / float(s["dt"]), 9) for pc in sorted(ok_p, key=lambda p: p["t0"])]),
            caps=sum(1 for at in atts if at.get("reason") == "pass_cap") + sum(1 for pc in pcs if pc.get("rule") == "cap"),
            L_refresh=cn.get("n_Lrefresh"), L_refresh_pieces=sum(int(pc.get("n_refresh", 0)) for pc in pcs),
            net_calls_attempts=sum(1 for at in atts for p in at.get("passes") or [] if p.get("net_on") and
                                   p.get("stop") != "phi_first"),
            net_calls_pieces=sum(int(pc.get("n_net", 0)) for pc in pcs),
            q_attempts=MT.stats(qa), q_attempts_plain=MT.stats(qap), q_pieces=MT.stats(qp_), q_pieces_plain=MT.stats(qpp),
            feq_step=f_step, feq_pieces=f_pcs, feq_attempt_rest=f_step - f_pcs,
            feq_attempts=json.dumps([dict(attempt=x.get("attempt"), accepted=x.get("accepted"), feq=f)
                                     for f, x in zip(f_att, al)]),
            feq_attempts_rejected=f_rej, feq_attempts_accepted=f_acc,
            feq_rest_predictor_estimate_bookkeeping=f_step - f_pcs - f_rej - f_acc,
            n_attempt_ledgers=len(al),
            n_attempts_refused_before_first_pass=sum(1 for x in al if x.get("refused_before_first_pass")),
            wall_step_s=s.get("wall_s"),
            failed=s.get("failed")))
    return out, passes


# ------------------------------------------------------------------------------------------------ the report
def flat_run(r, price_root, ref_rec):
    c = F.cost_of(priced_row(r), price_root)
    x = dict(case=r["case"], arm_id=r.get("arm_id", "ark3"), arm=r.get("arm"), N=r["N"], dt=r.get("dt"),
             dt_over_h_rk3=r.get("dt_over_h_rk3"), window_h_rk3=r.get("window"), T=r.get("T"),
             status=r.get("status"), completed=r.get("completed"), broke_reason=r.get("broke_reason"),
             t_first_nonfinite=r.get("t_first_nonfinite"), t_last_observed=r.get("t_last_observed"),
             n_observed=r.get("n_observed"), err_T_rel_l2=r.get("err_T_rel_l2"),
             err_T_scheme_norm=r.get("err_T_scheme_norm"),
             ref_own_error_T_rel_l2=((ref_rec or {}).get("own_error_at_T") or {}).get("rel_l2"),
             ref_own_error_T_scheme_norm=((ref_rec or {}).get("own_error_at_T") or {}).get("scheme_norm"),
             acoustic_cfl_u0=r.get("acoustic_cfl_u0"), acoustic_cfl_max=r.get("acoustic_cfl_max"),
             feq=c.get("Cmeas"), cost_status=c.get("cost_status"), C_nn_arith=c.get("C_nn_arith"),
             C_feat_excluded=c.get("C_feat_excluded"), C_bookkeeping_excluded=c.get("C_bookkeeping_excluded"),
             price_table=c.get("price_table"), wall_single_s=r.get("wall_single_s"), nsubfb=r.get("nsubfb"),
             n_three_step=r.get("n_three_step"), errors_rel_l2=json.dumps(r.get("errors_rel_l2") or {}),
             net_sha=(r.get("net") or {}).get("sha256"), code_commit=r.get("code_commit"), job=r.get("job"),
             piece_rate_threshold=r.get("piece_rate_threshold"), piece_reject_rule=r.get("piece_reject_rule"))
    x.update(counts(r))
    return x


def report(a):
    out, pr = a.out, a.price_root
    refs = {}
    for p in glob.glob(os.path.join(out, "json", CAMP, "reference", "*.json")):
        if p.endswith(".refused.json"):
            continue
        refs[os.path.basename(p)[:-5]] = json.load(open(p, encoding="utf-8"))
    arms = load_rows(out, "runs")
    ark = load_rows(out, "ark3")
    for r in ark:
        r["arm_id"] = "ark3"
    matches = load_rows(out, "match")
    bad = []
    flat = [flat_run(r, pr, refs.get(r["case"])) for r in arms + ark]
    steps, passes = [], []
    for r in arms:
        s, p = step_rows(r, pr)
        steps += s
        passes += p
        fr = next(x for x in flat if x["case"] == r["case"] and x["arm_id"] == r["arm_id"] and x["N"] == r["N"])
        tot = sum(x["feq_step"] for x in s)
        fr["feq_per_step"] = ratio(tot, len(s)) if s else None
        fr["feq_steps_attempt_rest"] = sum(x["feq_attempt_rest"] for x in s)
        fr["feq_steps_pieces"] = sum(x["feq_pieces"] for x in s)
        fr["feq_steps_attempts_rejected"] = sum(x["feq_attempts_rejected"] for x in s)
        fr["feq_steps_attempts_accepted"] = sum(x["feq_attempts_accepted"] for x in s)
        fr["feq_steps_rest"] = sum(x["feq_rest_predictor_estimate_bookkeeping"] for x in s)
        fr["feq_start_bookkeeping"] = (fr["feq"] - tot) if fin(fr["feq"]) else None        # raw csv only
        fr["fallback_steps"] = sum(1 for x in s if x["fell_back"])
        fr["fallback_frac"] = ratio(fr["fallback_steps"], len(s))
        fr["halvings_per_step"] = ratio(sum(x["halvings"] for x in s), len(s))
        hist = {}
        for x in s:
            for d in json.loads(x["depths"]):
                hist[d] = hist.get(d, 0) + 1
        fr["depth_hist"] = json.dumps(dict(sorted(hist.items())))
        fr["caps"] = sum(x["caps"] for x in s)
        qa = [p["q_k"] for p in p if p["where"] == "attempt"]
        qpc = [p["q_k"] for p in p if p["where"] == "piece"]
        for nm, v in (("q_attempts", qa), ("q_pieces", qpc)):
            st = MT.stats(v)
            for k_, v_ in st.items():
                fr["%s_%s" % (nm, k_)] = v_
        fr["passes_per_step"] = ratio(sum(x["passes_attempts"] + x["passes_pieces"] for x in s), len(s))
        # L003: the per-step f-eq never exceeds the run's; the start + bookkeeping remainder is >= 0; pieces <= step
        if fin(fr["feq"]) and tot > fr["feq"] * (1 + 1e-9):
            bad.append("%s %s N %s: sum of step f-eq %.6g > run f-eq %.6g" % (r["case"], r["arm_id"], r["N"], tot,
                                                                              fr["feq"]))
        for x in s:
            # exact accounting (supervisor ruling 2 Nov): ledgers = attempt records + attempts refused before their first
            # pass (those have a ledger but no attempt record; counted per step)
            if x["n_attempt_ledgers"] != x["n_attempts"] + x["n_attempts_refused_before_first_pass"]:
                bad.append("%s %s N %s step %s: %d attempt ledgers != %d attempt records + %d refused before their "
                           "first pass" % (r["case"], r["arm_id"], r["N"], x["step"], x["n_attempt_ledgers"],
                                           x["n_attempts"], x["n_attempts_refused_before_first_pass"]))
            if x["feq_rest_predictor_estimate_bookkeeping"] < -1e-9 * max(1.0, x["feq_step"]):
                bad.append("%s %s N %s step %s: attempts + pieces f-eq > step f-eq" % (r["case"], r["arm_id"], r["N"],
                                                                                        x["step"]))
            if x["feq_pieces"] > x["feq_step"] * (1 + 1e-9) + 1e-12:
                bad.append("%s %s N %s step %s: pieces f-eq > step f-eq" % (r["case"], r["arm_id"], r["N"], x["step"]))
        if r.get("completed") and len(s) != int(r["N"]) - 3:
            bad.append("%s %s N %s: %d step records for %d formula steps" % (r["case"], r["arm_id"], r["N"], len(s),
                                                                              int(r["N"]) - 3))
    for x in flat:
        if x.get("cost_status") != "ok":
            bad.append("%s %s N %s: cost %s" % (x["case"], x["arm_id"], x["N"], x.get("cost_status")))
    # observed order between consecutive rungs of one arm (same T for every rung of a case)
    for x in flat:
        x["observed_order_vs_next_smaller_dt"] = None
    for (cs, aid) in {(x["case"], x["arm_id"]) for x in flat if x["arm_id"] != "ark3"}:
        L = sorted([x for x in flat if x["case"] == cs and x["arm_id"] == aid and x["completed"] and fin(x["dt"])],
                   key=lambda x: x["dt"])
        for i in range(1, len(L)):
            e0, e1 = L[i - 1]["err_T_rel_l2"], L[i]["err_T_rel_l2"]
            if fin(e0) and fin(e1) and e0 > 0 and e1 > 0:
                L[i]["observed_order_vs_next_smaller_dt"] = math.log(e1 / e0) / math.log(L[i]["dt"] / L[i - 1]["dt"])
    byk = {(x["case"], x["arm_id"], int(x["N"])): x for x in flat}
    eq = []
    for m in matches:
        cs = m["case"]
        arm = byk.get((cs, m["arm_id"], int(m["N_arm"])))
        a1 = byk.get((cs, "ark3", int(m["N_star"]))) if m.get("N_star") else None
        a0 = byk.get((cs, "ark3", int(m["N_star_minus_1"]))) if m.get("N_star_minus_1") else None
        ae = byk.get((cs, "ark3", int(m["N_arm"])))
        eq.append(dict(case=cs, arm_id=m["arm_id"], N=m["N_arm"], dt=(arm or {}).get("dt"),
                       e_arm=m["e_arm_rel_l2"], e_arm_scheme=m.get("e_arm_scheme_norm"), feq_arm=(arm or {}).get("feq"),
                       wall_arm=(arm or {}).get("wall_single_s"), verdict=m["verdict"],
                       N_star=m.get("N_star"), err_N_star=(a1 or {}).get("err_T_rel_l2"),
                       err_N_star_scheme=(a1 or {}).get("err_T_scheme_norm"), dt_N_star=(a1 or {}).get("dt"),
                       feq_N_star=(a1 or {}).get("feq"), wall_N_star=(a1 or {}).get("wall_single_s"),
                       N_star_minus_1=m.get("N_star_minus_1"), err_N_star_minus_1=(a0 or {}).get("err_T_rel_l2"),
                       dt_N_star_minus_1=(a0 or {}).get("dt"), feq_N_star_minus_1=(a0 or {}).get("feq"),
                       wall_N_star_minus_1=(a0 or {}).get("wall_single_s"),
                       ratio_feq_equal_error=ratio((arm or {}).get("feq"), (a1 or {}).get("feq")),
                       ratio_wall_equal_error=ratio((arm or {}).get("wall_single_s"), (a1 or {}).get("wall_single_s")),
                       ark3_equal_dt_completed=(ae or {}).get("completed"), ark3_equal_dt_err=(ae or {}).get("err_T_rel_l2"),
                       feq_ark3_equal_dt=(ae or {}).get("feq"),
                       ratio_feq_equal_dt=ratio((arm or {}).get("feq"), (ae or {}).get("feq")) if (ae or {}).get(
                           "completed") else None,
                       non_monotone=m.get("non_monotone"), n_probes=m.get("n_probes")))
        if a1 is None and m.get("N_star"):
            bad.append("%s %s N %s: the N* = %s ARK3 row is missing" % (cs, m["arm_id"], m["N_arm"], m["N_star"]))
    os.makedirs(os.path.join(out, "csv"), exist_ok=True)
    _wcsv(os.path.join(out, "csv", "hfa_runs.csv"), flat)
    _wcsv(os.path.join(out, "csv", "hfa_steps.csv"), [_flatq(x) for x in steps])
    _wcsv(os.path.join(out, "csv", "hfa_passes.csv"), passes)
    _wcsv(os.path.join(out, "csv", "hfa_equal_error.csv"), eq)
    md(out, flat, steps, eq, refs, bad, a.old_fullt)
    if not a.no_plots:
        plots(out, flat)
    print("[hfa_report] %d runs (%d arm, %d ARK3), %d steps, %d equal-error matches; %d check failure(s)" % (
        len(flat), len(arms), len(ark), len(steps), len(eq), len(bad)))
    return 1 if bad else 0


def _flatq(x):
    y = dict(x)
    for k in ("q_attempts", "q_attempts_plain", "q_pieces", "q_pieces_plain"):
        for k_, v_ in (y.pop(k) or {}).items():
            y["%s_%s" % (k, k_)] = v_
    return y


def _wcsv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys or ["empty"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def md(out, flat, steps, eq, refs, bad, old_fullt):
    L = ["# Picard + NN2 with halves vs ARK3: full runs, exact equal error at T (spec v1.4)", "",
         "Window T − t0 = %d·h_RK3 for every Δt of a case (KH, TGV 64³, UPWIND5). Each run executed once. Error at T: "
         "relative l2 over all 5 N³ entries (rel l2) and the scheme's field-weighted norm. f-eq = ledger counts × the "
         "L40S unit-price table of job 27564772 (feature builds excluded, the net forward at its arithmetic price). "
         "Wall = the single run's wall incl. compile (a by-product, not a cost). Per (case, Δt), never pooled." % H.WINDOW,
         ""]
    if bad:
        L += ["## Consistency check failures (STOP: reconcile before any verdict)", ""] + ["- " + b for b in bad] + [""]
    L += ["## Reference", "", "| case | stored base | last stored c (bit-exact reproduced; c 0 = u0) | extension to | own "
          "error |h/4 − h/8| at c_base (rel l2 / scheme) | own error at T (rel l2 / scheme), h/8 from u0 | refs.json in "
          "effect |", "|---|---|---|---|---|---|---|"]
    notes8 = []
    for cs, r in sorted(refs.items()):
        r8 = None
        if old_fullt:
            p8 = os.path.join(old_fullt, "json", "reference", "%s_h4_vs_h8.json" % cs)
            if os.path.exists(p8):
                r8 = json.load(open(p8, encoding="utf-8"))
        o = r.get("own_error_at_T") or {}
        ob = r.get("own_error_at_c_base") or {}
        rj = r.get("refs_json") or {}
        L.append("| %s | %s | %s (%s; %s) | %s | %s / %s | %s / %s | %s |" % (
            CASE_WORDS.get(cs, cs), r.get("base_dir"), r.get("c_base"), r.get("bitexact_last_stored"),
            r.get("base_c0_equals_u0"), r.get("window"), g(ob.get("rel_l2")), g(ob.get("scheme_norm")),
            g(o.get("rel_l2")), g(o.get("scheme_norm")),
            ("absent: the runner's built-in registry" if not rj.get("exists") else "sha256 %s, keys %s" % (
                rj.get("sha256"), rj.get("keys")))))
        if r8:
            notes8.append("Job 27564772's own check at c 400 (%s): |h/4 − h/8| rel l2 %s." % (
                cs, g(r8.get("e_h4_vs_h8_rel_l2"))))
    if notes8:
        L += [""] + notes8
    for cs in sorted({x["case"] for x in flat}):
        L += ["", "## %s" % CASE_WORDS.get(cs, cs), ""]
        L += ["### Runs (every arm, every Δt)", "",
              "| run | Δt | Δt/h_RK3 | N | status | error at T rel l2 / scheme | CFL start / max | f-eq | f-eq per step "
              "(accepted attempts / rejected attempts / pieces / rest) | f | J·f | E⁻¹ actions | Krylov vectors | L refreshes | net calls (MACs) | wall s | "
              "fallbacks (fraction) | halvings / step | depth histogram | 60-pass caps | q attempts mean / median / max, "
              "> 1 | q pieces mean / median / max, > 1 | observed order |", "|" + "---|" * 23]
        for x in sorted([x for x in flat if x["case"] == cs], key=lambda x: (x["arm_id"], -float(x["dt"] or 0))):
            ns = sum(1 for s in steps if s["case"] == cs and s["arm_id"] == x["arm_id"] and s["N"] == x["N"])
            L.append("| %s | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s (%s / %s / %s / %s) | %s | %s | %s | %s | %s | %s "
                     "(%s) | %s | %s (%s) | %s | %s | %s | %s / %s / %s, %s | %s / %s / %s, %s | %s |" % (
                         _aw(x["arm_id"]), g(x["dt"], "%.4g"), g(x["dt_over_h_rk3"], "%.4g"), x["N"],
                         "completed" if x["completed"] else "BROKE: %s" % x["broke_reason"], g(x["err_T_rel_l2"]),
                         g(x["err_T_scheme_norm"]), g(x["acoustic_cfl_u0"]), g(x["acoustic_cfl_max"]),
                         g(x["feq"], "%.5g"), g(x.get("feq_per_step"), "%.4g"),
                         g(ratio(x.get("feq_steps_attempts_accepted"), ns), "%.4g"),
                         g(ratio(x.get("feq_steps_attempts_rejected"), ns), "%.4g"),
                         g(ratio(x.get("feq_steps_pieces"), ns), "%.4g"), g(ratio(x.get("feq_steps_rest"), ns), "%.4g"), x["n_f"], x["n_Jf"], x["n_Einv_actions"],
                         x["n_krylov"], x["n_Lrefresh"] if x["n_Lrefresh"] is not None else "-", x["n_net_calls"],
                         g(x["net_MACs"], "%.3e"), g(x["wall_single_s"]), x.get("fallback_steps", "-"),
                         g(x.get("fallback_frac"), "%.2f"), g(x.get("halvings_per_step"), "%.2f"),
                         x.get("depth_hist", "-"), x.get("caps", "-"), g(x.get("q_attempts_mean")),
                         g(x.get("q_attempts_median")), g(x.get("q_attempts_max")), g(x.get("q_attempts_frac_gt1"), "%.2f"),
                         g(x.get("q_pieces_mean")), g(x.get("q_pieces_median")), g(x.get("q_pieces_max")),
                         g(x.get("q_pieces_frac_gt1"), "%.2f"), g(x["observed_order_vs_next_smaller_dt"], "%.2f")))
        L += ["", "### Equal error at T (exact: two measured ARK3 runs, no interpolation) and equal Δt", "",
              "| arm run | Δt | error at T (rel l2 / scheme) | f-eq | ARK3 N* − 1: Δt, error, f-eq, wall | ARK3 N*: Δt, error "
              "(rel l2 / scheme), f-eq, wall | f-eq ratio arm ÷ ARK3 at equal error | wall ratio | ARK3 at equal Δt: "
              "error, f-eq | f-eq ratio at equal Δt | verdict |", "|" + "---|" * 11]
        for e in sorted([e for e in eq if e["case"] == cs], key=lambda e: (e["arm_id"], -float(e["dt"] or 0))):
            L.append("| %s | %s | %s / %s | %s | N %s: %s, %s, %s, %s | N %s: %s, %s / %s, %s, %s | %s | %s | %s, %s | %s | %s |"
                     % (_aw(e["arm_id"]), g(e["dt"], "%.4g"), g(e["e_arm"]), g(e["e_arm_scheme"]), g(e["feq_arm"], "%.5g"),
                        e["N_star_minus_1"], g(e["dt_N_star_minus_1"], "%.4g"), g(e["err_N_star_minus_1"]),
                        g(e["feq_N_star_minus_1"], "%.5g"), g(e["wall_N_star_minus_1"]), e["N_star"],
                        g(e["dt_N_star"], "%.4g"), g(e["err_N_star"]), g(e["err_N_star_scheme"]), g(e["feq_N_star"], "%.5g"),
                        g(e["wall_N_star"]), g(e["ratio_feq_equal_error"]), g(e["ratio_wall_equal_error"]),
                        ("breaks at this Δt" if e["ark3_equal_dt_completed"] is False else g(e["ark3_equal_dt_err"])),
                        g(e["feq_ark3_equal_dt"], "%.5g"), g(e["ratio_feq_equal_dt"]), e["verdict"]))
        L += ["", "### (a) ÷ (c) at equal Δt", "", "| Δt | f-eq (a) ÷ (c) | error (a) ÷ (c) | wall (a) ÷ (c) |",
              "|---|---|---|---|"]
        cc = {x["N"]: x for x in flat if x["case"] == cs and x["arm"] == "plain_halves"}
        for aid in sorted({x["arm_id"] for x in flat if x["case"] == cs and x["arm"] == "nn2_halves"}):
            aa = {x["N"]: x for x in flat if x["case"] == cs and x["arm_id"] == aid}
            L.append("| %s | | | |" % _aw(aid))
            for N in sorted(set(aa) & set(cc), reverse=True):
                L.append("| %s | %s | %s | %s |" % (g(aa[N]["dt"], "%.4g"), g(ratio(aa[N]["feq"], cc[N]["feq"])),
                                                    g(ratio(aa[N]["err_T_rel_l2"], cc[N]["err_T_rel_l2"])),
                                                    g(ratio(aa[N]["wall_single_s"], cc[N]["wall_single_s"]))))
        L += ["", "### Largest Δt that does not break", ""]
        for aid in sorted({x["arm_id"] for x in flat if x["case"] == cs}):
            ok = [x for x in flat if x["case"] == cs and x["arm_id"] == aid and x["completed"] and fin(x["dt"])]
            br = [x for x in flat if x["case"] == cs and x["arm_id"] == aid and not x["completed"]]
            L.append("- %s: %s%s" % (_aw(aid), ("Δt %.4g (%.4g·h_RK3)" % (max(ok, key=lambda x: x["dt"])["dt"], max(
                ok, key=lambda x: x["dt"])["dt_over_h_rk3"])) if ok else "none", ("; breaks at Δt %s" % ", ".join(
                    g(x["dt"], "%.4g") for x in sorted(br, key=lambda x: float(x["dt"] or 0)))) if br else ""))
        L += ["", "### q and CFL over the window (per run, by quarter of the window: median q_k of the attempts, "
              "fallback fraction, largest CFL)", "", "| run | Δt | quarter 1 | quarter 2 | quarter 3 | quarter 4 |",
              "|---|---|---|---|---|---|"]
        for x in sorted([x for x in flat if x["case"] == cs and x["arm_id"] != "ark3"],
                        key=lambda x: (x["arm_id"], -float(x["dt"] or 0))):
            ss = [s for s in steps if s["case"] == cs and s["arm_id"] == x["arm_id"] and s["N"] == x["N"]]
            cells = []
            for qi in range(4):
                part = ss[qi * len(ss) // 4:(qi + 1) * len(ss) // 4]
                med = MT.stats([s["q_attempts"]["median"] for s in part]).get("median")
                fb = ratio(sum(1 for s in part if s["fell_back"]), len(part))
                cf = [s["acoustic_cfl"] for s in part if fin(s["acoustic_cfl"])]
                cells.append("q %s, fallbacks %s, CFL %s" % (g(med), g(fb, "%.2f"), g(max(cf) if cf else None)))
            L.append("| %s | %s | %s |" % (_aw(x["arm_id"]), g(x["dt"], "%.4g"), " | ".join(cells)))
    L += ["", "## Provenance (json/%s/provenance/)" % CAMP, "", "| stage | repository modules loaded | outside the stamped "
          "tree | S5_EXPERIMENTS |", "|---|---|---|---|"]
    for p in sorted(glob.glob(os.path.join(out, "json", CAMP, "provenance", "*.json"))):
        pv = json.load(open(p, encoding="utf-8"))
        L.append("| %s | %s | %s | %s |" % (pv.get("what"), pv.get("n_modules"), len(pv.get("outside_tree") or []),
                                            pv.get("S5_EXPERIMENTS")))
    L += ["", "## RK3", "", "No new RK3 runs (spec 3). " + NOT_RECORDED[-1] + ".", "", "## Fields not recorded", ""]
    L += ["- " + x for x in NOT_RECORDED[:-1]]
    L += ["", "Raw csv (all columns): csv/hfa_runs.csv, csv/hfa_steps.csv, csv/hfa_passes.csv, csv/hfa_equal_error.csv. "
          "Start-phase and feature-build amounts appear there only."]
    p = os.path.join(out, "md", "HFA_RESULTS.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


def _aw(aid):
    """plain words (no internal names, no hashes on a canvas): the ruled weights = 'current', any other = 'retrained'"""
    base = aid.split("__w")[0]
    w = ARM_WORDS.get(base, base)
    if "__w" not in aid:
        return w
    return w + (", current weights" if H.NET_SHA.startswith(aid.split("__w")[1]) else ", retrained weights")


def plots(out, flat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = os.path.join(out, "png", CAMP)
    os.makedirs(d, exist_ok=True)
    caps = []
    for cs in sorted({x["case"] for x in flat}):
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        n = 0
        for aid in sorted({x["arm_id"] for x in flat if x["case"] == cs}):
            P = sorted([x for x in flat if x["case"] == cs and x["arm_id"] == aid and x["completed"] and
                        fin(x["err_T_rel_l2"]) and fin(x["feq"])], key=lambda x: x["err_T_rel_l2"])
            if not P:
                continue
            ax.loglog([x["err_T_rel_l2"] for x in P], [x["feq"] for x in P], "o-" if aid != "ark3" else "s:",
                      ms=4, label=_aw(aid))
            n += 1
        if not n:
            plt.close(fig)
            continue
        ax.set_xlabel("relative l2 error at T")
        ax.set_ylabel("cost (f-equivalents, whole run)")
        ax.set_title(CASE_WORDS.get(cs, cs))
        ax.legend(fontsize=8)
        fig.tight_layout()
        name = "cost_vs_error_%s.png" % cs
        fig.savefig(os.path.join(d, name), dpi=130)
        plt.close(fig)
        caps.append("%s: %s, window T − t0 = %d·h_RK3. Cost of the whole run (ledger counts × the L40S unit prices, "
                    "feature builds excluded) against the relative l2 error at T, raw units. Circles: the two Picard "
                    "arms with the halves fallback, one point per Δt that completed. Squares: every ARK3 run that "
                    "completed (equal-Δt runs and the exact equal-error search runs). Runs that broke are not drawn; "
                    "see md/HFA_RESULTS.md." % (name, CASE_WORDS.get(cs, cs), H.WINDOW))
    with open(os.path.join(d, "CAPTIONS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n\n".join(caps) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--old-fullt", default=None)
    ap.add_argument("--no-plots", action="store_true")
    return report(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
