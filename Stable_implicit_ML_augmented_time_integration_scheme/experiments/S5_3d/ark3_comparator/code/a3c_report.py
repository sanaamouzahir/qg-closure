"""a3c_report.py -- the report of the 3-D ARK3 comparator job (spec ARK3_COMPARATOR_3D_spec.md v2 section 2).  No jax.
Reads (READ only): this job's records, job 27564772's full-T rows + price tables (run_fullT3d), job 27483236's items +
price tables (run_highq), the fallback study's items (run_fb, only cells whose march record exists = finished).
Costing reused, never re-derived (L009): full-T rows by ft3d.cost_of (cost3d.cost_fields, the 1-D convention: f-eq with
feature builds and bookkeeping excluded, net forward at its arithmetic price); per-step items by c3d_report.price_set /
price_completed (the same convention, 27483236's price tables).  Equal error: c3d.cost_at_ladder (the 1-D cost_at rule:
log-log interpolation between measured runs, or the cheapest measured run meeting the error) INSIDE the measured error
range only; outside it the text "<method> not run at an error this large" (or "... this small"), never extrapolated.
Writes md/, csv/, png/ under <out>/{md,csv,png}/ark3_comparator_3d/."""
import csv
import glob
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code"), os.path.join(S5, "fallback_study", "code"),
           os.path.join(S5, "conduction_sweep", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import a3c as A  # noqa: E402
import c3d as C  # noqa: E402

CAMP = A.CAMPAIGN
ORDER_MARGINAL = 4.0           # ARK3 / RK3 are order 3: a local observed order > 4 = faster-than-truncation growth
UNITS = ("f", "wall")
WORDS = {"KHr_64": "Kelvin–Helmholtz 64³", "TGVL_64": "Taylor–Green 64³",
         "H1_64": "strong heater 64³", "Q1a_64": "weak heater 64³", "HOT_64": "hot conduction bump 64³",
         "TGV16": "Taylor–Green 16³ (laptop wiring)"}
METH = {"plain_picard": "plain Picard", "picard_inloop_nn2": "Picard + NN2", "rk3": "RK3", "ark3": "ARK3 (IMEX RK3)"}
NORMS = (("err_T_rel_l2", "relative l2"), ("err_T_scheme_norm", "scheme norm"))
CAP = {}
DT_OF = {}                     # cell -> dt (plot titles)


def fin(x):
    return A._fin(x)


def g(x, f="%.3g"):
    return (f % float(x)) if fin(x) else "-"


def ratio(a, b):
    return float(a) / float(b) if (fin(a) and fin(b) and float(b) > 0) else float("nan")


def eq_cost(ladder, target, label):
    """(cost or nan, how) at error `target` on a measured ladder [dict(dt, err, cost, stable)]: inside the measured error
    range of the stable runs = c3d.cost_at_ladder; outside it = '<label> not run at an error this large / small'"""
    if not fin(target) or float(target) <= 0:
        return float("nan"), "no finite error to match"
    st = [r for r in ladder if r.get("stable") and fin(r.get("err")) and float(r["err"]) > 0 and fin(r.get("cost"))
          and float(r["cost"]) > 0]
    if not st:
        return float("nan"), "%s has no stable run" % label
    es = [float(r["err"]) for r in st]
    if float(target) > max(es):
        return float("nan"), "%s not run at an error this large" % label
    if float(target) < min(es):
        return float("nan"), "%s not run at an error this small" % label
    v, how = C.cost_at_ladder(st, float(target))
    how = {"interp": "log-log interpolated between measured runs",
           "stability-limited": "cheapest measured run with an error at most this"}.get(how, how)
    return v, how


# ------------------------------------------------------------------------------------------------ part A rows
def read_cells(root, folder_glob):
    out = []
    for p in sorted(glob.glob(os.path.join(root, folder_glob, "*.json"))):
        if p.endswith((".error.json", ".attempts.json", ".tmp")):         # rows only (a rung attempt counter is not a row)
            continue
        r = json.load(open(p))
        r["_file"] = p
        out.append(r)
    return out


def _sum_key(row, *keys):
    from integrators.tools import cost3d as CO
    cnt = CO.counts_of(row)
    return sum(int(n) for (_c, k), n in cnt.items() if k in keys)


def ev_time(row):
    """error vs time summary (relative l2, every reference point of the cold run): the largest error and its time, the
    error at the first and the middle reference point, and e(T) / e(T/2 nearest)"""
    e = {int(k): float(v) for k, v in (row.get("errors_rel_l2") or {}).items() if fin(v)}
    if not e:
        return dict(ev_n=0)
    ks = sorted(e)
    h, t0 = float(row.get("h_rk3") or 0), float(row.get("T") or 0) - float(row.get("cend") or 0) * float(row.get("h_rk3") or 0)
    kmax = max(ks, key=lambda k: e[k])
    km = min(ks, key=lambda k: abs(k - ks[-1] / 2.0))
    return dict(ev_n=len(ks), ev_max=e[kmax], ev_t_max=t0 + kmax * h, ev_first=e[ks[0]], ev_t_first=t0 + ks[0] * h,
                ev_mid=e[km], ev_t_mid=t0 + km * h, ev_end_over_mid=ratio(e[ks[-1]], e[km]))


def fullt_rows(out, old_fullt):
    import ft3d as F
    rows = []
    for r in read_cells(os.path.join(old_fullt, "json", "cells"), "*"):
        r["source"] = "job 27564772"
        rows.append(r)
    for folder in ("ark3", "rk3_probe"):
        for r in read_cells(os.path.join(out, "json", CAMP, "fullt"), folder):
            r["source"] = "this job (%s)" % folder
            rows.append(r)
    price_root = os.path.join(old_fullt, "prices", C.CAMPAIGN)
    flat = []
    for r in rows:
        x = F.row_fields(r, price_root)
        ws = [float(w) for w in (r.get("walls_s") or []) if fin(w)]
        x.update(method=METH.get(r["arm"], r["arm"]), source=r["source"], case_words=WORDS.get(r["case"], r["case"]),
                 dt_over_h_rk3=r.get("M_effective", r.get("dt_over_h")), wall_min_s=min(ws) if ws else None,
                 wall_max_s=max(ws) if ws else None, wall_n=len(ws), shifted_solves=_sum_key(r, "solve_r", "solve_c"),
                 shifted_solves_real=_sum_key(r, "solve_r"), shifted_solves_complex=_sum_key(r, "solve_c"),
                 krylov_vectors=_sum_key(r, "gmres_it_r", "gmres_it_c"), raw_f=x.get("f_count"),
                 finite_end=r.get("finite_end"), status_cold=r.get("status_cold"), t_end=r.get("t_end"),
                 counts_identical_over_repeats=r.get("counts_identical_over_repeats"),
                 end_norm_identical_over_repeats=r.get("end_norm_identical_over_repeats"), dtype=r.get("dtype"))
        x.update(ev_time(r))
        flat.append(x)
    label_stability(flat)
    return flat


def label_stability(flat):
    """stable / marginal / unstable per row over the whole window: unstable = not s5_run 'stable' (status ok, finite end,
    error at T finite and <= 10); marginal = stable but its error grows faster than order ORDER_MARGINAL against the next
    smaller stable dt of the same (case, method) in either norm (order breakdown, the onset seen on RK3 Q1a at 3 h_RK3)"""
    by = {}
    for r in flat:
        by.setdefault((r["case"], r["arm"]), []).append(r)
    for g_ in by.values():
        g_.sort(key=lambda r: float(r["dt"] or 0))
        prev = None
        for r in g_:
            p = {}
            if not r.get("stable"):
                r["stability"] = "unstable"
                r["local_order_rel"] = r["local_order_scheme"] = None
                continue
            if prev is not None:
                for k, nm in (("err_T_rel_l2", "rel"), ("err_T_scheme_norm", "scheme")):
                    a, b = prev.get(k), r.get(k)
                    if fin(a) and fin(b) and float(a) > 0 and float(b) > 0 and float(r["dt"]) > float(prev["dt"]):
                        p[nm] = math.log(float(b) / float(a)) / math.log(float(r["dt"]) / float(prev["dt"]))
            r["local_order_rel"], r["local_order_scheme"] = p.get("rel"), p.get("scheme")
            r["stability"] = "marginal" if any(v > ORDER_MARGINAL for v in p.values()) else "stable"
            prev = r


def ladder_of(flat, case, arm, ekey, unit):
    out = []
    for r in flat:
        if r["case"] == case and r["arm"] == arm and r.get("cost_status") == "ok":
            out.append(dict(dt=float(r["dt"]), err=r.get(ekey), stable=r.get("stability") in ("stable", "marginal"),
                            cost=r.get("Cmeas") if unit == "f" else r.get("wall_s")))
    return out


def fullt_md(flat, ladders):
    L = ["# 3-D full-T: ARK3 against plain Picard, Picard + NN2 and RK3 -- every (case, dt, method)", "",
         "Same start states, same T, same references (RK3 h_RK3/4) and error norms as job 27564772 (its rows are read, "
         "not rerun). ARK3 = ARS(3,4,3), the heat Jacobian L(u_n) implicit and frozen over the step (3 real shifted "
         "solves per step on the same MG-GMRES heat solve as the scheme). Cost: f-equivalents (feature builds and "
         "bookkeeping excluded, net forward at the arithmetic price) with job 27564772's price tables (L40S); raw f = "
         "f evaluations; wall = median of the timed runs (min, max). Stability over the whole window: unstable = the "
         "run did not finish finite or its error at T > 10; marginal = finished, but its error grows faster than "
         "order %g against the next smaller dt (order breakdown); blow-up = the first non-finite state / the time the "
         "run stopped." % ORDER_MARGINAL, "", "## ARK3 ladders (pre-registered rungs; extension rule of spec 1A)", ""]
    for c in A.A_CASES:
        ld = ladders.get(c)
        if ld:
            L.append("- %s: fixed dt = %s; extension run %s; stop: %s; largest Picard error at T: %s (relative l2), %s "
                     "(scheme norm)." % (WORDS[c], ", ".join(g(m * ld["h_rk3"], "%.4g") for m in ld["fixed"]),
                                         ", ".join(g(m * ld["h_rk3"], "%.4g") for m in ld["extension_run"]) or "none",
                                         ld["stop"], g(ld["picard_max"]["rel_l2"]), g(ld["picard_max"]["scheme_norm"])))
        else:
            L.append("- %s: no ladder record (not run yet)." % WORDS[c])
    L += ["", "| case | method | dt | dt / h_RK3 | acoustic CFL | error at T (rel l2) | error at T (scheme norm) | "
          "largest error over time (at t) | e(T) / e(mid) | f-eq | raw f | shifted solves (real + complex) | Krylov "
          "vectors | wall s median (min, max) | stability | local order (rel, scheme) | blow-up | source |",
          "|" + "---|" * 18]
    for r in sorted(flat, key=lambda r: (A.A_CASES.index(r["case"]) if r["case"] in A.A_CASES else 99, r["arm"],
                                         float(r["dt"] or 0))):
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s (%s, %s) | %s | %s, %s | %s | %s |"
                 % (r["case_words"], r["method"], g(r["dt"], "%.4g"), g(r["dt_over_h_rk3"], "%.4g"),
                    g(r["acoustic_cfl_u0"]), g(r["err_T_rel_l2"]), g(r["err_T_scheme_norm"]), g(r.get("ev_max")),
                    g(r.get("ev_t_max"), "%.4g"), g(r.get("ev_end_over_mid")), g(r.get("Cmeas"), "%.4g"),
                    r.get("raw_f", "-"), r["shifted_solves"], r["krylov_vectors"], g(r["wall_s"]), g(r["wall_min_s"]),
                    g(r["wall_max_s"]), r["stability"], g(r.get("local_order_rel"), "%.2f"),
                    g(r.get("local_order_scheme"), "%.2f"), r.get("blowup") or "-", r["source"]))
    return L


def fullt_equal_md(flat):
    """per (case, dt): plain Picard / ARK3, Picard + NN2 / ARK3 at equal error; per ARK3 run: ARK3 / RK3; both norms,
    f-eq and wall"""
    L = ["# 3-D full-T: cost at equal error (per case and dt; never pooled)", "",
         "Ratio = the method's cost / ARK3's cost at the method's own error at T (ARK3's cost at that error by log-log "
         "interpolation between its measured stable runs, or its cheapest measured run with an error at most that; "
         "outside ARK3's measured error range: 'ARK3 not run at an error this large / small'; never extrapolated). Below "
         "1 = the method is cheaper than ARK3. ARK3 / RK3 the same way on RK3's runs (job 27564772's and this job's probe "
         "rungs). Marginal runs are used (flagged in the row table); unstable runs never.", ""]
    rows_csv = []
    for ekey, nm in NORMS:
        L += ["## Error norm: %s" % nm, "", "| case | method | dt | error at T | ARK3 cost f-eq (how) | method f-eq / "
              "ARK3 | ARK3 wall s (how) | method wall / ARK3 |", "|---|---|---|---|---|---|---|---|"]
        for c in A.A_CASES:
            ldf, ldw = ladder_of(flat, c, "ark3", ekey, "f"), ladder_of(flat, c, "ark3", ekey, "wall")
            for arm in ("plain_picard", "picard_inloop_nn2"):
                for r in sorted([x for x in flat if x["case"] == c and x["arm"] == arm], key=lambda x: float(x["dt"])):
                    vf, hf = eq_cost(ldf, r.get(ekey), "ARK3")
                    vw, hw = eq_cost(ldw, r.get(ekey), "ARK3")
                    rf, rw = ratio(r.get("Cmeas"), vf), ratio(r.get("wall_s"), vw)
                    L.append("| %s | %s | %s | %s | %s (%s) | %s | %s (%s) | %s |" % (
                        WORDS[c], METH[arm], g(r["dt"], "%.4g"), g(r.get(ekey)), g(vf, "%.4g"), hf, g(rf), g(vw), hw,
                        g(rw)))
                    rows_csv.append(dict(table="method_over_ark3", norm=nm, case=c, method=METH[arm], dt=r["dt"],
                                         error=r.get(ekey), method_f=r.get("Cmeas"), method_wall=r.get("wall_s"),
                                         ark3_f=vf, ark3_f_how=hf, ratio_f=rf, ark3_wall=vw, ark3_wall_how=hw, ratio_wall=rw))
        L += ["", "| case | ARK3 dt | ARK3 error at T | ARK3 f-eq | RK3 f-eq at that error (how) | ARK3 / RK3 f-eq | "
              "ARK3 wall | RK3 wall (how) | ARK3 / RK3 wall | ARK3 stability |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in A.A_CASES:
            ldf, ldw = ladder_of(flat, c, "rk3", ekey, "f"), ladder_of(flat, c, "rk3", ekey, "wall")
            for r in sorted([x for x in flat if x["case"] == c and x["arm"] == "ark3"], key=lambda x: float(x["dt"])):
                if r.get("stability") == "unstable":
                    L.append("| %s | %s | %s | %s | - | - | - | - | - | unstable (%s) |" % (
                        WORDS[c], g(r["dt"], "%.4g"), g(r.get(ekey)), g(r.get("Cmeas"), "%.4g"), r.get("blowup")))
                    continue
                vf, hf = eq_cost(ldf, r.get(ekey), "RK3")
                vw, hw = eq_cost(ldw, r.get(ekey), "RK3")
                L.append("| %s | %s | %s | %s | %s (%s) | %s | %s | %s (%s) | %s | %s |" % (
                    WORDS[c], g(r["dt"], "%.4g"), g(r.get(ekey)), g(r.get("Cmeas"), "%.4g"), g(vf, "%.4g"), hf,
                    g(ratio(r.get("Cmeas"), vf)), g(r.get("wall_s")), g(vw), hw, g(ratio(r.get("wall_s"), vw)),
                    r.get("stability")))
                rows_csv.append(dict(table="ark3_over_rk3", norm=nm, case=c, method="ARK3", dt=r["dt"], error=r.get(ekey),
                                     method_f=r.get("Cmeas"), method_wall=r.get("wall_s"), ark3_f=vf, ark3_f_how=hf,
                                     ratio_f=ratio(r.get("Cmeas"), vf), ark3_wall=vw, ark3_wall_how=hw,
                                     ratio_wall=ratio(r.get("wall_s"), vw)))
        L.append("")
    return L, rows_csv


# ------------------------------------------------------------------------------------------------ part B / C items
def _prices(old, it):
    import c3d_report as CR
    from integrators.tools import cost3d as CO
    root = os.path.join(old, "prices", C.CAMPAIGN)
    p = CO.find_table(root, it["case"], int(it["N"]), it.get("device"))
    return CO.load_prices(p)


def _spec(net, points):
    if not net or not net.get("name"):
        return {}
    return {"nn[%s]" % net["name"]: dict(macs_per_point=int(net["macs_per_point"]), tanh_per_point=int(net["tanh_per_point"]),
                                         points=int(points))}


def _items(root, sub, cell):
    out = {}
    for p in glob.glob(os.path.join(root, sub, "%s__step*.json" % C.cell_tag(cell))):
        if p.endswith(".failed.json"):
            continue
        it = C.load(p)
        out[int(it["step"])] = it
    return out


def _march_done(root, part, cell):
    p = os.path.join(root, "json", CAMP, part, "march", "%s.json" % C.cell_tag(cell))
    return C.load(p) if os.path.exists(p) else None


def perstep_tables(out, old, fb, cells, prices_for=None):
    """Part B: per (cell, step) -- every method's completed step as paid (27483236: plain Picard, Picard + NN2; the
    fallback study: NN2 in the sub-steps, finished cells only; this job part C: the same arm on all 8 cells), RK3 ladder
    (27483236's item) and the ARK3 ladder (this job), cost at equal error both norms, f-eq and wall"""
    import c3d_report as CR
    L = ["# Per step: ARK3 against the scheme's completed steps (8 high-q cells, every formula step of job 27483236)", "",
         "Every step from the SAME state u_n (the recorded march of job 27483236's Picard + NN2 run; pairing checked: "
         "time, reference error and the march state's error vs the stored ones). Errors vs u_ref = RK3 from u_n at "
         "h_RK3/4 over the step (both norms: scheme norm and raw l2 over all 5 N³ entries). ARK3 from u_n over the "
         "step with n_sub = %s equal sub-steps. Costs priced with job 27483236's price tables (L40S). Methods: plain "
         "Picard and Picard + NN2 = 27483236's completed steps as paid; NN2 in the sub-steps = the fallback study's "
         "(finished cells only) and this job's part C arm (2) (all 8 cells). Ratio = method / ARK3 at the method's own "
         "error; outside ARK3's measured range the text says so." % (", ".join(str(s) for s in A.B_SUBS)), ""]
    csvrows, plotpts = [], {}
    for cell in cells:
        march = _march_done(out, "perstep", cell)
        items = _items(os.path.join(out, "json", CAMP, "perstep"), "items", cell)
        L += ["## %s" % cell, ""]
        if not items:
            L += ["Not run yet (no per-step item).", ""]
            continue
        L.append("March record: %s; paired with 27483236: %s." % (
            "complete" if (march or {}).get("complete") else "INCOMPLETE / missing", (march or {}).get("paired_with_27483236")))
        DT_OF[cell] = next(iter(items.values()))["dt"]
        fbm = None
        if fb:
            pm = os.path.join(fb, "json", "fallback_study_3d", "march", "%s.json" % C.cell_tag(cell))
            fbm = C.load(pm) if os.path.exists(pm) else None
            if fbm is not None and (fbm.get("errors") or fbm.get("n_formula_completed") != fbm.get("n_formula_planned")):
                fbm = None                               # an unfinished / failed fallback-study cell is not read (L025)
        fbi = _items(os.path.join(fb, "json", "fallback_study_3d", "picard_nn2_substep_net"), "items", cell) if (
            fb and fbm) else {}
        ci = _items(os.path.join(out, "json", CAMP, "halves", "nn2_ramp_subnet"), "items", cell)
        L.append("Fallback study items for this cell: %s." % ("read (%d)" % len(fbi) if fbi else
                                                          ("cell not in the study or not finished" if fb else "not given")))
        L += ["", "| step | t_n | norm | method | error | f-eq | wall s | ARK3 f-eq at that error (how) | method / ARK3 "
              "f-eq | ARK3 wall (how) | method / ARK3 wall |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        tot = {}
        for i in sorted(items):
            bi = items[i]
            oi = A._load_old(old, cell, i)
            pr = prices_for(bi) if prices_for else _prices(old, bi)
            sp = _spec((oi or {}).get("net"), bi["points"])
            ark = []
            for r in bi["competitors"]:
                pz = CR.price_set(r["counts"], pr, {}, r.get("wall"))
                ark.append(dict(r, f=pz["f"], n_f=pz["n_f"]))
            rk = []
            for r in ((oi or {}).get("competitors") or []):
                if r.get("method") == "rk3":
                    pz = CR.price_set(r["counts"], pr, sp, r.get("wall"))
                    rk.append(dict(r, f=pz["f"]))
            meths = []
            if oi is not None:
                pc = CR.price_completed(oi, pr)
                for m, lab in (("picard", "plain Picard (as paid)"), ("picard_nn2", "Picard + NN2 (as paid)")):
                    x = pc.get(m) or {}
                    meths.append((lab, x.get("e_ref"), x.get("e_ref_raw"), (x.get("cost") or {}).get("f"),
                                  (x.get("cost") or {}).get("wall")))
            for src, lab in ((fbi, "NN2 in the sub-steps (fallback study)"), (ci, "NN2 in the sub-steps (this job, arm 2)")):
                x = src.get(i)
                if x:
                    c_ = x["completed"]
                    pz = CR.price_set(c_.get("counts") or {}, pr, _spec(x.get("net"), x["points"]), c_.get("wall"))
                    meths.append((lab, c_.get("e_ref"), c_.get("e_ref_raw"), pz["f"], c_.get("wall")))
            for nk, nm, ek in (("e_ref", "scheme norm", "err"), ("e_ref_raw", "raw l2", "err_raw")):
                for lab, e, er, f_, w_ in meths:
                    ee = e if nk == "e_ref" else er
                    ldf = [dict(dt=r["dt"], err=r[ek], cost=r["f"], stable=r["stable"]) for r in ark]
                    ldw = [dict(dt=r["dt"], err=r[ek], cost=r["wall"], stable=r["stable"]) for r in ark]
                    vf, hf = eq_cost(ldf, ee, "ARK3")
                    vw, hw = eq_cost(ldw, ee, "ARK3")
                    L.append("| %d | %s | %s | %s | %s | %s | %s | %s (%s) | %s | %s (%s) | %s |" % (
                        i, g(bi["t"], "%.6g"), nm, lab, g(ee), g(f_, "%.4g"), g(w_), g(vf, "%.4g"), hf, g(ratio(f_, vf)),
                        g(vw), hw, g(ratio(w_, vw))))
                    t = tot.setdefault((nm, lab), dict(n=0, m=0, mf=0.0, af=0.0, mw=0.0, aw=0.0))
                    t["n"] += 1
                    if fin(vf) and fin(f_) and fin(vw) and fin(w_):
                        t["m"] += 1
                        t["mf"] += float(f_)
                        t["af"] += vf
                        t["mw"] += float(w_)
                        t["aw"] += vw
                    csvrows.append(dict(part="B", cell=cell, step=i, t=bi["t"], dt=bi["dt"], norm=nm, method=lab,
                                        error=ee, method_f=f_, method_wall=w_, ark3_f=vf, ark3_f_how=hf, ratio_f=ratio(f_, vf),
                                        ark3_wall=vw, ark3_wall_how=hw, ratio_wall=ratio(w_, vw)))
                    if nk == "e_ref":
                        plotpts.setdefault(cell, {}).setdefault(lab, []).append((ee, f_))
                for r in ark:
                    vf, hf = eq_cost([dict(dt=x["dt"], err=x[ek], cost=x["f"], stable=x["stable"]) for x in rk], r[ek],
                                     "RK3")
                    vw, hw = eq_cost([dict(dt=x["dt"], err=x[ek], cost=x.get("wall"), stable=x["stable"]) for x in rk],
                                     r[ek], "RK3")
                    csvrows.append(dict(part="B", cell=cell, step=i, t=bi["t"], dt=bi["dt"], norm=nm,
                                        method="ARK3 n_sub %d" % r["n_sub"], error=r[ek], method_f=r["f"],
                                        method_wall=r.get("wall"), ark3_f=vf, ark3_f_how="RK3 at that error: " + hf,
                                        ratio_f=ratio(r["f"], vf), ark3_wall=vw, ark3_wall_how="RK3 at that error: " + hw,
                                        ratio_wall=ratio(r.get("wall"), vw), stable=r["stable"],
                                        stability=r.get("stability"), n_f=r["n_f"], sub_dt=r["dt"],
                                        dt_over_h_rk3=r.get("dt_over_h_rk3"), acoustic_cfl_u0=r.get("acoustic_cfl_u0"),
                                        shifted_solves=r.get("shifted_solves"), krylov_vectors=r.get("krylov_vectors"),
                                        wall_min=r.get("wall_min"), wall_max=r.get("wall_max"),
                                        wall_all=json.dumps(r.get("wall_all"))))
                    if nk == "e_ref":
                        plotpts.setdefault(cell, {}).setdefault("ARK3 (sub-step ladder)", []).append((r["err"], r["f"]))
                if nk == "e_ref":
                    for r in rk:
                        plotpts.setdefault(cell, {}).setdefault("RK3 (sub-step ladder)", []).append((r["err"], r["f"]))
        L += ["", "Per cell (sum over the steps where ARK3 was matched; never pooled across cells):", "",
              "| norm | method | steps matched / steps | method f-eq / ARK3 f-eq | method wall / ARK3 wall |",
              "|---|---|---|---|---|"]
        for (nm, lab), t in sorted(tot.items()):
            L.append("| %s | %s | %d / %d | %s | %s |" % (nm, lab, t["m"], t["n"], g(ratio(t["mf"], t["af"])),
                                                          g(ratio(t["mw"], t["aw"]))))
        L.append("")
    return L, csvrows, plotpts


def _ladders(items_b, oi, pr, i):
    """ARK3 (part B item of the same step) and RK3 (27483236's item) ladders per (norm key, unit)"""
    import c3d_report as CR
    out = {}
    for meth, rows in (("ARK3", (items_b.get(i) or {}).get("competitors") or []),
                       ("RK3", [r for r in ((oi or {}).get("competitors") or []) if r.get("method") == "rk3"])):
        for r in rows:
            q = CR.price_set(r["counts"], pr, {}, r.get("wall"))
            for ek in ("err", "err_raw"):
                for u, c in (("f", q["f"]), ("wall", r.get("wall"))):
                    out.setdefault((meth, ek, u), []).append(dict(dt=r["dt"], err=r.get(ek), cost=c, stable=r["stable"]))
    return out


def halves_tables(out, old, cells, prices_for=None):
    """Part C: per (cell, arm) (never pooled): every step's fallback / pieces / passes / q / rules / net / cost / error
    (a3c_metrics, one module), cost and error vs plain-ramp and vs arm (4), ARK3 / RK3 at equal error (f-eq and wall,
    scheme norm and raw l2), the S1 / S2 accept rule, the start diagnostic D; every step and every piece in the csv"""
    import a3c_metrics as MT
    import c3d_report as CR
    from integrators.scheme import rhem3 as R3
    L = ["# Halves fallback (Sanaa, 1 Nov): the fallback arms on the 8 high-q cells", "",
         "Every step replayed as paid from the SAME state and scheme state as job 27483236's recorded run. Arms: %s." % (
             "; ".join("%s = %s" % (k, v) for k, v in A.C_WORDS.items())), "",
         "Maps and rules. The full-step attempt solves the g7 three-step map under the g7 rules (rate > 1 rejects at once, "
         "slow passes 0.98 < rate <= 1, 60-pass cap; NN2 66884ca4 in the loop, gate q_Phi > 0.2). A rejected step is "
         "redone from u_n by pieces of the one-step member (Pade (2,3)): ramp = dt (1/16, 1/16, 1/8, 1/4, 1/2), halves = "
         "dt/2 + dt/2. Each piece is solved by today's sub-step solver; its rejection rule is the named choice "
         "'substep_1d' (rate > 0.9 after 3 L refreshes, 60 passes, a non-finite iterate, an inadmissible / non-finite end "
         "state, a solver exception); a rejected piece is split into two equal pieces (depth <= 4), the others untouched. "
         "With NN2 in the pieces the net follows the same gate as the full step (q_Phi > 0.2) on passes k >= 1. Piece "
         "starts: 'auto' (Taylor-2 if its second-order term is small, else the rational guess, u0 if inadmissible) except "
         "S1 (piece 1 from u_Q at the half point) and S2 (piece 2 from the 3-node Hermite), both guarded.", "",
         "Errors vs u_ref (RK3 from u_n at h_RK3/4) at the step end and at every piece end (its own reference from u_n to "
         "the piece end, same rule; its own error |h/4 - h/8| beside). Costs in f-equivalents with job 27483236's price "
         "tables (feature builds and bookkeeping excluded by the c3d step_total booking, the net forward at its arithmetic "
         "price; the excluded amount in its own column), raw f, wall (feature builds excluded). Cost ratios at each arm's "
         "OWN error (one dt per cell: no ladder to interpolate on) with the error ratio beside it.", ""]
    csvs, csvp, plotpts, accept = [], [], {}, {}
    for cell in cells:
        try:
            Lc, cs, cp, pp, acc = _halves_cell(out, old, cell, prices_for, MT, CR, R3)
        except Exception as ex:                          # noqa: BLE001  one cell's failure never loses the report
            Lc, cs, cp, pp, acc = ["## %s" % cell, "", "REPORT FAILED for this cell: %s: %s" % (type(ex).__name__, ex),
                                   ""], [], [], {}, {}
        L += Lc
        csvs += cs
        csvp += cp
        if pp:
            plotpts[cell] = pp
        accept[cell] = acc
    L += ["## S1 / S2 against arm (4): the pre-registered accept rule", "",
          "Accepted iff the paid cost (sum over the cell's steps, f-eq) falls in >= %d of the 8 cells with the step-end "
          "error unchanged (sum over the steps of e_ref, scheme norm, ratio <= %g). Killed = the guard fell back on more "
          "than %g of the pieces it applies to in a cell (later cells not run)." % (
              A.S_ACCEPT["cells"], A.S_ACCEPT["error_ratio"], A.S_KILL_FRAC), "",
          "| arm | cells where cost falls and error unchanged | cells measured | verdict |", "|---|---|---|---|"]
    for arm in A.S_ARMS:
        n_ok = sum(1 for c in cells if (accept.get(c) or {}).get(arm) is True)
        n_m = sum(1 for c in cells if (accept.get(c) or {}).get(arm) is not None)
        killed = os.path.exists(A.kill_path(out, arm))
        verdict = ("ACCEPTED" if n_ok >= A.S_ACCEPT["cells"] else
                   ("rejected" if (n_m == len(cells) or killed) else "not decidable yet (%d of %d cells measured)" % (
                       n_m, len(cells))))
        L.append("| %s | %d | %d | %s%s |" % (A.C_WORDS[arm], n_ok, n_m, verdict, " (killed by the guard rule)" if killed
                                              else ""))
    L.append("")
    return L, csvs, csvp, plotpts


def _halves_cell(out, old, cell, prices_for, MT, CR, R3, spec=None):
    """one cell of part C.  spec (the 3-D NN2 retrain's halves costing, 2 Nov; None = part C exactly as before):
    dict(dirs={arm: the folder holding its items/}, words={arm: words}, order=[arms], s_arms=(), perstep_out=root of
    the per-step ARK3 items) -- the arms read from several outputs (the retrain's own arms + part C's reused arms)"""
    march = _march_done(out, "halves", cell)
    L = ["## %s" % cell, ""]
    order = list(spec["order"]) if spec else list(A.C_ARMS)
    words = spec["words"] if spec else A.C_WORDS
    s_arms = tuple(spec.get("s_arms", ())) if spec else A.S_ARMS
    dirs = spec["dirs"] if spec else {arm: os.path.join(out, "json", CAMP, "halves", arm) for arm in order}
    arms = {arm: _items(dirs[arm], "items", cell) for arm in order}
    if not any(arms.values()):
        return L + ["Not run yet.", ""], [], [], {}, {}
    L.append("March record: %s; march paired with 27483236: %s; items not paired %s; without partner %s." % (
        "complete" if (march or {}).get("complete") else "INCOMPLETE / missing", (march or {}).get("paired_with_27483236"),
        (march or {}).get("n_items_not_paired"), (march or {}).get("n_items_without_partner")))
    bitems = _items(os.path.join((spec or {}).get("perstep_out") or out, "json", CAMP, "perstep"), "items", cell)
    steps = sorted(set().union(*[set(v) for v in arms.values()]))
    DT_OF[cell] = next(iter(next(v for v in arms.values() if v).values()))["dt"]
    agg, csvs, csvp, pp, acc = {}, [], [], {}, {}
    for arm, its in arms.items():
        for i in steps:
            it = its.get(i)
            if it is None:
                continue
            c_ = it["completed"]
            pr = prices_for(it) if prices_for else _prices(old, it)
            sp = _spec(it.get("net"), it["points"])
            pz = CR.price_set(c_.get("counts") or {}, pr, sp, c_.get("wall"))
            sm = MT.step_metrics(it)
            base = (arms["plain_ramp"].get(i) or {}).get("completed") or {}
            bit = arms["plain_ramp"].get(i) or {}       # review 2 Nov: each item priced with ITS OWN net's spec
            bpz = CR.price_set(base.get("counts") or {}, pr, _spec(bit.get("net"), it["points"]),
                               base.get("wall")) if base else None
            a4 = (arms["nn2_halves_subnet"].get(i) or {}).get("completed") or {}
            a4it = arms["nn2_halves_subnet"].get(i) or {}
            a4z = CR.price_set(a4.get("counts") or {}, pr, _spec(a4it.get("net"), it["points"]),
                               a4.get("wall")) if a4 else None
            lad = _ladders(bitems, A._load_old(old, cell, i), pr, i)
            eq = {}
            for meth in ("ARK3", "RK3"):
                for ek, nk in (("err", "e_ref"), ("err_raw", "e_ref_raw")):
                    for u in UNITS:
                        eq[(meth, ek, u)] = eq_cost(lad.get((meth, ek, u), []), c_.get(nk), meth)
            pcs = c_.get("pieces") or []
            halves_top = [p for p in pcs if p.get("depth") == 0 and p.get("schedule") == "halves"]
            a = agg.setdefault(arm, dict(n=0, nfb=0, f=0.0, w=0.0, bf=0.0, bw=0.0, er=[], nh=0, nhf=0, rules={}, arules={},
                                         npieces=0, nrej=0, eq={}, e=0.0, a4f=0.0, a4e=0.0, a4n=0))
            a["n"] += 1
            a["nfb"] += 1 if sm["fell_back"] else 0
            a["f"] += pz["f"] if fin(pz["f"]) else float("nan")
            a["w"] += float(c_.get("wall")) if fin(c_.get("wall")) else float("nan")
            a["e"] += float(c_.get("e_ref")) if fin(c_.get("e_ref")) else float("nan")
            if bpz:
                a["bf"] += bpz["f"]
                a["bw"] += float(base.get("wall")) if fin(base.get("wall")) else float("nan")
                a["er"].append(ratio(c_.get("e_ref"), base.get("e_ref")))
            if a4z:
                a["a4n"] += 1
                a["a4f"] += a4z["f"]
                a["a4e"] += float(a4.get("e_ref")) if fin(a4.get("e_ref")) else float("nan")
            a["nh"] += len(halves_top)
            a["nhf"] += sum(1 for p in halves_top if not p.get("ok"))
            a["npieces"] += len(pcs)
            for k, v in sm["piece_rules"].items():
                a["nrej"] += v
                a["rules"][k] = a["rules"].get(k, 0) + v
            if sm["attempt_reject_rule"]:
                a["arules"][sm["attempt_reject_rule"]] = a["arules"].get(sm["attempt_reject_rule"], 0) + 1
            for key, (v, _h) in eq.items():
                s_ = a["eq"].setdefault(key, [0, 0.0])
                if fin(v):
                    s_[0] += 1
                    s_[1] += v
            row = dict(cell=cell, case=it["case"], dt=it["dt"], dt_over_h_rk3=it.get("dt_over_h_rk3"),
                       acoustic_cfl_u0=it.get("acoustic_cfl_u0"), step=i, t=it["t"], arm=arm, arm_words=words[arm],
                       kind=c_.get("kind"), e_ref=c_.get("e_ref"), e_ref_raw=c_.get("e_ref_raw"),
                       reference_own_error=(it.get("reference") or {}).get("e_ref_own"), f=pz["f"], n_f=pz["n_f"],
                       wall=c_.get("wall"), wall_mean_min_max=json.dumps(c_.get("wall_mean_min_max")),
                       feat_excluded_f=pz.get("feat_excluded"), wall_feat_excluded=c_.get("wall_feat_excluded"),
                       nn_arith_f=pz.get("nn_arith"),
                       einv_actions=_ksum(c_.get("counts"), ("solve_r", "solve_c")),
                       krylov_vectors=_ksum(c_.get("counts"), ("gmres_it_r", "gmres_it_c")),
                       ratio_f_vs_plain_ramp=ratio(pz["f"], (bpz or {}).get("f")),
                       error_ratio_vs_plain_ramp=ratio(c_.get("e_ref"), base.get("e_ref")),
                       ratio_f_vs_arm4=ratio(pz["f"], (a4z or {}).get("f")),
                       error_ratio_vs_arm4=ratio(c_.get("e_ref"), a4.get("e_ref")),
                       paired=(it.get("pairing") or {}).get("paired"), replay_equals_recorded=c_.get("replay_equals_recorded"),
                       piece_reject=it.get("piece_reject"), piece_start=it.get("piece_start"))
            psum = sum(CR.price_set(C.step_total({"ledger": p.get("ledger") or {}}), pr, sp)["f"] for p in pcs)
            row.update(pieces_f_sum=psum, attempt_and_rest_f=pz["f"] - psum,
                       pieces_sum_check=bool(psum <= pz["f"] * (1 + 1e-9)))      # L003: the pieces are part of the step
            for k, v in sm.items():
                row["m_" + k] = json.dumps(v) if isinstance(v, (dict, list)) else v
            for (meth, ek, u), (v, h_) in eq.items():
                row["%s_%s_%s" % (meth, ek, u)] = v
                row["%s_%s_%s_how" % (meth, ek, u)] = h_
            csvs.append(row)
            pp.setdefault(words[arm], []).append((c_.get("e_ref"), pz["f"]))
            for p in pcs:
                q = CR.price_set(C.step_total({"ledger": p.get("ledger") or {}}), pr, sp, p.get("wall_s"))
                pm = MT.piece_metrics(p)
                dg = p.get("diag") or {}
                csvp.append(dict(cell=cell, step=i, arm=arm, index=p["index"], h=p["h"], h_over_dt=p["h_over_dt"],
                                 t0=p["t0"], t_end=p["t_end"], depth=p["depth"], npass=p["npass"],
                                 rates=json.dumps(p["rates"]), q=json.dumps(pm["q"]), q_plain=json.dumps(pm["q_plain"]),
                                 gate=json.dumps(p.get("gate")), q_stats=json.dumps(pm["q_stats"]),
                                 q_plain_stats=json.dumps(pm["q_plain_stats"]), n_net=p["n_net"],
                                 net_passes=json.dumps(p["net_passes"]), c_over_d=json.dumps(p.get("c_over_d")),
                                 n_refresh=p["n_refresh"], n_nonfinite_net=p.get("n_nonfinite"),
                                 stop_value=json.dumps(p.get("stop_value")), rejected=not p["ok"], rule=p.get("rule"),
                                 rule_words=p.get("rule_words"), rule_set=p.get("rule_set"), schedule=p.get("schedule"),
                                 map=p.get("map"), reason=p.get("reason"), start=json.dumps(p.get("start")),
                                 f=q["f"], n_f=q["n_f"], feat_excluded_f=q.get("feat_excluded"),
                                 bk_excluded_f=q.get("bk_excluded"), nn_arith_f=q.get("nn_arith"),
                                 einv_actions=_ksum(p.get("ledger"), ("solve_r", "solve_c")),
                                 krylov_vectors=_ksum(p.get("ledger"), ("gmres_it_r", "gmres_it_c")),
                                 wall=p.get("wall_s"), wall_with_features=p.get("wall_with_features_s"),
                                 wall_feat_excluded=p.get("wall_feat_excluded_s"), wall_all=json.dumps(p.get("wall_all_s")),
                                 e_ref_piece_end=p.get("e_ref"), e_ref_raw_piece_end=p.get("e_ref_raw"),
                                 reference_own_error_piece_end=p.get("e_ref_reference_own_error"),
                                 e_ref_step_end=p.get("e_ref_step_end"), e_ref_raw_step_end=p.get("e_ref_raw_step_end"),
                                 diag_status=dg.get("status"), diag_auto_branch=dg.get("auto_branch_recomputed"),
                                 diag_rho=json.dumps(dg.get("rho")), diag_rho_raw=json.dumps(dg.get("rho_raw")),
                                 diag_root=json.dumps(dg.get("root")),
                                 true_contraction=json.dumps(dg.get("true_contraction")),
                                 true_contraction_stats=json.dumps(pm["true_contraction_stats"])))
    L += ["| arm | steps | fell back | f-eq (sum) | wall s (sum) | f-eq / plain-ramp | wall / plain-ramp | error / "
          "plain-ramp per step: mean (min to max) | f-eq / arm (4) | error sum / arm (4) | top-level halves failed | "
          "pieces rejected / pieces (piece rules) | full-step attempt rejections (rule) | arm / ARK3 f-eq (steps matched) | "
          "arm / ARK3 wall | arm / RK3 f-eq | arm / RK3 wall |", "|" + "---|" * 17]
    for arm in order:
        a = agg.get(arm)
        if not a:
            killed = os.path.exists(A.kill_path(os.path.dirname(os.path.dirname(os.path.dirname(dirs[arm]))), arm))
            L.append("| %s | %s |%s" % (words[arm], "killed (guard rule)" if killed else "not run", " |" * 15))
            continue
        er = [x for x in a["er"] if fin(x)]

        def eqr(meth, u, ek="err"):
            n_, s_ = a["eq"].get((meth, ek, u), [0, 0.0])
            tot = a["f"] if u == "f" else a["w"]
            return "%s (%d of %d)" % (g(ratio(tot, s_)), n_, a["n"]) if n_ == a["n"] else "%d of %d steps matchable" % (
                n_, a["n"])
        L.append("| %s | %d | %d | %s | %s | %s | %s | %s (%s to %s) | %s | %s | %s | %d / %d (%s) | %s | %s | %s | %s | "
                 "%s |" % (
                     words[arm], a["n"], a["nfb"], g(a["f"], "%.5g"), g(a["w"]), g(ratio(a["f"], a["bf"])),
                     g(ratio(a["w"], a["bw"])), g(sum(er) / len(er)) if er else "-", g(min(er)) if er else "-",
                     g(max(er)) if er else "-", g(ratio(a["f"], a["a4f"])) if a["a4n"] == a["n"] else "-",
                     g(ratio(a["e"], a["a4e"])) if a["a4n"] == a["n"] else "-",
                     ("%d of %d" % (a["nhf"], a["nh"])) if a["nh"] else "n/a (no halves)", a["nrej"], a["npieces"],
                     ", ".join("%s %d" % (R3.PIECE_RULE_WORDS.get(k, k), v) for k, v in sorted(a["rules"].items(), key=str))
                     or "none", ", ".join("%s %d" % (k, v) for k, v in sorted(a["arules"].items())) or "none",
                     eqr("ARK3", "f"), eqr("ARK3", "wall"), eqr("RK3", "f"), eqr("RK3", "wall")))
        if arm in s_arms and a["a4n"] == a["n"] and a["n"]:
            acc[arm] = bool(a["f"] < a["a4f"] and ratio(a["e"], a["a4e"]) <= A.S_ACCEPT["error_ratio"])
    L += ["", "Per step and arm: the piece list (fractions of dt, converged pieces in time order), pieces failed, depth, "
          "passes (attempt / pieces), full-step rejection (rule, pass, last rate), q of the attempt and of the pieces "
          "(median / max / fraction > 1), net calls in the pieces, cost, error (scheme norm, raw l2).", "",
          "| step | arm | pieces | failed | depth | passes attempt / pieces | attempt rejected (rule, at pass, last rate) | "
          "q attempt med / max / >1 | q pieces med / max / >1 | net calls (pieces) | f-eq | wall s | e_ref | e_ref raw |",
          "|" + "---|" * 14]
    for r in csvs:
        qa, qp = json.loads(r["m_q_attempt"]), json.loads(r["m_q_pieces"])
        L.append("| %s | %s | %s | %s | %s | %s / %s | %s | %s / %s / %s | %s / %s / %s | %s | %s | %s | %s | %s |" % (
            r["step"], r["arm"], r["m_pieces"], r["m_n_pieces_failed"], r["m_depth_max"], r["m_passes_attempt"],
            r["m_passes_pieces"], ("%s, %s, %s" % (r["m_attempt_reject_rule"], r["m_attempt_rejected_at_pass"],
                                                   g(r["m_attempt_last_rate"]))) if r["m_fell_back"] else "accepted",
            g(qa["median"]), g(qa["max"]), g(qa["frac_gt1"]), g(qp["median"]), g(qp["max"]), g(qp["frac_gt1"]),
            r["m_net_calls_pieces"], g(r["f"], "%.4g"), g(r["wall"]), g(r["e_ref"]), g(r["e_ref_raw"])))
    qm = {arm: MT.q_map(list(its.values())) for arm, its in arms.items() if its}
    L += ["", "q_map of the cell per arm (median over the attempts of the median secant |d_k| / |d_(k-1)|): " +
          ", ".join("%s %s" % (arm, g(v)) for arm, v in qm.items()), ""]
    dps = [p for p in csvp if p["arm"] == "nn2_halves_subnet" and p.get("diag_status") == "ok"]
    if dps:
        keys = sorted({k for p in dps for k in (json.loads(p["diag_rho"]) or {})})
        L += ["Start diagnostic D (arm (4)'s pieces): rho = |start - u*| / |auto start - u*| (scheme norm) per candidate; "
              "the auto branch; the root by Newton-Krylov on the piece's one-step equation (measurement only, not priced).",
              "", "| step | piece (h/dt, depth) | auto branch | " + " | ".join("rho %s" % k for k in keys) +
              " | true contraction med / max |", "|" + "---|" * (len(keys) + 4)]
        for p in dps:
            rh = json.loads(p["diag_rho"]) or {}
            tc = json.loads(p["true_contraction_stats"])
            L.append("| %s | %s, %s | %s | %s | %s / %s |" % (p["step"], g(p["h_over_dt"]), p["depth"],
                                                             p.get("diag_auto_branch"),
                                                             " | ".join(g(rh.get(k)) for k in keys), g(tc["median"]),
                                                             g(tc["max"])))
        L.append("")
    return L, csvs, csvp, pp, acc


def _ksum(counts, keys):
    return int(sum(int(n) for k, n in (counts or {}).items() if str(k).split("|")[-1] in keys))


def cond_tables(out, cond_root, cells=None, prices_for=None, h_ratio_root=None):
    """the conduction-sweep cells: the sweep's Picard / Picard + NN2 rows (READ only) and this job's ARK3 / RK3 rows,
    every row priced by cond3d_report.price with the sweep's own price table of the cell (one currency), equal error in
    both of the sweep's norms (scheme norm, raw l2), f-eq and wall; dt / h_RK3 in the shared (full-T) definition with the
    sweep's own beside it (a3c_hunits)"""
    import cond3d as CD
    import cond3d_report as CR3
    import a3c_hunits as HU
    from integrators.tools import cost3d as CO
    cells = cells or A.COND_CELLS
    hr, rdet = HU.ratio_cond3d_over_fullT(h_ratio_root or cond_root)
    L = ["# Conduction-sweep cells: ARK3 and RK3 against plain Picard and Picard + NN2 (per cell and dt; never pooled)", "",
         "Cells TGV kappa0 x 4, TGV kappa0 x 16, KH kappa0 x 16 of the conduction sweep (job 27590366 part 2, "
         "run_20261101; its stored u(t0), reference RK3 at h/4 and Picard / NN2 rows, read only). Errors: the sweep's "
         "scheme norm and raw l2 over all 5 N^3 entries at the window end. Costs: the sweep's price table of the cell (L40S), "
         "cond3d_report.price (feature builds and bookkeeping excluded, net forward at its arithmetic price); wall = median "
         "of the timed runs. dt / h_RK3: the SHARED definition (the full-T / c3d one) = dt / h_cond3d x %.4f (measured at "
         "kappa0 x 1: KH %.4f, TGV %.4f; a3c_hunits); the sweep's own dt / h_cond3d beside it. RK3 rungs 0.5 - 1.0 x "
         "h_cond3d; ARK3 from 1 x h_cond3d to beyond the largest Picard dt." % (hr, rdet["KH"]["ratio"],
                                                                                rdet["TGV"]["ratio"]), ""]
    csvrows = []
    for cell in cells:
        L += ["## %s" % cell, ""]
        try:
            prep = CD.load(CD.jpath(cond_root, cell, "prep.json"))
            pin = CD.load(CD.jpath(cond_root, cell, "prices.json"))
            if prices_for:
                pr = prices_for(cell)
            else:
                tab = pin["table"]
                if not os.path.exists(tab):              # the table path as stored on ORCD; else under cond_root
                    tab = os.path.join(cond_root, "prices", CD.CAMPAIGN, "cond_%s" % CD.tag(cell), "N%d" % int(prep["N"]),
                                       "csv", os.path.basename(tab))
                pr = CO.load_prices(tab)
            rows = []
            srep = {}                                    # the sweep's own report rows: its wall convention and f-eq
            pj = os.path.join(cond_root, "json", CD.CAMPAIGN, "report.json")
            if os.path.exists(pj):
                for x in (json.load(open(pj)).get("rows") or []):
                    if x.get("cell") == cell:
                        srep[(x.get("arm"), round(float(x.get("dt") or 0), 15))] = x
            for r in A.cond_picard(cond_root, cell):
                sx = srep.get((r["arm"], round(float(r["dt"]), 15))) or {}
                rows.append(dict(method={"picard": "plain Picard", "nn2": "Picard + NN2"}.get(r["arm"], r["arm"]),
                                 dt=float(r["dt"]), err=r["err"], err_raw=r["err_raw"], stable=True,
                                 wall=sx.get("wall", r.get("wall")), f_sweep=sx.get("f"), counts=r["counts"],
                                 spec=CR3.nn_specs(r), acfl=r.get("acfl"), source="conduction sweep",
                                 fallbacks=r.get("n_fallback")))
            for meth in ("ark3", "rk3"):
                for p in sorted(glob.glob(os.path.join(out, "json", CAMP, "cond", meth, "%s_dt*.json" % CD.tag(cell)))):
                    if p.endswith((".error.json", ".attempts.json")):
                        continue
                    r = json.load(open(p))
                    rows.append(dict(method={"ark3": "ARK3", "rk3": "RK3"}[meth], dt=float(r["dt"]), err=r.get("err"),
                                     err_raw=r.get("err_raw"), stable=bool(r.get("stable")), wall=r.get("wall"),
                                     counts=r["counts"], spec={}, acfl=r.get("acoustic_cfl_u0"), source="this job",
                                     blowup=r.get("blowup"), walls=r.get("walls")))
            h = float(prep["h_rk3"])
            for r in rows:
                q = CR3.price(r["counts"], pr, r["spec"], r.get("wall"))
                r.update(f=q["f"], n_f=q["n_f"], dt_over_h_rk3=HU.dt_over_h_fullT(r["dt"], h, "cond3d", hr),
                         dt_over_h_cond3d=r["dt"] / h)
                if fin(r.get("f_sweep")):                # L003: this pricing = the sweep's own report, same rows
                    r["f_equals_sweep_report"] = bool(abs(r["f"] - float(r["f_sweep"])) <= 1e-9 * max(1.0, r["f"]))
                    if not r["f_equals_sweep_report"]:
                        L.append("CHECK FAILED: %s dt %s f-eq %s vs the sweep's %s" % (r["method"], r["dt"], r["f"],
                                                                                     r["f_sweep"]))
            lad = {(m, ek, u): [dict(dt=r["dt"], err=r[ek], cost=(r["f"] if u == "f" else r.get("wall")),
                                     stable=r["stable"]) for r in rows if r["method"] == m]
                   for m in ("ARK3", "RK3") for ek in ("err", "err_raw") for u in UNITS}
            L += ["| method | dt | dt / h_RK3 (shared) | dt / h_RK3 (sweep) | acoustic CFL | error (scheme) | error (raw l2) "
                  "| f-eq | wall s | stable | ARK3 f-eq at that error, scheme norm (how) | method / ARK3 f-eq | method / "
                  "ARK3 wall | method / ARK3 f-eq, raw l2 | ARK3 / RK3 f-eq (scheme) | ARK3 / RK3 wall |",
                  "|" + "---|" * 16]
            for r in sorted(rows, key=lambda r: (r["method"], r["dt"])):
                x = dict(cell=cell, **{k: v for k, v in r.items() if k not in ("counts", "spec")})
                if r["method"] in ("plain Picard", "Picard + NN2"):
                    for ek in ("err", "err_raw"):
                        for u in UNITS:
                            v, how = eq_cost(lad[("ARK3", ek, u)], r[ek], "ARK3")
                            x["ark3_%s_%s" % (ek, u)], x["ark3_%s_%s_how" % (ek, u)] = v, how
                            x["ratio_%s_%s" % (ek, u)] = ratio(r["f"] if u == "f" else r.get("wall"), v)
                if r["method"] == "ARK3" and r["stable"]:
                    for ek in ("err", "err_raw"):
                        for u in UNITS:
                            v, how = eq_cost(lad[("RK3", ek, u)], r[ek], "RK3")
                            x["rk3_%s_%s" % (ek, u)], x["rk3_%s_%s_how" % (ek, u)] = v, how
                            x["ark3_over_rk3_%s_%s" % (ek, u)] = ratio(r["f"] if u == "f" else r.get("wall"), v)
                csvrows.append(x)
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    r["method"], g(r["dt"], "%.4g"), g(r["dt_over_h_rk3"], "%.4g"), g(r["dt_over_h_cond3d"], "%.4g"),
                    g(r.get("acfl")), g(r["err"]), g(r["err_raw"]), g(r["f"], "%.4g"), g(r.get("wall")),
                    "yes" if r["stable"] else "no (%s)" % r.get("blowup"),
                    ("%s (%s)" % (g(x.get("ark3_err_f"), "%.4g"), x.get("ark3_err_f_how"))) if "ark3_err_f" in x else "-",
                    g(x.get("ratio_err_f")), g(x.get("ratio_err_wall")), g(x.get("ratio_err_raw_f")),
                    g(x.get("ark3_over_rk3_err_f")), g(x.get("ark3_over_rk3_err_wall"))))
            L.append("")
        except Exception as ex:                          # noqa: BLE001  one cell's failure never loses the report
            L += ["REPORT FAILED for this cell: %s: %s" % (type(ex).__name__, str(ex)[:300]), ""]
    return L, csvrows


# ------------------------------------------------------------------------------------------------ plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path, caption):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    _plt().close(fig)
    CAP.setdefault(os.path.dirname(path), []).append((os.path.basename(path), caption))


def plots(out, flat, ppB, ppC):
    plt = _plt()
    root = os.path.join(out, "png", CAMP)
    sty = {"plain_picard": dict(c="#1f77b4", m="o"), "picard_inloop_nn2": dict(c="#d62728", m="s"),
           "rk3": dict(c="#2ca02c", m="^"), "ark3": dict(c="#8a2be2", m="v")}
    n = 0
    for c in A.A_CASES:
        rows = [r for r in flat if r["case"] == c]
        if not rows:
            continue
        for kind, (xk, xl) in (("fullT_cost_vs_error", ("err_T_rel_l2", "error at T (relative l2)")),
                               ("fullT_error_vs_dt", ("dt", "Δt"))):
            fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
            for ax, (yk, yl) in zip(axs, (("Cmeas", "cost (f-equivalents)"), ("wall_s", "wall (s)")) if kind ==
                                    "fullT_cost_vs_error" else (("err_T_rel_l2", "error at T (relative l2)"),
                                                                 ("err_T_scheme_norm", "error at T (scheme norm)"))):
                for arm, s in sty.items():
                    pts = sorted([(float(r[xk]), float(r[yk]), r["stability"]) for r in rows if r["arm"] == arm and
                                  fin(r.get(xk)) and fin(r.get(yk)) and float(r[xk]) > 0 and float(r[yk]) > 0 and
                                  r.get("stability") != "unstable"])
                    if not pts:
                        continue
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=s["c"], lw=1, label=METH[arm])
                    for p in pts:
                        ax.plot(p[0], p[1], s["m"], color=s["c"], mfc="none" if p[2] == "marginal" else s["c"])
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel(xl)
                ax.set_ylabel(yl)
                ax.grid(True, which="both", alpha=0.3)
            axs[0].legend(fontsize=8)
            fig.suptitle("%s: %s" % (WORDS[c], "cost against error at T" if kind == "fullT_cost_vs_error" else
                                     "error at T against Δt"))
            fig.tight_layout()
            _save(fig, os.path.join(root, kind, "%s.png" % c),
                  "%s, full window, same start / T / reference as the full-T job. %s Methods: plain Picard, Picard + NN2, "
                  "RK3, ARK3 (IMEX RK3, heat Jacobian implicit). Filled marker = stable over the window, hollow = "
                  "marginal (order breakdown); unstable runs not drawn (listed in the row table). Raw units." % (
                      WORDS[c], "Left: f-equivalents, right: wall seconds, against the relative l2 error at T." if
                      kind == "fullT_cost_vs_error" else "Left: relative l2, right: scheme norm, against Δt."))
            n += 1
    cols = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#2ca02c", "#8a2be2", "#17becf"]
    for kind, pp, what in (("perstep_cost_vs_error", ppB, "every formula step: each method's completed step and the "
                            "ARK3 / RK3 sub-step ladders from the same u_n"),
                           ("halves_cost_vs_error", ppC, "every formula step: each arm's completed step as paid")):
        for cell, d in sorted(pp.items()):
            fig, ax = plt.subplots(figsize=(7.5, 5.2))
            for j, (lab, pts) in enumerate(sorted(d.items())):
                pts = [(float(e), float(f)) for e, f in pts if fin(e) and fin(f) and float(e) > 0 and float(f) > 0]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=4, color=cols[j % len(cols)], label=lab,
                            alpha=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("error of the step vs the reference (scheme norm)")
            ax.set_ylabel("cost of the step (f-equivalents)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=7)
            _k, case, M = C.parse_cell(cell)
            ax.set_title("%s, Δt = %s: one step from the same state" % (WORDS.get(case, case),
                                                                         g(DT_OF.get(cell), "%.4g")))
            fig.tight_layout()
            _save(fig, os.path.join(root, kind, "%s.png" % C.cell_tag(cell)),
                  "%s, cell %s (Δt = M h_RK3 with M %s of the high-q list): %s. Error vs u_ref = RK3 from u_n at "
                  "h_RK3/4, scheme norm; cost in f-equivalents (27483236's price tables). Raw units." % (
                      WORDS.get(case, case), cell, M, what))
            n += 1
    for d, items in CAP.items():
        with open(os.path.join(d, "CAPTIONS.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# Captions\n\n" + "\n\n".join("## %s\n%s" % (f, c) for f, c in items) + "\n")
    return n


# ------------------------------------------------------------------------------------------------ report
NOT_RECORDED = [
    "ARK3 full-T: per-step wall (one wall per whole run: median of the timed runs, min and max); the error only at the "
    "case's reference points (every 50-ish h_RK3 as stored), not at every step.",
    "ARK3 per step (part B): no per-sub-step error (only the error of the ladder rung at the step end); wall = whole rung, "
    "1 warm-up + median of 3.",
    "RK3 per step: read from job 27483236's items (not rerun).",
    "Part C piece walls: device-synchronised per piece inside the timed replays (median of 3); the step wall comes from "
    "the same replays (piece syncs included, one extra block per piece). Feature builds excluded as for the step.",
    "Part C piece errors: each piece end against its own reference from u_n (c3d.reference rule over [t_n, piece end]); "
    "a rejected piece has no end state (no error).",
    "Part C: the cost of the rejected full-step attempt is in the step total, not in any piece (pieces = the solves of "
    "the fallback only).",
    "Newton: not in this job (job 27483236's numbers stand).",
    "Part C true contraction e_(k+1) / e_k vs a Newton root: arm (4) only (its pieces' roots are computed by the start "
    "diagnostic D); no root for the other arms' pieces nor for the full-step attempts (cost: one Newton-Krylov per piece).",
    "Part C full-step attempt q series: the per-pass q_D / |d| of the REJECTED attempt of a fallback step are recorded "
    "(rhem3 attempt_rates / attempt_du); an attempt-0 accepted step's pass series comes from rec['g7'] attempts.",
    "Part C L refreshes of the full-step attempt: only the refresh points (attempt_Lrefresh_at), no separate count.",
    "Part B ARK3 rows: 'marginal' is not assessed per step (a one-step ladder from u_n has no long-window growth); "
    "stable / unstable only.",
    "Part B / C acoustic CFL: at u_0 of the cell (s5_run rule), scaled by the sub-step for the ARK3 rungs.",
]


def report(out, old_fullt, old, fb, prices_for=None, plots_on=True, cond_root=None, cond_cells=None,
           cond_prices_for=None, cond_h_ratio_root=None):
    md = os.path.join(out, "md", CAMP)
    cd = os.path.join(out, "csv", CAMP)
    os.makedirs(md, exist_ok=True)
    os.makedirs(cd, exist_ok=True)
    rc = 0
    flat, ladders = [], {}
    for p in glob.glob(os.path.join(out, "json", CAMP, "fullt", "ladders", "*.json")):
        x = json.load(open(p))
        ladders[x["case"]] = x
    if old_fullt:
        flat = fullt_rows(out, old_fullt)
        with open(os.path.join(md, "FULLT_ROWS.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(fullt_md(flat, ladders)) + "\n")
        E, erows = fullt_equal_md(flat)
        with open(os.path.join(md, "FULLT_EQUAL_ERROR.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(E) + "\n")
        keys = sorted({k for r in flat for k in r})
        with open(os.path.join(cd, "FULLT_ALLCOLUMNS.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in flat:
                w.writerow({k: r.get(k) for k in keys})
        _wcsv(os.path.join(cd, "FULLT_EQUAL_ERROR.csv"), erows)
        bad = [r for r in flat if r.get("cost_status") != "ok"]
        if bad:
            rc = 1
    cells = list(A.B_CELLS)
    ppB, ppC = {}, {}
    if old:
        try:
            B, brows, ppB = perstep_tables(out, old, fb, cells, prices_for)
        except Exception as ex:                          # noqa: BLE001  part B's report failing never loses C
            B, brows, ppB, rc = ["# Per step: REPORT FAILED: %s: %s" % (type(ex).__name__, ex)], [], {}, 1
        with open(os.path.join(md, "PERSTEP_EQUAL_ERROR.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(B) + "\n")
        _wcsv(os.path.join(cd, "PERSTEP_ALLCOLUMNS.csv"), brows)
        H, hs, hp, ppC = halves_tables(out, old, cells, prices_for)
        with open(os.path.join(md, "HALVES.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(H) + "\n")
        _wcsv(os.path.join(cd, "HALVES_STEPS.csv"), hs)
        if any(r.get("pieces_sum_check") is False for r in hs):
            print("== a3c report: a step whose pieces cost more than the step (L003 sum check FAILED)")
            rc = 1
        _wcsv(os.path.join(cd, "HALVES_PIECES.csv"), hp)
    if cond_root:
        try:
            K, krows = cond_tables(out, cond_root, cond_cells, cond_prices_for, cond_h_ratio_root)
        except Exception as ex:                          # noqa: BLE001
            K, krows, rc = ["# Conduction cells: REPORT FAILED: %s: %s" % (type(ex).__name__, ex)], [], 1
        with open(os.path.join(md, "COND_EQUAL_ERROR.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(K) + "\n")
        _wcsv(os.path.join(cd, "COND_ALLCOLUMNS.csv"), krows)
    with open(os.path.join(md, "COMPLETENESS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(completeness(out, ladders)) + "\n")
    with open(os.path.join(cd, "NOT_RECORDED.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Fields not recorded\n\n" + "\n".join("- " + x for x in NOT_RECORDED) + "\n")
    nfig = plots(out, flat, ppB, ppC) if plots_on else 0
    print("== a3c report: %d full-T rows, %d figures, rc %d" % (len(flat), nfig, rc))
    return rc


def completeness(out, ladders):
    """per part and cell / case: finished (the end-of-run stamps: march record complete, ladder record complete) or not
    (L025: a partial run is labelled, never read as finished)"""
    L = ["# Completeness of this job's parts (end-of-run stamps)", "", "| part | cell / case | state |", "|---|---|---|"]
    for part in ("halves", "perstep"):
        for cell in A.B_CELLS:
            m = _march_done(out, part, cell)
            L.append("| %s | %s | %s |" % ({"halves": "C", "perstep": "B"}[part], cell, "not started" if m is None else (
                "complete" if m.get("complete") else "INCOMPLETE (errors %d, items not paired %s, without partner %s)" % (
                    len(m.get("errors") or []), m.get("n_items_not_paired"), m.get("n_items_without_partner")))))
    for c in A.A_CASES:
        ld = ladders.get(c)
        L.append("| A | %s | %s |" % (c, "not started" if ld is None else ("complete; bracketed %s" % json.dumps(
            {k: v.get("bracketed") for k, v in (ld.get("bracketed") or {}).items()}) if ld.get("complete") else
            "INCOMPLETE")))
    for c in A.RK3_PROBE:
        n = len(glob.glob(os.path.join(out, "json", CAMP, "fullt", "rk3_probe", "%s_M*[0-9].json" % c)))
        L.append("| B (RK3 probe) | %s | %d of %d rungs |" % (c, n, len(A.RK3_PROBE[c])))
    for arm in A.S_ARMS:
        if os.path.exists(A.kill_path(out, arm)):
            L.append("| C | arm %s | KILLED by the guard rule (%s) |" % (arm, json.dumps(C.load(A.kill_path(out, arm)))))
    if os.path.exists(os.path.join(out, "STOPPED_RESTART_CAP.txt")):
        L.append("| job | - | STOPPED at the restart cap |")
    return L


def _wcsv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys or ["empty"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
