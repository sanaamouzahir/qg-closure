"""fbs_report.py -- tables, csv and plots of the 3-D fallback study (spec experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md
v1 sections 2 and 4).  No jax.  Pricing, Newton and RK3 are REUSED from the cost study (never re-implemented):
c3d_report.load_prices / price_set / price_item / analyse, breakeven_core.cost_at_error, c3d.cost_at_ladder, all applied to
job 27483236's items (OLD_OUT) for Newton and RK3, and price_set to this job's three arms.

Outputs (folder rule <what>/<campaign>/<sub>):
  md/fallback_study_3d/FALLBACK_STUDY_3D.md   per (case, dt): every arm's paid cost (f-equivalents, raw f, plain wall),
                                              error vs the same reference, passes per step and per sub-step, fallback
                                              fraction, rejections and reasons, switch-A counts; ratios vs plain Picard,
                                              Picard + NN2, Newton and RK3; the per-step tables; the consistency checks
  csv/fallback_study_3d/steps.csv             one row per (cell, arm, step)
  png/fallback_study_3d/<kind>/<cell>.png + png/fallback_study_3d/CAPTIONS.md
Canvases: titles, axis labels, legends and ticks only (no annotation); every number is in the tables and captions."""
import csv
import math
import os
import sys
from collections import Counter

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "cost_like_1d", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import breakeven_core as BC  # noqa: E402
import c3d as C  # noqa: E402
import c3d_report as RP  # noqa: E402
import fbs  # noqa: E402

UNITS = ("f", "n_f", "wall")
UNIT_WORDS = {"f": "f-equivalents", "n_f": "raw f count", "wall": "plain wall (s)"}
KINDS = ("cost_per_step", "error_vs_reference", "substep_passes")
STY = {"plain_picard": dict(color="#444444", marker="o"), "picard_nn2": dict(color="#1f6fd1", marker="s"),
       "picard_nn2_substep_net": dict(color="#c05a00", marker="^")}


def fin(x):
    return C._fin(x)


def fvals(xs):
    return [float(x) for x in xs if fin(x)]


def fmean(xs):
    v = fvals(xs)
    return sum(v) / len(v) if v else float("nan")


def frange(xs):
    """(min, max) over the finite values (L016), (nan, nan) when none"""
    v = fvals(xs)
    return (min(v), max(v)) if v else (float("nan"), float("nan"))


def g(x, n=3):
    return ("%." + str(n) + "g") % x if fin(x) else "n/a"


def e3(x):
    return "%.3e" % x if fin(x) else "n/a"


def title_words(it):
    return "%s, " % str(it.get("words", it.get("case"))).split(" (")[0].replace("^3", "³") + \
           "Δt %.3e" % float(it["dt"])


# ------------------------------------------------------------------------------------------------ collect + price
def collect(out, old, prices_for=None):
    """{cell: dict(march, arms {arm: [item...]}, old {i: old item})}; every arm item priced (it['priced'] = {f, n_f, wall})"""
    root = os.path.join(out, "json", fbs.CAMPAIGN)
    cells = {}
    md = os.path.join(root, "march")
    for fn in sorted(os.listdir(md)) if os.path.isdir(md) else []:
        if not fn.endswith(".json"):
            continue
        m = C.load(os.path.join(md, fn))
        cell = m["cell"]
        rec = dict(march=m, arms={}, old={}, failed=[])
        for arm in fbs.ARMS:
            d = os.path.join(root, arm, "items")
            its = []
            tag = C.cell_tag(cell) + "__step"
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if not f.startswith(tag):
                    continue
                if f.endswith(".failed.json"):
                    if not os.path.exists(os.path.join(d, f[:-len(".failed.json")])):   # a later success supersedes it
                        rec["failed"].append((arm, f))
                    continue
                if not f.endswith(".json"):                  # a preempted dump's .tmp.<pid>, a superseded failure
                    continue
                it = C.load(os.path.join(d, f))
                prices = prices_for(it) if prices_for else RP.load_prices(old, it)[0]
                cmp_ = it["completed"]
                it["priced"] = (RP.price_set(cmp_["counts"], prices, RP.nn_specs(it), cmp_.get("wall"))
                                if cmp_.get("kind") != "never_completed" else dict(f=float("nan"), n_f=float("nan"),
                                                                                  wall=float("nan")))
                its.append(it)
            rec["arms"][arm] = sorted(its, key=lambda x: int(x["step"]))
        steps = sorted({int(x["step"]) for v in rec["arms"].values() for x in v})
        for i in steps:
            oi = fbs.old_item(old, cell, i)
            if oi is not None:
                prices = prices_for(oi) if prices_for else RP.load_prices(old, oi)[0]
                pc = RP.price_item(oi, prices)
                oi["_pc"] = pc
                oi["_an"] = RP.analyse(oi, pc)
                rec["old"][i] = oi
        cells[cell] = rec
    return cells


def newton_rk3_at(oi, level):
    """Newton and RK3 of job 27483236's item at the error level `level` (vs u_ref), per unit -- the cost study's rules:
    Newton = the least cumulative cost (c_N0 + overhead + iterations, c3d_report.analyse) at which its iterate's e_ref <=
    level (breakeven_core.cost_at_error); RK3 = c3d.cost_at_ladder on its ladder.  Also Newton as paid (to tolerance) and
    Newton at ITS lowest e_ref (c3d_report.equal_error_ref's second level): the fallback states are usually more accurate
    than Newton's root, so Newton rarely reaches the arm's level; at Newton's own lowest level the arm qualifies when its
    error is at or below it (newton_best_ok)."""
    out = {u: dict(newton_paid=float("nan"), newton_at=float("nan"), rk3_at=float("nan"), rk3_how=None,
                   newton_best=float("nan"), newton_best_e=float("nan"), newton_best_ok=False) for u in UNITS}
    if oi is None or not fin(level):
        return out
    pc, an = oi["_pc"], oi.get("_an")
    nwp = ((pc.get("completed") or {}).get("newton") or {}).get("cost") or {}
    for u in UNITS:
        out[u]["newton_paid"] = float(nwp.get(u, float("nan")))
        if an is not None and "series" in oi:
            Cm = an["units"][u]["newton"]["C"]
            en = oi["series"]["newton"]["e_ref"][:len(Cm)]
            out[u]["newton_at"] = BC.cost_at_error(en, Cm, level)
            fe = fvals(en)
            if fe:
                lb = min(fe)
                out[u]["newton_best_e"] = lb
                out[u]["newton_best"] = BC.cost_at_error(en, Cm, lb)
                out[u]["newton_best_ok"] = bool(level <= lb)
        rr = [dict(err=r["err"], cost=r["priced"][u] if u != "wall" else r.get("wall"), stable=r["stable"], dt=r["dt"])
              for r in pc.get("competitors") or [] if r["method"] == "rk3"]
        if rr:
            out[u]["rk3_at"], out[u]["rk3_how"] = C.cost_at_ladder(rr, level)
    return out


# ------------------------------------------------------------------------------------------------ per-step rows
def step_row(it):
    c = it["completed"]
    d = c.get("detail") or {}
    sl = d.get("sub_log") or []
    fb = [x for x in sl if x.get("kind") == "fallback"]
    att = d.get("attempts") or []
    reasons = [d["attempt_reason"]] if d.get("attempt_reason") else [x.get("reason") for x in att if x.get("reason")
                                                                      and x.get("reason") not in ("theta", "floor",
                                                                                                  "phi_first")]
    if c.get("kind") == "never_completed" and c.get("why"):
        reasons.append("never completed: %s" % c["why"])
    sn = d.get("substep_net") or {}
    return dict(step=int(it["step"]), kind=c.get("kind"), f=it["priced"]["f"], n_f=it["priced"]["n_f"],
                wall=it["priced"]["wall"], e_ref=c.get("e_ref"), after_fallback=it.get("after_fallback"),
                formula_passes=(sum(int(x.get("npass") or 0) for x in att) if att else d.get("attempt_npass")),
                sub_solves=len(fb), sub_passes=sum(int(x.get("npass") or 0) for x in fb),
                sub_failed=sum(1 for x in fb if not x.get("ok")),
                sub_net=sum(int(x.get("n_net") or 0) for x in fb),
                sub_nonfinite=sum(int(x.get("n_nonfinite") or 0) for x in fb),
                sub_gate_off=int(sn.get("n_gate_off") or 0),
                sub_by_size=[(float(x["h"]) / float(it["dt"]), int(x.get("npass") or 0)) for x in fb],
                halvings=int((d.get("counters") or {}).get("n_starthalve") or 0),
                reasons=[str(r) for r in reasons], pairing=it.get("pairing"))


def arm_summary(rows):
    n = len(rows)
    comp = [r for r in rows if r["kind"] != "never_completed"]
    rc = Counter()
    for r in rows:
        for x in r["reasons"]:
            rc[x.split(": ", 1)[-1][:70]] += 1
    lo, hi = frange([r["e_ref"] for r in comp])
    return dict(n=n, completed=len(comp), never=n - len(comp),
                fallback_frac=(sum(1 for r in rows if r["kind"] == "fallback") / n) if n else float("nan"),
                f=fmean([r["f"] for r in comp]), n_f=fmean([r["n_f"] for r in comp]), wall=fmean([r["wall"] for r in comp]),
                e_mean=fmean([r["e_ref"] for r in comp]), e_min=lo, e_max=hi,
                formula_passes=fmean([r["formula_passes"] for r in comp]),
                sub_passes=fmean([r["sub_passes"] for r in comp if r["sub_solves"]]),
                sub_per_solve=(sum(r["sub_passes"] for r in comp) / max(1, sum(r["sub_solves"] for r in comp))),
                sub_failed=sum(r["sub_failed"] for r in rows), halvings=sum(r["halvings"] for r in rows),
                sub_net=sum(r["sub_net"] for r in rows), sub_nonfinite=sum(r["sub_nonfinite"] for r in rows),
                reasons=dict(rc))


def ratio(num, den, u):
    """sum over the steps where both are finite (L016): (ratio, steps used)"""
    pairs = [(a[u], b[u]) for a, b in zip(num, den) if fin(a[u]) and fin(b[u])]
    s1, s2 = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    return (s1 / s2 if s2 > 0 else float("nan")), len(pairs)


# ------------------------------------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def figures(out, cells):
    plt = _plt()
    made = []
    for cell, rec in cells.items():
        any_it = next((v[0] for v in rec["arms"].values() if v), None)
        if any_it is None:
            continue
        tw = title_words(any_it)
        rows = {arm: [step_row(x) for x in its] for arm, its in rec["arms"].items()}
        # (1) paid cost per step, f-equivalents and wall
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, u, lab in ((axs[0], "f", "paid cost per step (f-equivalents)"), (axs[1], "wall", "paid wall per step (s)")):
            for arm, rr in rows.items():
                ax.plot([r["step"] for r in rr], [r[u] if fin(r[u]) else float("nan") for r in rr],
                        label=fbs.ARM_WORDS[arm], ls="-", **STY[arm])
            ax.set_xlabel("formula step")
            ax.set_ylabel(lab)
            ax.set_ylim(bottom=0)
        axs[0].legend(fontsize=8)
        fig.suptitle("%s: paid cost of each completed step" % tw)
        made.append(_save(fig, out, "cost_per_step", cell, plt))
        # (2) error vs the reference
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for arm, rr in rows.items():
            ax.semilogy([r["step"] for r in rr], [r["e_ref"] if fin(r["e_ref"]) else float("nan") for r in rr],
                        label=fbs.ARM_WORDS[arm], ls="-", **STY[arm])
        ax.set_xlabel("formula step")
        ax.set_ylabel("|u − u_ref| (scheme norm)")
        ax.legend(fontsize=8)
        ax.set_title("%s: error of each completed step" % tw)
        made.append(_save(fig, out, "error_vs_reference", cell, plt))
        # (3) sub-step passes: per step, and per solve by sub-step size
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
        for arm, rr in rows.items():
            axs[0].plot([r["step"] for r in rr], [r["sub_passes"] if r["sub_solves"] else float("nan") for r in rr],
                        label=fbs.ARM_WORDS[arm], ls="-", **STY[arm])
            by = {}
            for r in rr:
                for fr, npass in r["sub_by_size"]:
                    by.setdefault(round(math.log2(fr), 3), []).append(npass)
            ks = sorted(by)
            axs[1].plot(ks, [sum(by[k]) / len(by[k]) for k in ks], label=fbs.ARM_WORDS[arm], ls="-", **STY[arm])
        axs[0].set_xlabel("formula step")
        axs[0].set_ylabel("Picard passes in the sub-steps (per step)")
        axs[1].set_xlabel("log₂(sub-step Δt / Δt)")
        axs[1].set_ylabel("mean passes per sub-step solve")
        axs[0].set_ylim(bottom=0)
        axs[1].set_ylim(bottom=0)
        axs[0].legend(fontsize=8)
        fig.suptitle("%s: Picard passes in the sub-step fallback" % tw)
        made.append(_save(fig, out, "substep_passes", cell, plt))
    return made


def _save(fig, out, kind, cell, plt):
    d = os.path.join(out, "png", fbs.CAMPAIGN, kind)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "%s.png" % C.cell_tag(cell))
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def captions(out, cells, summ):
    L = ["# Captions: 3-D fallback study", "",
         "Three arms replay every formula step of the cell from the same state (the recorded run of job 27483236, the "
         "new in-loop net in the loop): plain Picard (no net); Picard + NN2 (net in the three-step passes); Picard + NN2 "
         "with the net also in the sub-step fallback solves (switch A). Paid cost = the whole step as paid (rejected "
         "attempt, predictor, estimate, sub-steps), f-equivalents with feature builds and bookkeeping excluded and the "
         "net forward at its arithmetic price; plain wall = 1 warm-up + median of 3 device-synchronised replays, feature "
         "builds excluded. Error = |u - u_ref| in the scheme norm, u_ref = RK3 from u_n at h_RK3/4.", ""]
    for cell, rec in cells.items():
        any_it = next((v[0] for v in rec["arms"].values() if v), None)
        if any_it is None:
            continue
        tw = title_words(any_it)
        s = summ[cell]
        L.append("## %s" % tw)
        L.append("- cost_per_step/%s.png: paid cost of each completed step, f-equivalents (left) and plain wall in s "
                 "(right). Mean per step: %s." % (C.cell_tag(cell), "; ".join(
                     "%s %s f-eq, %s s" % (fbs.ARM_WORDS[a], g(s[a]["f"], 4), g(s[a]["wall"], 3)) for a in s)))
        L.append("- error_vs_reference/%s.png: error of each completed step vs u_ref, log scale. Mean (min to max): %s."
                 % (C.cell_tag(cell), "; ".join("%s %s (%s to %s)" % (fbs.ARM_WORDS[a], e3(s[a]["e_mean"]),
                                                                        e3(s[a]["e_min"]), e3(s[a]["e_max"])) for a in s)))
        L.append("- substep_passes/%s.png: left, Picard passes spent in the sub-step fallback per step; right, mean passes "
                 "per sub-step solve against the sub-step size (log2 of sub-step dt over dt: -4 = dt/16, -1 = dt/2; "
                 "halved pieces of a failed sub-step appear at smaller sizes). Mean per step: %s." % (
                     C.cell_tag(cell), "; ".join("%s %s" % (fbs.ARM_WORDS[a], g(s[a]["sub_passes"], 3)) for a in s)))
        L.append("")
    p = os.path.join(out, "png", fbs.CAMPAIGN, "CAPTIONS.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    return p


# ------------------------------------------------------------------------------------------------ report
def report(out, old, prices_for=None, plots=True):
    cells = collect(out, old, prices_for)
    if not cells:
        print("fbs report: no march record under %s" % out)
        return 1
    rc = 0
    L = ["# 3-D fallback study (spec FALLBACK_STUDY_3D_spec.md v1)", "",
         "Arms, all replayed from the SAME state at every formula step (the recorded run of job 27483236, arm with the new "
         "in-loop net): **plain Picard** (no net); **Picard + NN2** (net in the three-step passes); **Picard + NN2 + "
         "sub-step net** (switch A: the net also inside the sub-step fallback solves, gate q > 0.2, rate and stop on the "
         "applied update). Question B was answered without a GPU (LOG.md section 1): not built.",
         "Cost = the completed step as paid (every attempt, predictor, estimate, sub-steps). f-eq = f-equivalents (feature "
         "builds and bookkeeping excluded, net forward at its arithmetic price); raw f = f evaluations; wall = plain "
         "measured wall (1 warm-up + median of 3 replays, feature builds excluded). Error = |u - u_ref|, scheme norm, "
         "u_ref = RK3 from u_n at h_RK3/4. Newton and RK3: job 27483236's items, its rules (Newton: least cumulative cost "
         "reaching the level; RK3: its ladder, c3d.cost_at_ladder).", ""]
    summ = {}
    csv_rows = []
    checks = []
    for cell, rec in cells.items():
        any_it = next((v[0] for v in rec["arms"].values() if v), None)
        if any_it is None:
            continue
        m = rec["march"]
        rows = {arm: [step_row(x) for x in its] for arm, its in rec["arms"].items()}
        summ[cell] = {arm: arm_summary(rr) for arm, rr in rows.items() if rr}
        L.append("## %s (%d formula steps)" % (title_words(any_it), m.get("n_formula_planned", 0)))
        L.append("")
        L.append("March: %s, %d steps completed; paired with job 27483236 step by step (kind and counted ledger): %s."
                 % (m.get("status"), m.get("n_formula_completed", 0), m.get("paired_with_27483236")))
        if rec["failed"]:
            L.append("FAILED items: %s" % ", ".join("%s/%s" % x for x in rec["failed"]))
            rc = 1
        L.append("")
        L.append("| arm | completed | fallback fraction | f-eq / step | raw f / step | wall s / step | error mean (min to max) | "
                 "formula passes / step | sub-step passes / step | passes per sub-step solve | failed sub-step solves "
                 "(halvings) | net calls in sub-steps (non-finite) | rejections (reason: count) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm, s in summ[cell].items():
            L.append("| %s | %d/%d | %s | %s | %s | %s | %s (%s to %s) | %s | %s | %s | %d (%d) | %d (%d) | %s |" % (
                fbs.ARM_WORDS[arm], s["completed"], s["n"], g(s["fallback_frac"]), g(s["f"], 4), g(s["n_f"], 3),
                g(s["wall"], 3), e3(s["e_mean"]), e3(s["e_min"]), e3(s["e_max"]), g(s["formula_passes"], 3),
                g(s["sub_passes"], 3), g(s["sub_per_solve"], 3), s["sub_failed"], s["halvings"], s["sub_net"],
                s["sub_nonfinite"], "; ".join("%s: %d" % kv for kv in sorted(s["reasons"].items())) or "none"))
        L.append("")
        # ratios
        A = rows.get("picard_nn2_substep_net") or []
        L.append("Ratios = sum of cost over the steps where both are finite, f-eq / raw f / wall (steps used). Against "
                 "plain Picard every step is at equal error at the level max(this arm's error, plain's error), which both "
                 "completed steps reach, so the equal-error cost ratio is the paid ratio; the error ratio this arm / plain "
                 "is given beside it (mean, min to max). Newton at its lowest error = the cost study's second level: the "
                 "steps where this arm's error is at or below Newton's lowest e_ref.")
        L.append("")
        L.append("| arm | ÷ plain Picard (= at equal error) | error ÷ plain error | ÷ Picard + NN2 | "
                 "÷ Newton, paid | ÷ Newton at this arm's error (steps) | ÷ Newton at Newton's lowest error "
                 "(steps) | ÷ RK3 at this arm's error (steps) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for arm, rr in rows.items():
            P, N = rows.get("plain_picard") or [], rows.get("picard_nn2") or []
            byi = {r["step"]: r for r in rr}
            Pi = {r["step"]: r for r in P}
            Ni = {r["step"]: r for r in N}
            st = sorted(byi)
            cols = []
            for den in (Pi, Ni):
                cols.append(" / ".join(g(ratio([byi[i] for i in st if i in den], [den[i] for i in st if i in den], u)[0])
                                       for u in UNITS))
            er = [byi[i]["e_ref"] / Pi[i]["e_ref"] for i in st if i in Pi and fin(byi[i]["e_ref"]) and
                  fin(Pi[i]["e_ref"]) and Pi[i]["e_ref"] > 0]
            lo, hi = frange(er)
            cols.insert(1, "%s (%s to %s)" % (g(fmean(er)), g(lo), g(hi)))
            nw = {u: [] for u in UNITS}
            for i in st:
                lv = byi[i]["e_ref"]
                x = newton_rk3_at(rec["old"].get(i), lv)
                for u in UNITS:
                    nb = x[u]["newton_best"] if x[u]["newton_best_ok"] else float("nan")
                    nw[u].append((byi[i][u], x[u]["newton_paid"], x[u]["newton_at"], nb, x[u]["rk3_at"]))
            for j in (1, 2, 3, 4):
                parts, used = [], 0
                for u in UNITS:
                    pr = [(a[0], a[j]) for a in nw[u] if fin(a[0]) and fin(a[j])]
                    s2 = sum(b for _, b in pr)
                    parts.append(g(sum(a for a, _ in pr) / s2 if s2 > 0 else float("nan")))
                    used = max(used, len(pr))
                cols.append("%s (%d of %d)" % (" / ".join(parts), used, len(st)))
            L.append("| %s | %s |" % (fbs.ARM_WORDS[arm], " | ".join(cols)))
        L.append("")
        # per-step table
        L.append("Per step (f-eq, wall s, error; sub-step passes per solve in order):")
        L.append("")
        L.append("| step | after a fallback | " + " | ".join(fbs.ARM_WORDS[a] for a in rows) + " |")
        L.append("|---|---|" + "---|" * len(rows))
        steps = sorted({r["step"] for rr in rows.values() for r in rr})
        for i in steps:
            cells_ = []
            afb = None
            for arm, rr in rows.items():
                r = next((x for x in rr if x["step"] == i), None)
                if r is None:
                    cells_.append("missing")
                    continue
                afb = r["after_fallback"]
                cells_.append("%s: %s f-eq, %s s, e %s; sub %s" % (
                    r["kind"], g(r["f"], 4), g(r["wall"], 3), e3(r["e_ref"]),
                    ",".join(str(n) for _, n in r["sub_by_size"]) or "none"))
            L.append("| %d | %s | %s |" % (i, afb, " | ".join(cells_)))
            for arm, rr in rows.items():
                r = next((x for x in rr if x["step"] == i), None)
                if r is not None:
                    csv_rows.append(dict(cell=cell, arm=arm, step=i, kind=r["kind"], f=r["f"], n_f=r["n_f"],
                                         wall=r["wall"], e_ref=r["e_ref"], after_fallback=r["after_fallback"],
                                         formula_passes=r["formula_passes"], sub_solves=r["sub_solves"],
                                         sub_passes=r["sub_passes"], sub_failed=r["sub_failed"], halvings=r["halvings"],
                                         sub_net=r["sub_net"], sub_nonfinite=r["sub_nonfinite"],
                                         reasons="; ".join(r["reasons"])))
        L.append("")
        checks += consistency(cell, rows)
    L.append("## Consistency checks (L003)")
    L.append("")
    L += ["- " + c for c in checks] or ["- none run"]
    L.append("")
    md = os.path.join(out, "md", fbs.CAMPAIGN)
    os.makedirs(md, exist_ok=True)
    with open(os.path.join(md, "FALLBACK_STUDY_3D.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    cd = os.path.join(out, "csv", fbs.CAMPAIGN)
    os.makedirs(cd, exist_ok=True)
    with open(os.path.join(cd, "steps.csv"), "w", newline="") as fh:
        if csv_rows:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
            w.writeheader()
            for r in csv_rows:
                w.writerow({k: (v if not isinstance(v, float) or fin(v) else "nan") for k, v in r.items()})
    if plots:
        figures(out, cells)
        captions(out, cells, summ)
    if any(c.startswith("FAIL") for c in checks):
        rc = 1
    print("fbs report: %d cell(s), %d check line(s), rc %d" % (len(cells), len(checks), rc))
    return rc


def consistency(cell, rows):
    """the identities the code implies (L003): (a) on a step that fell back, plain Picard and Picard + NN2 end in the SAME
    state (switch A off: the sub-steps never call the net), so their errors are equal; (b) switch A cannot act on a step
    that did not fall back, so there arm A equals Picard + NN2 (error and paid ledger); (c) the paired arms equal job
    27483236 (error, reference, kind, ledger)"""
    out = []
    P = {r["step"]: r for r in rows.get("plain_picard") or []}
    N = {r["step"]: r for r in rows.get("picard_nn2") or []}
    A = {r["step"]: r for r in rows.get("picard_nn2_substep_net") or []}
    fbsteps = [i for i in N if N[i]["kind"] == "fallback" and i in P and P[i]["kind"] == "fallback"]
    bad = [i for i in fbsteps if not (fin(P[i]["e_ref"]) and P[i]["e_ref"] == N[i]["e_ref"])]
    out.append("%s %s: (a) plain = Picard + NN2 error on the %d steps both fell back%s" % (
        "FAIL" if bad else "ok", cell, len(fbsteps), (": differ at %s" % bad) if bad else ""))
    acc = [i for i in N if N[i]["kind"] in ("accepted", "retry") and i in A]
    bad = [i for i in acc if not (fin(N[i]["e_ref"]) and N[i]["e_ref"] == A[i]["e_ref"] and N[i]["f"] == A[i]["f"])]
    out.append("%s %s: (b) switch A = Picard + NN2 on the %d steps without a fallback%s" % (
        "FAIL" if bad else "ok", cell, len(acc), (": differ at %s" % bad) if bad else ""))
    idle = [i for i in N if N[i]["kind"] == "fallback" and i in A and A[i]["kind"] == "fallback" and A[i]["sub_net"] == 0
            and A[i]["sub_nonfinite"] == 0]
    bad = [i for i in idle if not (fin(N[i]["e_ref"]) and N[i]["e_ref"] == A[i]["e_ref"])]
    out.append("%s %s: (d) switch A = Picard + NN2 on the %d fallback steps where the sub-step net never ran%s" % (
        "FAIL" if bad else "ok", cell, len(idle), (": differ at %s" % bad) if bad else ""))
    pr = [(arm, r["step"], r["pairing"]) for arm, rr in rows.items() for r in rr if r.get("pairing") is not None]
    bad = [(arm, i) for arm, i, p in pr if not p.get("paired")]
    out.append("%s %s: (c) %d paired replays equal job 27483236 (error, reference, kind, ledger)%s" % (
        "FAIL" if bad else "ok", cell, len(pr), (": differ at %s" % bad) if bad else ""))
    return out


if __name__ == "__main__":
    sys.exit(report(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
