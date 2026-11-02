"""ft3d_plots.py -- the 1-D group-meeting plot set (mseas .../group_meeting_plots/, PLAN.md section 1.4), drawn for the
3-D full-T runs of ft3d.py.  PLOTS ONLY: every number is a recorded row field or a stored counter (ft3d.row_fields);
nothing is simulated or re-priced here.  Look = the 1-D one (HOI benchmark/arm_plots.py, main_plots_v3.py,
itconv_plots.py): square log-log panels, DPI 120, LaTeX equation title, legend under the canvas, the 1-D axis labels
(XERR, YCOST verbatim), the 1-D colours (plain Picard #444444, the net arm #1f6fd1, RK3 = the 1-D SSPRK3 hue #bcbd22).
No text on a canvas beyond titles, axis labels, legends and tick labels; every number and rule goes in CAPTIONS.md
(one per kind folder).  PNG only.  No field map is drawn (no imshow).

  python -B ft3d_plots.py --out OUT --price-root DIR
Output: OUT/png/fullT_3d_group_meeting/
  1_plain_Picard_vs_Picard_plus_inloop_NN2/<kind>/<arm folder>/<case>.png   (+ all_cases_vs_q/, iteration_convergence_.../)
  2_Picard_plus_inloop_NN2_vs_3D_comparators/<kind>/Picard_plus_inloop_NN2/<case>.png   (+ Newton_vs_Picard_plus_NN2/)
Population of every curve: stable, non-rejected rungs (rejected regime = sub-step fallbacks on more than half the formula
steps, the 1-D rule); the ladder-with-fallback kind draws every rung with its marker.  Exit 0 ok; 3 a kind with data
wrote no PNG (never a silent success)."""
import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import ft3d as F  # noqa: E402

DPI = 120
XERR = r"$\|u_N(T)-u(T)\|_2\,/\,\|u(T)\|_2$"            # 1-D main_plots_v3.XERR, verbatim
YCOST = r"$C_{\mathrm{meas}}=\sum_k n_k\pi_k/\pi_f$"     # 1-D main_plots_v3.YCOST, verbatim
STY = {"plain_picard": dict(color="#444444", marker="o", ls="-"),
       "picard_inloop_nn2": dict(color="#1f6fd1", marker="o", ls="-"),
       "rk3": dict(color="#bcbd22", marker="s", ls="--")}
LAB = {"plain_picard": "plain Picard", "picard_inloop_nn2": "Picard + learned in-loop increment correction",
       "rk3": "RK3 (strong-stability-preserving, three stages)"}
WORDS = {"KHr_64": "Kelvin" + chr(0x2013) + "Helmholtz", "TGVL_64": "Taylor" + chr(0x2013) + "Green",
         "H1_64": "strong heater", "Q1a_64": "weak heater", "HOT_64": "hot conduction bump", "TGV16": "Taylor-Green (wiring)"}
FILE = {"KHr_64": "Kelvin-Helmholtz_64cubed", "TGVL_64": "Taylor-Green_64cubed", "H1_64": "strong_heater_64cubed",
        "Q1a_64": "weak_heater_64cubed", "HOT_64": "hot_conduction_bump_64cubed", "TGV16": "Taylor-Green_16cubed"}
EQ = (r"\partial_t E+\nabla\cdot((E+p)\mathbf{v})=\nabla\cdot(\tau\cdot\mathbf{v})"
      r"+\nabla\cdot(\kappa_0T^3\nabla T)")
PARAMS = {"KHr_64": r",\ \kappa_0=0.003,\ \Delta U=1", "TGVL_64": r",\ \kappa_0=0.05,\ V_0=0.35"}
HEATERS = ("H1_64", "Q1a_64")
HEATER_NOTE = ("Heater cases: JAX-Fluids evaluates the heater source once per step at t_n and reuses it in every "
               "Runge-Kutta stage (exact only for a constant source), so with this time-dependent heater every method, "
               "RK3 included, converges at order about 1 against the reference; the order here is that of the source "
               "treatment, not of the scheme.")
TOP = "fullT_3d_group_meeting"
C1 = "1_plain_Picard_vs_Picard_plus_inloop_NN2"
C2 = "2_Picard_plus_inloop_NN2_vs_3D_comparators"
AF = {"plain_picard": "plain_Picard", "picard_inloop_nn2": "Picard_plus_inloop_NN2"}
PART_COLORS = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#ff9da6", "#9d755d", "#eeca3b",
               "#2f4b7c", "#bab0ac", "#8c6d31", "#17becf")
CAP = {}            # folder -> [(file, caption)]
WROTE = {}          # kind -> number of PNG written
HAD = {}            # kind -> had plottable data


def fin(x):
    return F._fin(x)


def lp(path):
    """the 1-D arm_plots.lp rule: on Windows an absolute path of >= 240 characters gets the extended-length prefix (laptop
    tests under the long scratchpad path); elsewhere, and in every printed / caption path, the plain path"""
    a = os.path.abspath(path)
    if os.name == "nt" and len(a) >= 240 and not a.startswith("\\\\?\\"):
        return "\\\\?\\" + a
    return path


def title(case):
    eq = EQ + (r"+Q(\mathbf{x},t)" if case in HEATERS else "")
    return "%s, $64^3$\n$%s%s$" % (WORDS.get(case, case), eq, PARAMS.get(case, ""))


def _ax(fig_w=6.4, fig_h=6.6):
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_box_aspect(1)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    return fig, ax


def _proxy(arm):
    s = STY[arm]
    return Line2D([], [], color=s["color"], marker=s["marker"], ls=s["ls"], label=LAB[arm])


def save(fig, path, ttl, handles, caption, kind, ncol=1):
    fig.suptitle(ttl, fontsize=8.5)
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=ncol, fontsize=7, frameon=False)
    fig.subplots_adjust(bottom=0.08 + 0.035 * math.ceil(max(1, len(handles)) / ncol), top=0.86)
    os.makedirs(lp(os.path.dirname(path)), exist_ok=True)
    fig.savefig(lp(path), dpi=DPI)
    plt.close(fig)
    CAP.setdefault(os.path.dirname(path), []).append((os.path.basename(path), caption))
    WROTE[kind] = WROTE.get(kind, 0) + 1


def png(comp, kind, arm_folder, name):
    return os.path.join(OUT[0], "png", TOP, comp, kind, arm_folder, name + ".png")


OUT = [None]


def good(r):
    """stable, not rejected regime, finished at its nominal dt (a march that halved dt mid-run is not drawn at it)"""
    return (bool(r.get("stable")) and not r.get("rejected_regime") and str(r.get("status", "")).startswith("ok")
            and not (r.get("halvings") or 0))


def series(rows, arm, case, yk, xk="dt", pos=True):
    pts = sorted((float(r[xk]), float(r[yk])) for r in rows if r["arm"] == arm and r["case"] == case and good(r)
                 and fin(r.get(xk)) and fin(r.get(yk)) and (not pos or float(r[yk]) > 0))
    return [p[0] for p in pts], [p[1] for p in pts]


def ref_note(case, refs, rows):
    """the reference and its own error at T (ft3d ref8 for KH / TGV, else the E31 h/8 check of the rows)"""
    r8 = refs.get(case)
    if r8:
        return ("Reference: RK3 at h_RK3/4 (E31 files); its own error at T = |h/4 - h/8| = %s (relative l2), %s (scheme "
                "norm); %s" % (_g(r8.get("e_h4_vs_h8_rel_l2")), _g(r8.get("e_h4_vs_h8_scheme_norm")), r8.get("note")))
    e = [((r.get("_eref") or {}).get("e_h4_vs_h8")) for r in rows if r["case"] == case]
    e = [x for x in e if fin(x)]
    if e:
        return ("Reference: RK3 at h_RK3/4 (E31 files); its own error at T = |h/4 - h/8| = %s in the scheme's "
                "field-weighted norm (not the plotted relative l2; no h/8 state is stored to form it)." % _g(e[0]))
    rc = [((r.get("_eref") or {}).get("refchk") or {}) for r in rows if r["case"] == case]
    rc = [x for x in rc if fin(x.get("e_ref"))]
    if rc:
        return ("Reference: RK3 at h_RK3/4 (E31 files); its own error estimate from the E31 reference check nearest T "
                "(c = %s h_RK3): e_ref = %s in the scheme's field-weighted norm." % (rc[0].get("c"), _g(rc[0]["e_ref"])))
    return "Reference: RK3 at h_RK3/4 (E31 files); reference error unknown (no h/8 run at T)."


def _g(x, f="%.3g"):
    return (f % float(x)) if fin(x) else "n/a"


def case_caption(case, what, refs, rows, extra=""):
    T = next((r["T"] for r in rows if r["case"] == case and fin(r.get("T"))), None)
    s = "%s, 64^3, whole window to T = %s (constant dt; every arm from the same start state, same steps, same rules: g7, " \
        "NaN guard, warm start off). %s %s %s" % (WORDS.get(case, case), _g(T, "%.6g"), what, ref_note(case, refs, rows), extra)
    if case in HEATERS:
        s += " " + HEATER_NOTE
    return s


# ------------------------------------------------------------------------------------------------ per-case kinds
def k_order(rows, refs, case, arms, comp, kind, folder):
    fig, ax = _ax()
    hs = []
    for arm in arms:
        x, y = series(rows, arm, case, "err_T_rel_l2")
        if x:
            ax.loglog(x, y, **STY[arm])
            hs.append(_proxy(arm))
    if not hs:
        plt.close(fig)
        return
    HAD[kind] = True
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(XERR)
    save(fig, png(comp, kind, folder, FILE.get(case, case)), title(case), hs, case_caption(
        case, "Order of accuracy: relative l2 error at T over all 5 N^3 entries against dt (log-log), stable non-rejected "
        "rungs; arms: %s." % ", ".join(LAB[a] for a in arms), refs, rows), kind)


def k_cost_error(rows, refs, case, arms, comp, kind, folder):
    fig, ax = _ax()
    hs = []
    for arm in arms:
        pts = sorted((float(r["err_T_rel_l2"]), float(r["Cmeas"])) for r in rows if r["arm"] == arm and r["case"] == case
                     and good(r) and fin(r.get("err_T_rel_l2")) and fin(r.get("Cmeas")) and r["err_T_rel_l2"] > 0)
        if pts:
            ax.loglog([p[0] for p in pts], [p[1] for p in pts], **STY[arm])
            hs.append(_proxy(arm))
    if not hs:
        plt.close(fig)
        return
    HAD[kind] = True
    ax.invert_xaxis()
    ax.set_xlabel(XERR)
    ax.set_ylabel(YCOST)
    save(fig, png(comp, kind, folder, FILE.get(case, case)), title(case), hs, case_caption(
        case, "Cost against error: C_meas (f-equivalents; feature builds and bookkeeping excluded, net forward at the "
        "arithmetic price, rejected attempts and sub-step fallbacks paid) against the relative l2 error at T, stable "
        "non-rejected rungs (x inverted: right = more accurate). Plain measured wall per rung: FULLT_3D_TABLE.md.",
        refs, rows), kind)


def k_stable(rows, refs, case, arms, comp, kind, folder):
    import s5_run as S5R                                 # the 1-D stability_limits rule (s5_run.stability_limits)
    lim = {x["scheme"]: x for x in S5R.stability_limits([dict(r, scheme=r["arm"]) for r in rows
                                                          if r["case"] == case and r["arm"] in arms])}
    vals = [(a, lim[a]["dt_max_formula"]) for a in arms if a in lim and fin(lim[a]["dt_max_formula"])]
    if not vals:
        return
    HAD[kind] = True
    fig, ax = _ax()
    ax.bar(range(len(vals)), [v for _, v in vals], color=[STY[a]["color"] for a, _ in vals], width=0.6)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(["" for _ in vals])
    ax.set_yscale("log")
    ax.set_ylabel(r"$\Delta t_{\max}$ (largest stable rung)")
    save(fig, png(comp, kind, folder, FILE.get(case, case)), title(case), [_proxy(a) for a, _ in vals], case_caption(
        case, "Largest stable step: the largest dt of the ladder whose run is stable (finite end, error at T finite and "
        "<= 10) and not in the rejected regime: %s." % "; ".join("%s %s" % (LAB[a], _g(v, "%.4g")) for a, v in vals),
        refs, rows), kind)


ROWK = {"passes_per_step": ("passes per step $=n_{\\mathrm{pass}}/n_{\\mathrm{steps}}$", "linear",
                            "Passes per step = the g7 pass counter (every pass of every three-step attempt, rejected attempts "
                            "and retries included) / the formula steps after the start. The one-step solves of the start "
                            "and of sub-step fallbacks are not passes: they are counted in the denominator's steps only "
                            "(their cost is in C_meas)."),
        "nsubfb": ("steps redone as sub-steps over the run", "integer",
                   "Sub-step fallbacks: formula steps redone as one-step-member sub-steps over the run."),
        "net_calls_per_step": (r"net calls per step $=n_{\mathrm{NN}}/n_{\mathrm{steps}}$", "linear",
                               "Net calls per step = the net-forward counter / the formula steps after the start.")}


def k_row(rows, refs, case, arms, comp, kind, folder, field):
    ylab, ysc, cap = ROWK[field]
    fig, ax = _ax()
    hs = []
    for arm in arms:
        pts = sorted((float(r["dt"]), float(r[field])) for r in rows if r["arm"] == arm and r["case"] == case and
                     str(r.get("status", "")).startswith("ok") and fin(r.get("dt")) and fin(r.get(field)))
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], **STY[arm])
            hs.append(_proxy(arm))
    if not hs:
        plt.close(fig)
        return
    HAD[kind] = True
    ax.set_xscale("log")
    if ysc == "integer":
        from matplotlib.ticker import MaxNLocator
        top = max([y for l_ in ax.get_lines() for y in l_.get_ydata()] + [0.0])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=3))
        ax.set_ylim(-0.5, max(2.5, top + 0.5))
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(ylab)
    save(fig, png(comp, kind, folder, FILE.get(case, case)), title(case), hs, case_caption(
        case, cap + " Every completed rung (rejected-regime rungs included: the counters are what the run did).", refs,
        rows), kind)


def k_breakdown(rows, refs, case, comp, kind, folder):
    who = ("plain_picard", "picard_inloop_nn2")
    sel = {a: {float(r["dt"]): r for r in rows if r["arm"] == a and r["case"] == case and r.get("cost_status") == "ok"
               and fin(r.get("Cmeas")) and r["Cmeas"] > 0} for a in who}
    if not sel["picard_inloop_nn2"]:
        return
    HAD[kind] = True
    dts = sorted({d for a in who for d in sel[a]}, reverse=True)
    parts = sorted({p for a in who for r in sel[a].values() for p in json.loads(r.get("breakdown_f") or "{}")})
    col = {p: PART_COLORS[i % len(PART_COLORS)] for i, p in enumerate(parts)}
    fig, ax = _ax(max(8.0, 1.0 * len(dts) + 2.0), 6.8)
    ax.set_box_aspect(None)
    w = 0.4
    for j, a in enumerate(who):
        for i, d in enumerate(dts):
            r = sel[a].get(d)
            if r is None:
                continue
            bd = json.loads(r.get("breakdown_f") or "{}")
            x, b = i + (j - 0.5) * w, 0.0
            for p in parts:
                v = float(bd.get(p, 0.0)) / float(r["Cmeas"])
                ax.bar([x], [v], width=w * 0.95, bottom=[b], color=col[p], edgecolor=STY[a]["color"], linewidth=1.0,
                       hatch=None if a == "plain_picard" else "//")
                b += v
            for k_, c_ in (("C_feat_excluded", "#bdbdbd"), ("C_bookkeeping_excluded", "#e0e0e0")):
                v = float(r.get(k_) or 0.0) / float(r["Cmeas"])
                if v > 0:
                    ax.bar([x], [v], width=w * 0.95, bottom=[b], color=c_, edgecolor=STY[a]["color"], linewidth=1.0,
                           hatch=None if a == "plain_picard" else "//")
                    b += v
    ax.axhline(1.0, color="0.2", lw=0.6)
    ax.set_xticks(range(len(dts)))
    ax.set_xticklabels(["%.2g" % d for d in dts], rotation=60, fontsize=7)
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"$C_{c}/C_{\mathrm{meas}}$")
    hs = [Patch(facecolor="white", edgecolor=STY[a]["color"], hatch=None if a == "plain_picard" else "//", label=LAB[a])
          for a in who]
    hs += [Patch(facecolor=col[p], label=p) for p in parts]
    hs += [Patch(facecolor="#bdbdbd", label="feature build (excluded)"),
           Patch(facecolor="#e0e0e0", label="bookkeeping (excluded)")]
    save(fig, png(comp, kind, folder, FILE.get(case, case)), title(case), hs, case_caption(
        case, "Cost breakdown per rung: each kept part's share of C_meas (they sum to 1; checked to 1e-9 on every bar), "
        "plain Picard plain bars, Picard + in-loop NN2 hatched; above 1 in grey the feature build and the bookkeeping that "
        "the convention leaves out of C_meas (their amounts / C_meas).", refs, rows), kind, ncol=2)


def k_error_time(cells, refs, rows, case, arms, comp, kind, folder):
    panels = [a for a in arms if any(c["arm"] == a and c["case"] == case and c.get("errors_rel_l2") for c in cells)]
    if not panels:
        return
    HAD[kind] = True
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels) + 1.0, 5.4), sharey=True, squeeze=False)
    axs = axs[0]
    dts = sorted({float(c["dt"]) for c in cells if c["case"] == case and c["arm"] in panels and fin(c.get("dt"))})
    cmap = plt.get_cmap("viridis")
    colr = {d: cmap(i / max(1, len(dts) - 1)) for i, d in enumerate(dts)}
    for ax, a in zip(axs, panels):
        for c in sorted((c for c in cells if c["case"] == case and c["arm"] == a), key=lambda c: c["dt"]):
            e = sorted((int(k), float(v)) for k, v in (c.get("errors_rel_l2") or {}).items() if fin(v) and float(v) > 0)
            if not e:
                continue
            t0 = float(c["T"]) - float(c["cend"]) * float(c["h_rk3"])
            ax.semilogy([t0 + k * float(c["h_rk3"]) for k, _ in e], [v for _, v in e], color=colr[float(c["dt"])],
                        marker=".", ls=STY[a]["ls"])
        ax.set_title(LAB[a], fontsize=8)
        ax.set_box_aspect(1)
        ax.grid(True, lw=0.3, alpha=0.5)
        ax.set_xlabel(r"$t$")
    axs[0].set_ylabel(r"$\|u_N(t)-u(t)\|_2\,/\,\|u(t)\|_2$")
    hs = [Line2D([], [], color=colr[d], marker=".", label=r"$\Delta t=%.3g$" % d) for d in dts]
    save(fig, png(comp, kind, folder, FILE.get(case, case)), title(case), hs, case_caption(
        case, "Error against time: relative l2 error at every reference point the cold run lands on (the stored RK3 "
              "h_RK3/4 states), one line per dt (colour), one panel per arm; points where a run had stopped are absent.",
        refs, rows), kind, ncol=4)


# ------------------------------------------------------------------------------------------------ cross-case kinds
def k_pairs(rows, refs, comp, kind, folder):
    cases = [c for c in F.CASES if any(r["case"] == c for r in rows)] or sorted({r["case"] for r in rows})
    fig, ax = _ax()
    cc = {c: PART_COLORS[i] for i, c in enumerate(cases)}
    n = 0
    for c in cases:
        P = {float(r["M"]): r for r in rows if r["case"] == c and r["arm"] == "plain_picard" and good(r)}
        N_ = {float(r["M"]): r for r in rows if r["case"] == c and r["arm"] == "picard_inloop_nn2" and good(r)}
        for M in sorted(set(P) & set(N_)):
            a, b = P[M], N_[M]
            if not all(fin(x) and float(x) > 0 for x in (a.get("err_T_rel_l2"), a.get("Cmeas"), b.get("err_T_rel_l2"),
                                                         b.get("Cmeas"))):
                continue
            ax.loglog([a["err_T_rel_l2"], b["err_T_rel_l2"]], [a["Cmeas"], b["Cmeas"]], color=cc[c], lw=0.8)
            ax.loglog([a["err_T_rel_l2"]], [a["Cmeas"]], marker="o", color=STY["plain_picard"]["color"], ls="")
            ax.loglog([b["err_T_rel_l2"]], [b["Cmeas"]], marker="o", color=STY["picard_inloop_nn2"]["color"], ls="")
            n += 1
    if not n:
        plt.close(fig)
        return
    HAD[kind] = True
    ax.invert_xaxis()
    ax.set_xlabel(XERR)
    ax.set_ylabel(YCOST)
    hs = [_proxy("plain_picard"), _proxy("picard_inloop_nn2")] + [Line2D([], [], color=cc[c], label=WORDS.get(c, c))
                                                                  for c in cases]
    save(fig, png(comp, kind, folder, "00_all_cases_all_rungs"), r"all cases, $64^3$: $%s$" % EQ, hs,
         "Every (case, dt) pair: plain Picard and Picard + in-loop NN2 at the same dt, joined (line colour = case); %d pairs; "
         "stable non-rejected rungs of both arms. C_meas and error as in the per-case canvases. " % n + HEATER_NOTE, kind, ncol=2)


def k_vs_q(rows, comp, kind, folder, field):
    P = {(r["case"], float(r["M"])): r for r in rows if r["arm"] == "plain_picard" and str(r.get("status", "")).startswith("ok")
         and fin(r.get("q_measured"))}
    if not P:
        return
    fig, ax = _ax()
    hs, fits = [], []
    for arm in ("plain_picard", "picard_inloop_nn2"):
        xs, ys = [], []
        for r in rows:
            k = (r["case"], float(r["M"]))
            if r["arm"] != arm or k not in P or not fin(r.get(field)):
                continue
            xs.append(float(P[k]["q_measured"]))
            ys.append(float(r[field]))
        if xs:
            ax.plot(xs, ys, ls="", marker="o", color=STY[arm]["color"])
            hs.append(Line2D([], [], ls="", marker="o", color=STY[arm]["color"], label=LAB[arm]))
            fp = [(x, y) for x, y in zip(xs, ys) if x < 1 and y > 0]
            if field == "passes_per_step" and len(fp) >= 3:
                import numpy as np
                X = np.log([1.0 / (1.0 - x) for x, _ in fp])
                Y = np.log([y for _, y in fp])
                b, la = np.polyfit(X, Y, 1)
                qq = np.linspace(min(x for x, _ in fp), max(x for x, _ in fp), 50)
                ax.plot(qq, math.exp(la) * (1.0 / (1.0 - qq)) ** b, color=STY[arm]["color"], lw=0.8)
                fits.append("%s: passes = %.3g (1/(1-q))^%.3g from %d rungs" % (LAB[arm], math.exp(la), b, len(fp)))
    if not hs:
        plt.close(fig)
        return
    HAD[kind] = True
    ax.axvline(1.0, color="0.3", ls="--", lw=0.6)
    ax.set_xlabel(r"$q_{\mathrm{map}}$ (measured, plain Picard)")
    ax.set_ylabel(ROWK[field][0])
    save(fig, png(comp, kind, folder, "all_rungs_all_cases"), r"all cases, $64^3$: $%s$" % EQ, hs,
         "Every completed rung of every case, both arms placed at the plain-Picard rung's measured q_map (the cost lane's "
         "rule, c3d.q_map_of = the 1-D breakeven_job.q_values: median over the formula-step attempts of the per-attempt "
         "median of |d_k| / |d_{k-1}|, k >= 1; stored values only). %s %s" % (
             ROWK[field][2], ("Least-squares fits in log space: " + "; ".join(fits) + ".") if fits else "") + " " +
         HEATER_NOTE, kind)


def k_equal_error_vs_q(rows, comp, kind, folder):
    import c3d as C
    pts = []
    for c in sorted({r["case"] for r in rows}):
        lad = [dict(err=r.get("err_T_rel_l2"), cost=r.get("Cmeas"), stable=good(r), dt=float(r["dt"]))
               for r in rows if r["case"] == c and r["arm"] == "picard_inloop_nn2" and fin(r.get("dt"))]
        for r in rows:
            if r["case"] != c or r["arm"] != "plain_picard" or not good(r):
                continue
            if not (fin(r.get("q_measured")) and fin(r.get("err_T_rel_l2")) and fin(r.get("Cmeas")) and r["Cmeas"] > 0):
                continue
            v, how = C.cost_at_ladder(lad, float(r["err_T_rel_l2"]))
            if fin(v):
                pts.append((float(r["q_measured"]), v / float(r["Cmeas"]), c, how))
    if not pts:
        return
    HAD[kind] = True
    fig, ax = _ax()
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="", marker="o", color=STY["picard_inloop_nn2"]["color"])
    ax.axhline(1.0, color="0.3", ls="--", lw=0.6)
    ax.axvline(1.0, color="0.3", ls="--", lw=0.6)
    ax.set_yscale("log")
    ax.set_xlabel(r"$q_{\mathrm{map}}$ (measured, plain Picard)")
    ax.set_ylabel(r"$C_{\mathrm{meas}}^{\mathrm{NN2}}(e_{\mathrm{base}})\,/\,C_{\mathrm{meas}}^{\mathrm{base}}$")
    save(fig, png(comp, kind, folder, "all_rungs_all_cases"), r"all cases, $64^3$: $%s$" % EQ,
         [Line2D([], [], ls="", marker="o", color=STY["picard_inloop_nn2"]["color"], label=LAB["picard_inloop_nn2"])],
         "Cost at equal error against q: for every stable plain-Picard rung (error e_base, cost C_base) the Picard + "
         "in-loop NN2 cost at e_base along its own ladder (the 1-D cost_at rule, c3d.cost_at_ladder: cheapest stable rung "
         "meeting e_base, capped by the log-log interpolation at the first crossing, never extrapolated), divided by "
         "C_base; %d rungs; below 1 = the net arm is cheaper at equal error. " % len(pts) + HEATER_NOTE, kind)


def k_ladder_fb(rows, refs, case, comp, kind, folder):
    import c3d as C
    who = ("plain_picard", "picard_inloop_nn2")
    if not any(r["case"] == case and r["arm"] == "picard_inloop_nn2" for r in rows):
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 5.8))
    hs = [_proxy(a) for a in who]
    for a in who:
        rr = sorted((r for r in rows if r["case"] == case and r["arm"] == a and fin(r.get("err_T_rel_l2")) and
                     fin(r.get("Cmeas")) and r["err_T_rel_l2"] > 0), key=lambda r: r["dt"])
        if not rr:
            continue
        a1.loglog([r["err_T_rel_l2"] for r in rr], [r["Cmeas"] for r in rr], color=STY[a]["color"], ls="-", lw=0.8)
        for r in rr:
            mk = "s" if r.get("rejected_regime") else ("x" if (r.get("nsubfb") or 0) > 0 else
                                                        ("^" if (r.get("n_reject_cap") or 0) > 0 else "o"))
            a1.loglog([r["err_T_rel_l2"]], [r["Cmeas"]], marker=mk, color=STY[a]["color"], ls="")
    a1.invert_xaxis()
    a1.set_box_aspect(1)
    a1.grid(True, lw=0.3, alpha=0.5)
    a1.set_xlabel(XERR)
    a1.set_ylabel(YCOST)
    lad = [dict(err=r.get("err_T_rel_l2"), cost=r.get("Cmeas"), stable=good(r), dt=float(r["dt"])) for r in rows
           if r["case"] == case and r["arm"] == "picard_inloop_nn2" and fin(r.get("dt"))]
    q = []
    for r in rows:
        if r["case"] == case and r["arm"] == "plain_picard" and good(r) and fin(r.get("err_T_rel_l2")) and fin(r.get("Cmeas")):
            v, _how = C.cost_at_ladder(lad, float(r["err_T_rel_l2"]))
            if fin(v):
                q.append((float(r["err_T_rel_l2"]), v / float(r["Cmeas"])))
    if q:
        a2.semilogx([x for x, _ in sorted(q)], [y for _, y in sorted(q)], color=STY["picard_inloop_nn2"]["color"],
                    marker="o")
    a2.axhline(1.0, color="0.3", ls="--", lw=0.6)
    a2.invert_xaxis()
    a2.set_box_aspect(1)
    a2.grid(True, lw=0.3, alpha=0.5)
    a2.set_xlabel(XERR)
    a2.set_ylabel(r"$C_{\mathrm{meas}}^{\mathrm{NN2}}/C_{\mathrm{meas}}^{\mathrm{base}}$ at equal error")
    hs += [Line2D([], [], color="0.4", marker=m, ls="", label=l_) for m, l_ in
           (("o", "clean rung"), ("x", "rung with sub-step fallbacks"), ("s", "rejected-regime rung"),
            ("^", "rung with a 60-pass-cap reject"))]
    HAD[kind] = True
    save(fig, png(comp, kind, "Picard_plus_inloop_NN2", FILE.get(case, case)), title(case), hs, case_caption(
        case, "Cost against error over the whole dt ladder, every rung of both arms with its marker (left); the net arm's "
        "cost at the plain arm's error / the plain cost, at the matched levels (right; c3d.cost_at_ladder, never "
        "extrapolated): %s." % ", ".join("%.3g" % y for _, y in sorted(q)), refs, rows), kind, ncol=3)


def _steps(cells, case, arm, M):
    for c in cells:
        if c["case"] == case and c["arm"] == arm and float(c["M"]) == float(M):
            return c.get("steps_log") or [], c
    return [], None


def pick_steps(cells):
    """(label, case, M, step index): the first plain-Picard step with a 60-pass-cap reject, the first with a rate > 1
    reject (the cases in scope order, dt ascending), and a normal step (one attempt, >= 3 passes) at the smallest dt of
    the first case that has one"""
    out = []
    order = sorted((c for c in cells if c["arm"] == "plain_picard"),
                   key=lambda c: (F.CASES.index(c["case"]) if c["case"] in F.CASES else 99, float(c["dt"])))
    for reason, lab in (("pass_cap", "plain Picard rejected at the 60-pass cap"),
                        ("rate_gt1", "plain Picard rejected by a pass rate above 1")):
        hit = None
        for c in order:
            for i, s in enumerate(c.get("steps_log") or []):
                if any(at.get("reason") == reason for at in s.get("attempts") or []):
                    hit = (lab, c["case"], c["M"], i)
                    break
            if hit:
                break
        if hit:
            out.append(hit)
    for c in order:
        for i, s in enumerate(c.get("steps_log") or []):
            at = s.get("attempts") or []
            if len(at) == 1 and len(at[0].get("passes") or []) >= 3 and not s.get("substep_fallback"):
                out.append(("normal step: both arms accept", c["case"], c["M"], i))
                break
        if len(out) and out[-1][0].startswith("normal"):
            break
    return out


def k_itconv(cells, refs, rows, comp, kind):
    picks = pick_steps(cells)
    for lab, case, M, i in picks:
        sp, cp = _steps(cells, case, "plain_picard", M)
        sn, cn = _steps(cells, case, "picard_inloop_nn2", M)
        if i >= len(sp):
            continue
        fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.9))
        hs = []
        for a, s in (("plain_picard", sp[i] if i < len(sp) else None), ("picard_inloop_nn2", sn[i] if i < len(sn) else None)):
            if not s or not s.get("attempts"):
                continue
            ps = s["attempts"][0].get("passes") or []
            k = [int(p.get("k", 0)) for p in ps]
            D = [float(p["D"]) if fin(p.get("D")) else float("nan") for p in ps]
            q = [float(p["q_D"]) if fin(p.get("q_D")) else float("nan") for p in ps]
            nc, cum = 0, []
            for p in ps:
                nc += 1 if p.get("net_on") else 0
                cum.append(nc)
            axs[0].semilogy(k, D, color=STY[a]["color"], marker="o", ms=3)
            axs[1].plot(k[1:], q[1:], color=STY[a]["color"], marker="o", ms=3)
            axs[1].plot([kk for kk, qq in zip(k[1:], q[1:]) if fin(qq) and qq >= 1], [qq for qq in q[1:] if fin(qq) and qq >= 1],
                        ls="", marker="D", color=STY[a]["color"])
            axs[2].step(k, cum, where="post", color=STY[a]["color"])
            hs.append(_proxy(a))
        if not hs:
            plt.close(fig)
            continue
        HAD[kind] = True
        axs[1].axhline(1.0, color="0.3", ls="--", lw=0.6)
        for ax, yl in zip(axs, (r"$\|D_k\|_2$", r"$\rho_k=\|D_k\|/\|D_{k-1}\|$", "cumulative net calls")):
            ax.set_box_aspect(1)
            ax.grid(True, lw=0.3, alpha=0.5)
            ax.set_xlabel(r"pass $k$")
            ax.set_ylabel(yl)
        dt = float(cp["dt"])
        name = "%s__dt%s__step%d" % (FILE.get(case, case), F.tag(dt), i)
        save(fig, png(comp, "iteration_convergence_q_above_one_and_base_fallback", "iteration_convergence_one_step", name),
             "Step 2: ML increment correction vs plain Picard\n" + title(case), hs, case_caption(
                 case, "Iteration convergence on one step (%s): dt %.4g, formula step %d (t = %s), the first attempt of "
                 "each arm at the same step index. Panels against pass k: |D_k|_2 (the applied update; plain Picard: d_k), "
                 "rho_k with a dashed line at 1 and diamonds on rho_k >= 1, cumulative net calls (zero for plain Picard). "
                 "The e_k = |u_k - u*| panel and the convergence-order figure need the step's root u* (full-Jacobian "
                 "Newton-Krylov); they come from the costing lane's per-step records." % (lab, dt, i, _g(sp[i].get("t"), "%.6g")),
                 refs, rows), kind)


def k_itwork(cells, rows, comp, kind):
    P = [c for c in cells if c["arm"] == "plain_picard"]
    if not P:
        return
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 5.2))
    n_und = 0
    for a, mk in (("plain_picard", "o"), ("picard_inloop_nn2", "o")):
        xs, ys = [], []
        for c in P:
            sn, _ = _steps(cells, c["case"], a, c["M"])
            for i, s in enumerate(c.get("steps_log") or []):
                qs = [float(p["q_D"]) for at in s.get("attempts") or [] for p in at.get("passes") or []
                      if int(p.get("k", 0)) >= 1 and fin(p.get("q_D"))]
                if i >= len(sn):
                    continue
                y = sum(len(at.get("passes") or []) for at in sn[i].get("attempts") or [])
                x = max(qs) if qs else -0.15
                n_und += 0 if qs else 1
                xs.append(x)
                ys.append(y)
        axs[0].plot(xs, ys, ls="", marker=mk, ms=3, alpha=0.6, color=STY[a]["color"])
    axs[0].axvline(1.0, color="0.3", ls="--", lw=0.6)
    axs[0].set_xticks([-0.15, 0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_xticklabels(["undefined", "0", "0.25", "0.5", "0.75", "1"])
    axs[0].set_xlabel("largest pass rate of the plain-Picard step")
    axs[0].set_ylabel("passes spent on the step")
    fx, fy = [], []
    for c in P:
        _, cn = _steps(cells, c["case"], "picard_inloop_nn2", c["M"])
        rp = next((r for r in rows if r["case"] == c["case"] and r["arm"] == "plain_picard" and float(r["M"]) == float(c["M"])), None)
        rn = next((r for r in rows if r["case"] == c["case"] and r["arm"] == "picard_inloop_nn2" and float(r["M"]) == float(c["M"])), None)
        if rp and rn and (rp.get("n_three_step") or 0) > 0 and (rn.get("n_three_step") or 0) > 0:
            fx.append(rp["steps_first_attempt"] / rp["n_three_step"])
            fy.append(rn["steps_first_attempt"] / rn["n_three_step"])
    axs[1].plot(fx, fy, ls="", marker="o", color=STY["picard_inloop_nn2"]["color"])
    axs[1].plot([0, 1], [0, 1], color="0.3", ls="--", lw=0.6)
    axs[1].set_xlabel("first-attempt fraction, plain Picard")
    axs[1].set_ylabel("first-attempt fraction, Picard + in-loop NN2")
    stall = max(P, key=lambda c: (c.get("counters") or {}).get("n_pass", 0) / max(1, c.get("n_three_step") or 1))
    for a in ("plain_picard", "picard_inloop_nn2"):
        s, _ = _steps(cells, stall["case"], a, stall["M"])
        t, cum, n = [], [], 0
        for st in s:
            n += sum(len(at.get("passes") or []) for at in st.get("attempts") or [])
            t.append(st.get("t"))
            cum.append(n)
        if t:
            axs[2].step(t, cum, where="post", color=STY[a]["color"])
    axs[2].set_xlabel(r"$t$")
    axs[2].set_ylabel("cumulative passes")
    for ax in axs:
        ax.set_box_aspect(1)
        ax.grid(True, lw=0.3, alpha=0.5)
    HAD[kind] = True
    save(fig, png(comp, "iteration_convergence_q_above_one_and_base_fallback", "iteration_work_per_step",
                  "iteration_work_all_cases"), r"Step 2: ML increment correction vs plain Picard, all cases, $64^3$",
         [_proxy("plain_picard"), _proxy("picard_inloop_nn2")],
         "Iteration work over the runs. Left: every formula step of every (case, dt), x = the largest pass rate "
         "|D_k|/|D_{k-1}| of the plain-Picard step (all its attempts), y = passes the arm spent on the step (all attempts), "
         "both arms at the same step index; %d single-pass steps (no rate defined) on the strip 'undefined'. Middle: per "
         "(case, dt) the fraction of formula steps accepted on the first attempt without fallback, plain (x) vs net arm (y). "
         "Right: cumulative passes against t on the cell with the most passes per plain step (%s, dt %.4g)." % (
             n_und, WORDS.get(stall["case"], stall["case"]), float(stall["dt"])), kind)


# ------------------------------------------------------------------------------------------------ driver
def write_captions():
    for d, items in CAP.items():
        L = ["# Captions", ""]
        for fn, cap in items:
            L += ["## " + fn, "", cap, ""]
        with open(lp(os.path.join(d, "CAPTIONS.md")), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    a = ap.parse_args(argv)
    OUT[0] = a.out
    cells = F.read_rows(a.out)
    rows = []
    for c in cells:
        r = F.row_fields(c, a.price_root)
        r["_eref"] = c.get("e_ref_T") or {}
        rows.append(r)
        c.setdefault("cend", c.get("cend"))
    refs = {}
    rd = os.path.join(a.out, "json", "reference")
    if os.path.isdir(rd):
        for fn in os.listdir(rd):
            if fn.endswith("_h4_vs_h8.json"):
                with open(os.path.join(rd, fn), encoding="utf-8") as fh:
                    j = json.load(fh)
                refs[j["case"]] = j
    cases = [c for c in F.CASES if any(r["case"] == c for r in rows)] or sorted({r["case"] for r in rows})
    P, N, R = "plain_picard", "picard_inloop_nn2", "rk3"
    for case in cases:
        k_order(rows, refs, case, (P,), C1, "order_of_accuracy_base_only", AF[P])
        k_order(rows, refs, case, (P, N), C1, "order_of_accuracy_vs_base", AF[N])
        k_cost_error(rows, refs, case, (P,), C1, "cost_vs_error_base_only", AF[P])
        k_cost_error(rows, refs, case, (P, N), C1, "cost_vs_error_vs_base", AF[N])
        k_stable(rows, refs, case, (P,), C1, "largest_stable_step_base_only", AF[P])
        k_stable(rows, refs, case, (P, N), C1, "largest_stable_step_vs_base", AF[N])
        k_row(rows, refs, case, (P,), C1, "passes_per_step_base_only", AF[P], "passes_per_step")
        k_row(rows, refs, case, (P, N), C1, "passes_per_step_vs_base", AF[N], "passes_per_step")
        k_row(rows, refs, case, (P, N), C1, "fallbacks_vs_base", AF[N], "nsubfb")
        k_row(rows, refs, case, (N,), C1, "net_calls_per_step", AF[N], "net_calls_per_step")
        k_breakdown(rows, refs, case, C1, "cost_breakdown", AF[N])
        k_error_time(cells, refs, rows, case, (P, N), C1, "error_vs_time", AF[N])
        k_ladder_fb(rows, refs, case, os.path.join(C1, "iteration_convergence_q_above_one_and_base_fallback"),
                    "cost_vs_error_ladder_with_fallback_rungs", AF[N])
        k_order(rows, refs, case, (N, P, R), C2, "order_of_accuracy_vs_comparators", AF[N])
        k_cost_error(rows, refs, case, (N, P, R), C2, "cost_vs_error_vs_comparators", AF[N])
        k_stable(rows, refs, case, (N, P, R), C2, "largest_stable_step_vs_comparators", AF[N])
        k_error_time(cells, refs, rows, case, (N, P, R), C2, "error_vs_time_vs_comparators", AF[N])
    k_pairs(rows, refs, C1, "cost_vs_error_vs_base", AF[N])
    k_vs_q(rows, os.path.join(C1, "all_cases_vs_q"), "passes_per_step_vs_q", AF[N], "passes_per_step")
    k_vs_q(rows, os.path.join(C1, "all_cases_vs_q"), "fallbacks_vs_q", AF[N], "nsubfb")
    k_equal_error_vs_q(rows, os.path.join(C1, "all_cases_vs_q"), "cost_at_equal_error_vs_q", AF[N])
    k_itconv(cells, refs, rows, C1, "iteration_convergence_one_step")
    k_itwork(cells, rows, C1, "iteration_work_per_step")
    nd = os.path.join(a.out, "png", TOP, C2, "Newton_vs_Picard_plus_NN2")
    os.makedirs(lp(nd), exist_ok=True)
    CAP.setdefault(nd, []).append(("(no PNG in this job)", "Newton vs Picard + NN2 (cost at equal error, cost against the "
                                   "iteration number, cost per pass) is measured per step by the costing lane (branch "
                                   "cost3d-like-1d, c3d.py measure, the no-slab net sha 66884ca4...); its PNG are placed "
                                   "here from that lane's output. Not measured in this job (supervisor ruling 6)."))
    write_captions()
    empty = [k for k in HAD if not WROTE.get(k)]
    print("[ft3d_plots] %d PNG in %d kinds; skipped kinds without data: %s" % (
        sum(WROTE.values()), len(WROTE), sorted(set(["order_of_accuracy_base_only"]) - set(HAD)) or "none"))
    if empty:
        print("[ft3d_plots] kinds with data and no PNG: %s" % empty)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
