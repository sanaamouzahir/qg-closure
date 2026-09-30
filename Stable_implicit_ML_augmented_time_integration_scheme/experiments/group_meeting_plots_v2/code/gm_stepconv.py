"""Time-step convergence figures, pilot conventions B (Sanaa 2026-09-30), from the EXISTING E3 results (no simulation).

    python gm_stepconv.py --case Q1 --run-dir <64^3 run of the case> --out <dir> [--times 0.6 1.2]

Per ladder start t_K and per region (whole box = E3 population 'full', core, shell; never mixed), one PNG with 6 panels:
columns u = rho, rho v, E; top row t = 0.6, bottom row t = 1.2; in each panel
    markers        relative error ||u_dt - u_ref||_P / ||u_ref||_P of every tested fixed step dt  (ladder.csv err_rel)
    horizontal     measured spatial error of the 64^3 run, eps_dx = tol / ||u_ref||_P    (h_acc.csv RK3_top3 space128)
    vertical       dt of the explicit (adaptive RK3) 64^3 run at t                       (h_acc.csv h_RK3)
    grey band      round-off floor, relative error <= 1e-13
    corner guides  slope 2 and slope 3 (labelled; drawn in the upper-left corner, not through the data)
    arrow          'extrapolated xN': from (dt_top, e_top) to dt_acc = dt_top (eps_dx/e_top)^(1/3), e_top = max over the
                   tested rungs of err_rich (E3 RK3_top3 basis as in e3_combine; equals the top rung's error only when the
                   ladder error is monotone), N = dt_acc/dt_top; e_top = C_value and the identity are machine-checked here
and one PNG per region of the one-step (local) error vs dt: measured one step from u_ref(t_k) (ladder.csv local_err)
and the theory dt^4 ||PE||_P (local_pred_PE, PE = RK3 principal local-error vector by AD), both / ||u_ref||_P.
Header: governing equations + the case's 64^3 run.json; title: start time, data grid, region; footer: every symbol.
Every plotted number is read from the E3 csv; checks -> <out>/../json/stepconv_checks_<case>.json.
All-folder decisions (Sanaa 2026-09-30): each restart ladder uses ITS OWN two output times, t_mid = the output nearest
(t_0 + t_end)/2 and t_end, panels labelled t - t_0 (no blank panels; t_0 in the title); the one-step round-off band is
the float64 unit round-off 2.2e-16 (relative to ||u_ref||), not 1e-13.  Regions follow the case's E3 population family
(blast: whole box, core, shell; hot spots / KH: whole box, hot, rest; SLAB: whole box, shock, front, hot, between;
TGV: whole box; 'ambient' is not drawn, as in the approved Q1 pilot).  Header run: the plan's adaptive 64^3 run unless
--run-dir.  Tolerance line: tol_kind space128 (64 vs 128); cases without a 128^3 run (K0) use rel1e-3 (fixed 10^-3).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from animplots import plotstyle as ps, loaders  # noqa: E402

HOME = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
RES = os.path.join(HOME, "experiments", "E3_step_size_resolution", "results")
FLDS = ("rho", "mom", "E")
FTEX = {"rho": r"\rho", "mom": r"\rho\mathbf{v}", "E": r"E"}
REGIONS_OF = {"blast": [("full", "wholebox", "whole box"), ("core", "core", "core"), ("shell", "shell", "shell")],
              "hotspots": [("full", "wholebox", "whole box"), ("hot", "hot", "hot"), ("rest", "rest", "rest")],
              "slab": [("full", "wholebox", "whole box"), ("shock", "shock", "shock"), ("front", "front", "front"),
                       ("hot", "hot", "hot"), ("between", "between", "between")],
              "full": [("full", "wholebox", "whole box")]}
REG_DEF = {"full": r"whole box: all $64^{3}$ cells",
           "core": r"core: cells with $T>0.5\max_{\mathbf{x}}T$ of $u_{\mathrm{ref}}(t)$, minus the shell",
           "shell": r"shell: cells with $|r-R_s^{\mathrm{ref}}(t)|\leq3\Delta x$, $R_s^{\mathrm{ref}}=\arg\max_r(-\partial_r\langle p\rangle)$ of $u_{\mathrm{ref}}(t)$"}
REG_DEF_OF = {
    "hotspots": {"full": REG_DEF["full"],
                 "hot": r"hot: cells with $T>0.5\max_{\mathbf{x}}T$ of $u_{\mathrm{ref}}(t)$",
                 "rest": r"rest: all cells outside hot ($T\leq0.5\max_{\mathbf{x}}T$ of $u_{\mathrm{ref}}(t)$)"},
    "slab": {"full": REG_DEF["full"],
             "shock": r"shock: cells with $|d-d_s|\leq3\Delta x$, $d=|x-0.5|$, $d_s=\arg\max_d(-\partial_d\langle p\rangle_{yz})$ of $u_{\mathrm{ref}}(t)$",
             "front": r"front: cells with $|d-d_f|\leq3\Delta x$ minus shock, $d_f$: outermost $d$ with $\langle T\rangle_{yz}\geq0.5\max\langle T\rangle_{yz}$ of $u_{\mathrm{ref}}(t)$",
             "hot": r"hot: cells with $d<\min(d_f,d_s)$, minus shock and front",
             "between": r"between: cells with $\min(d_f,d_s)\leq d\leq\max(d_f,d_s)$, minus shock and front",
             "yz": r"$\langle f\rangle_{yz}(x)=N^{-2}\sum_{j,k}f(x,y_j,z_k)$ over the $64^{3}$ grid"},
    "full": {"full": REG_DEF["full"]}, "blast": REG_DEF}
ROUNDOFF = 1e-13                                   # global-error panels (unchanged)
ROUNDOFF_1STEP = float(np.finfo(np.float64).eps)   # one-step panels: float64 unit round-off 2.2e-16 relative (Sanaa 2026-09-30)
COL = "#0072B2"
COL_TH = "#D55E00"


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def rows_of(path, case, pred=None):
    out = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["case"] == case and (pred is None or pred(r)):
                out.append(r)
    return out


def slope_guides(ax, orders=(2, 3)):
    """short labelled segments of slope p in the upper-left corner (axes limits already fixed)"""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    lx0, lx1, ly0, ly1 = np.log10(x0), np.log10(x1), np.log10(y0), np.log10(y1)
    xa = 10 ** (lx0 + 0.62 * (lx1 - lx0)); xb = 10 ** (lx0 + 0.73 * (lx1 - lx0))
    for j, p in enumerate(orders):
        yb = 10 ** (ly0 + (0.36 - 0.14 * j) * (ly1 - ly0))
        ya = yb / (xb / xa) ** p
        ax.plot([xa, xb], [ya, yb], color="k", lw=1.0)
        ax.text(xb * 1.15, yb, r"$\propto\Delta t^{%d}$" % p, fontsize=8, va="center", ha="left")


def fig_frame(run, n_foot, title):
    W, Hb = 12.6, 6.6
    Hh, Hf, Ht = ps.head_h(), ps.foot_h(n_foot), 0.34
    H = Hb + Hh + Hf + Ht
    fig = plt.figure(figsize=(W, H))
    top = 1 - (Hh + Ht) / H
    bot = Hf / H
    fig.set_layout_engine("constrained")
    fig.get_layout_engine().set(rect=(0, bot, 0.84, top - bot), w_pad=0.05, h_pad=0.05)
    ps.add_header(fig, run, t=None)
    fig.text(0.5, 1 - (Hh + 0.04) / H, title, ha="center", va="top", fontsize=11)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="Q1")
    ap.add_argument("--run-dir", default=None, help="header run (default: the plan's adaptive_run)")
    ap.add_argument("--tol-kind", default="auto", help="h_acc tol_kind: space128 | rel1e-3 | auto (space128 if present)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = json.load(open(os.path.join(HOME, "experiments", "E3_step_size_resolution", "setup", a.case, "plan.json")))
    run = loaders.load_run(a.run_dir or os.path.join(HOME, plan["adaptive_run"]))
    lad = rows_of(os.path.join(RES, "ladder.csv"), a.case)
    hac_all = rows_of(os.path.join(RES, "h_acc.csv"), a.case, lambda r: r["scheme"] == "RK3_top3")
    kinds = sorted({r["tol_kind"] for r in hac_all})
    tol_kind = a.tol_kind if a.tol_kind != "auto" else ("space128" if "space128" in kinds else "rel1e-3")
    hac = [r for r in hac_all if r["tol_kind"] == tol_kind]
    if not lad or not hac:
        raise SystemExit("no E3 rows for %s (tol kinds %s)" % (a.case, kinds))
    SPACE = tol_kind == "space128"
    REL = None if SPACE else float(tol_kind.replace("rel", ""))
    REGIONS = REGIONS_OF[plan["pops"]]
    RDEF = REG_DEF_OF[plan["pops"]]
    os.makedirs(a.out, exist_ok=True)
    jd = os.path.join(os.path.dirname(os.path.abspath(a.out)), "json")
    os.makedirs(jd, exist_ok=True)
    specs = sorted({int(r["start_k"]) for r in lad})
    out_dt = float(plan["out_dt"]); k_end = int(plan["n_out"])
    t_of_k = {}
    for r in lad:
        t_of_k.setdefault(int(r["k"]), fnum(r["t"]))
    for k, t in t_of_k.items():
        assert abs(t - k * out_dt) < 1e-9, ("ladder t != k out_dt", k, t)

    def pop_empty(k, pop):
        """population with no cells at output k: every ladder row of (k, pop) has ref_rms NaN"""
        rr = [r for r in lad if int(r["k"]) == k and r["pop"] == pop]
        return bool(rr) and all(not np.isfinite(fnum(r["ref_rms"])) for r in rr)

    def ladder_ks(K):
        """the ladder's own two output indices: nearest output to (t_0 + t_end)/2, and t_end"""
        return [K + int(np.floor((k_end - K) / 2.0 + 0.5)), k_end]
    dt0 = float(plan["dt0"])                  # local tests use h = dt0/m of the PLAN (e3_combine; incident 2026-09-29)
    k_first = min(specs)
    if k_first == 0:                          # from-IC ladder: rung m=1 is the plan dt0 (restart ladders use dt0_K)
        h1 = {fnum(r["h"]) for r in lad if r["m"] == "1" and int(r["start_k"]) == k_first}
        assert len(h1) == 1 and abs(h1.pop() / dt0 - 1) < 1e-9, "ladder m=1 step of the first spec != plan dt0"
    checks, written, record = [], [], {}

    def hac_row(K, k, pop, fld):
        rr = [r for r in hac if int(r["start_k"]) == K and int(r["k"]) == k and r["pop"] == pop and r["field"] == fld]
        if len(rr) != 1:
            raise AssertionError(("h_acc rows", K, k, pop, fld, len(rr)))
        return rr[0]

    common = [r"$\Delta t$: fixed step of the RK3 run (one E3 ladder rung)",
              r"$u_{\Delta t}(t)$: solution at $t$ with fixed step $\Delta t$, started from $u_{\mathrm{ref}}(t_0)$",
              r"$u_{\mathrm{ref}}=u_{\Delta t_{\mathrm{ref}}}$, $\Delta t_{\mathrm{ref}}=\Delta t_0/8$, $\Delta t_0=%s$" % ps._fmt(dt0),
              r"$\|x\|=(\sum_{i\in P}|x_i|^{2}/n_P)^{1/2}$ over the $n_P$ cells of the region $P$",
              r"$u\in\{\rho,\rho\mathbf{v},E\}$ (one column each)"]
    EPS = r"\epsilon_{\Delta x}" if SPACE else r"\epsilon_{\mathrm{tol}}"
    ext_defs = [(r"horizontal: $\epsilon_{\Delta x}=\max(\|u_{64}-\mathcal{R}u_{128}\|,10^{-8}\|u_{\mathrm{ref}}\|)/\|u_{\mathrm{ref}}\|$, "
                 r"measured spatial error of the $64^{3}$ run, $\mathcal{R}$: $2^{3}$-cell average of the $128^{3}$ run") if SPACE else
                (r"horizontal: $\epsilon_{\mathrm{tol}}=%s$, fixed relative tolerance (no $128^{3}$ run of this case, so no measured spatial error)" % ps._fmt(REL)),
                r"vertical: $\Delta t_{\mathrm{RK3}}(t)$, step of the explicit adaptive $64^{3}$ RK3 run at $t$ (CFL 0.5)",
                r"grey band: relative error $\leq10^{-13}$ (round-off floor)",
                (r"arrow: $(\Delta t_{\mathrm{top}},e_{\mathrm{top}}/\|u_{\mathrm{ref}}\|)\rightarrow\Delta t_{\mathrm{acc}}=\Delta t_{\mathrm{top}}(%s\|u_{\mathrm{ref}}\|/e_{\mathrm{top}})^{1/3}$, " % EPS) +
                r"label 'extrapolated $\times n_{\mathrm{ext}}$', $n_{\mathrm{ext}}=\Delta t_{\mathrm{acc}}/\Delta t_{\mathrm{top}}$ ($\Delta t_{\mathrm{top}}$: largest tested step at $t$)",
                r"$e_{\mathrm{top}}=\max_{\Delta t}e_R(\Delta t)$ over the tested steps, $e_R(\Delta t)=\|u_{\Delta t}-u_{\mathrm{ref}}\|/(1-(\Delta t_{\mathrm{ref}}/\Delta t)^{3})$ (E3 RK3_top3 basis, $\Delta t^{3}$ upward)"]

    # ------------------------------------------------------------------ B1: global error vs dt, per start and region
    for K in specs:
        tK = K * out_dt
        kk_K = ladder_ks(K)
        for pop, ptag, pname in REGIONS:
            def draw(footer):
                nf = len(footer) if footer else 12
                title = (r"ladder start $t_0=%s$, data grid $64^{3}$, region: %s" % (ps._fmt(tK) if K else "0", pname))
                fig = fig_frame(run, nf, title)
                axs = fig.subplots(2, 3, squeeze=False)
                rec = []
                for irow, k in enumerate(kk_K):
                    t = t_of_k[k]
                    assert k > K, ("panel at or before the ladder start", K, k)
                    for icol, fld in enumerate(FLDS):
                        ax = axs[irow][icol]
                        ttl = r"$u=%s,\ t-t_0=%s$" % (FTEX[fld], ps._fmt(round(t - tK, 10)))
                        rr = sorted([r for r in lad if int(r["start_k"]) == K and int(r["k"]) == k and r["pop"] == pop
                                     and r["field"] == fld and np.isfinite(fnum(r["err_rel"])) and fnum(r["err_rel"]) > 0],
                                    key=lambda r: fnum(r["h"]))
                        if not rr and pop_empty(k, pop):   # the population has no cells at this output (ref_rms NaN)
                            ax.set_title(ttl + r" (region empty: $n_P=0$)", fontsize=9)
                            ax.set_xticks([]); ax.set_yticks([])
                            rec.append(dict(k=k, t=t, t_minus_t0=t - tK, field=fld, empty="n_P = 0 (ref_rms NaN in ladder.csv)"))
                            continue
                        h = np.array([fnum(r["h"]) for r in rr]); e = np.array([fnum(r["err_rel"]) for r in rr])
                        ref = fnum(rr[0]["ref_rms"])
                        # L003: err_rel = err_rms / ref_rms on every plotted point
                        dv = max(abs(fnum(r["err_rms"]) / fnum(r["ref_rms"]) / fnum(r["err_rel"]) - 1) for r in rr)
                        hr = hac_row(K, k, pop, fld)
                        tol_rel = fnum(hr["tol"]) / ref
                        if not SPACE:                 # consistency: a fixed relative tolerance is REL ||u_ref||
                            assert abs(tol_rel / REL - 1) < 1e-8, ("rel tol", tol_rel, REL)
                        hrk3, hacc = fnum(hr["h_RK3"]), fnum(hr["h_acc"])
                        itop = int(np.argmax(h)); htop = h[itop]
                        # E3 RK3_top3 (e3_combine): e_top = max over the tested rungs of err_rich (NOT the top rung's own
                        # error: they differ when the ladder error is non-monotone, e.g. SLAB), anchored at h_top
                        er_top = max(fnum(r["err_rich"]) for r in rr)
                        dC = abs(er_top / fnum(hr["C_value"]) - 1.0)
                        ident = htop * (fnum(hr["tol"]) / er_top) ** (1.0 / 3.0) / hacc - 1.0
                        extrap = hacc / htop
                        if footer is None:
                            checks.append(dict(spec=K, k=k, pop=pop, field=fld, err_rel_vs_err_rms_over_ref_maxdev=dv,
                                               h_acc_identity_reldev=ident, e_top_vs_C_value_reldev=dC,
                                               h_top_csv=fnum(hr["h_max_tested"]), h_top_plot=htop,
                                               extrapolation_csv=fnum(hr["extrapolation"]), extrapolation_plot=extrap,
                                               status="PASS" if (dv < 1e-8 and abs(ident) < 1e-8 and dC < 1e-8 and
                                                                 abs(htop / fnum(hr["h_max_tested"]) - 1) < 1e-12 and
                                                                 abs(extrap / fnum(hr["extrapolation"]) - 1) < 1e-8) else "FAIL"))
                            if checks[-1]["status"] != "PASS":
                                raise AssertionError(checks[-1])
                        xlo = h.min() / 2.5
                        xhi = max(hacc, hrk3, htop) * 3.0
                        ylo = 1e-15
                        yhi = max(tol_rel, e.max()) * 30
                        ax.axhspan(ylo, ROUNDOFF, color="0.85", lw=0, zorder=0)
                        ax.loglog(h, e, "o-", color=COL, ms=4.5, lw=1.2, zorder=3)
                        ax.axhline(tol_rel, color="k", ls="--", lw=1.0)
                        ax.axvline(hrk3, color="#009E73", ls="-", lw=1.2)
                        e_top_rel = er_top / ref
                        ax.annotate("", xy=(hacc, tol_rel), xytext=(htop, e_top_rel),
                                    arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.3, shrinkA=3, shrinkB=0))
                        xm = np.sqrt(htop * hacc); ym = np.sqrt(e_top_rel * tol_rel)
                        ax.text(xm, ym / 3.0, r"extrapolated $\times%d$" % int(round(extrap)), color="#CC79A7", fontsize=8,
                                ha="left", va="top", rotation=0)
                        ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
                        slope_guides(ax)
                        ax.set_title(ttl, fontsize=9)
                        ax.set_xlabel(r"$\Delta t$")
                        if icol == 0:
                            ax.set_ylabel(r"$\|u_{\Delta t}-u_{\mathrm{ref}}\|/\|u_{\mathrm{ref}}\|$")
                        rec.append(dict(k=k, t=t, t_minus_t0=t - tK, field=fld, dt=h.tolist(), err_rel=e.tolist(), eps_dx_rel=tol_rel, tol_kind=tol_kind,
                                        e_top_rel=e_top_rel,
                                        dt_RK3=hrk3, dt_acc=hacc, dt_top=htop, extrapolation=extrap, ref_rms=ref,
                                        source="E3 results/ladder.csv err_rel; h_acc.csv RK3_top3 %s (tol, h_RK3, h_acc)" % tol_kind))
                hdl = [Line2D([], [], color=COL, marker="o", ms=4.5, lw=1.2, label=r"$\|u_{\Delta t}-u_{\mathrm{ref}}\|/\|u_{\mathrm{ref}}\|$"),
                       Line2D([], [], color="k", ls="--", lw=1.0, label=(r"$\epsilon_{\Delta x}$: spatial error ($64^{3}$ vs $128^{3}$)" if SPACE
                                                                          else r"$\epsilon_{\mathrm{tol}}$: fixed tolerance")),
                       Line2D([], [], color="#009E73", lw=1.2, label=r"$\Delta t_{\mathrm{RK3}}(t)$: explicit run"),
                       Line2D([], [], color="#CC79A7", lw=1.3, label=r"extrapolation to $\Delta t_{\mathrm{acc}}$"),
                       Patch(color="0.85", label=r"round-off floor ($\leq10^{-13}$)")]
                fig.legend(handles=hdl, loc="upper left", bbox_to_anchor=(0.845, 0.80), fontsize=8.5)
                if footer:
                    ps.add_footer(fig, footer)
                return fig, rec
            own = common + [RDEF[pop]] + ([RDEF["yz"]] if plan["pops"] == "slab" and pop != "full" else []) + \
                [r"$t_0=%s$: start of the ladder (all steps restart from $u_{\mathrm{ref}}(t_0)$)" % (ps._fmt(tK) if K else "0")] + ext_defs
            fig, _ = draw(None)
            footer, srec = ps.definitions(fig, run, own, drop={"u", "u_ref", "\\Delta t", "\\Delta t_ref", "\\Delta t_0", "P", "n_P",
                                                              "\\epsilon_Deltax", "\\Delta t_RK3", "\\Delta t_acc", "\\Delta t_top",
                                                              "e_R", "e_top", "t_0", "n_ext", "R_s_ref", "u_Deltat", "\\epsilon_tol",
                                                              "d", "d_s", "d_f"})
            plt.close(fig)
            fig, rec = draw(footer)
            stem = "timestep_convergence_%s_%s_start%s" % (a.case, ptag, ("%g" % tK).replace(".", "p") if K else "0")
            out = ps.save(fig, os.path.join(a.out, stem + ".png"))
            json.dump(dict(case=a.case, start_k=K, t_0=tK, output_k=kk_K, region=pop, tol_kind=tol_kind, panels=rec, **srec),
                      open(os.path.join(jd, stem + ".json"), "w"), indent=1)
            written.append(out); record[stem] = rec
            print(out, flush=True)

    # ------------------------------------------------------------------ B2: one-step error vs dt, per region
    # one-step (local) tests are taken from the REFERENCE run (h = dt0/m, independent of the ladder start); times = the
    # own two outputs of the first ladder, rows from the first start that carries finite local_err at that output
    k1s = ladder_ks(k_first)

    def local_rows(k, pop, fld):
        for K in specs:
            rr = sorted([r for r in lad if int(r["start_k"]) == K and int(r["k"]) == k and r["pop"] == pop
                         and r["field"] == fld and r["m"] in ("1", "2", "4") and np.isfinite(fnum(r["local_err"]))],
                        key=lambda r: fnum(r["h"]))
            if len(rr) == 3:
                return K, rr
        return None, []
    have_local = all(local_rows(k, pop, fld)[1] or pop_empty(k, pop) for k in k1s for pop, _, _ in REGIONS for fld in FLDS)
    if not have_local:
        print("one-step figures skipped: no local-test rows at outputs", k1s, flush=True)
    for pop, ptag, pname in (REGIONS if have_local else []):
        def draw1(footer):
            nf = len(footer) if footer else 10
            title = r"one-step error, data grid $64^{3}$, region: %s" % pname
            fig = fig_frame(run, nf, title)
            axs = fig.subplots(2, 3, squeeze=False)
            rec = []
            for irow, k in enumerate(k1s):
                t = t_of_k[k]
                for icol, fld in enumerate(FLDS):
                    ax = axs[irow][icol]
                    K0, rr = local_rows(k, pop, fld)
                    if not rr:                             # empty population (checked above)
                        ax.set_title(r"$u=%s,\ t=%s$" % (FTEX[fld], ps._fmt(t)) + r" (region empty: $n_P=0$)", fontsize=9)
                        ax.set_xticks([]); ax.set_yticks([])
                        rec.append(dict(k=k, t=t, field=fld, empty="n_P = 0"))
                        continue
                    ref = fnum(rr[0]["ref_rms"])
                    hl = np.array([dt0 / int(r["m"]) for r in rr])
                    em = np.array([fnum(r["local_err"]) for r in rr]) / ref
                    et = np.array([fnum(r["local_pred_PE"]) for r in rr]) / ref
                    # L003: the theory column equals dt^4 ||PE|| with the SAME ||PE|| at every dt of one output
                    pe = et * ref / hl ** 4
                    has_th = bool(np.isfinite(et).all())      # local_pred_PE missing (no AD PE vector) -> no theory curve
                    dpe = float(np.max(np.abs(pe / pe[0] - 1))) if has_th else 0.0
                    if footer is None:
                        checks.append(dict(kind="one-step", k=k, pop=pop, field=fld, PE_const_reldev=dpe,
                                           status="PASS" if dpe < 1e-8 else "FAIL"))
                        if checks[-1]["status"] != "PASS":
                            raise AssertionError(checks[-1])
                    ylo = min(1e-18, np.nanmin(np.r_[em, et]) / 5)
                    if footer is None and not has_th:
                        print("no theory values at k=%d %s %s" % (k, pop, fld), flush=True)
                    yhi = max(1e-11, np.nanmax(np.r_[em, et]) * 50)
                    ax.axhspan(ylo, ROUNDOFF_1STEP, color="0.85", lw=0, zorder=0)
                    ax.loglog(hl, em, "o-", color=COL, ms=4.5, lw=1.2, zorder=3)
                    if has_th:
                        ax.loglog(hl, et, "s--", color=COL_TH, ms=4, lw=1.2, zorder=3)
                    ax.set_xlim(hl.min() / 1.6, hl.max() * 1.6); ax.set_ylim(ylo, yhi)
                    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                    ax.set_title(r"$u=%s,\ t=%s$" % (FTEX[fld], ps._fmt(t)), fontsize=9)
                    ax.set_xlabel(r"$\Delta t$")
                    if icol == 0:
                        ax.set_ylabel(r"one-step error $/\|u_{\mathrm{ref}}\|$")
                    rec.append(dict(k=k, t=t, field=fld, dt=hl.tolist(), measured_rel=em.tolist(), theory_rel=et.tolist(),
                                    ref_rms=ref, source="E3 results/ladder.csv local_err, local_pred_PE (start_k %d rows)" % K0))
            hdl = [Line2D([], [], color=COL, marker="o", ms=4.5, lw=1.2, label=r"measured: $\|\Phi_{\Delta t}-u_{\mathrm{ref}}\|/\|u_{\mathrm{ref}}\|$"),
                   Line2D([], [], color=COL_TH, marker="s", ms=4, ls="--", lw=1.2, label=r"theory: $\Delta t^{4}\|\mathrm{PE}\|/\|u_{\mathrm{ref}}\|$"),
                   Patch(color="0.85", label=r"round-off floor ($\leq2.2\cdot10^{-16}$)")]
            fig.legend(handles=hdl, loc="upper left", bbox_to_anchor=(0.845, 0.80), fontsize=8.0)
            if footer:
                ps.add_footer(fig, footer)
            return fig, rec
        own = common[:1] + [r"$u_{\mathrm{ref}}$: reference run ($\Delta t_{\mathrm{ref}}=\Delta t_0/8$, $\Delta t_0=%s$)" % ps._fmt(dt0),
                            r"measured: $\|\Phi_{\Delta t}-u_{\mathrm{ref}}\|$ stands for $\|\Phi_{\Delta t}(u_{\mathrm{ref}}(t))-u_{\mathrm{ref}}(t+\Delta t)\|$, $\Phi_{\Delta t}$: one RK3 step of size $\Delta t$ (E3 local test, $\Delta t=\Delta t_0/m$, $m=1,2,4$)",
                            r"$\mathrm{PE}=[-f''(f,f'f)+f'(f''(f,f))-f'(f'(f'f))]/24$: RK3 principal local-error vector (AD, E3), "
                            r"$\Phi_{\Delta t}(u)-u(t+\Delta t)=\Delta t^{4}\mathrm{PE}+O(\Delta t^{5})$",
                            r"$f(u)$: right-hand side of $\partial_tu=f(u)$ (spatial discretisation of the equations above)",
                            common[3], common[4], RDEF[pop]] + ([RDEF["yz"]] if plan["pops"] == "slab" and pop != "full" else []) + \
              [r"grey band: relative error $\leq2.2\cdot10^{-16}$ (float64 unit round-off, relative to $\|u_{\mathrm{ref}}\|$)"]
        fig, _ = draw1(None)
        footer, srec = ps.definitions(fig, run, own, drop={"u", "u_ref", "\\Delta t", "\\Delta t_ref", "\\Delta t_0", "P", "n_P",
                                                           "\\Phi_Deltat", "f", "m", "R_s_ref", "d", "d_s", "d_f"})
        plt.close(fig)
        fig, rec = draw1(footer)
        stem = "onestep_error_%s_%s" % (a.case, ptag)
        out = ps.save(fig, os.path.join(a.out, stem + ".png"))
        json.dump(dict(case=a.case, region=pop, panels=rec, **srec), open(os.path.join(jd, stem + ".json"), "w"), indent=1)
        written.append(out)
        print(out, flush=True)
    json.dump(checks, open(os.path.join(jd, "stepconv_checks_%s.json" % a.case), "w"), indent=1)
    print("checks", len(checks), "all PASS", "| figures", len(written), flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
