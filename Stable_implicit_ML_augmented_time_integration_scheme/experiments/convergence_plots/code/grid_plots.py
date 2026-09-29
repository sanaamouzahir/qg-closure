"""Grid-convergence figures (part A of the 2026-09-28 request), from EXISTING data only (no simulation).

A1  grid_law_<lane>        r_Nf/r_Nc (stiffness ratio of the fine over the coarse grid) vs t, reference N_f/N_c = 2,
                           pre-registered band [1.7, 2.3] shaded.
A2  grid_reldiff_<lane>    eps_q = |q_f - q_c|/|q_f| vs t (log axis), one fixed colour per key quantity.
A3  profiles_<field>_<lane>_grids   made by `python -m runplots.make_plots --grids` (run_conv.slurm); the existing
                           Q10 grid_comparison and P3 family *_grids figures are COPIED here (copy_existing).
A4  BLOBc three grids: grid_Mcold_<lane>, grid_tlast_<lane>, grid_t50_<lane>.
Sources (read-only): runs' tables/diagnostics.csv, fronts.csv, compare_*.csv, snapshots/cons_t*.npy (centre-8 means via
the archived compare_centre.py metrics(), the code path that wrote compare_centre_64_128.csv).  Every plotted number is
checked against its source table (L003) and the check log is written to json/checks_<lane>.json.
Writes only below experiments/convergence_plots/grid/<case>/{png,pdf,json}/.
Usage: python grid_plots.py [--only KEY ...] [--copy-only]
"""
import argparse
import glob
import sys
import hashlib
import importlib.util
import shutil

from conv_common import *   # noqa: F401,F403
from conv_common import (C, EXP, P1F, P2F, P3F, QCOL, BAND_KW, Run, run_dir, plot_paths, read_csv_rows, col, fnum,
                         pair_nearest, reldiff, header_text, save, check_equal, out_dir, np, plt, json, os, math)

PAIR_TOL_P12 = 2e-3        # compare_centre.py / diag_merge pairing rule
CC_SRC = os.path.join(EXP, P2F, "cases", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3", "runs", "N128_t1.2",
                      "code", "compare_centre.py")

CASES = [
    dict(key="Q10", kind="P2", fam=P2F, case="blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2",
         runs=["N64_t1.2", "N128_t1.1"]),
    dict(key="Q1", kind="P2", fam=P2F, case="blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3",
         runs=["N64_t1.2", "N128_t1.2"]),
    dict(key="K1", kind="P2", fam=P2F, case="blast_g1.667_kappa0.216T1_mu1e-6_T01e-3", runs=["N64_t1.2", "N128_t1.2"]),
    dict(key="G125", kind="P2", fam=P2F, case="blast_g1.25_kappa0.216T3_mu1e-6_T01e-3", runs=["N64_t1.2", "N128_t1.2"]),
    dict(key="C3", kind="P2", fam=P2F, case="blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", runs=["N64_t1.2", "N128_t1.2"]),
    dict(key="S", kind="P2", fam=P2F, case="blast_g1.667_kappa0_mu1e-6_T01e-3", runs=["N64_t1.2", "N128_t1.2"]),
    dict(key="P1", kind="P1", fam=P1F, case="hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7",
         runs=["N64_t2.0", "N128_t2.0"]),
    dict(key="TGV", kind="P3", fam=P3F, case="TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", runs=["N64_t4.5", "N128_t4.5"],
         quant=["c8_T", "c8_rho", "E_kin_over_E_kin0"]),
    dict(key="KH", kind="P3", fam=P3F, case="KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", runs=["N64_t2.0", "N128_t2.0"],
         quant=["theta", "theta_T"]),
    dict(key="SLAB", kind="P3", fam=P3F, case="SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6",
         runs=["N64_t0.72", "N128_t0.72"], quant=["x_T", "x_s"]),
    dict(key="BLOBc", kind="P3", fam=P3F, case="BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6",
         runs=["N64_t1.0", "N128_t1.0", "N256_t0.6"], quant=["x_s", "M_cold", "V_cold"]),
]

LAB = {"rho_c": r"$\rho_{\mathrm{c}}$", "T_c": r"$T_{\mathrm{c}}$", "alpha": r"$\max\alpha_v$", "R_s": r"$R_s$",
       "mach": r"$\max|\mathbf{v}|/c$", "Tmax": r"$\max T$", "rhomin": r"$\min\rho$",
       "r_hi": r"$r_{\mathrm{hi}}$", "r_lo": r"$r_{\mathrm{lo}}$",
       "c8_T": r"$T_{\mathrm{c}}$", "c8_rho": r"$\rho_{\mathrm{c}}$", "E_kin_over_E_kin0": r"$E_{\mathrm{kin}}/E_{\mathrm{kin},0}$",
       "theta": r"$\theta$", "theta_T": r"$\theta_T$", "x_T": r"$x_T$", "x_s": r"$x_s$",
       "M_cold": r"$M_{\mathrm{cold}}$", "V_cold": r"$V_{\mathrm{cold}}$"}

EPS_DEF = r"$\epsilon_q=|q_f-q_c|/|q_f|$"
EPS_TXT = r"$q_f,\ q_c$: the quantity $q$ on the finer ($N_f^{3}$) and coarser ($N_c^{3}$) grid at paired outputs"
RATIO_REF = [r"$N_f,\ N_c$: cells per direction of the finer and coarser grid", r"shaded: pre-registered band $1.7\leq r_{N_f}/r_{N_c}\leq2.3$",
             r"dashed: $r_{N_f}/r_{N_c}=N_f/N_c=2$ (stiffness $\propto1/\Delta x$ at fixed state)"]


def lane_of(runs):
    return C.base_lane(runs[-1].lane)


def cc_module():
    spec = importlib.util.spec_from_file_location("compare_centre_archived", CC_SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def centre_rows(cc, r64, r128):
    """centre-8 means per paired output, exactly as compare_centre.py main() (pairing |t128 - t64| <= 2e-3)"""
    m64, s64 = cc.load_run(r64)
    m128, s128 = cc.load_run(r128)
    for m, rd_ in ((m64, r64), (m128, r128)):
        if not all(k in m for k in ("gamma", "R", "cv", "kappa0")):
            # old-lane run_meta (S) lacks the EOS keys: take them from the run's run.json (written from its case JSON)
            rj = json.load(open(os.path.join(rd_, "setup", "run.json")))
            m.update(gamma=rj["gamma"], R=rj["R"], cv=rj["R"] / (rj["gamma"] - 1.0), kappa0=rj["kappa0"])
    rows = []
    for t64 in sorted(s64):
        t128 = min(s128, key=lambda t: abs(t - t64)) if s128 else None
        if t128 is None or abs(t128 - t64) > 2e-3:
            continue
        A = cc.metrics(np.load(s64[t64]), m64)
        B = cc.metrics(np.load(s128[t128]), m128)
        rows.append(dict(t64=t64, t128=t128, c8_rho_mean_64=A["c8_rho_mean"], c8_rho_mean_128=B["c8_rho_mean"],
                         c8_T_mean_64=A["c8_T_mean"], c8_T_mean_128=B["c8_T_mean"]))
    return rows


# ---------------------------------------------------------------------------------------------------- figures
def fig_ratio(runs, curves, P, stem, extra, checks):
    """curves: list of dict(t, ratio, Nc, Nf)"""
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.axhspan(1.7, 2.3, **BAND_KW)
    ax.axhline(2.0, **C.EXACT_KW)
    data = dict(kind="grid_law", band=[1.7, 2.3], reference=2.0, curves=[])
    for c in curves:
        ax.plot(c["t"], c["ratio"], "o-", ms=3, lw=1.0, color=C.grid_color(c["Nf"]), ls=C.grid_ls(c["Nf"]),
                label=rf"$N_c={c['Nc']},\ N_f={c['Nf']}$")
        data["curves"].append(dict(Nc=c["Nc"], Nf=c["Nf"], t=list(map(float, c["t"])), ratio=list(map(float, c["ratio"])),
                                   source=c["source"]))
    v = np.concatenate([np.asarray(c["ratio"], float) for c in curves])
    v = v[np.isfinite(v)]
    ax.set_ylim(min(1.5, v.min() - 0.1), max(2.5, v.max() + 0.1))
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$r_{N_f}/r_{N_c}$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    ax.set_title(header_text(runs), fontsize=7, pad=6)
    data["checks"] = checks
    return save(fig, P, stem, data, runs, extra_defs=list(extra) + RATIO_REF)


def fig_reldiff(runs, series, P, stem, extra, checks, pair_styles=None):
    """series: list of dict(q, t, eps, pair=(Nc, Nf)); one fixed colour per quantity (order of first appearance)"""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    qs = list(dict.fromkeys(s["q"] for s in series))
    colq = {q: QCOL[i] for i, q in enumerate(qs)}
    pairs = list(dict.fromkeys(tuple(s["pair"]) for s in series))
    pls = {p: ("-", "o") if i == 0 else ("--", "s") for i, p in enumerate(pairs)}
    data = dict(kind="grid_reldiff", definition="eps_q = |q_f - q_c| / |q_f|", series=[], colours=colq)
    allv = []
    for s in series:
        ls, mk = pls[tuple(s["pair"])]
        e = np.asarray(s["eps"], float)
        e_pl = np.where(e > 0, e, np.nan)                     # log axis: exact zeros (identical values) are not drawn
        lab = LAB[s["q"]] if tuple(s["pair"]) == pairs[0] else None
        ax.plot(s["t"], e_pl, ls=ls, marker=mk, ms=2.5, lw=1.0, color=colq[s["q"]], label=lab)
        allv.append(e_pl[np.isfinite(e_pl)])
        data["series"].append(dict(q=s["q"], pair=list(s["pair"]), t=list(map(float, s["t"])), eps=[float(x) for x in e],
                                   n_zero=int(np.sum(e == 0)), n_undefined=int(np.sum(~np.isfinite(e))),
                                   source=s["source"]))
    ax.axhline(0.1, **C.REF_KW)
    ax.set_yscale("log")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\epsilon_q$")
    if len(pairs) > 1:
        for p in pairs:
            ax.plot([], [], color="k", ls=pls[p][0], marker=pls[p][1], ms=2.5, label=rf"$N_c={p[0]},\ N_f={p[1]}$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    ax.set_title(header_text(runs), fontsize=7, pad=6)
    data["checks"] = checks
    ex = [EPS_DEF, EPS_TXT, r"dotted: $\epsilon_q=0.1$",
          r"points with $q_f=q_c$ exactly ($\epsilon_q=0$) or undefined $q$ are not drawn (counts in the sidecar)"]
    if len(pairs) == 1:
        ex.insert(2, rf"$N_c={pairs[0][0]}$, $N_f={pairs[0][1]}$")
    return save(fig, P, stem, data, runs, extra_defs=ex + list(extra))


# ---------------------------------------------------------------------------------------------------- P2 cases
def do_p2(cfg, cc, written, checks):
    r64, r128 = [run_dir(cfg["fam"], cfg["case"], r) for r in cfg["runs"]]
    runs = [Run(r64), Run(r128)]
    lane = lane_of(runs)
    P = plot_paths("grid", cfg["case"])
    d64 = read_csv_rows(os.path.join(r64, "tables", "diagnostics.csv"))
    d128 = read_csv_rows(os.path.join(r128, "tables", "diagnostics.csv"))
    t64, t128 = col(d64, "t"), col(d128, "t")
    pairs = pair_nearest(t64, t128, PAIR_TOL_P12)
    i64 = [i for i, _ in pairs]; i128 = [j for _, j in pairs]
    tp = t64[i64]
    cmp_diag = os.path.join(r128, "tables", "compare_diag_64_128.csv")
    kappa0 = float(runs[0].params["kappa0"])
    # ---- A1
    if kappa0 > 0:
        key = "ratio_cv_over_ac_3vmag"
        ratio = col(d128, key)[i128] / col(d64, key)[i64]
        if os.path.exists(cmp_diag):
            cd = read_csv_rows(cmp_diag)
            tc = col(cd, "t64")
            jj = [int(np.argmin(np.abs(tc - t))) for t in tp]
            check_equal(f"{lane} A1 ratio vs compare_diag_64_128.csv", ratio, col(cd, key + "_ratio_128_64")[jj], log=checks)
            check_equal(f"{lane} A1 t64 vs compare_diag", tp, tc[jj], log=checks)
        check_equal(f"{lane} A1 ratio = diagnostics.csv {key} 128 / 64", ratio,
                    np.array([fnum(d128[j][key]) / fnum(d64[i][key]) for i, j in pairs]), log=checks)
        written.append(fig_ratio(runs, [dict(t=tp, ratio=ratio, Nc=64, Nf=128,
                                             source=f"tables/diagnostics.csv {key}, both runs")], P,
                                 f"grid_law_{lane}", [r"$r_N=\lambda_{\mathrm{diff}}/\lambda_{\mathrm{ac}}$ on the $N^{3}$ grid "
                                                      r"(ratio column of diagnostics.csv)",
                                                      r"outputs paired by nearest $t$, $|t_{128}-t_{64}|\leq2\cdot10^{-3}$, "
                                                      r"$t=t_{64}$"], checks))
    # ---- A2 centre-8 (compare_centre.py metrics on the snapshots)
    crow = centre_rows(cc, r64, r128)
    cmp_c = os.path.join(r128, "tables", "compare_centre_64_128.csv")
    if os.path.exists(cmp_c):
        tab = read_csv_rows(cmp_c)
        if len(tab) != len(crow):
            raise AssertionError(f"{lane}: {len(crow)} centre rows vs {len(tab)} in compare_centre_64_128.csv")
        for k in ("t64", "t128", "c8_rho_mean_64", "c8_rho_mean_128", "c8_T_mean_64", "c8_T_mean_128"):
            check_equal(f"{lane} A2 {k} recomputed vs compare_centre_64_128.csv", [r[k] for r in crow], col(tab, k),
                        rtol=1e-13, log=checks)
        src_c = "tables/compare_centre_64_128.csv (recomputed from snapshots: identical)"
    else:
        src_c = f"snapshots/cons_t*.npy via {os.path.relpath(CC_SRC, EXP)} metrics() (no compare_centre table for this case)"
        with open(os.path.join(P.json, f"compare_centre_recomputed_{lane}.json"), "w") as fh:
            json.dump(dict(source=src_c, rows=crow), fh)
    tc = np.array([r["t64"] for r in crow])
    series = [dict(q="rho_c", t=tc, eps=reldiff([r["c8_rho_mean_128"] for r in crow], [r["c8_rho_mean_64"] for r in crow]),
                   pair=(64, 128), source=src_c + " c8_rho_mean"),
              dict(q="T_c", t=tc, eps=reldiff([r["c8_T_mean_128"] for r in crow], [r["c8_T_mean_64"] for r in crow]),
                   pair=(64, 128), source=src_c + " c8_T_mean")]
    extra = [r"$\rho_{\mathrm{c}},\ T_{\mathrm{c}}$: means over the 8 cells touching $\mathbf{x}_c$"]
    if kappa0 > 0:
        a64, a128 = col(d64, "max_alpha_cv")[i64], col(d128, "max_alpha_cv")[i128]
        series.append(dict(q="alpha", t=tp, eps=reldiff(a128, a64), pair=(64, 128), source="diagnostics.csv max_alpha_cv"))
        extra.append(r"$\alpha_v=\kappa(T)/(\rho c_v)$, max over all $N^{3}$ cells")
        if os.path.exists(cmp_diag):
            cd = read_csv_rows(cmp_diag); tcd = col(cd, "t64"); jj = [int(np.argmin(np.abs(tcd - t))) for t in tp]
            check_equal(f"{lane} A2 max_alpha_cv 64 vs compare_diag", a64, col(cd, "max_alpha_cv_64")[jj], log=checks)
            check_equal(f"{lane} A2 max_alpha_cv 128 vs compare_diag", a128, col(cd, "max_alpha_cv_128")[jj], log=checks)
    # R_s and max Mach: runplots Run histories (front flags applied: undefined R_s = NaN), checked vs the csv column
    for q, hk in (("R_s", "r_pjump"), ("mach", "maxmach")):
        h64, h128 = runs[0].history[hk], runs[1].history[hk]
        for rr, dd, h in ((runs[0], d64, h64), (runs[1], d128, h128)):
            csvv = col(dd, rr.history_source[hk])
            fin = np.isfinite(h)
            check_equal(f"{lane} A2 {q} ({rr.params['N']}) history = diagnostics.csv {rr.history_source[hk]} where defined",
                        h[fin], csvv[fin], log=checks)
        series.append(dict(q=q, t=tp, eps=reldiff(h128[i128], h64[i64]), pair=(64, 128),
                           source=f"diagnostics.csv {runs[0].history_source[hk]} (runplots front flags)"))
    extra.append(r"outputs paired by nearest $t$, $|t_{128}-t_{64}|\leq2\cdot10^{-3}$, $t=t_{64}$")
    written.append(fig_reldiff(runs, series, P, f"grid_reldiff_{lane}", extra, checks))
    return P, lane


# ---------------------------------------------------------------------------------------------------- P1
def fronts_mean(path, level, times):
    rows = read_csv_rows(path)
    out = []
    for t in times:
        rr = [r for r in rows if abs(fnum(r["t"]) - t) <= 1e-9 * max(1.0, t) and abs(fnum(r["level"]) - level) < 1e-12]
        if len(rr) != 3 or any(r["status"] != "ok" for r in rr):
            out.append(float("nan"))
        else:
            out.append(float(np.mean([fnum(r["radius"]) for r in rr])))
    return np.array(out)


def do_p1(cfg, written, checks):
    r64, r128 = [run_dir(cfg["fam"], cfg["case"], r) for r in cfg["runs"]]
    runs = [Run(r64), Run(r128)]
    lane = lane_of(runs)
    P = plot_paths("grid", cfg["case"])
    d64 = read_csv_rows(os.path.join(r64, "tables", "diagnostics.csv"))
    d128 = read_csv_rows(os.path.join(r128, "tables", "diagnostics.csv"))
    t64, t128 = col(d64, "t"), col(d128, "t")
    pairs = pair_nearest(t64, t128, PAIR_TOL_P12)
    i64 = [i for i, _ in pairs]; i128 = [j for _, j in pairs]
    tp = t64[i64]
    r_64 = col(d64, "dt_acoustic") / col(d64, "dt_heat_cv")
    r_128 = col(d128, "dt_acoustic") / col(d128, "dt_heat_cv")
    ratio = r_128[i128] / r_64[i64]
    check_equal(f"{lane} A1 ratio = (dt_acoustic/dt_heat_cv) 128 / 64 from diagnostics.csv", ratio,
                np.array([(fnum(d128[j]["dt_acoustic"]) / fnum(d128[j]["dt_heat_cv"])) /
                          (fnum(d64[i]["dt_acoustic"]) / fnum(d64[i]["dt_heat_cv"])) for i, j in pairs]), log=checks)
    written.append(fig_ratio(runs, [dict(t=tp, ratio=ratio, Nc=64, Nf=128,
                                         source="tables/diagnostics.csv dt_acoustic/dt_heat_cv, both runs")], P,
                             f"grid_law_{lane}",
                             [r"$r_N=\max[\kappa(T)/(\rho c_v)]/(0.1\,\Delta x\max(\sum_i|v_i|+3c))$ on the $N^{3}$ grid "
                              r"$=\Delta t_{\mathrm{ac}}/\Delta t_{\mathrm{heat}}$ of diagnostics.csv (the CFL factor cancels; "
                              r"no $\lambda$ columns in the P1 table)", r"$\mathbf{v}=(v_1,v_2,v_3)$",
                              r"outputs paired by nearest $t$, $|t_{128}-t_{64}|\leq2\cdot10^{-3}$, $t=t_{64}$"], checks))
    A = float(runs[0].params["ic"]["A"])
    lev_hi, lev_lo = (1.0 + A) / 2.0, 2.0
    series = []
    for q, c in (("Tmax", "T_max"), ("rhomin", "rho_min"), ("mach", "mach_max")):
        series.append(dict(q=q, t=tp, eps=reldiff(col(d128, c)[i128], col(d64, c)[i64]), pair=(64, 128),
                           source=f"diagnostics.csv {c}"))
    for q, lev in (("r_hi", lev_hi), ("r_lo", lev_lo)):
        f64 = fronts_mean(os.path.join(r64, "tables", "fronts.csv"), lev, t64[i64])
        f128 = fronts_mean(os.path.join(r128, "tables", "fronts.csv"), lev, t128[i128])
        series.append(dict(q=q, t=tp, eps=reldiff(f128, f64), pair=(64, 128),
                           source=f"fronts.csv level {lev} radius, mean over the 3 spots"))
    extra = [r"$r_{\mathrm{hi}},\,r_{\mathrm{lo}}=\frac{1}{3}\sum_{k=1}^{3}(3n_k\Delta x^{3}/(4\pi))^{1/3}$",
             r"$n_k$: cells of the connected set $T\geq T_{\mathrm{lev}}$ containing $\mathbf{x}_k$ (fronts.csv)",
             rf"$T_{{\mathrm{{lev}}}}=(1+A)/2={C._fmt(lev_hi)}$ (hi), ${C._fmt(lev_lo)}$ (lo)",
             r"outputs paired by nearest $t$, $|t_{128}-t_{64}|\leq2\cdot10^{-3}$, $t=t_{64}$"]
    written.append(fig_reldiff(runs, series, P, f"grid_reldiff_{lane}", extra, checks))
    return P, lane


# ---------------------------------------------------------------------------------------------------- P3
def do_p3(cfg, written, checks):
    rds = [run_dir(cfg["fam"], cfg["case"], r) for r in cfg["runs"]]
    runs = [Run(d) for d in rds]
    lane = lane_of(runs)
    P = plot_paths("grid", cfg["case"])
    tabs = []
    for c, f in zip(rds[:-1], rds[1:]):
        Nc = int(json.load(open(os.path.join(c, "setup", "run.json")))["N"])
        Nf = int(json.load(open(os.path.join(f, "setup", "run.json")))["N"])
        p = os.path.join(f, "tables", f"compare_grid_{Nc}_{Nf}.csv")
        tabs.append((Nc, Nf, p, read_csv_rows(p)))
    curves, series = [], []
    for Nc, Nf, p, rows in tabs:
        t = col(rows, "t")
        ratio = col(rows, "ratio_cv_over_ac_3vmag_ratio_f_c")
        check_equal(f"{lane} A1 ratio_f_c = ratio_f / ratio_c ({Nc}/{Nf})", ratio,
                    col(rows, "ratio_cv_over_ac_3vmag_f") / col(rows, "ratio_cv_over_ac_3vmag_c"), log=checks)
        rel = os.path.relpath(p, EXP)
        curves.append(dict(t=t, ratio=ratio, Nc=Nc, Nf=Nf, source=rel + " ratio_cv_over_ac_3vmag_ratio_f_c"))
        for q in cfg["quant"]:
            series.append(dict(q=q, t=t, eps=reldiff(col(rows, q + "_f"), col(rows, q + "_c")), pair=(Nc, Nf),
                               source=rel + f" {q}_f, {q}_c"))
    pair_txt = r"outputs paired as in the P3 grid test: $|t_f-t_c|\leq0.1\Delta t_{\mathrm{save}}$, $t=t_c$"
    extra1 = [r"$r_N=\lambda_{\mathrm{diff}}/\lambda_{\mathrm{ac}}$ on the $N^{3}$ grid (ratio column of diagnostics.csv)",
              pair_txt]
    if cfg["key"] == "BLOBc":
        extra1.append(r"$N_f=256$ run ends at $t=0.6$")
    written.append(fig_ratio(runs, curves, P, f"grid_law_{lane}", extra1, checks))
    extra2 = [pair_txt]
    if cfg["key"] == "TGV":
        extra2.insert(0, r"$\rho_{\mathrm{c}},\ T_{\mathrm{c}}$: means over the 8 cells touching $(0.5,0.5,0.5)$")
    if cfg["key"] == "BLOBc":
        extra2.append(r"$x_s$ undefined after the shock wraps ($t\geq0.35$)")
    written.append(fig_reldiff(runs, series, P, f"grid_reldiff_{lane}", extra2, checks))
    if cfg["key"] == "BLOBc":
        do_blobc(runs, rds, P, lane, written, checks)
    return P, lane


def crossing(t, f, lev):
    """first t with f(t) < lev, linear interpolation between the bracketing outputs"""
    i = int(np.where(f < lev)[0][0])
    return float(t[i - 1] + (lev - f[i - 1]) * (t[i] - t[i - 1]) / (f[i] - f[i - 1]))


def do_blobc(runs, rds, P, lane, written, checks):
    Ns = [int(r.params["N"]) for r in runs]
    tm, fm = [], []
    for d in rds:
        rows = read_csv_rows(os.path.join(d, "tables", "diagnostics.csv"))
        t = col(rows, "t"); M = col(rows, "M_cold")
        tm.append(t); fm.append(M / M[0])
    # M_cold(t)/M_cold(0), three grids
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    data = dict(kind="blobc_Mcold", curves=[])
    for N, t, f in zip(Ns, tm, fm):
        fp = np.where(f > 0, f, np.nan)
        ax.plot(t, fp, color=C.grid_color(N), ls=C.grid_ls(N), lw=1.1, label=rf"$N={N}^{{3}}$")
        data["curves"].append(dict(N=N, t=list(map(float, t)), M_over_M0=[float(x) for x in f],
                                   source="tables/diagnostics.csv M_cold"))
    for lev in (0.5, 1e-3):
        ax.axhline(lev, **C.REF_KW)
    ax.set_yscale("log"); ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$M_{\mathrm{cold}}(t)/M_{\mathrm{cold}}(0)$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    ax.set_title(header_text(runs), fontsize=7, pad=6)
    written.append(save(fig, P, f"grid_Mcold_{lane}", data, runs,
                        extra_defs=[r"dotted: $M_{\mathrm{cold}}/M_{\mathrm{cold}}(0)=0.5$ and $10^{-3}$",
                                    r"outputs with $M_{\mathrm{cold}}=0$ (no cold gas left) are not drawn on the log axis"]))
    # t_last and t50, Richardson from the three grids
    ref = {"tlast": dict(lev=1e-3, vals=(0.4531, 0.4830, 0.4928), p=1.62, ext=0.497),
           "t50": dict(lev=0.5, vals=(0.1280, 0.1298, 0.1319), p=-0.31, ext=None)}
    for name, rd in ref.items():
        tx = np.array([crossing(t, f, rd["lev"]) for t, f in zip(tm, fm)])
        p = math.log2((tx[1] - tx[0]) / (tx[2] - tx[1]))
        ext = tx[2] + (tx[2] - tx[1]) / (2.0 ** p - 1.0)
        # L003: the recomputed times / order equal the P3_DESIGN verdict-log numbers to their printed digits
        rec = dict(check=f"{lane} {name} vs P3_DESIGN.md sec. 8 verdict log", computed=list(map(float, tx)), p=p, ext=ext,
                   logged=list(rd["vals"]), logged_p=rd["p"], logged_ext=rd["ext"])
        dv = np.abs(tx - np.array(rd["vals"]))
        rec["max_abs_diff_times"] = float(dv.max())
        rec["status"] = "PASS" if (dv.max() <= 1.0e-4 + 1e-12 and abs(round(p, 2) - rd["p"]) < 1e-9 and
                                   (rd["ext"] is None or abs(round(ext, 3) - rd["ext"]) < 1e-9)) else "FAIL"
        if dv.max() > 5e-5:
            rec["note"] = "differences of <= 1e-4 are last-digit rounding of the logged 4-decimal values"
        checks.append(rec)
        if rec["status"] != "PASS":
            raise AssertionError(rec)
        dx = 1.0 / np.array(Ns, float)
        err = np.abs(tx - ext)
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for N, x, e in zip(Ns, dx, err):
            ax.loglog([x], [e], "o", ms=5, color=C.grid_color(N), label=rf"$N={N}^{{3}}$")
        xx = np.geomspace(dx.min() / 1.3, dx.max() * 1.3, 50)
        ax.loglog(xx, err[-1] * (xx / dx[-1]) ** p, **C.EXACT_KW, label=rf"$\propto\Delta x^{{{p:.2f}}}$")
        sym = r"t_{\mathrm{last}}" if name == "tlast" else r"t_{50}"
        syminf = r"t_{\mathrm{last},\infty}" if name == "tlast" else r"t_{50,\infty}"
        ax.set_xlabel(r"$\Delta x$"); ax.set_ylabel(rf"$|{sym}-{syminf}|$")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        ax.set_title(header_text(runs), fontsize=7, pad=6)
        lev_txt = r"10^{-3}" if name == "tlast" else r"0.5"
        ex = [rf"${sym}$: first $t$ with $M_{{\mathrm{{cold}}}}(t)<{lev_txt}\,M_{{\mathrm{{cold}}}}(0)$ (linear interpolation between outputs)",
              rf"${sym}={tx[0]:.4f},\,{tx[1]:.4f},\,{tx[2]:.4f}$ at $N=64,128,256$",
              rf"$p=\log_2(({sym}^{{128}}-{sym}^{{64}})/({sym}^{{256}}-{sym}^{{128}}))={p:.2f}$",
              rf"${syminf}={sym}^{{256}}+({sym}^{{256}}-{sym}^{{128}})/(2^{{p}}-1)={ext:.4f}$",
              r"three grids fix $p$ and the limit exactly, so the three points lie on the line by construction"]
        if name == "t50":
            ex.append(rf"${sym}$ shows NO monotone convergence: the differences grow under refinement ($p={p:.2f}<0$); "
                      rf"${syminf}$ is formal only")
        data = dict(kind=f"blobc_{name}", N=Ns, dx=list(map(float, dx)), t=list(map(float, tx)), p=p, t_inf=ext,
                    abs_err=list(map(float, err)), level=rd["lev"], source="tables/diagnostics.csv M_cold (3 runs)")
        written.append(save(fig, P, f"grid_{name}_{lane}", data, runs, extra_defs=ex))


# ---------------------------------------------------------------------------------------------------- A3 copies
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def copy_existing(log):
    """Q10 grid_comparison and the P3 family *_grids figures -> grid/<case>/{png,pdf,json} (sha-checked copies)"""
    jobs = []
    q10 = os.path.join(EXP, P2F, "cases", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2", "grid_comparison")
    for sub in ("png", "pdf", "json"):
        for f in sorted(glob.glob(os.path.join(q10, sub, "*"))):
            jobs.append((f, "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2", sub))
    fam = os.path.join(EXP, P3F, "family_plots")
    for lane, case in (("TGV_k2", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6"),
                       ("KH_k2", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6"),
                       ("SLABp_k2", "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6"),
                       ("BLOBc_k1", "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6")):
        for sub, ext in (("png", "png"), ("pdf", "pdf"), ("json", "json")):
            for f in sorted(glob.glob(os.path.join(fam, sub, f"profiles_*_{lane}_grids.{ext}"))):
                jobs.append((f, case, sub))
    for src, case, sub in jobs:
        d = out_dir("grid", case, sub)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, os.path.basename(src))
        shutil.copyfile(src, dst)
        a, b = sha(src), sha(dst)
        if a != b:
            raise RuntimeError(f"sha mismatch copying {src}")
        log.append(dict(src=os.path.relpath(src, EXP), dst=os.path.relpath(dst, EXP), sha256=a))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--copy-only", action="store_true")
    a = ap.parse_args()
    C.apply_style()
    manifest = dict(copies=[], cases={})
    copy_existing(manifest["copies"])
    if a.copy_only:
        print(json.dumps(manifest, indent=1)); return
    cc = cc_module()
    failed = []
    for cfg in CASES:
        if a.only and cfg["key"] not in a.only:
            continue
        written, checks = [], []
        try:
            if cfg["kind"] == "P2":
                P, lane = do_p2(cfg, cc, written, checks)
            elif cfg["kind"] == "P1":
                P, lane = do_p1(cfg, written, checks)
            else:
                P, lane = do_p3(cfg, written, checks)
            with open(os.path.join(P.json, f"checks_{lane}.json"), "w") as fh:
                json.dump(checks, fh, indent=1)
            manifest["cases"][cfg["key"]] = dict(case=cfg["case"], figures=[os.path.relpath(w, EXP) for w in written],
                                                 n_checks=len(checks),
                                                 all_pass=all(c.get("status") == "PASS" for c in checks))
            print(f"[grid {cfg['key']}] {len(written)} figures, {len(checks)} checks PASS", flush=True)
        except Exception as e:                                  # noqa: BLE001  (report and continue with the next case)
            import traceback
            traceback.print_exc()
            failed.append((cfg["key"], repr(e)))
    manifest["failed"] = failed
    tag = "_".join(a.only) if a.only else "all"
    os.makedirs(out_dir("grid"), exist_ok=True)
    with open(out_dir("grid", f"manifest_grid_{tag}.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("FAILED:", failed if failed else "none", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
