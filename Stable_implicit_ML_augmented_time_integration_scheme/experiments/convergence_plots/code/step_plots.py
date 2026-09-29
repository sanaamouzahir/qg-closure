"""Step-size convergence figures (part B of the 2026-09-28 request), from the EXISTING E3 results only.

B1  step_error_vs_h_<E3 case>[_sKK]   per ladder spec (from-IC and each restart @K), one panel per population and two
    output times (middle, last): the measured time error e(h) of every rung for rho, rho v, E (log-log), guide lines
    prop. h^2 and h^3, the spatial tolerance of each field (horizontal), h_RK3(t) and the RK3_top3 h_acc(t) (vertical).
    Adds to the E3 ladder plots (field E only, no tolerance, no h_RK3 / h_acc marks).
B2  step_size_summary: per spec and population, e(h_RK3)/eps_dx (RK3_top3 extrapolation to the time-local h_RK3, max over
    outputs and fields; and the measured e(h_top)/eps_dx) and the BDF4 gain min_t h_acc^BDF4/h_RK3.
Sources (read-only): experiments/E3_step_size_resolution/results/{ladder.csv, h_acc.csv, table.md}, setup/<case>/plan.json;
definitions from each case's own 64^3 run.json (runplots), T1 (E1 HIT) from the E3 setup case.json.
Writes only below experiments/convergence_plots/step_size/.
"""
import argparse
import sys
from collections import defaultdict

from conv_common import (C, EXP, P1F, P2F, P3F, FIELD_COL, POP_COL, Run, run_dir, plot_paths, read_csv_rows, fnum,
                         save, save_custom, check_equal, out_dir, np, plt, json, os, math)

E3 = os.path.join(EXP, "E3_step_size_resolution")
RES = os.path.join(E3, "results")
FLDS = ("rho", "mom", "E")
FLDTEX = {"rho": r"\rho", "mom": r"\rho\mathbf{v}", "E": r"E"}
CASEMAP = {   # E3 case id -> (family, case, 64^3 run) of the archived run E3 restarted/ran (e3_common.CASES)
    "Q1": (P2F, "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3", "N64_t1.2"),
    "K1": (P2F, "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3", "N64_t1.2"),
    "G125": (P2F, "blast_g1.25_kappa0.216T3_mu1e-6_T01e-3", "N64_t1.2"),
    "S": (P2F, "blast_g1.667_kappa0_mu1e-6_T01e-3", "N64_t1.2"),
    "C3b": (P2F, "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", "N64_t1.2"),
    "C3bp": (P2F, "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", "N64_t1.2"),
    "K0": (P2F, "blast_g1.667_kappa0.216const_mu1e-6_T01e-3", "N64_t1.2"),
    "C3v": (P2F, "blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3", "N64_t1.2"),
    "P1": (P1F, "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7", "N64_t2.0"),
    "TGV": (P3F, "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "N64_t4.5"),
    "KH": (P3F, "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "N64_t2.0"),
    "SLAB": (P3F, "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6", "N64_t0.72"),
    "T1": None,
}
T1_DIR = "T1_HIT"
CHAOTIC = ("T1", "TGV")                      # E3 report: pointwise tolerance saturates; h_acc not meaningful
POP_ORDER = ["core", "ambient", "hot", "rest", "between", "shell", "shock", "front", "full"]
POP_DEF = {
    "blast": [r"$P_{\mathrm{shell}}$: $|r-R_s^{\mathrm{ref}}|\leq3\Delta x$, $R_s^{\mathrm{ref}}=\arg\max_r(-\partial_r\langle p\rangle_{\mathrm{shell}})$ of the reference state",
              r"$P_{\mathrm{core}}$: $T>0.5\max T$ minus $P_{\mathrm{shell}}$", r"$P_{\mathrm{ambient}}$: the rest"],
    "hotspots": [r"$P_{\mathrm{hot}}$: $T>0.5\max T$ of the reference state", r"$P_{\mathrm{rest}}$: the complement"],
    "slab": [r"$d=|x-0.5|$; $P_{\mathrm{shock}}$: $|d-d_s|\leq3\Delta x$, $d_s=\arg\max(-\partial_d\langle p\rangle_{yz})$",
             r"$P_{\mathrm{front}}$: $|d-d_f|\leq3\Delta x$ minus $P_{\mathrm{shock}}$, $d_f$ = outermost $d$ with $\langle T\rangle_{yz}\geq0.5\max\langle T\rangle_{yz}$",
             r"$P_{\mathrm{hot}}$: inside both, $P_{\mathrm{between}}$: between them, $P_{\mathrm{ambient}}$: outside both"],
    "full": [r"$P_{\mathrm{full}}$: all $N^{3}$ cells"],
}


def rd(name):
    return read_csv_rows(os.path.join(RES, name))


def tol_kind_of(hac_case):
    kinds = {r["tol_kind"] for r in hac_case}
    return "space128" if "space128" in kinds else "rel1e-2"


def common_defs(tk, pops_kind, restart):
    d = [r"$h$: fixed RK3 step of a ladder rung; $e(h)=\|u_h-u_{\mathrm{ref}}\|_{2,P}/(1-(h_{\mathrm{ref}}/h)^{3})$ at output $t$, "
         r"$h_{\mathrm{ref}}=h_0/8$ (reference run), $h_0$ = base rung",
         r"$\|x\|_{2,P}=(\sum_{i\in P}|x_i|^{2}/n_P)^{1/2}$ over the $n_P$ cells of population $P$, "
         r"$u\in\{\rho,\rho\mathbf{v},E\}$ (one curve each)"]
    if tk == "space128":
        d.append(r"$\epsilon_{\Delta x}=\max(\|u_{64}-\mathcal{R}u_{128}\|_{2,P},10^{-8}\|u\|_{2,P})$ per field "
                 r"(spatial error of the $64^{3}$ run), $\mathcal{R}$ = $2^{3}$-cell average of the $128^{3}$ run")
    else:
        d.append(r"$\epsilon_{\Delta x}=10^{-2}\|u\|_{2,P}$ per field (no $128^{3}$ run for this case; E3 table convention)")
    d += [r"$h_{\mathrm{RK3}}(t)$: step of the adaptive $64^{3}$ RK3 run at $t$ (heat / acoustic limited, CFL 0.5)",
          r"$h_{\mathrm{acc}}(t)=\min_u h_{\mathrm{top}}(\epsilon_{\Delta x}/e(h_{\mathrm{top}}))^{1/3}$, $h_{\mathrm{top}}$ = largest tested step "
          r"(E3 RK3 top-rung basis, $h^{3}$ upward)"]
    d += POP_DEF[pops_kind]
    d.append(r"$t_K$: start of the ladder ($t_K=0$: from the initial condition; $t_K>0$: all rungs restart from the "
             r"reference state at $t_K$)")
    return d


def t1_defs(case):
    """definitions of the E1 HIT case (T1) from the E3 setup case.json (no run.json exists for it)"""
    eos = case["material_properties"]["equation_of_state"]
    tr = case["material_properties"]["transport"]
    turb = case["initial_condition"]["turbulent"]; par = turb["parameters"]
    L = case["domain"]["x"]["range"][1]
    g, R = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    mu = str(tr["dynamic_viscosity"]["value"]).replace("lambda T:", "").replace("**", "^").replace("*", r"\,").strip()
    return [rf"$\mathbf{{x}}\in[0,{L / math.pi:.0f}\pi]^{{3}}$", r"$\Delta x=2\pi/N$", r"$N=64$",
            rf"$\gamma={C._fmt(g)}$", rf"$R={R:.6g}$", rf"$\mu(T)={mu}$".replace("T^0.76", "T^{0.76}"),
            rf"$\kappa=\mu c_p/\mathrm{{Pr}}$, $\mathrm{{Pr}}={tr['thermal_conductivity']['prandtl_number']}$",
            r"$c_p=\gamma R/(\gamma-1)$", r"$c_v=R/(\gamma-1)$", r"$E=\frac{p}{\gamma-1}+\frac{1}{2}\rho|\mathbf{v}|^{2}$",
            rf"initial state: {turb['case']} (seed {turb['random_seed']}), {par['energy_spectrum'].lower()} spectrum, "
            rf"$\xi_0={par['xi_0']}$, $M_{{\mathrm{{target}}}}={par['ma_target']}$, $T_{{\mathrm{{ref}}}}={par['T_ref']}$, "
            rf"$\rho_{{\mathrm{{ref}}}}={par['rho_ref']}$", r"$\kappa(T)=\mu(T)c_p/\mathrm{Pr}$", r"$t\in[0,1]$",
            r"$\boldsymbol{\tau}=\mu(\nabla\mathbf{v}+\nabla\mathbf{v}^{\top}-\frac{2}{3}(\nabla\!\cdot\mathbf{v})\mathbf{I})$",
            r"$\mathbf{I}=(\delta_{ij})$"]


def spec_list(lad):
    return sorted({(r["case"], int(r["start_k"])) for r in lad}, key=lambda s: (list(CASEMAP).index(s[0]), s[1]))


def pops_of(rows):
    ps = [p for p in POP_ORDER if any(r["pop"] == p and np.isfinite(fnum(r["err_rich"])) for r in rows)]
    return [p for p in ps if p != "full"] or ps


def b1(lad_idx, hac_idx, plan_of, runs_of, cid, K, checks, identity):
    rows = lad_idx[(cid, K)]
    hrows = hac_idx[(cid, K)]
    plan = plan_of(cid)
    tk = tol_kind_of(hac_idx[(cid, None)])
    n_out, out_dt = int(plan["n_out"]), float(plan["out_dt"])
    ks = sorted({max(K + 1, int(round(n_out / 2))), n_out})
    pops = pops_of(rows)
    fig, axs = plt.subplots(len(ks), len(pops), figsize=(3.3 * len(pops) + 1.6, 2.9 * len(ks)), squeeze=False)
    data = dict(kind="E3_error_vs_h", case=cid, start_k=K, tol_kind=tk, panels=[])
    top3 = {(r["k"], r["pop"], r["field"]): r for r in hrows if r["scheme"] == "RK3_top3" and r["tol_kind"] == tk}
    for irow, k in enumerate(ks):
        for icol, pop in enumerate(pops):
            ax = axs[irow][icol]
            pan = dict(k=k, pop=pop, fields={})
            hmin, hmax, emin, emax = np.inf, 0.0, np.inf, 0.0
            hrk3s, haccs, t_k = [], [], None
            etop_E = None
            for fld in FLDS:
                rr = sorted([r for r in rows if int(r["k"]) == k and r["pop"] == pop and r["field"] == fld],
                            key=lambda r: fnum(r["h"]))
                if not rr:
                    continue
                h = np.array([fnum(r["h"]) for r in rr]); e = np.array([fnum(r["err_rich"]) for r in rr])
                t_k = fnum(rr[0]["t"])
                hr = top3.get((str(k), pop, fld))
                tol = fnum(hr["tol"]) if hr else float("nan")
                hrk3 = fnum(hr["h_RK3"]) if hr else float("nan")
                hacc = fnum(hr["h_acc"]) if hr else float("nan")
                fin = np.isfinite(e) & (e > 0)
                ax.loglog(h[fin], e[fin], "o-", ms=3, lw=1.0, color=FIELD_COL[fld],
                          label=rf"$e(h),\ u={FLDTEX[fld]}$" if (irow == 0 and icol == 0) else None)
                if np.isfinite(tol):
                    ax.axhline(tol, color=FIELD_COL[fld], ls="--", lw=0.9,
                               label=rf"$\epsilon_{{\Delta x}},\ u={FLDTEX[fld]}$" if (irow == 0 and icol == 0) else None)
                pan["fields"][fld] = dict(h=h.tolist(), e=e.tolist(), m=[r["m"] for r in rr], tol=tol, h_RK3=hrk3,
                                          h_acc_RK3top3=hacc, source="results/ladder.csv err_rich; results/h_acc.csv RK3_top3 "
                                                                     f"tol_kind {tk} (tol, h_RK3, h_acc)")
                # L003: plotted = table (err_rich per rung, tol, h_RK3, h_acc)
                check_equal(f"{cid}@{K} k{k} {pop} {fld} e(h) = ladder.csv err_rich", e,
                            [fnum(r["err_rich"]) for r in rr], log=checks)
                if hr:
                    # identity: h_acc(RK3_top3) = h_top (tol/e(h_top))^(1/3), e = err_rich at the largest tested step
                    ht = h[fin].max() if fin.any() else float("nan")
                    et = e[fin][np.argmax(h[fin])] if fin.any() else float("nan")
                    if np.isfinite(hacc) and np.isfinite(et):
                        ok = abs(ht * (tol / et) ** (1.0 / 3.0) / hacc - 1.0)
                        identity.append(ok)
                    if np.isfinite(hrk3): hrk3s.append(hrk3)
                    if np.isfinite(hacc): haccs.append(hacc)
                if fin.any():
                    hmin, hmax = min(hmin, h[fin].min()), max(hmax, h[fin].max())
                    emin, emax = min(emin, e[fin].min()), max(emax, e[fin].max())
                    if np.isfinite(tol): emax = max(emax, tol)
                    if fld == "E": etop_E = (h[fin].max(), e[fin][np.argmax(h[fin])])
            if hrk3s and (max(hrk3s) - min(hrk3s)) > 1e-12 * max(hrk3s):
                raise AssertionError(f"{cid}@{K} k{k} {pop}: h_RK3 differs between fields {hrk3s}")
            hrk3 = hrk3s[0] if hrk3s else float("nan")
            hacc = min(haccs) if haccs else float("nan")
            if np.isfinite(hrk3):
                ax.axvline(hrk3, color="k", lw=0.9, ls="-", label=r"$h_{\mathrm{RK3}}(t)$" if (irow == 0 and icol == 0) else None)
            if np.isfinite(hacc):
                ax.axvline(hacc, color="k", lw=0.9, ls="-.", label=r"$h_{\mathrm{acc}}(t)$" if (irow == 0 and icol == 0) else None)
            if etop_E is not None:
                hx = max([hmax] + [v for v in (hrk3, hacc) if np.isfinite(v)]) * 1.3
                hh = np.geomspace(hmin / 1.3, hx, 60)
                ax.loglog(hh, etop_E[1] * (hh / etop_E[0]) ** 3, color="0.45", ls="--", lw=0.8,
                          label=r"$\propto h^{3}$" if (irow == 0 and icol == 0) else None)
                ax.loglog(hh, etop_E[1] * (hh / etop_E[0]) ** 2, color="0.45", ls=":", lw=0.8,
                          label=r"$\propto h^{2}$" if (irow == 0 and icol == 0) else None)
            pan.update(t=t_k, h_RK3=hrk3, h_acc_min_fields=hacc, guide_anchor_E=etop_E)
            data["panels"].append(pan)
            ax.set_xlabel(r"$h$"); ax.set_ylabel(r"$e(h)$")
            ttl = rf"$P_{{\mathrm{{{pop}}}}},\ t={t_k:.3g}$" if t_k is not None else rf"$P_{{\mathrm{{{pop}}}}}$"
            ax.set_title(ttl, fontsize=8)
    kt = rf",\ t_K={K * out_dt:.3g}" if K else r",\ t_K=0"
    runs = runs_of(cid)
    if runs:
        head = C.eq_lines(any(C.is_forced(r.params) for r in runs)) + "\n" + C.par_line(runs[0].params) + rf",  ${kt[3:]}$"
    else:
        head = C.eq_lines(False) + "\n" + rf"$N=64^{{3}}{kt}$"
    fig.suptitle(head, fontsize=7)
    fig.legend(*axs[0][0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.995, 0.93), fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    pk = plan.get("pops")
    defs = common_defs(tk, pk, K > 0)
    if cid in CHAOTIC:
        defs.append(r"chaotic flow: trajectories diverge, the pointwise tolerance saturates and $h_{\mathrm{acc}}$ is not "
                    r"meaningful (E3 report); drawn for completeness only")
    stem = f"step_error_vs_h_{cid}" + (f"_s{K:02d}" if K else "")
    sub = CASEMAP[cid][1] if CASEMAP[cid] else T1_DIR
    P = plot_paths("step_size", sub)
    data["plan"] = {k: plan.get(k) for k in ("N", "t_end", "out_dt", "n_out", "dt0", "case", "pops")}
    if runs:
        return save(fig, P, stem, data, runs, extra_defs=defs)
    case = json.load(open(os.path.join(E3, "setup", cid, "case.json")))
    return save_custom(fig, P, stem, data, t1_defs(case) + defs)


def parse_table_md():
    """results/table.md -> {(case label, pop): {column: 'h_acc / gain'}}"""
    lines = open(os.path.join(RES, "table.md"), encoding="utf-8").read().splitlines()
    hdr = None; out = {}
    for ln in lines:
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells[0] == "case":
            hdr = cells; continue
        if hdr is None or "tol" not in hdr or set(cells[0]) <= set("-"):
            continue
        out[(cells[0], cells[1], cells[hdr.index("tol")])] = dict(zip(hdr, cells))
    return out


def b2(lad_idx, hac_idx, specs, checks):
    tab = parse_table_md()
    rows_out = []
    for cid, K in specs:
        if cid in CHAOTIC:
            continue
        lrows = lad_idx[(cid, K)]; hrows = hac_idx[(cid, K)]
        tk = tol_kind_of(hac_idx[(cid, None)])
        label = cid if K == 0 else f"{cid}@{K}"
        for pop in pops_of(lrows):
            by = defaultdict(dict)
            for r in hrows:
                if r["pop"] == pop and r["tol_kind"] == tk and r["field"] in FLDS and r["scheme"] in ("RK3_top3", "BDF4"):
                    by[(r["scheme"], int(r["k"]))][r["field"]] = r
            ext, meas, g_rk3, g_bdf = [], [], [], []
            for (sch, k), fr in by.items():
                ha = [fnum(r["h_acc"]) for r in fr.values() if np.isfinite(fnum(r["h_acc"]))]
                hr = [fnum(r["h_RK3"]) for r in fr.values() if np.isfinite(fnum(r["h_RK3"]))]
                if not ha or not hr:
                    continue
                g = min(ha) / hr[0]
                if sch == "RK3_top3":
                    g_rk3.append(g); ext.append((hr[0] / min(ha)) ** 3)
                    for fld, r in fr.items():
                        rr = [x for x in lrows if int(x["k"]) == k and x["pop"] == pop and x["field"] == fld
                              and np.isfinite(fnum(x["err_rich"])) and fnum(x["err_rich"]) > 0]
                        if rr:
                            top = max(rr, key=lambda x: fnum(x["h"]))
                            meas.append(fnum(top["err_rich"]) / fnum(r["tol"]))
                else:
                    g_bdf.append(g)
            if not g_rk3:
                continue
            rec = dict(spec=label, case=cid, start_k=K, pop=pop, tol_kind=tk, ratio_ext=max(ext), ratio_meas=max(meas) if meas else float("nan"),
                       gain_RK3top3=min(g_rk3), gain_BDF4=min(g_bdf) if g_bdf else float("nan"))
            # L003: gains equal results/table.md (printed to 3 significant digits)
            t = tab.get((label, pop, tk))
            for colname, key in (("RK3 [measured top rung, h^3 up]", "gain_RK3top3"), ("BDF4 [exact-LMM]", "gain_BDF4")):
                if t and colname in t and "/" in t[colname]:
                    tv = float(t[colname].split("/")[1])
                    mine = float(f"{rec[key]:.3g}")
                    st = "PASS" if abs(mine - tv) <= 1e-9 * max(1.0, abs(tv)) else "FAIL"
                    checks.append(dict(check=f"B2 {label} {pop} {key} vs table.md", plotted=rec[key], plotted_3g=mine,
                                       table=tv, status=st))
                    if st != "PASS":
                        raise AssertionError(checks[-1])
                else:
                    checks.append(dict(check=f"B2 {label} {pop} {key} vs table.md", plotted=rec[key], table=None,
                                       status="NO_TABLE_ROW"))
            if t and t.get("tol") and t["tol"] != tk:
                raise AssertionError(f"{label} {pop}: tol kind {tk} vs table.md {t['tol']}")
            rows_out.append(rec)
    return rows_out


def fig_b2(rows, P, checks):
    labels = list(dict.fromkeys(r["spec"] for r in rows))
    xs = {l: i for i, l in enumerate(labels)}
    pops = [p for p in POP_ORDER if any(r["pop"] == p for r in rows)]
    off = {p: (i - (len(pops) - 1) / 2) * 0.1 for i, p in enumerate(pops)}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(max(7.5, 0.42 * len(labels) + 2.5), 6.4), sharex=True)
    for p in pops:
        rr = [r for r in rows if r["pop"] == p]
        x = [xs[r["spec"]] + off[p] for r in rr]
        a1.semilogy(x, [r["ratio_ext"] for r in rr], "o", ms=4, color=POP_COL[p], label=rf"$P_{{\mathrm{{{p}}}}}$")
        a1.semilogy(x, [r["ratio_meas"] for r in rr], "o", ms=4, mfc="none", color=POP_COL[p])
        a2.semilogy(x, [r["gain_BDF4"] for r in rr], "s", ms=4, color=POP_COL[p])
    a1.plot([], [], "o", color="k", ms=4, label=r"$e(h_{\mathrm{RK3}})/\epsilon_{\Delta x}$")
    a1.plot([], [], "o", color="k", mfc="none", ms=4, label=r"$e(h_{\mathrm{top}})/\epsilon_{\Delta x}$")
    for a in (a1, a2):
        a.axhline(1.0, **C.EXACT_KW)
    a1.set_ylabel(r"$e/\epsilon_{\Delta x}$")
    a2.set_ylabel(r"$h_{\mathrm{acc}}^{\mathrm{BDF4}}/h_{\mathrm{RK3}}$")
    a2.set_xticks(range(len(labels))); a2.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    a1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, fontsize=6.5)
    fig.suptitle(r"$N=64^{3}$", fontsize=8)
    fig.tight_layout()
    tk_rel = sorted({r["case"] for r in rows if r["tol_kind"] != "space128"})
    items = [r"$N=64$", r"$\Delta x=1/N$",
             r"$h$: fixed RK3 step; $e(h)=\|u_h-u_{\mathrm{ref}}\|_{2,P}/(1-(h_{\mathrm{ref}}/h)^{3})$, $h_{\mathrm{ref}}=h_0/8$",
             r"$\|x\|_{2,P}=(\sum_{i\in P}|x_i|^{2}/n_P)^{1/2}$, $u\in\{\rho,\rho\mathbf{v},E\}$",
             r"$\epsilon_{\Delta x}=\max(\|u_{64}-\mathcal{R}u_{128}\|_{2,P},10^{-8}\|u\|_{2,P})$, $\mathcal{R}$ = $2^{3}$-cell average; "
             + (r"$\epsilon_{\Delta x}=10^{-2}\|u\|_{2,P}$ for " + ", ".join(tk_rel) + " (no $128^{3}$ run)" if tk_rel else ""),
             r"$h_{\mathrm{RK3}}(t)$: adaptive $64^{3}$ RK3 step at $t$; $h_{\mathrm{top}}$: largest tested step at $t$",
             r"filled: $e(h_{\mathrm{RK3}})/\epsilon_{\Delta x}=\max_{t,u}e(h_{\mathrm{top}})(h_{\mathrm{RK3}}/h_{\mathrm{top}})^{3}/\epsilon_{\Delta x}"
             r"=(\min_t h_{\mathrm{acc}}/h_{\mathrm{RK3}})^{-3}$ (E3 RK3 top-rung basis)",
             r"hollow: measured $\max_{t,u}e(h_{\mathrm{top}})/\epsilon_{\Delta x}$ (no extrapolation)",
             r"$h_{\mathrm{acc}}=\min_u h_{\mathrm{top}}(\epsilon_{\Delta x}/e(h_{\mathrm{top}}))^{1/3}$",
             r"$h_{\mathrm{acc}}^{\mathrm{BDF4}}/h_{\mathrm{RK3}}=\min_t[\min_u(\epsilon_{\Delta x}/(C\tau\|\partial_t^{5}u\|_{2,P}))^{1/4}/h_{\mathrm{RK3}}]$, "
             r"$C=12/125$ (exact BDF4 principal error), $\tau=t-t_K$",
             r"$t_K$: ladder start (0 from the IC; labels X@K: restart at output $K$)",
             r"dashed: 1; populations as in the per-case figures ($P_{\mathrm{core}}$: $T>0.5\max T$ minus $P_{\mathrm{shell}}$; "
             r"$P_{\mathrm{shell}}$: $|r-R_s|\leq3\Delta x$; $P_{\mathrm{ambient}}$: rest; $P_{\mathrm{hot}}$, $P_{\mathrm{rest}}$: $T\gtrless0.5\max T$; "
             r"slab $P_{\mathrm{hot}}$, $P_{\mathrm{between}}$, $P_{\mathrm{shock}}$, $P_{\mathrm{front}}$)",
             r"$R_s$: radius of $\max(-\partial_r\langle p\rangle)$ of the reference state",
             r"T1 (HIT) and TGV excluded: chaotic, pointwise tolerance saturates, $h_{\mathrm{acc}}$ not meaningful (E3 report)"]
    data = dict(kind="E3_summary", rows=rows, checks=checks)
    return save_custom(fig, P, "step_size_summary", data, items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="E3 case ids")
    a = ap.parse_args()
    C.apply_style()
    lad = rd("ladder.csv")
    hac = [r for r in rd("h_acc.csv") if r["scheme"] in ("RK3_top3", "BDF4")]
    lad_idx, hac_idx = defaultdict(list), defaultdict(list)
    for r in lad:
        lad_idx[(r["case"], int(r["start_k"]))].append(r)
    for r in hac:
        hac_idx[(r["case"], int(r["start_k"]))].append(r); hac_idx[(r["case"], None)].append(r)
    plans = {}
    def plan_of(cid):
        if cid not in plans:
            plans[cid] = json.load(open(os.path.join(E3, "setup", cid, "plan.json")))
        return plans[cid]
    runs = {}
    def runs_of(cid):
        if CASEMAP[cid] is None:
            return None
        if cid not in runs:
            runs[cid] = [Run(run_dir(*CASEMAP[cid]))]
        return runs[cid]
    specs = spec_list(lad)
    manifest = dict(figures=[], failed=[])
    checks_all, identity = [], []
    for cid, K in specs:
        if a.only and cid not in a.only:
            continue
        try:
            chk = []
            f = b1(lad_idx, hac_idx, plan_of, runs_of, cid, K, chk, identity)
            manifest["figures"].append(os.path.relpath(f, EXP)); checks_all += chk
            print(f"[B1 {cid}@{K}] {os.path.basename(f)}  {len(chk)} checks PASS", flush=True)
        except Exception as e:                                      # noqa: BLE001
            import traceback
            traceback.print_exc()
            manifest["failed"].append((f"{cid}@{K}", repr(e)))
    idv = np.array(identity)
    ident = dict(check="h_acc(RK3_top3) = h_top (eps_dx/e(h_top))^(1/3) on the plotted panels", n=int(idv.size),
                 n_exact_1e6=int(np.sum(idv < 1e-6)), max_rel_dev=float(idv.max()) if idv.size else None,
                 n_dev_gt_1pct=int(np.sum(idv > 1e-2)))
    manifest["identity_top3"] = ident
    if not a.only:
        chk2 = []
        rows = b2(lad_idx, hac_idx, specs, chk2)
        P = plot_paths("step_size", "_summary")
        f = fig_b2(rows, P, chk2)
        manifest["figures"].append(os.path.relpath(f, EXP))
        manifest["b2_checks"] = dict(n=len(chk2), n_pass=sum(c["status"] == "PASS" for c in chk2),
                                     n_no_table=sum(c["status"] == "NO_TABLE_ROW" for c in chk2))
        checks_all += chk2
        with open(os.path.join(P.json, "step_size_summary_table.json"), "w") as fh:
            json.dump(rows, fh, indent=1)
    os.makedirs(out_dir("step_size"), exist_ok=True)
    with open(out_dir("step_size", "checks_step_size.json"), "w") as fh:
        json.dump(checks_all, fh)
    with open(out_dir("step_size", "manifest_step_size.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps({k: v for k, v in manifest.items() if k != "figures"}, indent=1), flush=True)
    print("n figures", len(manifest["figures"]), "FAILED:", manifest["failed"] or "none", flush=True)
    if manifest["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
