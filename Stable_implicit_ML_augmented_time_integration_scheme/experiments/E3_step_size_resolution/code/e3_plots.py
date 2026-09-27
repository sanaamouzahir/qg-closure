"""E3 plots (CPU, env_plots):  PLOT=1 sbatch e3_cpu.slurm e3_plots.py --cases Q1 K1 G125 [--tag ""]

Per case, from results/{ladder,norms,h_acc}.csv (written by e3_combine.py) and the reference states:
  E3_<case>_ladder     e_m^R vs h at t = 0.2, 0.6, 1.2 (or the case's own 1/6, 1/2, 1 of the horizon), per population,
                       field E, with the model (1/24) h^3 t N_4 (dashed) and slope 3 (dotted)
  E3_<case>_order      p_succ(t) per population, fields rho, mom, E
  E3_<case>_norms      N_k(t), k = 1..5, per population, field E
  E3_<case>_hacc       h_acc(p, t) (C = C_cal), p = 1..4, min over rho, mom, E, per smooth population,
                       with h_RK3(t), h_heat(t), h_ac(t)
  E3_<case>_fields     mid-plane z-slice at t = t_end/2: T with the population boundaries, |E_dt0 - E_ref|,
                       |d^4 E/dt^4| (interpolation='gaussian')
PNG -> plots/png, PDF -> plots/pdf, data sidecar -> plots/json.  Every symbol is defined in the footer with values
read from the case JSON / plan.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import e3_common as C

POPC = {"core": "#c0392b", "shell": "#7f8c8d", "ambient": "#2e86c1", "full": "#222222", "hot": "#c0392b",
        "rest": "#2e86c1", "front": "#e67e22", "shock": "#7f8c8d", "between": "#27ae60"}
FLDS = ("rho", "mom", "E")
FLDTEX = {"rho": r"\rho", "mom": r"\rho\mathbf{u}", "E": r"E", "T": r"T"}


def read_csv(p):
    with open(p) as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
    num = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if k in ("case", "pop", "field", "C", "tol_kind", "N_source", "scheme", "basis"):
                d[k] = v
            else:
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = float("nan")
        num.append(d)
    return num


def footer(fig, case, plan):
    g, R = C.eos_of_case(case)
    tr = case["material_properties"]["transport"]
    tc = tr["thermal_conductivity"]
    kap = tc["value"] if "value" in tc else "mu(T) c_p / Pr, Pr = %s" % tc.get("prandtl_number")
    mu = tr["dynamic_viscosity"]["value"]
    icd = case["initial_condition"]
    ic = str(icd["p"]) if "p" in icd else "turbulent IC " + json.dumps(icd.get("turbulent", icd))[:120]
    lines = [r"$\gamma=%.6g$, $R=%.6g$, $\mu$: %s, $\kappa(T)$: %s" % (g, R, str(mu).replace("**", "^"), str(kap).replace("**", "^")),
             r"$p_0(x)$: %s" % ic.replace("jnp.", "").replace("**", "^")[:140]]
    cf = case.get("forcings", {}).get("custom_forcing")
    if cf:
        lines.append(r"heater $S_E(x)$: %s" % str(cf.get("p")).replace("jnp.", "").replace("**", "^"))
    lines += [r"$N=%d$, $\Delta x=1/N$, $h_0=%.6g$ (fixed RK3 ladder $h_0/m$, $m=1,2,4$; reference $h_0/8$), "
              r"$h_{\rm RK3}$ = adaptive step (CFL 0.5)" % (plan["N"], plan["dt0"]),
              r"$e_m^R=\|u_{h_0/m}-u_{\rm ref}\|_{2,P}/(1-(m/8)^3)$, $N_k=\|\partial_t^k u\|_{2,P}$ (AD, nested JVP; for $T$: 7-node FD, spacing $h_0$), "
              r"$p_{\rm succ}=\log_2(\|u_{h_0}-u_{h_0/2}\|/\|u_{h_0/2}-u_{h_0/4}\|)$",
              r"$h_{\rm acc}(p)=(\mathrm{tol}/(C\,t\,N_{p+1}))^{1/p}$, $C_{\rm cal}=e_2^R/(h_2^3 t N_4)$, "
              r"tol $=\|u_{64}-\mathcal{R}u_{128}\|_{2,P}$ (or $10^{-2},10^{-3}\|u\|_{2,P}$); RK3,PE: $e=h^3 t\|PE\|$; "
              r"BDF4/AM4: $C=12/125$, $19/720$ on $N_5$ (exact LMM principal error)",
              r"populations: shell $|r-R_s|\leq %d\Delta x$ ($R_s$ = max $-d\langle p\rangle/dr$), core $T>%.1f\,T_{\max}$ minus shell, "
              r"ambient = rest" % (C.W_SHELL, C.CORE_FRAC)]
    fig.text(0.99, 0.005, "\n".join(lines), ha="right", va="bottom", fontsize=6.2)


def save(fig, name, side):
    for sub in ("png", "pdf", "json"):
        os.makedirs(os.path.join(C.E3, "plots", sub), exist_ok=True)
    fig.savefig(os.path.join(C.E3, "plots", "png", name + ".png"), dpi=150)
    fig.savefig(os.path.join(C.E3, "plots", "pdf", name + ".pdf"))
    with open(os.path.join(C.E3, "plots", "json", name + ".json"), "w") as fh:
        json.dump(side, fh, default=float)
        fh.write(chr(10))
    plt.close(fig)


def plots_case(spec, tag, res):
    cid, K = (spec.split("@")[0], int(spec.split("@")[1])) if "@" in spec else (spec, 0)
    sfx = ("_s%02d" % K) if K else ""
    plan = json.load(open(C.plan_path(cid, tag)))
    case = json.load(open(os.path.join(os.path.dirname(C.plan_path(cid, tag)), "case.json")))
    sel = lambda r: r["case"] == cid and int(r.get("start_k", 0)) == K
    lad = [r for r in read_csv(os.path.join(res, "ladder.csv")) if sel(r)]
    nor = [r for r in read_csv(os.path.join(res, "norms.csv")) if sel(r)]
    hac = [r for r in read_csv(os.path.join(res, "h_acc.csv")) if sel(r)]
    pops = sorted({r["pop"] for r in lad}, key=lambda p: list(POPC).index(p))
    n_out, out_dt = plan["n_out"], plan["out_dt"]
    ks = sorted({max(K + 1, round(n_out / 6)), max(K + 1, round(n_out / 2)), n_out})
    pre = "E3_%s%s%s" % (cid, tag, sfx)
    # ---- ladder
    fig, axs = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 4.6), squeeze=False)
    side = {}
    for ax, k in zip(axs[0], ks):
        for pop in pops:
            rr = sorted([r for r in lad if r["k"] == k and r["pop"] == pop and r["field"] == "E"], key=lambda r: r["h"])
            h = [r["h"] for r in rr]
            e = [r["err_rich"] for r in rr]
            pa = [r["pred_A"] for r in rr]
            ax.loglog(h, e, "o-", color=POPC[pop], label=pop)
            ax.loglog(h, pa, "--", color=POPC[pop], lw=0.8)
            side["k%d_%s" % (k, pop)] = {"h": h, "err_rich": e, "pred_A": pa}
        hh = np.array([plan["dt0"] / 4, plan["dt0"]])
        e0 = max((r["err_rich"] for r in lad if r["k"] == k and r["field"] == "E" and np.isfinite(r["err_rich"])), default=1)
        ax.loglog(hh, e0 * (hh / hh[-1]) ** 3, ":", color="k", lw=0.8, label=r"$\propto h^3$")
        ax.set_xlabel(r"$h$")
        ax.set_ylabel(r"$e^R_m(E)$")
        ax.set_title(r"$t=%.3g$" % (k * out_dt), fontsize=9)
    axs[0][0].legend(fontsize=7)
    fig.suptitle(r"%s: $e^R_m$ (solid) and $\frac{1}{24}h^3 t N_4$ (dashed)" % plan.get("case", cid), fontsize=9)
    fig.subplots_adjust(bottom=0.36, top=0.88, wspace=0.3)
    footer(fig, case, plan)
    save(fig, pre + "_ladder", side)
    # ---- order
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    side = {}
    for pop in pops:
        for fld, ls in zip(FLDS, ("-", "--", ":")):
            rr = sorted([r for r in lad if r["pop"] == pop and r["field"] == fld and r["m"] == 1], key=lambda r: r["t"])
            t, p = [r["t"] for r in rr], [r["p_succ"] for r in rr]
            ax.plot(t, p, ls, color=POPC[pop], marker=".", label=r"%s, $%s$" % (pop, FLDTEX[fld]))
            side["%s_%s" % (pop, fld)] = {"t": t, "p_succ": p}
    ax.axhspan(2.7, 3.3, color="0.9", zorder=0)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$p_{\rm succ}$")
    ax.legend(fontsize=6, ncol=2)
    fig.subplots_adjust(bottom=0.36)
    footer(fig, case, plan)
    save(fig, pre + "_order", side)
    # ---- norms
    fig, axs = plt.subplots(1, len(pops), figsize=(3.6 * len(pops), 4.6), squeeze=False)
    side = {}
    for ax, pop in zip(axs[0], pops):
        for kk in range(1, 6):
            rr = sorted([r for r in nor if r["pop"] == pop and r["field"] == "E" and r["deriv"] == kk], key=lambda r: r["t"])
            t, n8 = [r["t"] for r in rr], [r["N_s8"] for r in rr]
            na = [r.get("N_ad", float("nan")) for r in rr]
            ln, = ax.semilogy(t, na, label=r"$k=%d$" % kk)          # solid: AD
            ax.semilogy(t, n8, ":", color=ln.get_color(), lw=0.8)   # dotted: FD, spacing h_0
            side["%s_k%d" % (pop, kk)] = {"t": t, "N_ad": na, "N_fd_s8": n8}
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$N_k(E)$")
        ax.set_title(pop, fontsize=9)
    axs[0][0].legend(fontsize=7)
    fig.subplots_adjust(bottom=0.36, wspace=0.35)
    footer(fig, case, plan)
    save(fig, pre + "_norms", side)
    # ---- h_acc(t)
    smooth = [p for p in C.SMOOTH_POPS[plan["pops"]] if p in pops]
    tk = sorted({r["tol_kind"] for r in hac})[0]
    fig, axs = plt.subplots(1, len(smooth), figsize=(5.0 * len(smooth), 4.8), squeeze=False)
    side = {"tol_kind": tk}
    lim = plan.get("limits_at_outputs", [])[1:]
    for ax, pop in zip(axs[0], smooth):
        for sch, lab, col, ls in (("p1_Ccal", r"$h_{\rm acc}(p=1)$", "#8e44ad", "o-"),
                                  ("p2_Ccal", r"$h_{\rm acc}(p=2)$", "#16a085", "o-"),
                                  ("p3_Ccal", r"$h_{\rm acc}(p=3)$", "#c0392b", "o-"),
                                  ("p4_Ccal", r"$h_{\rm acc}(p=4)$", "#d35400", "o-"),
                                  ("RK3_PE", r"$h_{\rm acc}^{\rm RK3,PE}$", "#c0392b", "s--"),
                                  ("BDF4", r"$h_{\rm acc}^{\rm BDF4}$", "#1f618d", "^--"),
                                  ("AM4", r"$h_{\rm acc}^{\rm AM4}$", "#117a65", "v--")):
            by = defaultdict(list)
            for r in hac:
                if r["pop"] == pop and r["scheme"] == sch and r["tol_kind"] == tk and r["field"] in FLDS and np.isfinite(r["h_acc"]):
                    by[r["t"]].append(r["h_acc"])
            t = sorted(by)
            v = [min(by[x]) for x in t]
            ax.semilogy(t, v, ls, ms=3, color=col, lw=1, label=lab)
            side["%s_%s" % (pop, sch)] = {"t": t, "h_acc_min_fields": v}
        t = [r["t"] for r in lim]
        for key, lab, ls in (("h_RK3", r"$h_{\rm RK3}$", "k-"), ("h_heat_cp", r"$h_{\rm heat}$", "k--"),
                             ("h_ac", r"$h_{\rm ac}$", "k:")):
            v = [r.get(key) if r.get(key) else np.nan for r in lim]
            ax.semilogy(t, v, ls, lw=1, label=lab)
            side["%s_%s" % (pop, key)] = {"t": t, key: v}
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$h$")
        ax.set_title(pop, fontsize=9)
    axs[0][0].legend(fontsize=7)
    fig.subplots_adjust(bottom=0.36, wspace=0.3)
    footer(fig, case, plan)
    save(fig, pre + "_hacc", side)
    # ---- field slices
    N = plan["N"]
    k = max(K + 1, round(n_out / 2))
    ref = C.ladder_run_dir(cid, N, C.M_REF, tag)
    u = np.load(C.state_path(ref, k, 0))
    g, R = C.eos_of_case(case)
    T = C.temperature(u, g, R)
    masks, info = C.populations(u, g, R, plan["pops"])
    u1 = np.load(C.state_path(C.ladder_run_dir(cid, N, 1, tag) + sfx, k))
    s8 = [np.load(C.state_path(ref, k, C.S1 * j)) for j in C.FD_OFFS]
    d4 = C.fd_derivatives(s8, plan["dt0"])[4][4]
    z = N // 2
    ext = (0, 1, 0, 1)
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.0))
    im0 = axs[0].imshow(T[:, :, z].T, origin="lower", extent=ext, cmap="inferno", interpolation="gaussian")
    for pop, mk in masks.items():
        if pop != "full":
            axs[0].contour(mk[:, :, z].T.astype(float), levels=[0.5], extent=ext, colors=[POPC[pop]], linewidths=0.8)
    fig.colorbar(im0, ax=axs[0], shrink=0.8, label=r"$T$")
    im1 = axs[1].imshow(np.abs(u1[4] - u[4])[:, :, z].T, origin="lower", extent=ext, cmap="viridis", interpolation="gaussian")
    fig.colorbar(im1, ax=axs[1], shrink=0.8, label=r"$|E_{h_0}-E_{\rm ref}|$")
    im2 = axs[2].imshow(np.abs(d4)[:, :, z].T, origin="lower", extent=ext, cmap="viridis", interpolation="gaussian")
    fig.colorbar(im2, ax=axs[2], shrink=0.8, label=r"$|\partial_t^4 E|$")
    for ax in axs:
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")
    fig.suptitle(r"%s, $t=%.3g$, $z=%.4g$" % (plan.get("case", cid), k * out_dt, (z + 0.5) / N), fontsize=9)
    fig.subplots_adjust(bottom=0.3, wspace=0.35)
    footer(fig, case, plan)
    save(fig, pre + "_fields", {"t": k * out_dt, "z_index": z, "populations_info": info,
                                "T_slice": T[:, :, z].tolist(), "absdE_slice": np.abs(u1[4] - u[4])[:, :, z].tolist(),
                                "absd4E_slice": np.abs(d4)[:, :, z].tolist()})
    print("== E3 plots %s done" % cid, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--res", default=os.path.join(C.E3, "results"))
    a = ap.parse_args()
    for cid in a.cases:
        plots_case(cid, a.tag, a.res)


if __name__ == "__main__":
    main()
