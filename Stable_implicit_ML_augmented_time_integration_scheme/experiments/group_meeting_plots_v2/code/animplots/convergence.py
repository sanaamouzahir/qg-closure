"""Convergence in the time step (RK3 only): error against dt on log-log with slope triangles, from the E3 ladders.

    python -m animplots.convergence --ladder ladder.csv --case Q1 --run-dir <64^3 run of the case> --out <png>
                                    [--start-k K] [--pop full] [--orders 3]

animplots v1.0 draws one line per scheme from an errors.csv (scheme, dt, error).  The group-meeting set is RK3 only
(Sanaa 2026-09-29), so here the lines are the three conserved fields of the E3 fixed-step RK3 ladder (rho, rho v, E) at
the last output of the ladder spec, population P (default: all cells), error e(h) = err_rich of
experiments/E3_step_size_resolution/results/ladder.csv (the E3 definition, printed in the footer), slope triangle(s)
at the requested orders.  Header: the case's 64^3 run.json.
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from . import plotstyle as ps

FLDTEX = {"rho": r"\rho", "mom": r"\rho\mathbf{v}", "E": r"E"}
FLDCOL = {"rho": "#0072B2", "mom": "#009E73", "E": "#D55E00"}


def triangle(ax, x0, y0, p, fac=2.0):
    ax.plot([x0, fac * x0, fac * x0, x0], [y0, y0, y0 * fac ** p, y0], "k-", lw=0.8)
    ax.text(fac * x0 * 1.08, y0 * fac ** (p / 2), r"$%g$" % p, fontsize=8, va="center")
    ax.text(x0 * fac ** 0.5, y0 * 0.7, r"$1$", fontsize=8, ha="center", va="top")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-k", type=int, default=None, help="ladder spec (default: every spec -> one figure each)")
    ap.add_argument("--pop", default="full")
    ap.add_argument("--orders", nargs="+", type=float, default=[3])
    a = ap.parse_args()
    from . import loaders
    run = loaders.load_run(a.run_dir)
    rows = [r for r in csv.DictReader(open(a.ladder)) if r["case"] == a.case and r["pop"] == a.pop]
    if not rows:
        raise SystemExit(f"no ladder rows for case {a.case} pop {a.pop}")
    specs = sorted({int(r["start_k"]) for r in rows}) if a.start_k is None else [a.start_k]
    written = []
    for K in specs:
        rk = [r for r in rows if int(r["start_k"]) == K]
        klast = max(int(r["k"]) for r in rk)
        rk = [r for r in rk if int(r["k"]) == klast]
        t_k = float(rk[0]["t"])

        def draw(footer):
            nf = len(footer) if footer else 6
            fig = plt.figure(figsize=(7.2, 4.4 + ps.head_h() + ps.foot_h(nf)))
            ps.layout(fig, nf)
            ax = fig.add_subplot(111)
            hs, es = [], []
            data = {}
            for fld in ("rho", "mom", "E"):
                d = sorted([r for r in rk if r["field"] == fld], key=lambda r: float(r["h"]))
                h = np.array([float(r["h"]) for r in d]); e = np.array([float(r["err_rich"]) for r in d])
                ok = np.isfinite(e) & (e > 0)
                if not ok.any():
                    continue
                ax.loglog(h[ok], e[ok], "o-", color=FLDCOL[fld], ms=4, label=r"$u=%s$" % FLDTEX[fld])
                hs += list(h[ok]); es += list(e[ok]); data[fld] = dict(h=h[ok].tolist(), e=e[ok].tolist())
            hs, es = np.array(hs), np.array(es)
            ax.set_xlabel(r"$h$"); ax.set_ylabel(r"$e(h)$"); ax.legend(fontsize=8)
            xmax, ymin = hs.max(), es.min()
            for j, p in enumerate(a.orders):
                triangle(ax, xmax / (2.0 ** (1.6 + 2.4 * j)), ymin * 0.3, p)
            ax.set_xlim(hs.min() / 1.6, xmax * 1.6); ax.set_ylim(ymin * 0.12, es.max() * 4)
            ps.add_header(fig, run, t=t_k)
            if footer:
                ps.add_footer(fig, footer)
            return fig, data

        own = [None,
               r"$e(h)=\|u_h(t)-u_{\mathrm{ref}}(t)\|_{2,P}/(1-(h_{\mathrm{ref}}/h)^{3})$",
               r"$\|x\|_{2,P}=(\sum_{i\in P}|x_i|^{2}/n_P)^{1/2}$",
               r"$h_{\mathrm{ref}}=h_0/8,\ h_0=\max h$", r"$u_{\mathrm{ref}}=u_{h_{\mathrm{ref}}}$", r"$u\in\{\rho,\rho\mathbf{v},E\}$",
               r"$P=\{1,\dots,N\}^{3}$" if a.pop == "full" else r"$P=P_{\mathrm{%s}}$" % a.pop,
               r"$t=%s$" % ps._fmt(t_k)]
        own[0] = r"$h=\Delta t_{\mathrm{RK3}}=\mathrm{const}$"
        fig, _ = draw(None)
        footer, rec = ps.definitions(fig, run, own, drop={"h", "e", "u", "P", "h_ref", "h_0", "n_P"})
        plt.close(fig)
        fig, data = draw(footer)
        out = a.out if len(specs) == 1 else a.out.replace(".png", "_s%02d.png" % K)
        ps.save(fig, out)
        jd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(out))), "json")
        os.makedirs(jd, exist_ok=True)
        json.dump(dict(case=a.case, start_k=K, k=klast, t=t_k, pop=a.pop, source="E3 results/ladder.csv err_rich",
                       data=data, **rec), open(os.path.join(jd, os.path.basename(out).replace(".png", ".json")), "w"), indent=1)
        written.append(out)
        print(out)
    return written


if __name__ == "__main__":
    main()
