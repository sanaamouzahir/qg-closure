"""Lane S Stage-1 analysis (laptop, no jax): per (case, recon, mode, solve) the start candidates vs the oracle and the
ramp (Stage 0): r = e_cand / e_oracle, p_start (ruling 6), and the A M^2 + B M^4 fit on the converged-solve cells
(oracle vs ramp) -- does the second-order term come from the start (oracle removes it) or from every step (it stays)?
Writes report/stage1_S.md.   python code/S/s_stage1.py"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s_report as SR  # noqa: E402

OUT = os.path.join(SR.E31, "report", "stage1_S.md")
STARTS = ["ramp", "oracle", "hermite", "ts1", "ts2"]


def start_of(e):
    for o in ("oracle", "ts1", "ts2", "hermite"):
        if o in e["opts"]:
            return o
    return "ramp"


def main():
    ents = [e for e in SR.entries() if e["kind"] in ("OURS", "CONV") and "perun" not in e["opts"]]
    cells = {}
    for e in ents:
        c = SR.cell_row(e)
        key = (e["case"], e["recon"], e["kind"], e["mode"], e["M"])
        cells.setdefault(key, {})[start_of(e)] = c
    L = ["# Stage 1 — start candidates on the S family (one change against Stage 0 = ramp)", "",
         "Built by `code/S/s_stage1.py` from `results/S/entries`. r = e_cand / e_oracle at the common end time; "
         "p_start = ln[(e_cand − e_oracle)(M2) / (e_cand − e_oracle)(M1)] / ln(M2/M1) over adjacent completed rungs "
         "(ruling 6). Start f = f of the start (ramp: ts1 history + ramp steps; oracle: 0 by J3).", ""]
    # A M^2 question first
    L += ["## Second-order term: start or every step? (converged solve, base window)", ""]
    for case in ("TGVL_128", "TGVL_64", "TGVm_64", "KHr_64", "KHm_64", "SLABprm_64"):
        for st in ("ramp", "oracle", "hermite", "ts1", "ts2"):
            pts = [(k[4], v[st]["err"]) for k, v in cells.items() if k[0] == case and k[1] == "UPWIND5" and k[2] == "CONV"
                   and k[3] == "base" and st in v and v[st]["status"] == "ok" and v[st]["err"]]
            pts.sort()
            if len(pts) < 3:
                continue
            M = np.array([p[0] for p in pts], float)
            e = np.array([p[1] for p in pts], float)
            A = np.vstack([M ** 2, M ** 4]).T
            c = np.linalg.lstsq(A, e, rcond=None)[0]
            mis = float(np.max(np.abs(A @ c / e - 1)))
            prs = ["%g→%g %.2f" % (M[i], M[i + 1], math.log(e[i + 1] / e[i]) / math.log(M[i + 1] / M[i])) for i in range(len(M) - 1)]
            L.append("- %s, start %s: errors %s; pair orders %s; fit A M² + B M⁴: A = %.3g, B = %.3g (misfit %.1f %%); "
                     "M² share at 2× %.0f %%, at 10× %.0f %%" % (
                         case, st, ", ".join("%g× %s" % (m, SR.fmt(x)) for m, x in pts), "; ".join(prs), c[0], c[1],
                         100 * mis, 100 * c[0] * 4 / e[0] if e[0] else 0, 100 * c[0] * 100 / e[-1] if e[-1] else 0))
    L.append("")
    # per case tables
    for case, name in SR.CASES:
        for recon in ("UPWIND5", "WENO5Z"):
            for kind in ("CONV", "OURS"):
                for mode in ("base", "ext"):
                    ks = sorted([k for k in cells if k[:4] == (case, recon, kind, mode)], key=lambda k: k[4])
                    if not ks or not any(len(cells[k]) > 1 for k in ks):
                        continue
                    L += ["## %s — %s, %s, %s window" % (name, recon, "converged solve" if kind == "CONV" else "production", mode), "",
                          "| M | " + " | ".join("%s: status / error / r / start f / f / wall" % s for s in STARTS) + " |",
                          "|---|" + "---|" * len(STARTS)]
                    for k in ks:
                        v = cells[k]
                        eo = v.get("oracle", {}).get("err") if v.get("oracle", {}).get("status") == "ok" else None
                        row = ["%g" % k[4]]
                        for s in STARTS:
                            c = v.get(s)
                            if not c:
                                row.append("—")
                                continue
                            r = (c["err"] / eo) if (eo and c["err"] and c["status"] == "ok") else None
                            row.append("%s / %s / %s / %s / %s / %s" % (c["status"].split(" ")[0], SR.fmt(c["err"]), SR.fmt(r),
                                                                       c["f_start"], c["f_tot"], SR.fmt(c["wall"])))
                        L.append("| " + " | ".join(row) + " |")
                    # p_start
                    for s in ("ramp", "hermite", "ts1", "ts2"):
                        pts = []
                        for k in ks:
                            v = cells[k]
                            if s in v and "oracle" in v and v[s]["status"] == "ok" and v["oracle"]["status"] == "ok" \
                                    and v[s]["err"] and v["oracle"]["err"]:
                                pts.append((k[4], v[s]["err"] - v["oracle"]["err"]))
                        ps = []
                        for (m1, d1), (m2, d2) in zip(pts, pts[1:]):
                            if d1 > 0 and d2 > 0:
                                ps.append("%g→%g %.2f" % (m1, m2, math.log(d2 / d1) / math.log(m2 / m1)))
                            else:
                                ps.append("%g→%g n/a (e_cand ≤ e_oracle)" % (m1, m2))
                        if ps:
                            L.append("p_start %s: %s" % (s, "; ".join(ps)))
                    L.append("")
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
