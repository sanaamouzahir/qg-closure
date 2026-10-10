"""E27 Part B' lane O2: per-wavenumber order of the 1D developed-start runs (o2_1d_dev.py --save).
For each pair (M, 2M): order_k = log2(|e_k(2M)| / |e_k(M)|), e_k = FFT over x of the weighted error, summed over the
three fields in |.|^2; x_k = dt lam_k with lam_k = lam_max sin^2(pi k / N) (second-difference heat symbol, the stiffness
of mode k at the step dt of the SMALLER M).  Prediction of the stiff-mode (Prothero-Robinson) explanation: order ~4
where x_k << 1 at both M, ~2 where x_k >> 1 at both M.  The frozen-kappa' explanation predicts low order also at
x_k << 1.  Usage: python o2_1d_spec.py <case> <variant> <wmode>"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results", "O2_1d")


def main(case, var, wm):
    D = {}
    for M in (2, 4, 8, 16):
        p = os.path.join(RES, "%s_%s_%s_M%d_end.npz" % (case, var, wm, M))
        if os.path.exists(p):
            D[M] = np.load(p)
    lines = ["# per-wavenumber order, %s %s %s" % (case, var, wm)]
    for M in (2, 4, 8):
        if M not in D or 2 * M not in D:
            continue
        a, b = D[M], D[2 * M]
        ea = np.fft.rfft((a["u"] - a["uref"]) * a["w"], axis=1)
        eb = np.fft.rfft((b["u"] - b["uref"]) * b["w"], axis=1)
        Ea = np.sqrt(np.sum(np.abs(ea) ** 2, axis=0))
        Eb = np.sqrt(np.sum(np.abs(eb) ** 2, axis=0))
        N = a["u"].shape[1]
        k = np.arange(Ea.size)
        xk = float(a["dt"]) * float(a["lam_max"]) * np.sin(np.pi * k / N) ** 2
        lines.append("## M %d -> %d  (|x|max %.1f -> %.1f)" % (M, 2 * M, float(a["dt"] * a["lam_max"]),
                                                                 float(b["dt"] * b["lam_max"])))
        lines.append("x_k band (at M) | modes | |e|(M) | |e|(2M) | order | share of |e(M)|^2")
        tot = np.sum(Ea ** 2)
        for lo, hi in ((0, 0.1), (0.1, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 20), (20, 1e9)):
            m = (xk >= lo) & (xk < hi) & (k > 0)
            if not m.any():
                continue
            na, nb = np.sqrt(np.sum(Ea[m] ** 2)), np.sqrt(np.sum(Eb[m] ** 2))
            lines.append("[%g, %g) | %d | %.2e | %.2e | %.2f | %.2f" % (lo, hi, int(m.sum()), na, nb, np.log2(nb / na),
                                                                     np.sum(Ea[m] ** 2) / tot))
    out = "\n".join(lines)
    print(out)
    open(os.path.join(RES, "spec_%s_%s_%s.txt" % (case, var, wm)), "w").write(out + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
