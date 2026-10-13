"""L-A1 symbol side (no run): per mode k of the 16^3 / 32^3 grids, at the uniform mean state of the step's u_n,
eigenvalues of Mhat^-1 Ahat for H (E(xhat)), P (E(xhat) mu0(Bhat_P)) and X (Ahat itself: code check, all = 1),
tabulated by the spec-v2 |B_k| bands and CFL 1-4, with the |k|_inf range of each band, |x_k|/|B_k|, and the heat-only
onset (smallest |B_k| with Re lam_H < 0; 2 sqrt 2 = 2.83).  Plus the 3D exactness control on a UNIFORM state with
uniform flow (u = 0.3 c-ish along x): |X^-1 A v - v| / |v| for random v (A from the exact JVPs at that state).
Usage: python a1_symbols.py N ks [wname]  -> results/A1/symbols_N<N>_<w>.json"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a1_lib as AL  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def stats(lam):
    lam = np.asarray(lam).ravel()
    return {"minRe": float(lam.real.min()), "maxabs": float(np.abs(lam).max()), "minabs": float(np.abs(lam).min()),
            "nReNeg": int(np.sum(lam.real < 0)), "n": int(lam.size)}


def main():
    N, ks = int(sys.argv[1]), float(sys.argv[2])
    wn = sys.argv[3] if len(sys.argv) > 3 else "pe_pfloor"
    out = {"N": N, "ks": ks, "weights": wn, "cfl": {}}
    for cfl in (1, 2, 3, 4):
        t0 = time.perf_counter()
        ctx = AL.setup(N, ks, cfl, wn, light=True)
        sy = AL.symbols(ctx)
        ws = ctx["ws"]
        Ah, Eh, Bh = sy["Ah"], sy["Eh"], sy["Bh"]
        I5 = np.eye(5)[None]
        Mu = I5 - ws.a1 * Bh + ws.a2 * (Bh @ Bh)
        lamH = np.linalg.eigvals(np.linalg.solve(Eh, Ah))
        lamP = np.linalg.eigvals(np.linalg.solve(Eh @ Mu, Ah))
        lamX = np.linalg.eigvals(np.linalg.solve(Ah, Ah))
        bands = AL.band_of_B(sy["Bk"])
        rows = []
        for b in range(8):
            m = bands == b
            if not np.any(m):
                rows.append({"band": b, "label": AL.B_LABELS[b], "empty": True})
                continue
            xb, Bb = sy["xk"][m], sy["Bk"][m]
            sel = Bb > 0
            rows.append({"band": b, "label": AL.B_LABELS[b], "n_modes": int(m.sum()),
                         "kinf_range": [int(sy["kinf"][m].min()), int(sy["kinf"][m].max())],
                         "B_range": [float(Bb.min()), float(Bb.max())], "x_range": [float(xb.min()), float(xb.max())],
                         "ratio_xB": [float((np.abs(xb[sel]) / Bb[sel]).min()), float((np.abs(xb[sel]) / Bb[sel]).max())] if np.any(sel) else None,
                         "Wnp1_at_x": [float(np.real(ws.W("Wnp1", xb.max()))), float(np.real(ws.W("Wnp1", xb.min())))],
                         "H": stats(lamH[m]), "P": stats(lamP[m]), "X_dev": float(np.max(np.abs(lamX[m] - 1)))})
        negH = np.any(lamH.real < 0, axis=1)
        negP = np.any(lamP.real < 0, axis=1)
        rec = {"M": ctx["M"], "dt": ctx["dt"], "smax": ctx["smax"], "mean": sy["mean"], "w_mean_BP": sy["w_mean_BP"],
               "rows": rows, "H_onset_B": float(sy["Bk"][negH].min()) if np.any(negH) else None,
               "P_onset_B": float(sy["Bk"][negP].min()) if np.any(negP) else None,
               "H_onset_Bs6": float(sy["Bs6"][negH].min()) if np.any(negH) else None,
               "H_neg_Bs6_range": [float(sy["Bs6"][negH].min()), float(sy["Bs6"][negH].max())] if np.any(negH) else None,
               "X_dev_max": float(np.max(np.abs(lamX - 1))), "x_max_symbol": float(np.abs(sy["xk"]).max()),
               "cond_Ahat_max": float(np.max(np.linalg.cond(Ah)))}
        # 3D exactness control at CFL 2: uniform state WITH uniform flow (the mean state boosted by u = 0.3 along x)
        if cfl == 2:
            gas, ops, dt = ctx["gas"], ctx["ops"], ctx["dt"]
            rb, ub, pb = sy["mean"]
            one = jnp.ones((N, N, N))
            uu = 0.3
            Uu = jnp.stack([rb * one, rb * uu * one, 0 * one, 0 * one, (pb / (gas.gamma - 1) + 0.5 * rb * uu * uu) * one])
            ctxu = dict(ctx, un=Uu)
            syu = AL.symbols(ctxu)
            L = lambda v: ops._jG(Uu, v)  # noqa
            J = lambda v: ops._jC(Uu, v)  # noqa
            A = lambda v: AL.ST.A8w(ws, L, dt, v, J(v), J(J(v)))  # noqa
            Xi = AL.X_apply(np.linalg.inv(syu["Ah"]), N)
            v = jnp.asarray(np.random.default_rng(3).standard_normal((5, N, N, N))) / ctx["w"]
            r = Xi(A(v)) - v
            rec["exactness_uniform_flow"] = {"rel_err": float(jnp.linalg.norm(r * ctx["w"]) / jnp.linalg.norm(v * ctx["w"])),
                                             "max_abs_err_scaled": float(jnp.max(jnp.abs(r * ctx["w"]))),
                                             "cond_Ahat_max": float(np.max(np.linalg.cond(syu["Ah"])))}
        rec["wall_s"] = time.perf_counter() - t0
        out["cfl"][str(cfl)] = rec
        print("N %d CFL %g M %.1f Honset %s Ponset %s Xdev %.1e xmax %.0f %s" % (
            N, cfl, ctx["M"], rec["H_onset_B"], rec["P_onset_B"], rec["X_dev_max"], rec["x_max_symbol"],
            rec.get("exactness_uniform_flow", "")), flush=True)
        for r_ in rows:
            if not r_.get("empty"):
                print("   %-8s kinf %s n %d ratio %s H %.3g/%.3g/%d P %.3g/%.3g/%d" % (
                    r_["label"], r_["kinf_range"], r_["n_modes"], r_["ratio_xB"] and ["%.2f" % x for x in r_["ratio_xB"]],
                    r_["H"]["minRe"], r_["H"]["maxabs"], r_["H"]["nReNeg"], r_["P"]["minRe"], r_["P"]["maxabs"], r_["P"]["nReNeg"]), flush=True)
    json.dump(AL.jsonable(out), open(os.path.join(AL.RES, "symbols_N%d_%s.json" % (N, wn)), "w"), indent=1)


if __name__ == "__main__":
    main()
