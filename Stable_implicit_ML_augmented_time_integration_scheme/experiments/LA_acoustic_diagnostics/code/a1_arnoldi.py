"""L-A1 run side: Arnoldi of A M^-1 (scaled variables, start G0 of the step, double-MGS) on the real variable-coefficient
operator (A from exact JVPs at u_n), inner solves exact (heat CG 1e-10, shifted solves 1e-10), for the arms
H (T-form heat block), P (product, c6 B_P), P2 (declared diagnostic: boosted B_P, E29 'f2k'), X (per-mode exact inverse
at the mean state; optional arm).  m vectors (60 on 16^3, 100 on 32^3); Ritz values also at m_check = 60 (same Krylov
basis) for the convergence check (10 smallest-Re and 10 largest-|lam| must move < 1 %).  For those 20 Ritz vectors:
energy per |B_k| band (spec v2 bands).  Then ONE production GCRO(10) solve per arm (isolated, kept space empty, tau_in
3e-3, cap 100, production tolerances: heat CG 1e-3, shifted 1e-6; true residual recorded; FD chord as production).
Usage: python a1_arnoldi.py N ks CFL m [arms=H,P,P2,X] [wname=pe_pfloor] [variant=base|zerovel|rip<a>]
  -> results/A1/arnoldi/N<N>_cfl<C>_<arm>_<w>[_<variant>].json
Resumable: an existing result file is skipped."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a1_lib as AL  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

ST, O = AL.ST, AL.O
OUT = os.path.join(AL.RES, "arnoldi")
os.makedirs(OUT, exist_ok=True)


def arnoldi(op, b, m):
    bn = float(jnp.linalg.norm(b))
    V = [b / bn]
    H = np.zeros((m + 1, m))
    k = 0
    for j in range(m):
        q = op(V[j])
        for _ in range(2):
            for i in range(j + 1):
                h = float(jnp.vdot(V[i], q))
                H[i, j] += h
                q = q - h * V[i]
        H[j + 1, j] = float(jnp.linalg.norm(q))
        k = j + 1
        if not np.isfinite(H[j + 1, j]) or H[j + 1, j] < 1e-13 * bn:
            break
        V.append(q / H[j + 1, j])
    return V, H, k


def ritz(H, k):
    lam, S = np.linalg.eig(H[:k, :k])
    return lam, S


def pick(lam, n=10):
    iRe = list(np.argsort(lam.real)[:n])
    iAb = list(np.argsort(-np.abs(lam))[:n])
    return iRe, iAb


def conv_check(lam_m, lam_c, n=10):
    """k-th smallest-Re (and k-th largest-|lam|) at m vs at m_check: relative move."""
    a = np.sort_complex(lam_m[np.argsort(lam_m.real)[:n]])
    b = np.sort_complex(lam_c[np.argsort(lam_c.real)[:n]])
    re_moves = [float(abs(x - y) / max(abs(x), 1e-300)) for x, y in zip(sorted(a, key=lambda z: z.real), sorted(b, key=lambda z: z.real))]
    am = sorted(lam_m, key=lambda z: -abs(z))[:n]
    bm = sorted(lam_c, key=lambda z: -abs(z))[:n]
    ab_moves = [float(abs(abs(x) - abs(y)) / abs(x)) for x, y in zip(am, bm)]
    return {"smallest_Re_moves": re_moves, "largest_abs_moves": ab_moves,
            "max_move": float(max(re_moves + ab_moves)), "pass_1pct": bool(max(re_moves + ab_moves) < 0.01)}


def conv_nearest(lam_m, lam_c, n=10):
    """for each of the 10 smallest-Re and 10 largest-|lam| Ritz values at m: distance to the NEAREST Ritz value of the
    smaller basis, relative to |lam| (a matching-free variant of conv_check)."""
    iRe, iAb = pick(lam_m, n)
    mv = [float(np.min(np.abs(lam_c - lam_m[i])) / abs(lam_m[i])) for i in iRe + iAb]
    return {"moves": mv, "max_move": float(max(mv)), "pass_1pct": bool(max(mv) < 0.01)}


def main():
    N, ks, cfl, m = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    arms = (sys.argv[5] if len(sys.argv) > 5 else "H,P,P2,X").split(",")
    wn = sys.argv[6] if len(sys.argv) > 6 else "pe_pfloor"
    var = sys.argv[7] if len(sys.argv) > 7 else "base"
    suf = ("" if var == "base" else "_" + var) + ("" if m in (60, 100) else "_m%d" % m)
    todo = [a for a in arms if not os.path.exists(os.path.join(OUT, "N%d_cfl%g_%s_%s%s.json" % (N, cfl, a, wn, suf)))]
    if not todo:
        return
    t0 = time.perf_counter()
    ctx = AL.setup(N, ks, cfl, wn, variant=var)
    st, su, w, ops, un, dt = ctx["st"], ctx["su"], ctx["w"], ctx["ops"], ctx["un"], ctx["dt"]
    A = AL.A_exact(ctx)
    sy = AL.symbols(ctx)
    bands_k = AL.band_of_B(sy["Bk"])
    Xi = AL.X_apply(np.linalg.inv(sy["Ah"]), N)
    t_setup = time.perf_counter() - t0
    b = su["G0"] * w
    for arm in todo:
        fn = os.path.join(OUT, "N%d_cfl%g_%s_%s%s.json" % (N, cfl, arm, wn, suf))
        t1 = time.perf_counter()
        mh = ST.heat_block_class()(ops, un, dt, 1e-10)
        if arm == "H":
            Pinv = ST.AcPrec(st, mh, "HT", k=1, tau_cg=1e-10).Pinv
        elif arm == "P":
            Pinv = ST.AcPrec(st, mh, "AC", k=1, tau_cg=1e-10, tau_ac=1e-10).Pinv
        elif arm == "P2":
            Pinv = ST.AcPrec(st, mh, "AC", k=1, tau_cg=1e-10, tau_ac=1e-10, bp="f2k").Pinv
        elif arm == "X":
            Pinv = Xi
        elif arm == "X0":
            Pinv = AL.X_apply(np.linalg.inv(sy["Ah0"]), N)
        else:
            raise ValueError(arm)
        op = jax.jit(lambda v: v) if False else (lambda v: A(Pinv(v / w)) * w)
        V, H, k = arnoldi(op, b, m)
        lam, S = ritz(H, k)
        rec = {"variant": var, "N": N, "ks": ks, "cfl": cfl, "M": ctx["M"], "dt": dt, "arm": arm, "weights": wn, "m": m, "k": k,
               "ritz": [[float(z.real), float(z.imag)] for z in lam],
               "stats": {"minRe": float(lam.real.min()), "maxabs": float(np.abs(lam).max()),
                         "minabs": float(np.abs(lam).min()), "nReNeg": int(np.sum(lam.real < 0))}}
        if k > 60 and m > 60:
            lam60, _ = ritz(H, 60)
            rec["ritz60"] = [[float(z.real), float(z.imag)] for z in lam60]
            rec["conv_60_vs_m"] = conv_check(lam, lam60)
            rec["conv_60_vs_m_nearest"] = conv_nearest(lam, lam60)
        if k > 100 and m > 100:
            lam100, _ = ritz(H, 100)
            rec["ritz100"] = [[float(z.real), float(z.imag)] for z in lam100]
            rec["conv_100_vs_m"] = conv_check(lam, lam100)
            rec["conv_100_vs_m_nearest"] = conv_nearest(lam, lam100)
        iRe, iAb = pick(lam)
        Vm = V[:k]
        ritzvec = {}
        for tag, ii in (("smallest_Re", iRe), ("largest_abs", iAb)):
            lst = []
            for i in ii:
                y = sum(complex(S[j, i]) * Vm[j] for j in range(k))      # scaled-variable Ritz vector
                fr = AL.band_energy(y, bands_k, 1.0)
                lst.append({"lam": [float(lam[i].real), float(lam[i].imag)], "band": int(np.argmax(fr)),
                            "frac": [round(float(x), 4) for x in fr]})
            ritzvec[tag] = lst
        rec["ritz_vectors"] = ritzvec
        rec["wall_arnoldi_s"] = time.perf_counter() - t1
        del V, Vm
        # production GCRO count (one isolated solve)
        t2 = time.perf_counter()
        if arm in ("X", "X0"):
            Ms = lambda vs: ST.S8._sync_tree(Pinv(vs / w) * w)  # noqa
            As = lambda zs: (ST.S8._sync_tree(st.A(zs / w) * w), None, None)  # noqa
            solver = ST.GCROTrue(As, Ms, 10, 3e-3, 100, 200)
            d, r, _, _, g = solver.solve(b, ST.R.Kept())
            rec["gcro"] = {"its": g["new"], "status": g["status"], "final_rel": g["final_rel"],
                           "true_rel": float(jnp.linalg.norm(b - As(d)[0]) / jnp.linalg.norm(b)),
                           "true_checks": g.get("true_checks")}
        else:
            form, po = {"H": ("HT", {"k": 1}), "P": ("AC", {"k": 1}), "P2": ("AC", {"k": 1, "bp": "f2k"})}[arm]
            g = ST.isolated_solve(st, su, form, po, tau=3e-3, cap=100, tau_cg=1e-3)
            rec["gcro"] = {kk: g[kk] for kk in ("its", "status", "final_rel", "true_rel", "true_checks")}
        rec["wall_gcro_s"] = time.perf_counter() - t2
        rec["wall_setup_s"] = t_setup
        json.dump(AL.jsonable(rec), open(fn, "w"))
        ex = rec.get("conv_60_vs_m", {})
        print(var, "N %d CFL %g %s: minRe %.3g maxabs %.3g nneg %d | GCRO %d (%s, true %.1e) | conv %s | bands Re %s abs %s | %.0fs" % (
            N, cfl, arm, rec["stats"]["minRe"], rec["stats"]["maxabs"], rec["stats"]["nReNeg"], rec["gcro"]["its"],
            rec["gcro"]["status"], rec["gcro"]["true_rel"], ex.get("max_move"),
            sorted(set(x["band"] for x in ritzvec["smallest_Re"])), sorted(set(x["band"] for x in ritzvec["largest_abs"])),
            time.perf_counter() - t1), flush=True)


if __name__ == "__main__":
    main()
