"""E28 T9 STOP-and-reconcile probe: the march arm TH+1s+tc+exch (exact dense chord solves inside the guarded step) gave
G/G0 = 3.6e-2, 3.3e-2 on the heated wave at rest, CFL 8, step 1, while t9_chord_dense's chord_n (the same exact chord
iteration from the same predictor) gave 1.4e-2, 2.4e-3, 1.4e-4, 1.5e-5.  This probe runs both on ONE step object and
compares, piece by piece: the predictor and G0, the dense matrix DenseGCRO builds (scaled) against the dense chord of
t9_chord_dense (scaled the same way), and the first update.
Usage: python t9_reconcile_exch.py [state] [cfl] -> results/T9/reconcile_exch.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import t9_lib as L9, e28_precond as P, t9_chord_dense as CD, t2_common as TC  # noqa
RES = os.path.join(os.path.dirname(HERE), "results", "T9")


def main():
    state = sys.argv[1] if len(sys.argv) > 1 else "wave_rest_h30"; cfl = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    st = TC.build_state(state); ws = P.get_ws(); dx, k0 = st["dx"], st["kap0"]; dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt); fn1, fn = P.f_lin(un1, dx, k0), P.f_lin(un, dx, k0)
    S = L9.step_class("TH+1s+tc+exch")
    s = S(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
    out = {"state": state, "cfl": cfl}
    G0, uP, F = s.first_residual(); g0 = s.norm(G0); w = s.w
    n = un.size
    # (1) DenseGCRO's matrix in scaled variables vs the dense chord of t9_chord_dense, scaled
    As = lambda z: s.A(z / w) * w  # noqa
    M = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0; M[:, j] = As(e.reshape(un.shape)).ravel()
    Dn = -CD.chord_at(s, CD.jac_at(s, un), s.Ldense())
    W = w.ravel() if np.ndim(w) and np.size(w) == n else np.broadcast_to(w, un.shape).ravel()
    Ds = (W[:, None] * Dn) / W[None, :]
    out["M_vs_Dscaled"] = float(np.linalg.norm(M - Ds) / np.linalg.norm(Ds))
    out["cond_M"] = float(np.linalg.cond(M))
    # (2) the exact iteration both ways from uP
    hist = {}
    for lab, Dop in (("dense_unscaled", lambda G: np.linalg.solve(Dn, G.ravel()).reshape(un.shape)),
                     ("denseGCRO_scaled", lambda G: (np.linalg.solve(M, (G * w).ravel()).reshape(un.shape)) / w)):
        u = uP.copy(); G = G0; h = []
        for k in range(5):
            u = u + Dop(G); G = s.Geval(u, F)[0]; h.append(float(s.norm(G) / g0))
        hist[lab] = h
    out["hist"] = hist
    # (3) the guarded step itself with exch (as in the march), from the same object type
    s2 = S(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
    G = P.GCRO
    P.GCRO = lambda *a, **k: (lambda o: (setattr(o, "step", s2), o)[1])(L9.DenseGCRO(*a, **k))
    try:
        _, _, info = s2.run("TH+1s+tc+exch")
    finally:
        P.GCRO = G
    out["run_Ghist"] = info["Ghist"]; out["run_stop"] = info["stop"]; out["run_G0"] = info["G0"]; out["probe_G0"] = float(g0)
    json.dump(out, open(os.path.join(RES, "reconcile_exch.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
