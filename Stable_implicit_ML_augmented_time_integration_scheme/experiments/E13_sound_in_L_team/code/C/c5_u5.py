"""PART_C C5 (unreconciled U5): sound wave against a Mach-0.3 flow, y = 2 (acoustic CFL 5.09), n = 16 cells per
wavelength, N = 64, amplitude 1e-4, relaxed weights, floored norm.  E9 measured a mean ratio 0.9713 (steps 6-20)
against the linear prediction 0.9608.
Here: 80-step marches; at every step the Fourier vector [u_hat_n; u_hat_{n-1}] at the wave's bin is projected onto the
eigenvectors of the 6x6 companion matrix C (prediction); per-mode amplitude ratios are compared with |xi_j|.
Arms (one change each):
  frozen_wenoz : G with WENO5-Z weights frozen at u_n (the E9 winner), production caps          [the U5 cell]
  linear5      : full residual with the linear-weight (upwind-5) flux                         [E9 part E 1D check]
  linear5_B    : linear5 with option B weights (control: E9 A3 matched prediction to 4-5 digits)
Companions: J from the FD of f with WENO5-Z at amplitude 1e-4 (as E9 partF) and with linear5 (exact symbol).
Usage: python c5_u5.py [arm ...]"""
import sys
import time

import numpy as np

import c_common as C

NSTEP = 80
ARMS = {"frozen_wenoz": ("relaxed", lambda: C.step_frozen_un(), C.EU.weno5z_left, {}),
        "linear5": ("relaxed", lambda: C.CS.Step1D, C.EU.linear5_left, {"recon": C.EU.linear5_left}),
        "linear5_B": ("B", lambda: C.CS.Step1D, C.EU.linear5_left, {"recon": C.EU.linear5_left}),
        # steady-state-preserving (q == 0) degree-4 set from the C2 search (ruled stop rule; 80 steps)
        "frozen_ssp": (C.json.load(open(C.os.path.join(C.RES, "weights_ssp_R2_d4.json"))), lambda: C.step_frozen_un(),
                       C.EU.weno5z_left, {})}


def companion_for(recon, y=2.0, Mach=0.3, n_per=16, N=64, amp=1e-4):
    dx = 1.0 / N
    dt = y / C.s6_of(n_per) * dx
    Ubg = C.EU.cons(np.ones(N), Mach * np.ones(N), 0.6 * np.ones(N))
    rho, u, p = C.EU.prim(Ubg)
    J, Lh = C.symbols(Ubg, dx, N // n_per, C.LA.Acoustic(C.LA.Background(rho, u, p, dx)), amp=amp, recon=recon)
    return C.companion(J, Lh, dt), J, Lh, dt


def modal(vecs, Cm):
    xi, V = np.linalg.eig(Cm)
    Vi = np.linalg.inv(V)
    A = np.array([Vi @ v for v in vecs])          # (nsteps+1, 6) modal coefficients
    return xi, V, A


def main(arms):
    res = C.json.load(open(C.os.path.join(C.RES, "c5_u5.json"))) if C.os.path.exists(C.os.path.join(C.RES, "c5_u5.json")) else {"doc": __doc__, "arms": {}}
    for arm in arms:
        ws, mk, rc, kw = ARMS[arm]
        C.set_weights(ws if isinstance(ws, str) else dict(ws))
        t0 = time.time()
        o = C.march_wave(mk(), 2.0, Mach=0.3, direction=-1, nstep=NSTEP, wall=900, keep_vectors=True, pred_recon=rc,
                         step_kw=kw)
        vec = np.array([[complex(a, b) for a, b in v] for v in o["vectors"]])
        comp = {}
        for lab, prc in (("wenoz_fd_symbol", C.EU.weno5z_left), ("linear5_symbol", C.EU.linear5_left)):
            Cm, J, Lh, dt = companion_for(prc)
            xi, V, A = modal(vec, Cm)
            # prediction from the same initial vector
            pv = [vec[0]]
            for _ in range(len(vec) - 1):
                pv.append(Cm @ pv[-1])
            pv = np.array(pv)
            _, _, Ap = modal(pv, Cm)
            # z_L / z_N of each physical family (eigen of dt*Lh and dt*(J-Lh))
            per = []
            for j in np.argsort(-np.abs(A[0])):
                mr = np.abs(A[1:, j] / A[:-1, j])
                per.append({"xi": [xi[j].real, xi[j].imag], "abs_xi": float(abs(xi[j])),
                            "|coef| step0 measured / predicted": [float(abs(A[0, j])), float(abs(Ap[0, j]))],
                            "|coef| last measured / predicted": [float(abs(A[-1, j])), float(abs(Ap[-1, j]))],
                            "measured per-mode ratio mean steps 6-20": float(np.mean(mr[5:20])),
                            "measured per-mode ratio mean steps 21-end": float(np.mean(mr[20:])) if len(mr) > 20 else None,
                            "measured per-mode ratio std steps 21-end": float(np.std(mr[20:])) if len(mr) > 20 else None})
            amp_m = np.linalg.norm(vec[:, :3], axis=1)
            amp_p = np.linalg.norm(pv[:, :3], axis=1)
            rm, rp = amp_m[1:] / amp_m[:-1], amp_p[1:] / amp_p[:-1]
            comp[lab] = {"eig": [[float(z.real), float(z.imag), float(abs(z))] for z in xi],
                         "zL_eigs(dt Lh)": [[float(z.real), float(z.imag)] for z in np.linalg.eigvals(dt * Lh)],
                         "zN_eigs(dt (J-Lh))": [[float(z.real), float(z.imag)] for z in np.linalg.eigvals(dt * (J - Lh))],
                         "modes_sorted_by_initial_weight": per,
                         "norm ratio measured mean 6-20 / 21-40 / 41-end": [float(np.mean(rm[5:20])), float(np.mean(rm[20:40])) if len(rm) > 40 else None, float(np.mean(rm[40:])) if len(rm) > 41 else None],
                         "norm ratio predicted mean 6-20 / 21-40 / 41-end": [float(np.mean(rp[5:20])), float(np.mean(rp[20:40])), float(np.mean(rp[40:]))],
                         "rel diff measured vs predicted vector, step 1/5/20/end": [float(np.linalg.norm(vec[k] - pv[k]) / np.linalg.norm(pv[k])) for k in (1, 5, 20, len(vec) - 1) if k < len(vec)]}
            print(arm, lab, comp[lab]["norm ratio measured mean 6-20 / 21-40 / 41-end"], comp[lab]["norm ratio predicted mean 6-20 / 21-40 / 41-end"], flush=True)
            for q in per[:4]:
                print("   ", q, flush=True)
        o.pop("vectors"); o.pop("companion")
        o["modal"] = comp
        o["wall_s"] = time.time() - t0
        res["arms"][arm] = o
        C.dump("c5_u5.json", res)
        print(arm, o["status"], o["ratio_mean"], o["pred_ratio_mean"], o["stops"], o["capped_steps"], o["wall_s"], flush=True)
    C.set_weights("B")


if __name__ == "__main__":
    main(sys.argv[1:] or list(ARMS))
