"""modified_wavenumber.py -- the dispersion / damping curve of OUR convective discretisation, analytically (no simulation).

Scheme (1-D, linear model u_t + a u_x = 0, a > 0, cell averages u_j, uniform dx):
  linear upwind-5 reconstruction (JAX-Fluids WENO5 stencils with the LINEAR weights d = 1/10, 6/10, 3/10 = E17's UPW):
      u_L(j+1/2) = ( 2 u_{j-2} - 13 u_{j-1} + 47 u_j + 27 u_{j+1} -  3 u_{j+2}) / 60
      u_R(j+1/2) = (-3 u_{j-1} + 27 u_j     + 47 u_{j+1} - 13 u_{j+2} + 2 u_{j+3}) / 60
  smooth Rusanov flux (sfc.soft_flux) on the linear model: F = a (u_L + u_R)/2 - alpha (u_R - u_L)/2,
      alpha = the smooth local wave speed; in the Euler system alpha ~ sqrt(u^2 + d^2) + c, i.e. alpha / a >= 1.
  du_j/dt = -(F_{j+1/2} - F_{j-1/2}) / dx.
Single Fourier mode u_j = exp(i j theta), theta = k dx in (0, pi]:  du/dt = lambda(theta) u with
  lambda dx / a = -(1 - e^{-i theta}) [ (U_L + U_R)/2 - (alpha/a)(U_R - U_L)/2 ],  U_L, U_R the stencil symbols.
Modified wavenumber k* dx = -Im(lambda dx / a); damping rate sigma dx / a = -Re(lambda dx / a) >= 0.
Cutoffs (resolving efficiency), as points per wavelength PPW = 2 pi / theta:
  dispersion: |k* dx - theta| / theta <= 1 %;
  dissipation: amplitude loss over ONE wave-crossing time of the box-scale motion is not the right yardstick for a
  turbulent cascade; we use the per-wave-period damping exp(-sigma * 2 pi / (a k)) >= 0.99, i.e.
  sigma dx / a * 2 pi / theta <= 0.01005.
Writes modified_wavenumber.json (+ PNG if matplotlib is present): curves for alpha/a = 1, 2, 3, 5 (in the flows here
alpha/a = (|u| + c)/|u| ~ 1 + 1/Mach: TGV Mach ~0.35 -> ~4; KH cold stream Mach 0.5 -> ~3).
"""
import json
import math
import os
import sys

import numpy as np

CL = np.array([2.0, -13.0, 47.0, 27.0, -3.0]) / 60.0      # offsets -2..+2 relative to j, face j+1/2
CR = np.array([-3.0, 27.0, 47.0, -13.0, 2.0]) / 60.0      # offsets -1..+3


def symbols(th):
    UL = sum(c * np.exp(1j * m * th) for c, m in zip(CL, range(-2, 3)))
    UR = sum(c * np.exp(1j * m * th) for c, m in zip(CR, range(-1, 4)))
    return UL, UR


def lam(th, ratio):
    UL, UR = symbols(th)
    return -(1.0 - np.exp(-1j * th)) * (0.5 * (UL + UR) - 0.5 * ratio * (UR - UL))


def cutoffs(ratio, n=200001):
    th = np.linspace(1e-4, math.pi, n)
    L = lam(th, ratio)
    ks, sg = -L.imag, -L.real
    disp = np.abs(ks - th) / th
    damp = sg * 2.0 * math.pi / th
    i_d = int(np.argmax(disp > 0.01))
    i_s = int(np.argmax(damp > 0.01005))
    return dict(alpha_over_a=ratio,
                dispersion_1pct=dict(theta=float(th[i_d]), PPW=float(2 * math.pi / th[i_d])),
                damping_1pct_per_period=dict(theta=float(th[i_s]), PPW=float(2 * math.pi / th[i_s])),
                damping_at_PPW={str(p): float(np.interp(2 * math.pi / p, th, sg)) for p in (4, 6, 8, 10, 12, 16, 20, 32)},
                kstar_over_k_at_PPW={str(p): float(np.interp(2 * math.pi / p, th, ks / th)) for p in (4, 6, 8, 10, 12, 16, 20)})


def main(out):
    # identities (lesson 3): consistency at theta -> 0 (k* -> theta, sigma ~ theta^6 for a 5th-order upwind scheme)
    t = np.array([1e-2, 2e-2])
    L = lam(t, 1.0)
    order = math.log2(abs(L[1].real) / abs(L[0].real))
    assert abs(-L[0].imag - t[0]) < 1e-9 and 5.5 < order < 6.5, (L, order)
    assert abs(sum(CL) - 1) < 1e-15 and abs(sum(CR) - 1) < 1e-15
    res = dict(scheme="linear upwind-5 + smooth Rusanov (linear model)", leading_damping_power=order,
               curves=[cutoffs(r) for r in (1.0, 2.0, 3.0, 5.0)])
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "modified_wavenumber.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        th = np.linspace(1e-3, math.pi, 2000)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        ax[0].plot(th, th, "k--", lw=0.8, label="exact")
        for r in (1.0, 2.0, 3.0, 5.0):
            L = lam(th, r)
            ax[0].plot(th, -L.imag, label=r"$\alpha/a=%g$" % r)
            ax[1].semilogy(th, np.maximum(-L.real, 1e-16), label=r"$\alpha/a=%g$" % r)
        ax[0].set_xlabel(r"$k\Delta x$"); ax[0].set_ylabel(r"$k^*\Delta x$"); ax[0].legend()
        ax[1].set_xlabel(r"$k\Delta x$"); ax[1].set_ylabel(r"$\sigma\Delta x/a$"); ax[1].legend()
        fig.savefig(os.path.join(out, "modified_wavenumber.png"), dpi=130)
    except ImportError:
        pass
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
