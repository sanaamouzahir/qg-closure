"""E13 PART_A: the 1D cells of the at-rest-blocker study (E9 part F / G) plus steeper cells, with exact history at any t.
  rest_y<y>     : n = 16 sound wave at rest, amplitude 1e-4, N = 64, dt = y/s6 dx      (acoustic CFL 2.55 y)
  flow_y<y>     : the same wave against a Mach-0.3 flow
  spot_c<c>     : entropy spot amplitude 0.2, width 0.05, Mach 0.3, N = 128, convective CFL c   (exact: translation)
  spot02_c<c>   : the same, width 0.02  (steep: 2.6 cells per e-folding width)
  spot03_c<c>   : the same, width 0.03
  wave6_y<y>    : sound wave at rest, 6 cells per wavelength, amplitude 1e-2, N = 60 (history: linear-acoustics exact
                  solution, as the 16-cell wave; the nonlinear amplitude makes it inexact at O(amp^2), the same for every
                  arm, and the one-step reference is a fine RK3 from u_n anyway)
For waves, y = omega_6 dt with the 6th-order modified wavenumber of the 16-cell (or 6-cell) wave."""
import os

import numpy as np

import remedies as R

EU, SF = R.EU, R.SF
src = open(os.path.join(R.BASE, "partC4.py")).read().split("def march_wave")[0]
ns = {"__file__": os.path.join(R.BASE, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
wave_state, symbols, companion, LA = ns["wave_state"], ns["symbols"], ns["companion"], ns["LA"]


def s6(n_per):
    th = 2 * np.pi / n_per
    return (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0


def cell(name):
    """returns dict(kind, N, dx, dt, state(t), smax, ubg, n_per, amp, Uf)."""
    kind, val = name.split("_")
    v = float(val[1:])
    if kind in ("rest", "flow", "wave6"):
        if kind == "wave6":
            N, n_per, amp, Uf, d = 60, 6, 1e-2, 0.0, 1
        else:
            N, n_per, amp = 64, 16, 1e-4
            Uf, d = (0.3, -1) if kind == "flow" else (0.0, 1)
        dx = 1.0 / N
        dt = v / s6(n_per) * dx
        ubg = EU.cons(np.ones(N), Uf * np.ones(N), 0.6 * np.ones(N))
        return dict(kind=kind, N=N, dx=dx, dt=dt, state=lambda t: wave_state(N, dx, t, Uf, d, amp, n_per),
                    smax=1.0 + Uf + 2 * amp, ubg=ubg, n_per=n_per, amp=amp, Uf=Uf, cfl_ac=v / s6(n_per), y=v)
    wid = {"spot": 0.05, "spot02": 0.02, "spot03": 0.03}[kind]
    N = 128; dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    dt = v * dx / 0.3

    def st(t):
        xx = (x - 0.3 * t) % 1.0
        dd = np.minimum(np.abs(xx - 0.5), 1 - np.abs(xx - 0.5))
        return EU.cons(1 + 0.2 * np.exp(-(dd / wid) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N))
    ubg = EU.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
    return dict(kind=kind, N=N, dx=dx, dt=dt, state=st, smax=1.56, ubg=ubg, cfl_ac=v / 0.3, cfl_conv=v)
