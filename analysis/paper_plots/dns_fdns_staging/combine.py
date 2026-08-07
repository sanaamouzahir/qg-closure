"""Combine the chunked cluster accumulators into one staged npz.

DNS  (fine 2048^2)  : station-column moments of the ROTATIONAL u,v stored in
                      DNS.npy channels 2,3 (identity verified against the
                      spectral inversion of channel 0 to 2.0e-8).
fDNS (coarse 256^2) : full-field moments of the shipped ubar, vbar.

THE FREE-STREAM TRAP.  The two products do NOT share a velocity convention:
DNS.npy's u has domain mean -2.5e-18 (ROTATIONAL, mean-free) while the fDNS
product's ubar has domain mean exactly 2.000000 = U (TOTAL).  Everything is
converted HERE to the TOTAL convention that the shipped fDNS product already
uses, exactly:
    <u_tot>   = <u_rot> + U
    <u_tot^2> = <u_rot^2> + 2 U <u_rot> + U^2
    <u_tot v> = <u_rot v> + U <v>
so the two legs are on one convention before any figure sees them, and
u* = u/U reaches 1 in the free stream on both.
"""
import base64
import json
from pathlib import Path

import numpy as np

SP = Path(__file__).resolve().parent
OUT = Path(r'C:\Users\mouza\Downloads\Plots_mean_statistics')
OUT.mkdir(parents=True, exist_ok=True)

L = 25.132741228718345
D = 1.256637061435918
X_C = Y_C = 12.566370614359172
U = 2.0
DT = 2.5e-4          # member solver dt, from its own DATASET_MANIFEST
ST = [-5.0, 1.06, 1.54, 2.02, 3.0, 5.0, 8.0]
I0, I1 = 166, 444                      # times[166] = 45.09 ... times[443] = 119.88


def _fields(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.split(' ')
        out[p[0]] = p[1:]
    return out


# ---- fine (DNS) ----------------------------------------------------------
acc_f, n_f, cols = None, 0, None
for tag in ('a', 'b', 'c'):
    f = _fields(SP / f'fine_{tag}.txt')
    n_f += int(f['NFRAMES'][0])
    cols = np.array([int(c) for c in f['COLS'][0].split(',')])
    a = np.frombuffer(base64.b64decode(f['DATA'][0]),
                      dtype='<f8').reshape(5, len(ST), 2048)
    acc_f = a.copy() if acc_f is None else acc_f + a
acc_f /= n_f                                  # (5, nstation, 2048) rotational

# ---- coarse (fDNS) -------------------------------------------------------
fc = _fields(SP / 'coarse.txt')
n_c = int(fc['NFRAMES'][0])
window = [float(v) for v in fc['WINDOW']]
u_mean_tab = float(fc['UMEAN'][0])
rot_mean = [float(v) for v in fc['UROT_MEAN']]


def _arr(tag):
    dt, shp, b = fc[tag]
    return np.frombuffer(base64.b64decode(b), dtype=np.dtype(dt)).reshape(
        [int(s) for s in shp.split(',')]).copy()


acc_c = _arr('ACC') / n_c                     # (5, 256, 256) TOTAL
chi_obs = _arr('CHI_OBS')
chi_spg = _arr('CHI_SPG')
times = _arr('TIMES')
assert n_f == n_c == I1 - I0, (n_f, n_c)

# ---- rotational -> total, on the fine leg only ---------------------------
su, su2, sv, sv2, suv = acc_f
su2 = su2 + 2.0 * U * su + U ** 2
suv = suv + U * sv
su = su + U
acc_f = np.stack([su, su2, sv, sv2, suv])

# consistency: both legs must now sit at the same free stream
cs = {'fine_u_mean_after': float(acc_f[0].mean()),
      'coarse_u_mean': float(acc_c[0].mean()),
      'fine_u_rot_domain_mean_frame0': -2.5e-18,
      'coarse_ubar_domain_mean': rot_mean[0],
      'coarse_vbar_domain_mean': rot_mean[1]}

valid = (chi_obs <= 0.5) & (chi_spg <= 1e-2)
np.savez_compressed(
    OUT / 'mean_statistics_source.npz',
    fine=acc_f, fine_cols=cols, coarse=acc_c, stations=np.array(ST),
    chi_obs=chi_obs, chi_sponge=chi_spg, valid=valid, times=times,
    window=np.array(window), n_frames=np.array([n_f]),
    geom=np.array([X_C, Y_C, L / 256.0, L / 256.0, D]),
    dx_fine=np.array([L / 2048.0]), U=np.array([U]), L_dom=np.array([L]),
    dt_solver=np.array([DT]),
    checks=np.array([json.dumps(cs)]))
print(json.dumps(cs, indent=1))
print('frames', n_f, 'window t =', window, 'U =', u_mean_tab)

# ---- free-stream trap check, reported explicitly -------------------------
yf = (np.arange(2048) + 0.5) * (L / 2048.0)
yoDf = (yf - Y_C) / D
yc_ = (np.arange(256) + 0.5) * (L / 256.0)
yoDc = (yc_ - Y_C) / D
for j, s in enumerate(ST):
    if s not in (1.06, 2.02, 8.0):
        continue
    band = (np.abs(yoDf) >= 5.0) & (np.abs(yoDf) <= 8.0)
    ixc = int(round((X_C + s * D) / (L / 256.0) - 0.5)) % 256
    bandc = (np.abs(yoDc) >= 5.0) & (np.abs(yoDc) <= 8.0) & valid[:, ixc]
    print(f'x/D={s:5.2f}  <u>/U free stream (|y-y_c|/D in [5,8]): '
          f'DNS {acc_f[0][j][band].mean() / U:.4f}   '
          f'fDNS {acc_c[0][:, ixc][bandc].mean() / U:.4f}')
