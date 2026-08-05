"""
diag_specg_pilot_probe.py — READ-ONLY re-examination of the FPC-const s8_specg
pilot Pi chain (coordinator order 2026-08-05, post Sanaa "not physical" verdict).

Changes NOTHING: no product files written or modified; output is the job log
only. Target reuse (L004): consumes the SHIPPED DNS_LES_s8_specg.npz, the
stored legacy DNS_LES.npz, and the pilot's PI_EQ5FILTER_JONLY_debug.npz.

Checks (coordinator list):
  C2  kill-band/dlz leakage: self-scan of the deployed refilter_specg.py
      source for dlz/kill/band-zeroing tokens.
  C6  near-wall dominance: Pi rms/max by SDF band (interior, 0-0.5D, 0.5-1D,
      1-2D, far>2D, sponge), share of total sum(Pi^2) per band; location of
      the global max|Pi|; ranges of new specg Pi vs eq5-filter Jacobian-only
      Pi on the SAME frames; omega_bar high-k shell tail old vs new.
Population statements: band stats are computed on the full coarse grid
partitioned by region (each row states its own population); shell tails are
valid-zeroed per PLOT_CONVENTIONS.md.
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

MDIR = Path('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
            'qg-simple-package-stable/src/qg/outputs/'
            'SGS_closure_ensemble_noreflection/FPC-const')
L = 8.0 * np.pi
D = 2.0 * 0.628318530717959          # obstacle diameter (mask r from yaml)
SPONGE_THRESH = 1.0e-2

# ---- C2: kill-band / dlz leakage self-scan -------------------------------- #
src = Path(__file__).with_name('refilter_specg.py').read_text()
hits = [ln for ln in src.splitlines()
        if re.search(r'dlz|kill', ln, re.I)]
print(f"[C2] refilter_specg.py dlz/kill token lines: {len(hits)}")
for ln in hits:
    print(f"[C2]   {ln.strip()}")
print("[C2] (expected 0 lines; the only spectral masks in the chain are the "
      "two solver dealias masks and the filter itself)")

# ---- load shipped artifacts ----------------------------------------------- #
z = np.load(MDIR / 'DNS_LES_s8_specg.npz')
pi = z['pi_ff'][0]                     # (T, 256, 256) f32
ob = z['omega_bar'][0]
times = z['times']
chi_o = z['chi_obs_bar'][0].astype(np.float64)
chi_s = z['chi_sponge_bar'][0].astype(np.float64)
T, Ny, Nx = pi.shape
dx = L / Nx

dbg = np.load(MDIR / 'plots_specg' / 'PI_EQ5FILTER_JONLY_debug.npz')
pi_e5 = dbg['pi_eq5_jonly']            # same frames, eq5 filter, Jacobian-only

zo = np.load(MDIR / 'DNS_LES.npz')
ob_old = zo['omega_bar'][0]
if ob_old.shape[0] == len(zo['times']) + 1:
    ob_old = ob_old[:-1]               # trailing final-state frame (writer-verified)

# ---- SDF + region bands --------------------------------------------------- #
inside = chi_o > 0.5
d_out = distance_transform_edt(~inside, sampling=(dx, dx))
d_in = distance_transform_edt(inside, sampling=(dx, dx))
sdf = np.where(inside, -d_in, d_out)
sponge = chi_s > SPONGE_THRESH
bands = [
    ('obstacle interior (sdf<0)', (sdf < 0) & ~sponge),
    ('wall 0-0.5D', (sdf >= 0) & (sdf < 0.5 * D) & ~sponge),
    ('wall 0.5-1D', (sdf >= 0.5 * D) & (sdf < 1.0 * D) & ~sponge),
    ('1-2D', (sdf >= 1.0 * D) & (sdf < 2.0 * D) & ~sponge),
    ('far >2D', (sdf >= 2.0 * D) & ~sponge),
    ('sponge (chi_s>1e-2)', sponge),
]

def band_stats(arr, name):
    tot = float((arr.astype(np.float64) ** 2).sum())
    print(f"[C6] {name}: global range [{arr.min():.4g}, {arr.max():.4g}], "
          f"rms {np.sqrt((arr.astype(np.float64)**2).mean()):.4g}")
    print(f"[C6]   band                      npix    rms         max|.|      share of sum(field^2)")
    for bname, m in bands:
        v = arr[:, m].astype(np.float64)
        share = float((v ** 2).sum()) / tot
        print(f"[C6]   {bname:24s} {int(m.sum()):6d}  {np.sqrt((v**2).mean()):.4g}   "
              f"{np.abs(v).max():.4g}   {share:.4f}")

band_stats(pi, 'NEW specg Pi (Jonly)')
band_stats(pi_e5, 'EQ5-filter Pi (Jonly, same frames)')

# global max location of new Pi
t_i, y_i, x_i = np.unravel_index(np.argmax(np.abs(pi)), pi.shape)
print(f"[C6] global max|Pi_new| = {abs(pi[t_i, y_i, x_i]):.4g} at frame {t_i} "
      f"(t={times[t_i]:.2f}), pixel ({y_i},{x_i}), sdf={sdf[y_i, x_i]:.3f} "
      f"({sdf[y_i, x_i]/D:.2f} D), sponge={bool(sponge[y_i, x_i])}")
# max over the far field only
far = (sdf >= 2.0 * D) & ~sponge
print(f"[C6] max|Pi_new| far field (>2D): {np.abs(pi[:, far]).max():.4g}; "
      f"max|Pi_eq5j| far field: {np.abs(pi_e5[:, far]).max():.4g}")

# ---- omega_bar high-k tail old vs new (valid-zeroed, forward norm) -------- #
valid = ((chi_o <= 0.5) & (chi_s <= SPONGE_THRESH)).astype(np.float64)
iy = np.fft.fftfreq(Ny, 1.0 / Ny)
ix = np.fft.rfftfreq(Nx, 1.0 / Nx)
rings = np.rint(np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)).astype(np.int64)
w = np.full(Nx // 2 + 1, 2.0); w[0] = 1.0; w[-1] = 1.0
w2 = np.broadcast_to(w[None, :], rings.shape)
nring = int(rings.max()) + 1

def shell_tavg(fld, n_sub=8):
    idx = range(0, min(fld.shape[0], T), max(1, T // n_sub))
    acc = np.zeros(nring)
    cnt = 0
    for t in idx:
        qh = np.fft.rfft2(fld[t].astype(np.float64) * valid, norm='forward')
        acc += np.bincount(rings.ravel(),
                           weights=((np.abs(qh) ** 2) * w2).ravel(),
                           minlength=nring)
        cnt += 1
    return acc / cnt

sh_new = shell_tavg(ob)
sh_old = shell_tavg(ob_old)
print("[C6] omega_bar shell tail (subsampled frames, valid-zeroed): ring  new  old  new/old")
for n in (32, 64, 100, 110, 120, 125, 127, 128):
    r = sh_new[n] / sh_old[n] if sh_old[n] > 0 else np.inf
    print(f"[C6]   {n:4d}  {sh_new[n]:.3e}  {sh_old[n]:.3e}  {r:.3f}")

# Pi shell share above ring 100 (ringing indicator)
def hi_share(fld):
    sh = shell_tavg(fld)
    return float(sh[100:].sum() / sh.sum())
print(f"[C6] Pi power share in rings>=100: new {hi_share(pi):.3f}, "
      f"eq5-jonly {hi_share(pi_e5):.3f}")
print("[probe] done (read-only; nothing written)")
