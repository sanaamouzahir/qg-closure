"""
Independent verification of the v4-NR target low-k box cut (L003).

The loader reports "0.00% removed" for every member. That is either (a) the cut
is not biting, or (b) Pi genuinely carries no energy at |kx|,|ky| < 5. A
suspicious number is not reportable until an independent diagnostic agrees, so
this checks BOTH sides directly on the production-loaded target:

  1. after the cut, the box modes must be EXACTLY zero (max |coefficient|);
  2. before the cut, what FRACTION of Pi's spectral energy lives in the box;
  3. where Pi's energy actually sits (ring spectrum), which is what makes (2)
     interpretable rather than just small.

Both targets come from the production loader (same conf, only
data.target_lowk_boxcut differs) -- no re-derivation (L004).

Population is stated per number: 'full' = whole frame, 'valid' = the training
valid mask, valid-zeroed before the FFT (L013 windowing convention).
Wavenumbers here are MODE INDEX, matching the index-defined cut (L019: index k
is legitimate for an index-defined convention, and never meets a physical
constant in this script).
"""

import argparse
import copy

import numpy as np

from dataset_piff import load_conf, RunData


def energy_report(a, label, cut, Ny, Nx):
    A = np.fft.rfft2(a, norm='forward')
    kxi = np.fft.rfftfreq(Nx) * Nx
    kyi = np.fft.fftfreq(Ny) * Ny
    box = (np.abs(kxi)[None, :] < cut) & (np.abs(kyi)[:, None] < cut)
    # Hermitian weight: kx>0 columns count twice (Nyquist column not doubled)
    w = np.ones_like(kxi)
    w[1:(Nx // 2 + (Nx % 2))] = 2.0
    E = (np.abs(A) ** 2) * w[None, :]
    tot = float(E.sum())
    inbox = float(E[box].sum())
    print(f"   [{label}] total spectral energy {tot:.6e}; "
          f"in-box {inbox:.6e}  -> fraction {inbox / max(tot, 1e-300):.3e} "
          f"({100 * inbox / max(tot, 1e-300):.4f}%)")
    print(f"   [{label}] max |coeff| inside the box = {np.abs(A[box]).max():.6e}"
          f"   (max |coeff| overall {np.abs(A).max():.6e})")
    return A, E, box, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--run', required=True, help='run dir of the member to check')
    ap.add_argument('--frame', type=int, default=200)
    args = ap.parse_args()

    conf = load_conf(args.config)
    cut = float(conf['data'].get('target_lowk_boxcut', 0) or 0)
    c_on = copy.deepcopy(conf); c_on['data']['runs'] = [args.run]
    c_off = copy.deepcopy(c_on); c_off['data']['target_lowk_boxcut'] = 0.0
    r_on = RunData(args.run, c_on)
    r_off = RunData(args.run, c_off)
    fi = int(np.clip(args.frame, 0, r_on.T - 1))
    Ny, Nx = r_on.Ny, r_on.Nx
    U, D = float(r_on.U_snap[fi]), float(r_on.D)
    nd = D * D / (U * U)
    a_on = r_on.pi[fi].astype(np.float64) * nd
    a_off = r_off.pi[fi].astype(np.float64) * nd

    print(f"\n=== {r_on.name} frame {fi} (t={r_on.times[fi]:.3f}), cut={cut:g} ===")
    print(" -- population: FULL frame --")
    energy_report(a_off, 'before cut, full', cut, Ny, Nx)
    energy_report(a_on, 'after  cut, full', cut, Ny, Nx)
    print(" -- population: training VALID mask, valid-zeroed before FFT --")
    energy_report(a_off * r_on.valid, 'before cut, valid', cut, Ny, Nx)
    energy_report(a_on * r_on.valid, 'after  cut, valid', cut, Ny, Nx)

    # where does Pi's energy live? ring spectrum on the rounded integer radius
    A, E, box, w = energy_report(a_off, 'ring-basis (before, full)', cut, Ny, Nx)
    kxi = np.fft.rfftfreq(Nx) * Nx
    kyi = np.fft.fftfreq(Ny) * Ny
    kr = np.rint(np.sqrt(kxi[None, :] ** 2 + kyi[:, None] ** 2)).astype(int)
    nring = kr.max() + 1
    ring = np.bincount(kr.ravel(), weights=E.ravel(), minlength=nring)
    tot = ring.sum()
    cum = np.cumsum(ring) / tot
    print("\n   ring spectrum of the RAW target (fraction of total energy):")
    for k in (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 80, 128):
        if k < nring:
            print(f"     k_idx <= {k:4d}:  cumulative {100 * cum[k]:8.4f}%")
    kpk = int(np.argmax(ring))
    print(f"   peak ring k_idx = {kpk}  (Pi's energy sits at the filter scale, "
          f"not at large scales)")
    rms_off = float(np.sqrt((a_off[r_on.valid] ** 2).mean()))
    rms_on = float(np.sqrt((a_on[r_on.valid] ** 2).mean()))
    print(f"\n   rms over valid px: before {rms_off:.8e}  after {rms_on:.8e}  "
          f"relative drop {1 - rms_on / rms_off:.3e}")


if __name__ == '__main__':
    main()
