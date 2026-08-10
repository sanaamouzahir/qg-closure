"""nr_extract_fine_chi.py -- extract the FINE chi_obs field from a member's
DNS_FR.npz into a small npz for the ORCD lockstep rig.

The rig (nr_perfect_run.py) reads `member/fine_chi_obs.npz` and falls back to
the 7-11 GB `DNS_FR.npz`, which lives on mseas only. Every ORCD member
therefore needs this small extract. FPC-const / FPSub-sail_3900 / FPC-telS-A
already have one (written 2026-08-06/07); this is the deployed payload that
reproduces it, so the next member is not an ad-hoc command (L017).

Layout is byte-compatible with the existing files: key `chi_obs`, shape
(1, N, N), float32, plus a `source` provenance string.

Usage: python nr_extract_fine_chi.py <member_dir> [out.npz]
"""
import sys
import time
from pathlib import Path

import numpy as np

member = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else member / 'fine_chi_obs.npz'

src = member / 'DNS_FR.npz'
assert src.exists(), f'no DNS_FR.npz under {member}'
z = np.load(src)
assert 'chi_obs' in z.files, f'DNS_FR.npz has no chi_obs (keys {z.files})'
chi = np.asarray(z['chi_obs'])
if chi.ndim == 2:
    chi = chi[None]
assert chi.ndim == 3 and chi.shape[-1] == chi.shape[-2], \
    f'unexpected chi_obs shape {chi.shape}'
chi = chi.astype(np.float32)

# L016/L018: a mask that is not finite, or not in [0,1], is not a mask.
assert np.isfinite(chi).all(), 'chi_obs carries non-finite entries'
assert chi.min() >= 0.0 and chi.max() <= 1.0, \
    f'chi_obs out of [0,1]: [{chi.min()}, {chi.max()}]'
assert float(chi.max()) > 0.5, 'chi_obs has no body (max <= 0.5)'

np.savez(out, chi_obs=chi,
         source='DNS_FR.npz chi_obs, member %s, extracted %s'
                % (member.name, time.strftime('%Y-%m-%d')))
print('[extract-chi] %s -> %s  shape %s  body px (chi>0.5) = %d  '
      'min/max %.3f/%.3f'
      % (src, out, chi.shape, int((chi > 0.5).sum()),
         float(chi.min()), float(chi.max())))
