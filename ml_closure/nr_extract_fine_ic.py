"""nr_extract_fine_ic.py -- extract ONE fine DNS_FR frame (f32 as stored)
to a small npz for the ORCD R-arm lockstep (single-frame pattern).
Usage: python nr_extract_fine_ic.py <member> <t0> <out.npz>
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import npz_frame, sha256_file

member = Path(sys.argv[1])
t0 = float(sys.argv[2])
out = Path(sys.argv[3])
z = np.load(member / 'DNS_FR.npz')
t_fr = np.asarray(z['times'], dtype=np.float64).reshape(-1)
i0 = int(np.argmin(np.abs(t_fr - t0)))
fr, shape, dtype = npz_frame(member / 'DNS_FR.npz', 'omega_FR.npy', i0)
np.savez(out, omega=fr.astype(np.float32), t=float(t_fr[i0]),
         frame=i0, source=str(member / 'DNS_FR.npz'),
         source_sha256_first_16MB='skipped (7GB); frame provenance = '
         'zip-seek offset read, dtype ' + str(dtype))
print(f'[extract] frame {i0} t={t_fr[i0]:.4f} shape {fr.shape} -> {out}')
