"""Recover the e4 review-folder mask by running the PRODUCTION dataset
loader, exactly as the phase-1 agent did (L011: the artifact must BE what
production makes -- never a re-implementation; my analytic rebuild gave
136042 vs the required 135012 and was refused).

Run on ORCD from ~/qg-closure/ml_closure.

ACCEPTANCE, both must hold or nothing is written:
  * rd.valid.sum() == 135012
  * that number byte-matches n_valid recorded in the arm stats.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import dataset_piff

HOME = Path.home()
CKPT = HOME / 'qg-closure/ml_closure/runs_piff/piff_fpc_cnn_v3p_ext1200/best.pt'
MEMBER = HOME / 'qg-data/SGS_closure_ensemble/FPC-const'
ARM = HOME / 'qg-closure/ml_closure/reports/e4_fpc_const_raw/stats.npz'
OUT = HOME / 'qg-closure/ml_closure/e4_valid_region_fpc_const.npz'

ck = torch.load(CKPT, map_location='cpu', weights_only=False)
conf = None
for k in ('conf', 'config', 'cfg'):
    if isinstance(ck, dict) and k in ck:
        conf = ck[k]
        break
if conf is None:
    sys.exit(f'no conf in checkpoint; top-level keys = '
             f'{list(ck)[:20] if isinstance(ck, dict) else type(ck)}')
if not isinstance(conf, dict):
    conf = dict(conf)
print('conf[data] =', json.dumps(dict(conf['data']), indent=1, default=str),
      flush=True)

rd = dataset_piff.RunData(MEMBER, conf)
valid = np.asarray(rd.valid, dtype=bool)
region = np.asarray(rd.region, dtype=np.int64)
n = int(valid.sum())

z = np.load(ARM, allow_pickle=True)
n_arm = int(z['n_valid'])
print(f'rd.valid.sum()          = {n}')
print(f'stats.npz n_valid       = {n_arm}')
print(f'published caption       = 135012')
print(f'shape {valid.shape}, {100.0 * valid.mean():.2f}% of the grid')

if n != 135012 or n != n_arm:
    sys.exit(f'ACCEPTANCE FAIL: {n} != 135012 or != arm n_valid {n_arm}. '
             f'Nothing written -- a mask that does not reproduce the '
             f'published population would silently shift every valid-masked '
             f'quantity in the review folder.')

np.savez_compressed(
    OUT, valid=valid, region=region,
    region_bounds=np.asarray(rd.region_bounds, dtype=np.float64),
    n_valid=np.int64(n),
    provenance=('dataset_piff.RunData(FPC-const, conf from '
                'runs_piff/piff_fpc_cnn_v3p_ext1200/best.pt) -- the '
                'PRODUCTION loader, not a reconstruction. Verified '
                'n_valid == 135012 == e4_fpc_const_raw/stats.npz n_valid.'))
print(f'ACCEPTANCE PASS -- wrote {OUT}')
