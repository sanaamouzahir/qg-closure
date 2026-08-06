"""Recover a run's valid/region mask by running the PRODUCTION dataset
loader, exactly as the phase-1 agent did (L011: the artifact must BE what
production makes -- never a re-implementation; an analytic rebuild gave
136042 against the required 135012 and was refused).

H1 (Sanaa, 2026-08-06): ANY ensemble member. Nothing here is hard-coded to
FPC-const any more -- the member, the checkpoint whose config defines the
mask, the arm whose n_valid is the acceptance target and the output file
are all arguments. Only the ACCEPTANCE RULE is fixed, and it is the point
of the script: the mask is written only if the production loader's pixel
count byte-matches the count the arm recorded, so a mask that would
silently shift every valid-masked quantity can never be written.

Run from ml_closure (flat sibling imports), e.g.

    python recover_e4_mask.py \
        --member  ~/qg-data/SGS_closure_ensemble/FPC-const \
        --ckpt    ~/qg-closure/ml_closure/runs_piff/<run>/best.pt \
        --arm     ~/qg-closure/ml_closure/reports/<arm>/stats.npz \
        --out     ~/qg-closure/ml_closure/valid_region_<member>.npz

--expect is optional: give it when a published caption quotes a pixel
count, and the script then requires agreement with THAT number too.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import dataset_piff


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True,
                    help='ensemble member directory (any member)')
    ap.add_argument('--ckpt', required=True,
                    help='checkpoint whose stored config defines the mask')
    ap.add_argument('--arm', required=True,
                    help="stats.npz whose n_valid is the acceptance target")
    ap.add_argument('--out', required=True, help='output npz')
    ap.add_argument('--expect', type=int, default=None,
                    help='published pixel count to also require, if any')
    a = ap.parse_args(argv)

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    conf = None
    for k in ('conf', 'config', 'cfg'):
        if isinstance(ck, dict) and k in ck:
            conf = ck[k]
            break
    if conf is None:
        sys.exit(f'no config in checkpoint; top-level keys = '
                 f'{list(ck)[:20] if isinstance(ck, dict) else type(ck)}')
    if not isinstance(conf, dict):
        conf = dict(conf)
    print('conf[data] =', json.dumps(dict(conf['data']), indent=1,
                                     default=str), flush=True)

    rd = dataset_piff.RunData(Path(a.member), conf)
    valid = np.asarray(rd.valid, dtype=bool)
    region = np.asarray(rd.region, dtype=np.int64)
    n = int(valid.sum())

    z = np.load(a.arm, allow_pickle=True)
    n_arm = int(z['n_valid'])
    print(f'production loader valid pixels = {n}')
    print(f'arm stats n_valid              = {n_arm}')
    if a.expect is not None:
        print(f'published caption              = {a.expect}')
    print(f'shape {valid.shape}, {100.0 * valid.mean():.2f}% of the grid')

    if n != n_arm or (a.expect is not None and n != a.expect):
        sys.exit(f'ACCEPTANCE FAIL: {n} != arm n_valid {n_arm}'
                 + ('' if a.expect is None else f' or != {a.expect}')
                 + '. Nothing written -- a mask that does not reproduce the '
                   'recorded population would silently shift every '
                   'valid-masked quantity downstream.')

    member_name = Path(a.member).name
    np.savez_compressed(
        Path(a.out), valid=valid, region=region,
        region_bounds=np.asarray(rd.region_bounds, dtype=np.float64),
        n_valid=np.int64(n), member=member_name,
        provenance=(f'dataset_piff.RunData({member_name}, config from '
                    f'{Path(a.ckpt).as_posix()}) -- the PRODUCTION loader, '
                    f'not a reconstruction. Verified n_valid == {n} == '
                    f'{Path(a.arm).as_posix()} n_valid.'))
    print(f'ACCEPTANCE PASS -- wrote {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
