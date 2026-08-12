"""Build the `expect` record `ml_closure/audit_truth_leg.py` audits against.

The audit proves that a delivered bundle's TRUTH accumulators reproduce
the STORED product over exactly the frames the bundle names.  For that it
needs, per arm: the product frame indices (or the truth times), and
high-entropy reductions of the bundle's own truth accumulators -- the
total, the sum of squares, and 24 fixed pixels from a seeded RNG.  A mean
can agree between two realisations of the same statistics; 24 pixels
cannot, which is the whole point of carrying them.

This file only READS the local bundles and writes the small JSON.  The
recomputation happens on the cluster, from the product, by a different
script -- that separation is what makes the comparison an L008 check
rather than f(x) == f(x).

    python make_audit_expect.py --member FPC-telS-A --out expect.json
"""
import argparse
import json
import os

import numpy as np

PULL = r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS\_pull'
STEM = {'SMAG': '01_smagorinsky_houli', 'LES': '05_coarse_houli',
        'LES-CNN': '07_subgrid_plus_brinkman'}
PREFIX = {'FPC-const': '', 'FPCape-const': 'cape_',
          'FPSub-sail_3900': 'sub_', 'FPC-telS-A': 'telS_',
          'FPCape-const_short': 'capeS_', 'FPSub-sail_6000': 'sub6_',
          'FPSq-chirp': 'sq'}
KEYS = ('truth_s_om', 'truth_s_om2', 'truth_s_Zk')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-probe', type=int, default=24)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    px = np.stack([rng.integers(0, 256, a.n_probe),
                   rng.integers(0, 256, a.n_probe)], axis=1)
    out = {a.member: {'probe_px': px.tolist(), 'arms': {}}}

    for tok, stem in STEM.items():
        p = os.path.join(PULL, PREFIX[a.member] + stem + '.npz')
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        d = {'kind': str(z['kind']),
             'n_stats': int(z['n_stats']),
             'truth_leg': (str(z['truth_leg']) if 'truth_leg' in z.files
                           else None),
             # every key whose NAME says twin, so the audit can report what
             # the bundle carries rather than what it is assumed to carry
             'files_with_twin': [k for k in z.files
                                 if 'twin' in k.lower()
                                 or k.startswith('TWIN')
                                 or k.endswith('_omega_truth')]}
        if 'truth_frame_index' in z.files:
            d['truth_frame_index'] = np.asarray(
                z['truth_frame_index'], int).tolist()
        if 'truth_times' in z.files:
            d['truth_times'] = np.asarray(z['truth_times'], float).tolist()
        d['stat_times'] = np.asarray(z['stat_times'], float).tolist()
        for k in KEYS:
            v = np.asarray(z[k], float)
            d[k] = {'sum': float(v.sum()),
                    'sumsq': float((v * v).sum()),
                    'probe': ([float(v[i, j]) for i, j in px]
                              if v.ndim == 2 else
                              [float(v[i % v.size]) for i, _ in px])}
        out[a.member]['arms'][tok] = d
        print('%-8s %-9s n=%-4d truth_leg=%-6s twin-named keys: %d'
              % (tok, d['kind'], d['n_stats'], d['truth_leg'],
                 len(d['files_with_twin'])))

    with open(a.out, 'w') as fh:
        json.dump(out, fh)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
