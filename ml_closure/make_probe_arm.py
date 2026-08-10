"""Reduce a lockstep rig's `probes.npz` to the ARM-ONLY stage file
`probe_arm_<MEMBER>.npz` that `analysis/paper_plots/pp_c2c4.c2` draws.

WHY ARM-ONLY.  That file's `truth_*` channels are paired against the fine
TWIN the rig re-integrated alongside the arm, and the twin separates from
the stored record on the Lyapunov clock (corr 0.9994 at 3 T_shed, 0.089 at
8).  A twin-paired truth is a statement about the rig, not about
reproducing filtered DNS, and CONVENTIONS forbids it reaching a canvas --
so those channels are NOT CARRIED INTO THIS FILE AT ALL rather than
carried and hoped to go unread (L010).  The truth leg of C2 comes from the
stored product, extracted by `extract_forces_probes.py`.

DECIMATION.  The rig samples probes every `probe_every` steps (0.0005 t.u.
here), which is ~3e5 samples over the run -- three orders more than a
canvas can show and ~1000x the shedding rate.  It is decimated to ~6000
samples, matching the three delivered members (6258 / 6029 / 6095), by an
integer stride computed from the record length -- not by interpolation, so
every drawn sample is a sample the rig actually took.

    python make_probe_arm.py --probes <run>/probes.npz \
        --member FPC-telS-A --out <stage dir> [--target 6000]
"""
import argparse
import os

import numpy as np

CARRY = ('arm_u', 'arm_v', 'arm_om')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probes', required=True)
    ap.add_argument('--member', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--target', type=int, default=6000,
                    help='approximate number of samples to keep')
    a = ap.parse_args()

    z = np.load(a.probes, allow_pickle=True)
    t = np.asarray(z['t'], np.float64)
    dec = max(1, int(round(t.size / float(a.target))))
    sl = slice(None, None, dec)
    out = {'t': t[sl], 'probe_table': str(z['probe_table']),
           'decimation': np.int64(dec), 'source': a.probes,
           'note': ('ARM channels only; truth_* in that file are '
                    'TWIN-paired and are deliberately NOT carried')}
    for k in CARRY:
        assert k in z.files, '%s: no %r in %s' % (a.member, k, a.probes)
        out[k] = np.asarray(z[k])[sl]
    assert not any(k.startswith('truth') for k in out), 'twin leaked'
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, 'probe_arm_%s.npz' % a.member)
    np.savez_compressed(p, **out)
    print('%s: %d -> %d samples (stride %d), t %.6f .. %.6f, dt %.6g -> %s'
          % (a.member, t.size, out['t'].size, dec, out['t'][0], out['t'][-1],
             float(np.median(np.diff(out['t']))), p))


if __name__ == '__main__':
    main()
