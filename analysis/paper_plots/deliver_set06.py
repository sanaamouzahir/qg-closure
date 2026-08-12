"""deliver_set06.py -- put set 06 into Sanaa's PNG-ONLY folder, in order.

Her folders are PNG ONLY: no sidecar, no .md, no .csv, no .pdf.  The
sidecars stay in `abcd_stage/render/<member>/` and the record lives in
`docs/FINAL_ROLLOUT_PROVENANCE.md`.

ORDER MATTERS AND IS ENFORCED HERE.  Two producers write
`B8_sgs_transfer_budget_consistency.png`:

  * `pp_posteriori.fig_B8` writes a GAP CARD -- no arm records the
    realised closure terms, which is still true and still correct for the
    ARM side.
  * `pp_c2c4.b8` writes the TRUTH-side realised budget, from the stored
    product's own `pi_ff` (the 2026-08-07 round).  That is the figure that
    ships.

So the render tree is synced FIRST and `pp_c2c4` runs SECOND, and the
delivered file is then ASSERTED to be the one `pp_c2c4` wrote -- by
comparing it against the render-tree copy, which must DIFFER.  A silent
reversal of these two would put a gap card back into an approved folder
with nothing saying so.

Stale delivered PNGs (a figure that was renamed, e.g. the arm-key
filename `..._nn.png` replaced by the token `..._LES-CNN.png`) are
removed, and every removal is printed.  Nothing outside `06_ABCD_battery`
is touched.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = {'FPC-const': 'FPC', 'FPCape-const': 'FPCape',
       'FPSub-sail_3900': 'FPSub',
       # the OOD members are delivered under their full member name, into
       # Final_rollout_constant_results_OOD_cases (--root)
       'FPC-telS-A': 'FPC-telS-A',
       'FPCape-const_short': 'FPCape-const_short',
       'FPSub-sail_6000': 'FPSub-sail_6000',
       'FPSq-chirp': 'FPSq-chirp'}
# written by pp_c2c4 straight into the delivery folder, never synced
C2C4 = ('C2_probe_timeseries.png', 'C4_forces.png', 'C4_forces_DNS.png',
        'C4_forces_fDNS.png', 'B8_sgs_transfer_budget_consistency.png',
        'B8_pi_cospectra.png')


def sync(member, root, stage_root):
    src = os.path.join(stage_root, member)
    dst = os.path.join(root, KEY[member], '06_ABCD_battery')
    os.makedirs(dst, exist_ok=True)
    have = set()
    for f in sorted(os.listdir(src)):
        if not f.endswith('.png'):
            continue
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        have.add(f)
    for f in sorted(os.listdir(dst)):
        if f.endswith('.png') and f not in have and f not in C2C4:
            os.remove(os.path.join(dst, f))
            print('  [stale removed] %s' % f)
    non_png = [f for f in os.listdir(dst) if not f.endswith('.png')]
    assert not non_png, 'non-PNG in the delivery folder: %s' % non_png
    return dst, len(have)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\Users\mouza\Downloads'
                                      r'\Final_rollout_constant_results')
    ap.add_argument('--stage-root',
                    default=os.path.join(HERE, 'abcd_stage', 'render'))
    ap.add_argument('--fp-stage', default=os.path.join(HERE, 'fp_stage'))
    ap.add_argument('--member', nargs='*', default=list(KEY))
    a = ap.parse_args()

    dsts = {}
    for m in a.member:
        d, n = sync(m, a.root, a.stage_root)
        dsts[m] = d
        print('[sync] %s -> %s  (%d png)' % (m, d, n))

    # SECOND: pp_c2c4 writes C2, C4 (both legs) and the truth-side B8
    cmd = [sys.executable, os.path.join(HERE, 'pp_c2c4.py'),
           '--stage', a.fp_stage, '--root', a.root,
           '--member'] + list(a.member)
    print('[c2c4] ' + ' '.join(cmd))
    r = subprocess.run(cmd, cwd=HERE)
    assert r.returncode == 0, 'pp_c2c4 failed'

    # ASSERT the ordering held: the delivered B8 must NOT be the render
    # tree's gap card.
    for m in a.member:
        dv = os.path.join(dsts[m], 'B8_sgs_transfer_budget_consistency.png')
        rv = os.path.join(a.stage_root, m,
                          'B8_sgs_transfer_budget_consistency.png')
        assert os.path.exists(dv), 'no delivered B8 for %s' % m
        if os.path.exists(rv):
            same = (open(dv, 'rb').read() == open(rv, 'rb').read())
            assert not same, ('%s: the delivered B8 is byte-identical to '
                              'the render-tree GAP CARD -- pp_c2c4 did not '
                              'overwrite it' % m)
        n = len([f for f in os.listdir(dsts[m]) if f.endswith('.png')])
        bad = [f for f in os.listdir(dsts[m]) if not f.endswith('.png')]
        assert not bad, '%s: non-PNG in the delivery folder: %s' % (m, bad)
        print('[ok] %s  %d png, zero non-PNG, B8 is the truth-side figure'
              % (m, n))


if __name__ == '__main__':
    main()
