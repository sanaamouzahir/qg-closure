"""Add a member's coarse chi_obs / chi_sponge to the shared
`_pull/chi_obs_coarse.npz`, without touching any key already in it.

WHY IT IS A SCRIPT AND NOT A HAND EDIT.  That file is an input to the
LOCKED constant-member deliverable; `fr_core.configure` and
`pp_abcd._chi` both read it by member key.  Adding a member must be
provably additive, so this rewrites the file and then RELOADS it and
compares every pre-existing array byte for byte against what was there
before.  A rewrite that moved an existing array would fail here rather
than silently move a delivered figure.

The new arrays come from the member's OWN reduced bundle -- which took
them from the stored product's `chi_obs_bar` / `chi_sponge_bar`, the same
arrays the rollout rig masked with (L004).  They are then checked to
reproduce the bundle's own stored `valid` mask exactly, which is a
genuine cross-artifact identity: `valid` was written by the rig on the
cluster and the mask recomputed here comes from the two chi maps
(L008).

    python add_member_chi.py --member FPC-telS-A \
        --bundle telS_05_coarse_houli.npz
"""
import argparse
import os
import shutil

import numpy as np

PULL = r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS\_pull'
TARGET = os.path.join(PULL, 'chi_obs_coarse.npz')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--bundle', required=True,
                    help='reduced bundle carrying chi_obs / chi_sponge')
    a = ap.parse_args()

    z = np.load(os.path.join(PULL, a.bundle), allow_pickle=True)
    for k in ('chi_obs', 'chi_sponge', 'valid'):
        assert k in z.files, '%s: bundle carries no %r' % (a.bundle, k)
    chi = np.asarray(z['chi_obs'], float)
    csp = np.asarray(z['chi_sponge'], float)
    stored_valid = np.asarray(z['valid'], bool)
    rebuilt = (chi <= 0.5) & (csp <= 1e-2)
    assert np.array_equal(rebuilt, stored_valid), (
        '%s: (chi_obs<=0.5 & chi_sponge<=1e-2) does not reproduce the mask '
        'the rig stored -- %d pixels differ'
        % (a.member, int((rebuilt != stored_valid).sum())))
    assert (chi > 0.5).sum() > 0, '%s: no obstacle in chi_obs' % a.member

    old = dict(np.load(TARGET))
    ko, ks = '%s_chi_obs' % a.member, '%s_chi_sponge' % a.member
    new = dict(old)
    new[ko], new[ks] = chi, csp
    shutil.copy2(TARGET, TARGET + '.bak')
    np.savez_compressed(TARGET, **new)

    back = np.load(TARGET)
    moved = [k for k in old
             if not np.array_equal(np.asarray(back[k]), np.asarray(old[k]))]
    assert not moved, 'REWRITE MOVED EXISTING ARRAYS: %s' % moved
    assert np.array_equal(np.asarray(back[ko]), chi)
    assert np.array_equal(np.asarray(back[ks]), csp)
    print('added %s: chi_obs body %d px, sponge %d px; %d pre-existing keys '
          'verified byte-identical; valid mask %d px reproduces the bundle'
          % (a.member, int((chi > 0.5).sum()), int((csp > 1e-2).sum()),
             len(old), int(rebuilt.sum())))


if __name__ == '__main__':
    main()
