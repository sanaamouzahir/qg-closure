"""ml/validation/leak_audit.py — asserts that train, val and every test group are pairwise disjoint, both as run labels
(physics + M + Nt) and as physics settings (physics + M): a trajectory may appear in ONE split only. Run in CI (tests/)
and before any training; it prints the offending labels and exits non-zero on overlap.

  python -m HighOrderIntegration.ml.validation.leak_audit [split ...] [--on-disk]   (default: train val T0..T7)
--on-disk also checks the folders under paths.DATA (and paths.DATA_LEGACY on its own); a missing or empty data root FAILS."""
import sys
from ..training import splits

def audit(names=None, verbose=True):
    names = names or ['train', 'val'] + sorted(splits.test_settings())
    phys = {s: splits.physics_labels(s) for s in names}; bad = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = phys[a] & phys[b]
            if both and not (a.startswith('T') and b.startswith('T')): bad.append((a, b, sorted(both)))     # test groups may share a setting with each other, never with train/val
    if verbose:
        for a, b, both in bad: print(f'LEAK: {a} & {b} = {len(both)} settings, e.g. {both[:3]}')
        if not bad: print('leak audit: train / val / test are disjoint (' + ', '.join(f'{s}:{len(phys[s])}' for s in names) + ')')
    return bad

def _scan_root(root, bad, seen, legacy):
    """one data root: every <split>/<family>/<run_label> folder; a label may sit under one split only"""
    import os
    nfolders = 0
    for split in sorted(os.listdir(root)):
        d = os.path.join(root, split)
        if not os.path.isdir(d) or split == 'reference': continue
        if split.startswith('legacy_') != legacy:     # a split under the wrong root is a finding, not a pass
            bad.append((split, root, 'split under the wrong data root (legacy_* belong in HOI_DATA_LEGACY only)')); continue
        for fam in sorted(os.listdir(d)):
            fd = os.path.join(d, fam)
            if not os.path.isdir(fd): continue        # stray file next to the family folders: ignore, do not crash
            for lab in os.listdir(fd):
                if not os.path.isdir(os.path.join(fd, lab)): continue
                nfolders += 1
                if lab in seen and seen[lab] != split: bad.append((lab, seen[lab], split))
                seen[lab] = split
    return nfolders

def audit_on_disk(verbose=True):
    """the same check on the data folders: a run label (folder name) may exist under one split only.
    FAILS (returns a non-empty list) when the main data root is missing or holds no run folder: an audit of nothing
    is not a pass. The legacy root (paths.DATA_LEGACY) is audited on its own when it exists; it is optional."""
    import os
    from ... import paths
    bad = []; seen = {}; n_main = 0; n_leg = None
    if not os.path.isdir(paths.DATA): bad.append(('<no data>', paths.DATA, 'data root does not exist'))
    else:
        n_main = _scan_root(paths.DATA, bad, seen, legacy=False)
        if n_main == 0: bad.append(('<no data>', paths.DATA, 'data root holds no run folder'))
    if os.path.isdir(paths.DATA_LEGACY) and os.path.abspath(paths.DATA_LEGACY) != os.path.abspath(paths.DATA):
        n_leg = _scan_root(paths.DATA_LEGACY, bad, {}, legacy=True)
    if verbose:
        for lab, a, b in bad:
            if lab == '<no data>' or b.startswith('split under'): print(f'ON-DISK AUDIT FAILED: {a}: {b}' + ('' if lab == '<no data>' else f' ({lab})'))
            else: print(f'LEAK on disk: {lab} in {a} and {b}')
        if not bad: print(f'on-disk audit: {n_main} run folders under {paths.DATA}, each under one split'
                          + (f'; legacy root {paths.DATA_LEGACY}: {n_leg} run folders' if n_leg is not None else '; no legacy root'))
    return bad

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--on-disk']
    bad = audit(args or None)
    if '--on-disk' in sys.argv: bad += audit_on_disk()
    sys.exit(1 if bad else 0)
