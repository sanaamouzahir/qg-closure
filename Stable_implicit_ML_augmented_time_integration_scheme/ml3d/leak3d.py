"""ml3d/leak3d.py -- the leak audit of the 3-D splits (port of HOI ml/validation/leak_audit.py): train, val and every test
group must be pairwise disjoint as PHYSICS labels (case, kappa0, N; test groups may share with each other), and on disk a run
label may sit under one split only (its '<split>_loop' twin counts as the same split).  Run before any training: the
trainers call audit() and refuse on a finding.

  python -m ml3d.leak3d [split ...] [--on-disk ROOT]       (default: train val + every test group); exit 1 on a finding"""
import os
import sys

from . import splits3d


def audit(names=None, verbose=True, level=None):
    """pairwise disjointness of the groups: level 'physics' (default; (case, kappa0, N) labels) or 'run' ((case, kappa0, N, M)
    labels: the design 'six_rung', whose splits share the physics by construction -- the overlap is reported, not a leak)"""
    names = names or ['train', 'val'] + list(splits3d.TEST_GROUPS)
    level = level or splits3d.LEAK_LEVEL
    phys = {s: (splits3d.labels(s) if level == 'run' else splits3d.physics_labels(s)) for s in names}
    bad = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = phys[a] & phys[b]
            if both and not (a.startswith('T') and b.startswith('T')):
                bad.append((a, b, sorted(both)))
    if verbose:
        for a, b, both in bad:
            print('LEAK: %s & %s = %d settings, e.g. %s' % (a, b, len(both), both[:3]))
        if not bad:
            print('leak audit (%s level, design %s): ' % (level, splits3d.DESIGN)
                  + ', '.join('%s:%d' % (s, len(phys[s])) for s in names) + ' are disjoint')
            for a, b, pair in resolution_pairs(names):
                print('  resolution-test pair (allowed, intended -- same physics, other grid): %s in %s <-> %s in %s'
                      % (pair[0], a, pair[1], b))
            if level == 'run':
                sh = splits3d.physics_labels('train') & splits3d.physics_labels('val')
                print('  physics shared by train and val BY DESIGN (rung split): %s' % sorted(sh))
    return bad


def resolution_pairs(names=None):
    """(train/val group, test group, (label, label)) for every case + kappa0 that sits in train / val on one grid and in a
    test group on ANOTHER grid: the same physics at another resolution -- a resolution test, allowed and intended"""
    names = names or ['train', 'val'] + list(splits3d.TEST_GROUPS)
    out = []
    for a in [n for n in names if not n.startswith('T')]:
        for b in [n for n in names if n.startswith('T')]:
            for sa in splits3d.settings(a):
                for sb in splits3d.settings(b):
                    if (sa['case'], sa['kappa0']) == (sb['case'], sb['kappa0']) and sa['N'] != sb['N']:
                        out.append((a, b, (sa['physics'], sb['physics'])))
    return out


def audit_on_disk(root, verbose=True):
    """every <root>/<split>/<case>/<label> folder: a run label under one split only ('<s>_loop' = s)"""
    bad, seen = [], {}
    if not os.path.isdir(root):
        return [(root, None, 'data root missing')]
    for split in sorted(os.listdir(root)):
        d = os.path.join(root, split)
        if not os.path.isdir(d):
            continue
        base = split[:-5] if split.endswith('_loop') else split
        for case in sorted(os.listdir(d)):
            cd = os.path.join(d, case)
            if not os.path.isdir(cd):
                continue
            for lab in os.listdir(cd):
                if not os.path.isdir(os.path.join(cd, lab)):
                    continue
                if lab in seen and seen[lab] != base:
                    bad.append((lab, seen[lab], base))
                seen[lab] = base
    if verbose:
        for b in bad:
            print('LEAK on disk:', b)
        if not bad:
            print('leak audit on disk: %d run folders, each under one split' % len(seen))
    return bad


def check_training(train_csv, val_csv):
    """refuse to train on any overlap of the splits used (and every test group); returns the green line"""
    tr = [s.strip() for s in train_csv.split(',') if s.strip()]
    va = [s.strip() for s in val_csv.split(',') if s.strip()]
    base = sorted({(s[:-5] if s.endswith('_loop') else s) for s in tr + va}) + list(splits3d.TEST_GROUPS)
    trb = {(s[:-5] if s.endswith('_loop') else s) for s in tr}
    bad = [b for b in audit(base, verbose=False) if not (b[0] in trb and b[1] in trb)]
    if bad:
        raise SystemExit('leak audit FAILED: ' + '; '.join('%s & %s: %s' % (a, b, x[:2]) for a, b, x in bad))
    return 'leak audit green over ' + ', '.join(base)


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--help' in a or '-h' in a:
        print(__doc__)
        sys.exit(0)
    root = None
    if '--on-disk' in a:
        i = a.index('--on-disk')
        root = a[i + 1]
        a = a[:i] + a[i + 2:]
    b = audit(a or None)
    if root:
        b += audit_on_disk(root)
    sys.exit(1 if b else 0)
