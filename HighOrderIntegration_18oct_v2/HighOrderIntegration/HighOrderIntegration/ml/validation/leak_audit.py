"""ml/validation/leak_audit.py — asserts that train, val and every test group are pairwise disjoint, both as run labels
(physics + M + Nt) and as physics settings (physics + M): a trajectory may appear in ONE split only. Run in CI (tests/)
and before any training; it prints the offending labels and exits non-zero on overlap.

  python -m HighOrderIntegration.ml.validation.leak_audit [split ...] [--on-disk]   (default: train val T0..T7)
--on-disk also checks the folders under paths.DATA (and paths.DATA_LEGACY on its own); a missing or empty data root FAILS.
Test groups live under paths.DATA/test/<group>/ (ruling R2): they take part in the label check, a test group outside
data/test (or a non-test folder inside it, or a group not in datasets.RECORD_TEST_GROUPS) FAILS, and every test folder
is listed as PRESENT and UNTOUCHED: no model manifest under paths.MODELS names a test group or a data/test path as its
train / val split (the loaders' role gate, datasets.assert_role, is what keeps it so)."""
import sys
from ..training import splits

def audit(names=None, verbose=True):
    names = names or ['train', 'val'] + sorted(splits.test_settings())
    phys = {s: splits.physics_labels(s) for s in names}; bad = []
    for s in ('train', 'val'):                        # inexact L (T6 variants) never in training or validation (Sanaa 19 Oct)
        inexact = sorted({kw['Lvar'] for _, kw, _ in splits.settings(s) if kw.get('Lvar', 'exact') != 'exact'})
        if inexact: bad.append((s, 'inexact L', inexact))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = phys[a] & phys[b]
            # test groups may share a setting with each other, never with train / val (26 Oct: 'test group' = every name of
            # splits.test_settings, not only T*: the high-q-throughout group QBLA re-runs the unseen-equation GBL physics on a denser ladder)
            if both and (a in ('train', 'val') or b in ('train', 'val')): bad.append((a, b, sorted(both)))
    if verbose:
        for a, b, both in bad: print(f'LEAK: {a} & {b} = {len(both)} settings, e.g. {both[:3]}' if b != 'inexact L' else f'LEAK: {a} holds inexact-L settings {both}')
        if not bad: print('leak audit: train / val / test are disjoint (' + ', '.join(f'{s}:{len(phys[s])}' for s in names) + ')')
    return bad

def _scan_split(d, split, bad, seen):
    """one <split>/<family>/<run_label> tree; returns the number of run folders"""
    import os
    nfolders = 0
    for fam in sorted(os.listdir(d)):
        fd = os.path.join(d, fam)
        if not os.path.isdir(fd): continue        # stray file next to the family folders: ignore, do not crash
        for lab in os.listdir(fd):
            if not os.path.isdir(os.path.join(fd, lab)): continue
            nfolders += 1
            if lab in seen and seen[lab] != split: bad.append((lab, seen[lab], split))
            seen[lab] = split
    return nfolders

def _scan_root(root, bad, seen, legacy, tests=None):
    """one data root: every <split>/<family>/<run_label> folder (and, in the main root, test/<group>/<family>/<label>);
    a label may sit under one split only. tests (dict, main root only) collects {group: run folders}."""
    import os
    from ... import paths
    from ..training.datasets import RECORD_TEST_GROUPS
    nfolders = 0
    for split in sorted(os.listdir(root)):
        d = os.path.join(root, split)
        if not os.path.isdir(d) or split == 'reference': continue
        if split.startswith('legacy_') != legacy:     # a split under the wrong root is a finding, not a pass
            bad.append((split, root, 'split under the wrong data root (legacy_* belong in HOI_DATA_LEGACY only)')); continue
        if not legacy and split == paths.TEST_SUBDIR:
            for g in sorted(os.listdir(d)):
                gd = os.path.join(d, g)
                if not os.path.isdir(gd): continue
                if not paths.is_test_split(g): bad.append((g, d, 'non-test folder inside data/test')); continue
                if g not in RECORD_TEST_GROUPS: bad.append((g, d, f'test group without records by ruling R2 (record groups {RECORD_TEST_GROUPS})')); continue
                n = _scan_split(gd, g, bad, seen); nfolders += n
                if tests is not None: tests[g] = n
            continue
        if paths.is_test_split(split):
            bad.append((split, root, 'test group outside data/test (ruling R2: test records live in data/test/<group>/ only)')); continue
        nfolders += _scan_split(d, split, bad, seen)
    return nfolders

def _manifests_touching_test(tests):
    """model manifests (paths.MODELS/*/manifest.json) whose train / val names a test group or a data/test path"""
    import os, json
    from ... import paths
    out = []
    if not os.path.isdir(paths.MODELS): return out
    for m in sorted(os.listdir(paths.MODELS)):
        mp = os.path.join(paths.MODELS, m, 'manifest.json')
        if not os.path.exists(mp): continue
        try: man = json.load(open(mp))
        except (OSError, ValueError): continue
        for k, v in man.items():
            if not isinstance(v, str) or not any(w in k for w in ('train', 'val', 'split')): continue
            for tok in v.split(','):
                tok = tok.strip()
                if tok and (paths.is_test_split(tok) or (os.sep in tok or '/' in tok) and paths.under_test_root(tok)): out.append((m, k, tok))
    return out

def audit_on_disk(verbose=True):
    """the same check on the data folders: a run label (folder name) may exist under one split only.
    FAILS (returns a non-empty list) when the main data root is missing or holds no run folder: an audit of nothing
    is not a pass. The legacy root (paths.DATA_LEGACY) is audited on its own when it exists; it is optional."""
    import os
    from ... import paths
    bad = []; seen = {}; n_main = 0; n_leg = None; tests = {}
    if not os.path.isdir(paths.DATA): bad.append(('<no data>', paths.DATA, 'data root does not exist'))
    else:
        n_main = _scan_root(paths.DATA, bad, seen, legacy=False, tests=tests)
        if n_main == 0: bad.append(('<no data>', paths.DATA, 'data root holds no run folder'))
    if os.path.isdir(paths.DATA_LEGACY) and os.path.abspath(paths.DATA_LEGACY) != os.path.abspath(paths.DATA):
        n_leg = _scan_root(paths.DATA_LEGACY, bad, {}, legacy=True)
    touched = _manifests_touching_test(tests)
    for m, k, tok in touched: bad.append((tok, m, f'model manifest {k!r} names test data: a training path touched data/test'))
    if verbose:
        for lab, a, b in bad:
            if lab == '<no data>' or b.startswith('split under'): print(f'ON-DISK AUDIT FAILED: {a}: {b}' + ('' if lab == '<no data>' else f' ({lab})'))
            else: print(f'LEAK on disk: {lab} in {a} and {b}')
        if not bad: print(f'on-disk audit: {n_main} run folders under {paths.DATA}, each under one split'
                          + (f'; legacy root {paths.DATA_LEGACY}: {n_leg} run folders' if n_leg is not None else '; no legacy root'))
        if tests: print('test folders (data/test, evaluation only): ' + ', '.join(f'{g}: {n} runs' for g, n in sorted(tests.items()))
                        + (' -- PRESENT and UNTOUCHED (no model manifest under ' + paths.MODELS + ' trains or validates on them)' if not touched else ' -- TOUCHED (see above)'))
        else: print('test folders: none on disk (data/test absent or empty)')
    return bad

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--on-disk']
    bad = audit(args or None)
    if '--on-disk' in sys.argv: bad += audit_on_disk()
    sys.exit(1 if bad else 0)
