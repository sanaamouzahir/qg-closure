"""b1_pin1d.py -- assemble the 1-D RUN PACKAGE of the big-training stage-1 record path (d = 1) from git, with sha256.

    python b1_pin1d.py --repo REPO --commit C --out DIR [--expect-manifest-sha SHA]
    python b1_pin1d.py --repo REPO --commit C --dry-run      (prints the manifest sha256 the job must be given; writes nothing)

The package = every file of the HighOrderIntegration package at commit C, taken from its GIT BLOB (never the working tree),
except the two files every stored g7 / hermLOCKED 1-D run declares (the laptop working tree of 30 Oct; see
ml/hermlocked_1d/make_hl_mseas_zip.py PATCHED / WC_SHA and ml/hermlocked_1d/CHANGES_VS_TODAY.md):
    integrators/sanaa/rhem2.py   <- ml/big1_rec1d/pin_wc/rhem2.py  (blob at C; sha256 45a5994e...)
    integrators/sanaa/rhem3.py   <- ml/big1_rec1d/pin_wc/rhem3.py  (blob at C; sha256 8ff1e020...)
whose sha256 are ASSERTED (a mismatch refuses to build).  Layout written (DIR must not exist):
    DIR/pkg/HighOrderIntegration/...     PYTHONPATH=DIR/pkg
    DIR/pkg/COMMIT                       the full commit hash
    DIR/pkg/PATCHED.txt                  the two replaced files, the blob sha256 at C and the shipped sha256
    DIR/MANIFEST.sha256                  'sha256  path' of every file under DIR/pkg, sorted (LF, no CR)
Prints the manifest's own sha256 (the job compares it to the value the lead passes: --expect-manifest-sha).
Read-only on the repo (git cat-file / ls-tree only).  No CR may appear in any .py / .sh / .json / .csv / .md file."""
import argparse
import hashlib
import os
import subprocess
import sys

PKG_IN_REPO = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration'
PIN_DIR = 'ml/big1_rec1d/pin_wc'
PATCHED = ('integrators/sanaa/rhem2.py', 'integrators/sanaa/rhem3.py')
WC_SHA = {'integrators/sanaa/rhem2.py': '45a5994e86ebbaada34a840536a28e1538162efeb1071a1d154c65e0b394d11f',
          'integrators/sanaa/rhem3.py': '8ff1e020c185e2a10cddefeb13726b25f1bb675833bf6893c84cfec885bc81b3'}
TEXT_EXT = ('.py', '.sh', '.json', '.csv', '.md', '.txt', '.slurm')


def git(repo, *a, binary=False):
    r = subprocess.run(['git', '-C', repo, '-c', 'core.autocrlf=false'] + list(a), capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def collect(repo, commit):
    """{rel path under pkg/: bytes}, full commit, notes"""
    full = git(repo, 'rev-parse', commit).strip()
    files, blobs = {}, {}
    for line in git(repo, 'ls-tree', '-r', full, '--', PKG_IN_REPO).splitlines():
        meta, path = line.split('\t')
        kind, blob = meta.split()[1], meta.split()[2]
        if kind != 'blob':
            continue
        rel = path[len(PKG_IN_REPO) + 1:]
        if '__pycache__' in rel or rel.endswith('.pyc'):
            continue
        blobs[rel] = blob
    notes = []
    for rel in PATCHED:
        pin = PIN_DIR + '/' + rel.split('/')[-1]
        if pin not in blobs:
            raise SystemExit('b1_pin1d: %s not in the tree at %s' % (pin, full))
        if rel not in blobs:
            raise SystemExit('b1_pin1d: %s not in the tree at %s' % (rel, full))
    for rel, blob in sorted(blobs.items()):
        files['HighOrderIntegration/' + rel] = git(repo, 'cat-file', 'blob', blob, binary=True)
    for rel in PATCHED:
        new = files['HighOrderIntegration/' + PIN_DIR + '/' + rel.split('/')[-1]]
        if sha(new) != WC_SHA[rel]:
            raise SystemExit('b1_pin1d: %s pinned copy sha256 %s != the stored runs\' %s' % (rel, sha(new), WC_SHA[rel]))
        old = files['HighOrderIntegration/' + rel]
        notes.append('HighOrderIntegration/%s  blob_sha256 %s  shipped_sha256 %s  (from %s)' % (rel, sha(old), sha(new), PIN_DIR))
        files['HighOrderIntegration/' + rel] = new
    files['COMMIT'] = (full + '\n').encode()
    files['PATCHED.txt'] = ('# rhem2.py / rhem3.py = the laptop working tree of 30 Oct (the files every stored g7 / hermLOCKED 1-D run '
                            'declares), shipped from ml/big1_rec1d/pin_wc at COMMIT; every other file = its git blob at COMMIT\n'
                            + '\n'.join(notes) + '\n').encode()
    bad = [k for k, v in files.items() if k.endswith(TEXT_EXT) and b'\r' in v]
    if bad:
        raise SystemExit('b1_pin1d: CR in %s' % bad[:10])
    return files, full


def manifest_bytes(files):
    return ''.join('%s  pkg/%s\n' % (sha(files[k]), k) for k in sorted(files)).encode()


def build(repo, commit, out, expect=None):
    if os.path.exists(out):
        raise SystemExit('b1_pin1d: %s exists (a package folder is written once)' % out)
    files, full = collect(repo, commit)
    man = manifest_bytes(files)
    msha = sha(man)
    if expect and msha != expect:
        raise SystemExit('b1_pin1d: manifest sha256 %s != expected %s' % (msha, expect))
    for k, v in files.items():
        p = os.path.join(out, 'pkg', *k.split('/'))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as fh:
            fh.write(v)
    with open(os.path.join(out, 'MANIFEST.sha256'), 'wb') as fh:
        fh.write(man)
    return full, msha, len(files)


def verify(out):
    """re-hash every file listed in DIR/MANIFEST.sha256 -> list of mismatches (empty = OK) and the manifest sha256"""
    man = open(os.path.join(out, 'MANIFEST.sha256'), 'rb').read()
    bad = []
    for ln in man.decode().splitlines():
        h, p = ln.split('  ', 1)
        fp = os.path.join(out, *p.split('/'))
        if not os.path.isfile(fp) or sha(open(fp, 'rb').read()) != h:
            bad.append(p)
    return bad, sha(man)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', required=True)
    ap.add_argument('--commit', default='HEAD')
    ap.add_argument('--out', default=None)
    ap.add_argument('--expect-manifest-sha', default=None)
    ap.add_argument('--dry-run', action='store_true', help='collect and print the manifest sha256 only; write nothing')
    a = ap.parse_args(argv)
    if a.dry_run:
        files, full = collect(a.repo, a.commit)
        print('commit %s files %d manifest_sha256 %s' % (full, len(files), sha(manifest_bytes(files))))
        return 0
    if not a.out:
        ap.error('--out is required (unless --dry-run)')
    full, msha, n = build(a.repo, a.commit, a.out, a.expect_manifest_sha)
    print('commit %s files %d manifest_sha256 %s -> %s' % (full, n, msha, a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
