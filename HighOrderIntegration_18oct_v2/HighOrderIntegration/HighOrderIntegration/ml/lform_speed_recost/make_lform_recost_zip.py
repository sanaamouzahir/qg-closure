"""make_lform_recost_zip.py -- PACKAGING (laptop only; reads git and this folder, runs nothing; NOT shipped).

Writes <out>/HOI_lform_speed_recost_20261111.zip (+ .sha256) holding ONE folder, lform_speed_recost/, for
`cd D/HighOrderIntegration/ml && unzip -n <zip> && rm <zip>`:
  lform_speed_recost/{lform_recost_job,expected_factors}.py, submit_lform_recost.sh, README.md, EXPECTED_*.csv
  lform_speed_recost/pinned/package/COMMIT        the commit the package is taken from (HEAD of herm1d-lform-speed-20261110)
  lform_speed_recost/pinned/package/PATCHED.txt   rhem2.py / rhem3.py from the working tree (the uncommitted 28-30 Oct edits that
                                                  job 1904765 also shipped, unchanged since 30 Oct) with both sha256
  lform_speed_recost/pinned/package/HighOrderIntegration/...  every other package file from its git blob at COMMIT
  lform_speed_recost/lform_speed_recost_manifest.sha256       sha256 of every other file (paths relative to the folder)
  python make_lform_recost_zip.py [OUT_DIR]      (default: ~/Downloads)"""
import os, sys, hashlib, subprocess, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(os.path.dirname(HERE))
REPO = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
PKG_IN_REPO = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration'
FOLDER = 'lform_speed_recost'; PIN = 'pinned/package'
PATCHED = ('integrators/sanaa/rhem2.py', 'integrators/sanaa/rhem3.py')
MODULES = ('lform_recost_job.py', 'expected_factors.py', 'submit_lform_recost.sh', 'README.md', 'EXPECTED_by_cell.csv', 'EXPECTED_pairs.csv')
ZIP = 'HOI_lform_speed_recost_20261111.zip'


def git(*a, binary=False):
    r = subprocess.run(['git', '-C', REPO, '-c', 'core.autocrlf=false'] + list(a), capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


def lf(b): return b.replace(b'\r\n', b'\n')


def pinned_files():
    full = git('rev-parse', 'HEAD').strip(); files = {}; notes = []
    dirty = [l for l in git('status', '--porcelain', '--', PKG_IN_REPO).splitlines() if l[:2].strip() and not any(l.endswith(p) for p in PATCHED)
             and '/ml/lform_speed_recost/' not in l and not l.startswith('??')]
    if dirty: raise SystemExit(f'uncommitted package changes (commit first): {dirty[:10]}')
    for line in git('ls-tree', '-r', full, '--', PKG_IN_REPO).splitlines():
        meta, path = line.split('\t'); blob = meta.split()[2]; rel = path[len(PKG_IN_REPO) + 1:]
        if '__pycache__' in rel or rel.endswith('.pyc'): continue
        data = git('cat-file', 'blob', blob, binary=True)
        assert hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() == blob
        if rel in PATCHED:
            new = lf(open(os.path.join(PKG, *rel.split('/')), 'rb').read())
            notes.append(f'HighOrderIntegration/{rel}  blob_HEAD_sha256 {hashlib.sha256(data).hexdigest()}  shipped_sha256 {hashlib.sha256(new).hexdigest()}')
            data = new
        files[f'{PIN}/HighOrderIntegration/{rel}'] = data
    if len(notes) != len(PATCHED): raise SystemExit(f'patched files not found in the tree: {PATCHED}')
    files[f'{PIN}/PATCHED.txt'] = ('# files taken from the laptop working tree (the uncommitted 28-30 Oct rhem2 / rhem3 edits that job 1904765 also '
                                   'shipped; unchanged since 30 Oct); every other file = its git blob at COMMIT\n' + '\n'.join(notes) + '\n').encode()
    files[f'{PIN}/COMMIT'] = (full + '\n').encode()
    return files


def build_files():
    files = pinned_files()
    for m in MODULES: files[m] = lf(open(os.path.join(HERE, m), 'rb').read())
    bad = [k for k, v in files.items() if k.endswith(('.py', '.sh', '.txt', '.json', '.md', '.csv')) and b'\r' in v]
    if bad: raise SystemExit(f'CRLF in {bad[:10]}')
    files[f'{FOLDER}_manifest.sha256'] = ''.join(f'{hashlib.sha256(files[k]).hexdigest()}  {k}\n' for k in sorted(files)).encode()
    return files


def main(argv):
    out = argv[0] if argv else os.path.join(os.path.expanduser('~'), 'Downloads')
    files = build_files(); zp = os.path.join(out, ZIP)
    if os.path.exists(zp): raise SystemExit(f'{zp} exists: move it aside')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for k in sorted(files):
            zi = zipfile.ZipInfo(f'{FOLDER}/{k}', date_time=(2026, 11, 11, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if k.endswith('.sh') else 0o644) << 16
            z.writestr(zi, files[k])
    sha = hashlib.sha256(open(zp, 'rb').read()).hexdigest()
    open(zp + '.sha256', 'w', newline='\n').write(f'{sha}  {ZIP}\n')
    msha = hashlib.sha256(files[f'{FOLDER}_manifest.sha256']).hexdigest()
    print(f'{zp}: {len(files)} files, zip sha256 {sha}, manifest sha256 {msha}, commit {files[PIN + "/COMMIT"].decode().strip()}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
