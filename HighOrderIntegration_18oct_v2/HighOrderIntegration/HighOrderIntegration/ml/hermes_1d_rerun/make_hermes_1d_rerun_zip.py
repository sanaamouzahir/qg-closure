"""make_hermes_1d_rerun_zip.py -- PACKAGING (laptop only; reads git and this folder, runs nothing; NOT shipped).

Writes <out>/HOI_hermes_1d_rerun_20261103.zip (+ .sha256) holding ONE folder, hermes_1d_rerun/, for
`cd D/HighOrderIntegration/ml && unzip -n <zip> && rm <zip>`:
  hermes_1d_rerun/{hermes_job,hermes_core,hermes_cases,hermes_scheme,test_hermes_1d_rerun}.py, submit_hermes_1d_rerun.sh
  hermes_1d_rerun/plots/hermes_plots.py              the plotting agent's script (benchmark/hermes_1d_rerun_plots/), pinned copy
  hermes_1d_rerun/pinned/721cff9d_wt20261103/COMMIT  the base commit
  hermes_1d_rerun/pinned/721cff9d_wt20261103/PATCHED.txt   the files taken from the working tree (rhem2.py, rhem3.py: the local
                                                     edits of 28-30 Oct, never reverted) with both sha256
  hermes_1d_rerun/pinned/721cff9d_wt20261103/HighOrderIntegration/...  every other package file from its 721cff9d git blob
  hermes_1d_rerun/hermes_1d_rerun_manifest.sha256    sha256 of every other file (paths relative to the folder)
  python make_hermes_1d_rerun_zip.py [OUT_DIR]            (default: ~/Downloads)
  python make_hermes_1d_rerun_zip.py --pin-only DIR       (only the pinned package into DIR: laptop tests against it)"""
import os, sys, hashlib, subprocess, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(os.path.dirname(HERE))      # .../HighOrderIntegration (the package)
REPO = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
PKG_IN_REPO = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration'
BASE = '721cff9d'; FOLDER = 'hermes_1d_rerun'; PIN = f'pinned/{BASE}_wt20261103'
PATCHED = ('integrators/sanaa/rhem2.py', 'integrators/sanaa/rhem3.py')
MODULES = ('hermes_job.py', 'hermes_core.py', 'hermes_cases.py', 'hermes_scheme.py', 'test_hermes_1d_rerun.py', 'submit_hermes_1d_rerun.sh')
PLOTS = os.path.join(PKG, 'benchmark', 'hermes_1d_rerun_plots', 'hermes_plots.py')
ZIP = 'HOI_hermes_1d_rerun_20261103.zip'


def git(*a, binary=False):
    r = subprocess.run(['git', '-C', REPO, '-c', 'core.autocrlf=false'] + list(a), capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


def pinned_files():
    full = git('rev-parse', BASE).strip(); files = {}; notes = []
    for line in git('ls-tree', '-r', full, '--', PKG_IN_REPO).splitlines():
        meta, path = line.split('\t'); blob = meta.split()[2]; rel = path[len(PKG_IN_REPO) + 1:]
        if '__pycache__' in rel or rel.endswith('.pyc'): continue
        data = git('cat-file', 'blob', blob, binary=True)
        assert hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() == blob
        if rel in PATCHED:
            new = open(os.path.join(PKG, *rel.split('/')), 'rb').read()
            if b'\r' in new: raise SystemExit(f'CRLF in the working-tree {rel}')
            notes.append(f'HighOrderIntegration/{rel}  blob_{BASE}_sha256 {hashlib.sha256(data).hexdigest()}  shipped_sha256 {hashlib.sha256(new).hexdigest()}')
            data = new
        files[f'{PIN}/HighOrderIntegration/{rel}'] = data
    if len(notes) != len(PATCHED): raise SystemExit(f'patched files not found in the tree: {PATCHED}')
    files[f'{PIN}/PATCHED.txt'] = ('# files taken from the laptop working tree (uncommitted local edits 28-30 Oct: g7 NaN guard, q_net record, e_floor '
                                   '(opt-in, off), rejected-attempt / sub-step records (record only)); every other file = its 721cff9d blob\n'
                                   + '\n'.join(notes) + '\n').encode()
    files[f'{PIN}/COMMIT'] = (full + '\n').encode()
    return files


def build_files():
    files = pinned_files()
    for m in MODULES: files[m] = open(os.path.join(HERE, m), 'rb').read()
    if not os.path.isfile(PLOTS): raise SystemExit(f'plot script missing: {PLOTS}')
    files['plots/hermes_plots.py'] = open(PLOTS, 'rb').read()
    bad = [k for k, v in files.items() if k.endswith(('.py', '.sh', '.txt', '.json', '.md', '.csv')) and b'\r' in v]
    if bad: raise SystemExit(f'CRLF in {bad[:10]}')
    man = ''.join(f'{hashlib.sha256(files[k]).hexdigest()}  {k}\n' for k in sorted(files)).encode()
    files[f'{FOLDER}_manifest.sha256'] = man
    return files


def main(argv):
    if argv[:1] == ['--pin-only']:
        dst = argv[1]
        for k, v in pinned_files().items():
            p = os.path.join(dst, *k.split('/')); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(v)
        print(f'pinned package -> {dst}'); return 0
    out = argv[0] if argv else os.path.join(os.path.expanduser('~'), 'Downloads')
    files = build_files(); zp = os.path.join(out, ZIP)
    if os.path.exists(zp): raise SystemExit(f'{zp} exists: move it aside')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for k in sorted(files):
            zi = zipfile.ZipInfo(f'{FOLDER}/{k}', date_time=(2026, 11, 3, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if k.endswith('.sh') else 0o644) << 16
            z.writestr(zi, files[k])
    sha = hashlib.sha256(open(zp, 'rb').read()).hexdigest()
    open(zp + '.sha256', 'w', newline='\n').write(f'{sha}  {ZIP}\n')
    msha = hashlib.sha256(files[f'{FOLDER}_manifest.sha256']).hexdigest()
    print(f'{zp}: {len(files)} files, zip sha256 {sha}, manifest sha256 {msha}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
