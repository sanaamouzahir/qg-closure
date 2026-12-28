"""make_ts_package.py -- build the deployable folder + zip of the Part I theory-check sweep (Part A) job (packaging only; runs nothing).

  python -I make_ts_package.py --p1-folder P1 --out PKGDIR

  P1 = the Part I 1-D job's unzipped package folder (Downloads/mseas_1D_partI_job_20261223/partI_1d_runs_20261223, version 2,
       manifest sha256 P1_MANIFEST_SHA below = build.json of that delivery). Its manifest is checked first; then
       - pinned/7131a955_wt20261030/ is copied byte for byte (every file checked against the P1 manifest);
       - the recost price tables of the Burgers family at M 256 / 1024 (csv + json) are copied, checked against the P1 manifest AND
         the P1 prices/PRICES_SHA256.txt (= the sha list taken on mseas); PRICES_SHA256.txt here = those four lines.
  The job's own files (ts_*.py, submit_theory_sweep.sh, test_ts.py) are copied from this folder with LF line endings.
Writes PKGDIR/partI_1d_theory_sweep_20261228/ (the folder unzipped on mseas), PKGDIR/HOI_partI_1d_theory_sweep_20261228.zip, its
.sha256 and PKGDIR/build.json."""
import os, sys, json, zipfile, hashlib, argparse, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = 'partI_1d_theory_sweep_20261228'
ZIPNAME = 'HOI_partI_1d_theory_sweep_20261228.zip'
MAN = f'{FOLDER}_manifest.sha256'
PIN = 'pinned/7131a955_wt20261030'
P1_MAN = 'partI_1d_runs_20261223_manifest.sha256'
P1_MANIFEST_SHA = 'c389061ffe7491203fc88c1bf84af4174612e758762a0dcee1091f7df013c53d'
OWN = ('ts_plan.py', 'ts_task.py', 'ts_job.py', 'ts_post.py', 'submit_theory_sweep.sh', 'test_ts.py')
PRICES = tuple(f'recost/{e}/prices_F3_M{M}.{e}' for M in (256, 1024) for e in ('csv', 'json'))


def sha_bytes(b): return hashlib.sha256(b).hexdigest()


def _lp(p):
    """Windows long-path form (laptop builds); unchanged elsewhere"""
    p = os.path.abspath(p)
    return ('\\\\?\\' + p) if os.name == 'nt' and not p.startswith('\\\\?\\') else p


def sha(p):
    with open(_lp(p), 'rb') as fh: return sha_bytes(fh.read())


def read_man(p):
    out = {}
    for line in open(p, encoding='utf-8'):
        if line.strip():
            h, f = line.rstrip('\n').split(None, 1); out[f.lstrip('*')] = h
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--p1-folder', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    p1 = os.path.abspath(a.p1_folder); out = os.path.abspath(a.out)
    if sha(os.path.join(p1, P1_MAN)) != P1_MANIFEST_SHA: raise SystemExit('P1 manifest sha differs from the Part I build.json')
    m1 = read_man(os.path.join(p1, P1_MAN))
    bad = [f for f, h in m1.items() if (f.startswith(PIN + '/') or f.startswith('prices/')) and sha(os.path.join(p1, f)) != h]
    if bad: raise SystemExit(f'P1 files differ from the P1 manifest: {bad[:5]}')
    dst = os.path.join(out, FOLDER)
    if os.path.exists(dst): raise SystemExit(f'{dst} exists: refused (build into a new --out)')
    files = {}
    pin = sorted(f for f in m1 if f.startswith(PIN + '/'))
    for f in pin:
        with open(_lp(os.path.join(p1, f)), 'rb') as fh: files[f] = fh.read()
    pr1 = read_man(os.path.join(p1, 'prices', 'PRICES_SHA256.txt'))
    lines = []
    for rel in PRICES:
        b = open(os.path.join(p1, 'prices', rel), 'rb').read()
        if sha_bytes(b) != pr1.get(rel) or sha_bytes(b) != m1.get('prices/' + rel): raise SystemExit(f'price table {rel}: sha differs')
        files['prices/' + rel] = b; lines.append(f'{pr1[rel]}  {rel}\n')
    files['prices/PRICES_SHA256.txt'] = ''.join(lines).encode()
    files['prices/SOURCES.txt'] = (open(os.path.join(p1, 'prices', 'SOURCES.txt'), 'rb').read() +
                                   b'\n# theory sweep (28 Dec): only the four recost Burgers tables above are shipped (F3, M 256 / 1024, csv + json),\n'
                                   b'# copied byte for byte from the Part I 1-D job package (partI_1d_runs_20261223, manifest c389061f).\n')
    for f in OWN:
        b = open(os.path.join(HERE, f), 'rb').read().replace(b'\r\n', b'\n')
        if b'\r' in b: raise SystemExit(f'{f}: stray CR')
        files[f] = b
    for f, b in files.items():
        p = _lp(os.path.join(dst, *f.split('/'))); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as fh: fh.write(b)
    if os.name != 'nt': os.chmod(os.path.join(dst, 'submit_theory_sweep.sh'), 0o755)
    man = ''.join(f'{sha_bytes(files[f])}  {f}\n' for f in sorted(files))
    with open(os.path.join(dst, MAN), 'wb') as fh: fh.write(man.encode())
    zp = os.path.join(out, ZIPNAME)
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files) + [MAN]:
            zi = zipfile.ZipInfo(f'{FOLDER}/{f}', date_time=(2026, 12, 28, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = ((0o755 if f.endswith('.sh') else 0o644) << 16)
            z.writestr(zi, files[f] if f != MAN else man.encode())
    zs = sha(zp)
    with open(zp + '.sha256', 'w', newline='\n') as fh: fh.write(f'{zs}  {ZIPNAME}\n')
    bj = dict(folder=FOLDER, n_files=len(files) + 1, manifest_sha256=sha_bytes(man.encode()), zip_sha256=zs,
              p1_manifest_sha256=P1_MANIFEST_SHA, pinned_files=len(pin), pinned_commit=files[PIN + '/COMMIT'].decode().strip(),
              price_tables=list(PRICES), own_files={f: sha_bytes(files[f]) for f in OWN})
    with open(os.path.join(out, 'build.json'), 'w', newline='\n') as fh: json.dump(bj, fh, indent=1)
    print(json.dumps(bj, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
