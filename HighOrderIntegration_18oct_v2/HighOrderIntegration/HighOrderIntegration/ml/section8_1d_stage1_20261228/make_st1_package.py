"""make_st1_package.py -- build the deployable folder + zip of the Section-8 Stage-1 (one dimension) job (packaging only; runs nothing).

  python -I make_st1_package.py --p1-folder P1 --out PKGDIR

  P1 = the final 1-D job's unzipped package folder (Downloads/mseas_1D_partI_job_20261223/partI_1d_runs_20261223, manifest sha256
       P1_MANIFEST_SHA). Its manifest is checked first; then
       - pinned/7131a955_wt20261030/ is copied byte for byte (every file checked against the P1 manifest);
       - p1_plan.py of this folder must equal the P1 manifest's p1_plan.py (it is the final job's file, unchanged);
       - the recost price tables of F1 / F3 / F6 / F9 at M 256 / 512 / 1024 / 2048 (csv + json) are copied, checked against the
         P1 manifest AND P1 prices/PRICES_SHA256.txt (the sha list taken on mseas).
  The job's own files (st1_*.py, submit_section8_1d.sh, test_st1.py, p1_plan.py, reused/*) and the Section-8 method files
  (../section8_1d_20261228/s8_*.py) are copied with LF line endings.
Writes PKGDIR/<FOLDER>/, PKGDIR/HOI_<FOLDER>.zip, its .sha256 and PKGDIR/build.json."""
import os, sys, json, zipfile, hashlib, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
S8 = os.path.join(os.path.dirname(HERE), 'section8_1d_20261228')
FOLDER = 'section8_1d_stage1_20261228_v2'      # v2 (28 Dec evening): tol_p 1e-7 everywhere + end-cause counts; v1 zip kept untouched
ZIPNAME = f'HOI_{FOLDER}.zip'
MAN = f'{FOLDER}_manifest.sha256'
PIN = 'pinned/7131a955_wt20261030'
P1_MAN = 'partI_1d_runs_20261223_manifest.sha256'
P1_MANIFEST_SHA = 'c389061ffe7491203fc88c1bf84af4174612e758762a0dcee1091f7df013c53d'
OWN = ('st1_plan.py', 'st1_task.py', 'st1_job.py', 'st1_post.py', 'st1_make_reused.py', 'submit_section8_1d.sh', 'test_st1.py', 'p1_plan.py',
       'reused/final_job_rows.csv', 'reused/expected_refs.json', 'reused/SOURCES.json', 'reused/estimate_calibration.json')
S8_FILES = ('s8_coeffs.py', 's8_methods.py', 's8_herm31new.py', 's8_identity.py', 's8_verify.py', 's8_problems.py')
PRICES = tuple(f'recost/{e}/prices_{fam}_M{M}.{e}' for fam in ('F1', 'F3', 'F6', 'F9') for M in (256, 512, 1024, 2048) for e in ('csv', 'json'))


def sha_bytes(b): return hashlib.sha256(b).hexdigest()


def _lp(p):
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


def lf(p):
    b = open(p, 'rb').read().replace(b'\r\n', b'\n')
    if b'\r' in b: raise SystemExit(f'{p}: stray CR')
    return b


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--p1-folder', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    p1 = os.path.abspath(a.p1_folder); out = os.path.abspath(a.out)
    if sha(os.path.join(p1, P1_MAN)) != P1_MANIFEST_SHA: raise SystemExit('P1 manifest sha differs from the final job build.json')
    m1 = read_man(os.path.join(p1, P1_MAN))
    bad = [f for f, h in m1.items() if (f.startswith(PIN + '/') or f.startswith('prices/') or f == 'p1_plan.py') and sha(os.path.join(p1, f)) != h]
    if bad: raise SystemExit(f'P1 files differ from the P1 manifest: {bad[:5]}')
    dst = os.path.join(out, FOLDER)
    if os.path.exists(dst): raise SystemExit(f'{dst} exists: refused (build into a new --out)')
    files = {}
    pin = sorted(f for f in m1 if f.startswith(PIN + '/'))
    for f in pin:
        with open(_lp(os.path.join(p1, f)), 'rb') as fh: files[f] = fh.read()
    pr1 = read_man(os.path.join(p1, 'prices', 'PRICES_SHA256.txt')); lines = []
    for rel in PRICES:
        b = open(os.path.join(p1, 'prices', rel), 'rb').read()
        if sha_bytes(b) != pr1.get(rel) or sha_bytes(b) != m1.get('prices/' + rel): raise SystemExit(f'price table {rel}: sha differs')
        files['prices/' + rel] = b; lines.append(f'{pr1[rel]}  {rel}\n')
    files['prices/PRICES_SHA256.txt'] = ''.join(lines).encode()
    files['prices/SOURCES.txt'] = (open(os.path.join(p1, 'prices', 'SOURCES.txt'), 'rb').read() +
                                   b'\n# Section 8 Stage 1 (28 Dec): only the recost tables of F1 / F3 / F6 / F9 at M 256..2048 are shipped (csv + json),\n'
                                   b'# copied byte for byte from the final 1-D job package (partI_1d_runs_20261223, manifest c389061f).\n')
    for f in OWN: files[f] = lf(os.path.join(HERE, *f.split('/')))
    if sha_bytes(files['p1_plan.py']) != m1['p1_plan.py']: raise SystemExit('p1_plan.py differs from the final job file')
    for f in S8_FILES: files[f] = lf(os.path.join(S8, f))
    for f, b in files.items():
        p = _lp(os.path.join(dst, *f.split('/'))); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as fh: fh.write(b)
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
              price_tables=list(PRICES), own_files={f: sha_bytes(files[f]) for f in OWN + S8_FILES})
    with open(os.path.join(out, 'build.json'), 'w', newline='\n') as fh: json.dump(bj, fh, indent=1)
    print(json.dumps({k: v for k, v in bj.items() if k != 'own_files'}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
