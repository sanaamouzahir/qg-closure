"""make_herm_1d_highq_withcmp_zip.py -- PACKAGING (laptop only; reads this folder, runs nothing; NOT shipped).

  python make_herm_1d_highq_withcmp_zip.py OUT_DIR
writes OUT_DIR/herm_1d_missing_M_highq_withcmp_submit.zip (ONE folder hermes_1d_missing_M_highq_withcmp/: hermes_cases.py,
hermes_trace.py, withcmp_job.py, submit_hermes_1d_missing_M_highq_withcmp.sh, test_hermes_1d_missing_M_highq_withcmp.py, README.txt,
hermes_1d_missing_M_highq_withcmp_manifest.sha256) and a .sha256 beside it. Refuses CRLF and an existing zip."""
import os, sys, hashlib, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = 'hermes_1d_missing_M_highq_withcmp'
ZIP = 'herm_1d_missing_M_highq_withcmp_submit.zip'
SHIP = ('hermes_cases.py', 'hermes_trace.py', 'withcmp_job.py', 'submit_hermes_1d_missing_M_highq_withcmp.sh',
        'test_hermes_1d_missing_M_highq_withcmp.py', 'README.txt')


def read(p):
    b = open(p, 'rb').read()
    if b'\r' in b: raise SystemExit(f'CRLF in {p}')
    return b


def main(argv):
    if not argv: print(__doc__); return 2
    out = argv[0]; os.makedirs(out, exist_ok=True); zp = os.path.join(out, ZIP)
    if os.path.exists(zp): raise SystemExit(f'{zp} exists: move it aside')
    files = {m: read(os.path.join(HERE, m)) for m in SHIP}
    man = ''.join(f'{hashlib.sha256(files[k]).hexdigest()}  {k}\n' for k in sorted(files)).encode()
    files[f'{FOLDER}_manifest.sha256'] = man
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for k in sorted(files):
            zi = zipfile.ZipInfo(f'{FOLDER}/{k}', date_time=(2026, 11, 10, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if k.endswith('.sh') else 0o644) << 16
            z.writestr(zi, files[k])
    sha = hashlib.sha256(open(zp, 'rb').read()).hexdigest()
    open(zp + '.sha256', 'w', newline='\n').write(f'{sha}  {ZIP}\n')
    print(f'{zp}: {len(files)} files, zip sha256 {sha}, manifest sha256 {hashlib.sha256(man).hexdigest()}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
