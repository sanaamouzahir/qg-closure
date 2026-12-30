"""make_v3_package.py -- build the deployable folder + zip of package v3 (packaging only; runs nothing).

  python -I make_v3_package.py --v2-folder V2 --out PKGDIR

  V2 = the unzipped package v2 folder (section8_1d_stage1_20261228_v2, manifest sha256 V2_MANIFEST_SHA). Its manifest is checked
       first; then every v2 file except its submit script and its manifest is copied byte for byte (pinned package, price tables,
       p1_plan.py, st1_*.py, s8_*.py, reused/*): package v3 imports them unchanged.
  Added (LF line endings): the member files of ../section8_1d_members_20261229 (s8_cheap_coef.py, rhem3_Q23.json, make_s8rp_core.py,
       s8rp_core.py, s8_hermrp.py, test_s8rp.py) and the v3 job files of this folder (st3_*.py, submit_section8_1d_v3.sh, test_st3.py,
       reused/estimate_calibration_v3.json).
Writes PKGDIR/<FOLDER>/, PKGDIR/HOI_<FOLDER>.zip, its .sha256 and PKGDIR/build.json."""
import os, sys, json, zipfile, hashlib, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
MEMB = os.path.join(os.path.dirname(HERE), 'section8_1d_members_20261229')
FOLDER = 'section8_1d_v3_20261229'
ZIPNAME = f'HOI_{FOLDER}.zip'
MAN = f'{FOLDER}_manifest.sha256'
V2_FOLDER = 'section8_1d_stage1_20261228_v2'
V2_MAN = f'{V2_FOLDER}_manifest.sha256'
V2_MANIFEST_SHA = 'e0fa9aea'          # first 8 hex (README_v2 / build_v2.json); the full sha is checked against build_v2.json if given
V2_SKIP = ('submit_section8_1d.sh',)
MEMBER_FILES = ('s8_cheap_coef.py', 'rhem3_Q23.json', 'make_s8rp_core.py', 's8rp_core.py', 's8_hermrp.py', 'test_s8rp.py')
OWN = ('st3_plan.py', 'st3_task.py', 'st3_job.py', 'st3_post.py', 'st3_calibrate.py', 'submit_section8_1d_v3.sh', 'test_st3.py',
       'reused/estimate_calibration_v3.json')


def sha_bytes(b): return hashlib.sha256(b).hexdigest()


def _lp(p):
    p = os.path.abspath(p)
    return ('\\\\?\\' + p) if os.name == 'nt' and not p.startswith('\\\\?\\') else p


def rb(p):
    with open(_lp(p), 'rb') as fh: return fh.read()


def read_man(p):
    out = {}
    for line in open(p, encoding='utf-8'):
        if line.strip():
            h, f = line.rstrip('\n').split(None, 1); out[f.lstrip('*')] = h
    return out


def lf(p):
    b = rb(p).replace(b'\r\n', b'\n')
    if b'\r' in b: raise SystemExit(f'{p}: stray CR')
    return b


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--v2-folder', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    v2 = os.path.abspath(a.v2_folder); out = os.path.abspath(a.out)
    mp = os.path.join(v2, V2_MAN); ms = sha_bytes(rb(mp))
    if not ms.startswith(V2_MANIFEST_SHA): raise SystemExit(f'v2 manifest sha {ms[:12]} != {V2_MANIFEST_SHA}')
    m2 = read_man(mp)
    bad = [f for f, h in m2.items() if sha_bytes(rb(os.path.join(v2, f))) != h]
    if bad: raise SystemExit(f'v2 files differ from the v2 manifest: {bad[:5]}')
    dst = os.path.join(out, FOLDER)
    if os.path.exists(dst): raise SystemExit(f'{dst} exists: refused (build into a new --out)')
    files = {f: rb(os.path.join(v2, f)) for f in sorted(m2) if f not in V2_SKIP}
    for f in MEMBER_FILES: files[f] = lf(os.path.join(MEMB, f)) if not f.endswith('.json') else rb(os.path.join(MEMB, f))
    for f in OWN: files[f] = lf(os.path.join(HERE, *f.split('/')))
    clash = [f for f in list(MEMBER_FILES) + list(OWN) if f in m2]
    if clash: raise SystemExit(f'new files would overwrite v2 files: {clash}')
    for f, b in files.items():
        p = _lp(os.path.join(dst, *f.split('/'))); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as fh: fh.write(b)
    man = ''.join(f'{sha_bytes(files[f])}  {f}\n' for f in sorted(files))
    with open(os.path.join(dst, MAN), 'wb') as fh: fh.write(man.encode())
    zp = os.path.join(out, ZIPNAME)
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files) + [MAN]:
            zi = zipfile.ZipInfo(f'{FOLDER}/{f}', date_time=(2026, 12, 29, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = ((0o755 if f.endswith('.sh') else 0o644) << 16)
            z.writestr(zi, files[f] if f != MAN else man.encode())
    zs = sha_bytes(rb(zp))
    with open(zp + '.sha256', 'w', newline='\n') as fh: fh.write(f'{zs}  {ZIPNAME}\n')
    bj = dict(folder=FOLDER, n_files=len(files) + 1, manifest_sha256=sha_bytes(man.encode()), zip_sha256=zs, v2_manifest_sha256=ms,
              v2_files_copied=len(m2) - len(V2_SKIP), v2_skipped=list(V2_SKIP),
              own_files={f: sha_bytes(files[f]) for f in list(MEMBER_FILES) + list(OWN)})
    with open(os.path.join(out, 'build.json'), 'w', newline='\n') as fh: json.dump(bj, fh, indent=1)
    print(json.dumps({k: v for k, v in bj.items() if k != 'own_files'}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
