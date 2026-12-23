"""make_p1_package.py -- build the deployable folder + zip of the 1-D Part I job (packaging only; runs nothing).

  python -I make_p1_package.py --v3-zip Z3 --rerun-zip Z1 --prices-src PS --delivery-csv ALL --out PKGDIR

  Z3  = HOI_hermlocked_1d_campaign_v3_20261118.zip (job 1906830's package; its pinned tree is copied byte for byte, every file
        checked against that zip's own manifest)
  Z1  = HOI_hermes_1d_rerun_20261103.zip (job 1904765's package): the comparator code identity is ASSERTED: hermes_core /
        hermes_cases / hermes_scheme of Z1 == those of the v3 pinned tree, and every module of Z1's pinned tree under integrators/,
        equations/, benchmark/ that the comparator path imports is byte-identical in the v3 pinned tree (ALLOWED_DIFF: none on
        that path; the only differences are files absent from Z1: integrators/sanaa/hermlocked.py and plotting modules)
  PS  = the recost bundle's inputs_from_mseas folder (price tables of jobs 1906652 / 1907171 = recost basis and of the v3 run =
        stored basis) with SHA256_on_mseas.txt + SHA256_on_mseas_missing6_job1907171.txt; every shipped table must equal its mseas sha256
  ALL = the 23 Dec delivery all_runs.csv (the identity expectations at M 256: HERM of the case's series at IDENT_HERM_N, ARK3 / BDF4
        ladder N 16)
Writes PKGDIR/partI_1d_runs_20261223/ (the folder unzipped on mseas), PKGDIR/HOI_partI_1d_runs_20261223.zip and its .sha256."""
import os, sys, csv, json, zipfile, hashlib, argparse, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = 'partI_1d_runs_20261223'
PIN = 'pinned/7131a955_wt20261030'
V3_FOLDER = 'hermlocked_1d_campaign_v3'
V3_MAN = 'hermlocked_1d_campaign_v3_manifest.sha256'
V3_ZIP_SHA = 'bc77fff7'                      # prefix recorded in the v3 bundle README / build.json
Z1_MAN_SHA = 'b2dea10c998ef082'              # job 1904765's run identity (manifest sha256 prefix)
JOB_FILES = ('p1_plan.py', 'p1_task.py', 'p1_cmp.py', 'p1_job.py', 'p1_assemble.py', 'submit_partI_1d.sh', 'test_p1.py')
CASE_KEYS = ('F1_n1', 'F6_n0p7', 'F3_sindecay_n0', 'F9_zeldovich', 'F5_S10_k0p02_n1')
# Sanaa 23 Dec: HERM series per case (= p1_plan.PIECE_TOL); the HERM identity rung = the stored first-fallback rung (pieces run, so
# the piece tolerance matters), N 16 for the heated rod (no fallback in its stored ladder)
SERIES_OF = {'F1_n1': 'ptol1e-7_B19', 'F6_n0p7': 'ptol1e-7_B19', 'F3_sindecay_n0': 'ptol3e-10_B19', 'F9_zeldovich': 'ptol1e-7_B19',
             'F5_S10_k0p02_n1': 'ptol1e-7_B19'}
IDENT_HERM_N = {'F1_n1': 16, 'F6_n0p7': 12, 'F3_sindecay_n0': 32, 'F9_zeldovich': 8, 'F5_S10_k0p02_n1': 6}
FAMS = ('F1', 'F3', 'F5', 'F6', 'F9'); MS = (256, 512, 1024, 2048)
RECOST = 'csv/HERMES_1d_rerun/lform_speed_recost_job1904765/run_2026-11-12_1916/prices_analytic'
MISSING6 = 'csv/HERMES_1d_rerun/lform_speed_recost_missing6/run_2026-11-20_0028/prices_analytic'
STORED = 'csv/HERM_LOCKED_1d/hermLOCKED_four_series/raw_runs_and_work/run_2026-11-19_0338_hermLOCKED_4series/prices'
CMP_PATH = ('integrators/', 'equations/', 'benchmark/', 'io/', 'ml/training/', 'ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/',
            'ml/hermes_1d_rerun/hermes_core.py', 'ml/hermes_1d_rerun/hermes_cases.py', 'ml/hermes_1d_rerun/hermes_scheme.py')
ONLY_IN_V3_OK = ('integrators/sanaa/hermlocked.py', 'benchmark/gm_style.py')     # + every file of benchmark/hermes_1d_rerun_plots/ (plots)
# plotting / analysis modules that changed between 721cff9d and 7131a955; none is imported on the run path (grep: only comments name
# them in equations/, benchmark/arm_tree.py, ml/training/splits.py); every task also records that none of them was imported
ALLOWED_DIFF = ('benchmark/arm_plots.py', 'benchmark/generalisation.py', 'benchmark/high_q_cost_error.py', 'benchmark/high_q_plots.py',
                'benchmark/high_q_throughout_curves.py', 'benchmark/high_q_vs_q.py')


def sha(b): return hashlib.sha256(b).hexdigest()


def man_of(text):
    out = {}
    for line in text.splitlines():
        if line.strip(): h, p = line.split(None, 1); out[p.strip().lstrip('*')] = h
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ('--v3-zip', '--rerun-zip', '--prices-src', '--delivery-csv', '--out'): ap.add_argument(k, required=True)
    ap.add_argument('--replace', action='store_true', help='rebuild: first remove exactly the files the previous build listed in its manifest')
    a = ap.parse_args(argv)
    dst = os.path.join(a.out, FOLDER)
    if os.path.exists(dst):
        if not a.replace: raise SystemExit(f'{dst} exists: refusing to overwrite (--replace removes only the previous build\'s own files)')
        mp = os.path.join(dst, f'{FOLDER}_manifest.sha256')
        if os.path.isfile(mp): own = list(man_of(open(mp).read())) + [f'{FOLDER}_manifest.sha256']
        else:                  # an interrupted build: only step 1 ran (the pinned files of the v3 manifest)
            m3p = man_of(zipfile.ZipFile(a.v3_zip).read(f'{V3_FOLDER}/{V3_MAN}').decode()); own = [r for r in m3p if r.startswith(PIN + '/')]
            own += list(JOB_FILES) + ['prices/PRICES_SHA256.txt', 'prices/SOURCES.txt', 'expected/expected_identity.json']
            own += [f'prices/{b}/{sub}/prices_{fa}_M{M}.{sub}' for b in ('recost', 'stored') for sub in ('csv', 'json') for fa in FAMS for M in MS]
        for rel in own:
            if os.path.isfile(os.path.join(dst, rel)): os.remove(os.path.join(dst, rel))
        for root, dirs, files in sorted(os.walk(dst), key=lambda x: -len(x[0])):
            if not os.listdir(root): os.rmdir(root)
        for f in (f'HOI_{FOLDER}.zip', f'HOI_{FOLDER}.zip.sha256', 'build.json'):
            if os.path.isfile(os.path.join(a.out, f)): os.remove(os.path.join(a.out, f))
        if os.path.exists(dst): raise SystemExit(f'{dst} holds files the previous build did not write: not touched; stop')
    z3b = open(a.v3_zip, 'rb').read()
    if not sha(z3b).startswith(V3_ZIP_SHA): raise SystemExit(f'v3 zip sha256 {sha(z3b)[:16]} != {V3_ZIP_SHA}')
    z3 = zipfile.ZipFile(a.v3_zip); m3 = man_of(z3.read(f'{V3_FOLDER}/{V3_MAN}').decode())
    # 1. the pinned tree of job 1906830, byte for byte
    n = 0
    for rel, h in m3.items():
        if not rel.startswith(PIN + '/'): continue
        b = z3.read(f'{V3_FOLDER}/{rel}')
        if sha(b) != h: raise SystemExit(f'v3 zip file {rel} does not match its manifest')
        p = os.path.join(dst, rel); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(b); n += 1
    print(f'pinned tree: {n} files from the v3 zip (manifest-checked)')
    # 2. comparator code identity with job 1904765
    z1 = zipfile.ZipFile(a.rerun_zip); m1t = z1.read('hermes_1d_rerun/hermes_1d_rerun_manifest.sha256')
    if not sha(m1t).startswith(Z1_MAN_SHA): raise SystemExit('1904765 manifest is not the job identity')
    m1 = man_of(m1t.decode()); bad = []; checked = 0
    for f in ('hermes_core.py', 'hermes_cases.py', 'hermes_scheme.py'):
        if m1.get(f) != m3.get(f'{PIN}/HighOrderIntegration/ml/hermes_1d_rerun/{f}'): bad.append(f'job file {f}')
    P1 = 'pinned/721cff9d_wt20261103/HighOrderIntegration/'
    for rel, h in m1.items():
        if not rel.startswith(P1) or not rel.endswith('.py'): continue
        sub = rel[len(P1):]
        if not sub.startswith(CMP_PATH): continue
        h3 = m3.get(f'{PIN}/HighOrderIntegration/{sub}'); checked += 1
        if h3 != h and sub not in ALLOWED_DIFF: bad.append(f'{sub}: 1904765 {h[:12]} v3 {str(h3)[:12]}')
    only3 = sorted(r[len(PIN + '/HighOrderIntegration/'):] for r in m3 if r.startswith(PIN + '/HighOrderIntegration/') and r.endswith('.py')
                   and r[len(PIN + '/HighOrderIntegration/'):].startswith(CMP_PATH[:3])
                   and 'pinned/721cff9d_wt20261103/HighOrderIntegration/' + r[len(PIN + '/HighOrderIntegration/'):] not in m1)
    unexpected = [x for x in only3 if x not in ONLY_IN_V3_OK and not x.startswith('benchmark/hermes_1d_rerun_plots/')]
    if bad: raise SystemExit('comparator path differs from job 1904765: ' + '; '.join(bad))
    print(f'comparator path: {checked} modules byte-identical to job 1904765; only in v3: {only3}' + (f' (UNEXPECTED: {unexpected})' if unexpected else ''))
    if unexpected: raise SystemExit('unexpected modules on the comparator path')
    # 3. the job files (LF only)
    for f in JOB_FILES:
        b = open(os.path.join(HERE, f), 'rb').read()
        if b'\r' in b: raise SystemExit(f'CRLF in {f}')
        open(os.path.join(dst, f), 'wb').write(b)
    # 4. price tables (both bases), checked against the sha256 taken on mseas
    mm = man_of(open(os.path.join(a.prices_src, 'SHA256_on_mseas.txt')).read())            # job 1906652 + the v3 run
    mm.update(man_of(open(os.path.join(a.prices_src, 'SHA256_on_mseas_missing6_job1907171.txt')).read()))   # job 1907171
    rows = []
    for fam in FAMS:
        for M in MS:
            for base, src in (('recost', MISSING6 if (fam == 'F9' and M in (512, 2048)) else RECOST), ('stored', STORED)):
                for sub, ext in (('csv', 'csv'), ('json', 'json')):
                    rel = f'{src}/{sub}/prices_{fam}_M{M}.{ext}'; p = os.path.join(a.prices_src, rel)
                    if not os.path.isfile(p):
                        if ext == 'json': continue
                        raise SystemExit(f'missing {rel}')
                    b = open(p, 'rb').read()
                    if mm.get(rel) != sha(b): raise SystemExit(f'{rel}: sha256 differs from the mseas list')
                    out_rel = f'{base}/{sub}/prices_{fam}_M{M}.{ext}'
                    q = os.path.join(dst, 'prices', out_rel); os.makedirs(os.path.dirname(q), exist_ok=True); open(q, 'wb').write(b)
                    rows.append((sha(b), out_rel, rel))
    with open(os.path.join(dst, 'prices', 'PRICES_SHA256.txt'), 'w', newline='\n') as fh:
        for h, r, _s in rows: fh.write(f'{h}  {r}\n')
    with open(os.path.join(dst, 'prices', 'SOURCES.txt'), 'w', newline='\n') as fh:
        fh.write('shipped table <- path under data/comparators/testing on mseas (sha256 equal to SHA256_on_mseas.txt of the recost bundle)\n')
        for h, r, s in rows: fh.write(f'{r}  <-  {s}\n')
    print(f'price tables: {len(rows)} files')
    # 5. identity expectations from the 23 Dec delivery
    exp = {}
    for r in csv.DictReader(open(a.delivery_csv, encoding='utf-8')):
        key, M = r['cell'].split('__M')
        if key not in CASE_KEYS or M != '256' or r['N'] not in ('16', str(IDENT_HERM_N[key])): continue
        if r['scheme'] == 'HERM' and r['series'] == SERIES_OF[key] and r['N'] == str(IDENT_HERM_N[key]):
            exp.setdefault(key, dict(cmp={}))['herm'] = dict(N=IDENT_HERM_N[key], series=r['series'], err_l2=float(r['err_l2']), err_linf=float(r['err_linf']),
                                                             C_stored=float(r['C_stored']), C_recost=float(r['C_recost']),
                                                             C_start=float(r['C_start']), ref_sha=r['ref_sha'])
        elif r['scheme'] in ('ARK3', 'BDF4') and r['run_kind'] == 'ladder' and r['N'] == '16':
            exp.setdefault(key, dict(cmp={}))['cmp'][r['scheme']] = dict(N=16, err_l2=float(r['err_l2']), err_linf=float(r['err_linf']),
                                                                         C_stored=float(r['C_stored']), C_recost=float(r['C_recost']),
                                                                         C_stored_with_start=float(r['C_stored_with_start']), ref_sha=r['ref_sha'])
    miss = [k for k in CASE_KEYS if k not in exp or 'herm' not in exp[k] or len(exp[k]['cmp']) != 2]
    if miss: raise SystemExit(f'identity expectations missing for {miss}')
    os.makedirs(os.path.join(dst, 'expected'), exist_ok=True)
    json.dump(dict(sorted(exp.items())), open(os.path.join(dst, 'expected', 'expected_identity.json'), 'w', newline='\n'), indent=1, sort_keys=True)
    # 6. manifest (every file), zip, sha
    files = []
    for root, _d, fs in os.walk(dst):
        for f in fs:
            p = os.path.join(root, f); files.append(os.path.relpath(p, dst).replace(os.sep, '/'))
    files.sort()
    man = ''.join(f'{sha(open(os.path.join(dst, f), "rb").read())}  {f}\n' for f in files)
    open(os.path.join(dst, f'{FOLDER}_manifest.sha256'), 'w', newline='\n').write(man)
    zp = os.path.join(a.out, f'HOI_{FOLDER}.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files + [f'{FOLDER}_manifest.sha256']:
            zi = zipfile.ZipInfo(f'{FOLDER}/{f}', date_time=(2026, 12, 23, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if f.endswith('.sh') else 0o644) << 16
            z.writestr(zi, open(os.path.join(dst, f), 'rb').read())
    zs = sha(open(zp, 'rb').read())
    open(zp + '.sha256', 'w', newline='\n').write(f'{zs}  HOI_{FOLDER}.zip\n')
    msha = sha(man.encode())
    json.dump(dict(folder=FOLDER, n_files=len(files) + 1, manifest_sha256=msha, zip_sha256=zs, v3_zip_sha256=sha(z3b),
                   rerun_manifest_sha256=sha(m1t), comparator_modules_checked=checked, only_in_v3=only3),
              open(os.path.join(a.out, 'build.json'), 'w'), indent=1)
    print(f'zip {zp}  sha256 {zs}  manifest {msha}  files {len(files) + 1}')


if __name__ == '__main__':
    main()
