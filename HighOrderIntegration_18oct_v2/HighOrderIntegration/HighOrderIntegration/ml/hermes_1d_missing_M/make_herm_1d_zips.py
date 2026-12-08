"""make_herm_1d_zips.py -- PACKAGING (laptop only; reads this folder and the plotting folder, runs nothing; NOT shipped).

  python make_herm_1d_zips.py OUT_DIR
writes OUT_DIR/herm_1d_missing_M_submit.zip  (ONE folder hermes_1d_missing_M/: hermes_cases.py, missing_job.py,
       submit_hermes_1d_missing_M.sh, test_hermes_1d_missing_M.py, README.txt, hermes_1d_missing_M_manifest.sha256)
   and OUT_DIR/herm_1d_plots_allcases.zip   (plots/herm_plots_v2.py, plots/herm_exact_tables.py, plots/README.txt;
       unzipped with -o inside ml/hermes_1d_rerun, it replaces the plot script there)
plus a .sha256 beside each. Refuses CRLF and an existing zip."""
import os, sys, hashlib, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'benchmark', 'hermes_1d_rerun_plots')
FOLDER = 'hermes_1d_missing_M'
SHIP = ('hermes_cases.py', 'missing_job.py', 'submit_hermes_1d_missing_M.sh', 'test_hermes_1d_missing_M.py', 'README.txt')
PLOT_SHIP = (('herm_plots_v2.py', os.path.join(PLOTS, 'herm_plots_v2.py')), ('herm_exact_tables.py', os.path.join(PLOTS, 'herm_exact_tables.py')),
             ('README.txt', os.path.join(PLOTS, 'README_allcases.txt')))


def read(p):
    b = open(p, 'rb').read()
    if b'\r' in b: raise SystemExit(f'CRLF in {p}')
    return b


def write_zip(zp, files):
    if os.path.exists(zp): raise SystemExit(f'{zp} exists: move it aside')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for k in sorted(files):
            zi = zipfile.ZipInfo(k, date_time=(2026, 11, 9, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if k.endswith('.sh') else 0o644) << 16
            z.writestr(zi, files[k])
    sha = hashlib.sha256(open(zp, 'rb').read()).hexdigest()
    open(zp + '.sha256', 'w', newline='\n').write(f'{sha}  {os.path.basename(zp)}\n')
    print(f'{zp}: {len(files)} files, sha256 {sha}')


def main(argv):
    if not argv: print(__doc__); return 2
    out = argv[0]; os.makedirs(out, exist_ok=True)
    files = {m: read(os.path.join(HERE, m)) for m in SHIP}
    man = ''.join(f'{hashlib.sha256(files[k]).hexdigest()}  {k}\n' for k in sorted(files)).encode()
    files[f'{FOLDER}_manifest.sha256'] = man
    write_zip(os.path.join(out, 'herm_1d_missing_M_submit.zip'), {f'{FOLDER}/{k}': v for k, v in files.items()})
    print(f'  manifest sha256 {hashlib.sha256(man).hexdigest()}')
    write_zip(os.path.join(out, 'herm_1d_plots_allcases.zip'), {f'plots/{k}': read(p) for k, p in PLOT_SHIP})
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
